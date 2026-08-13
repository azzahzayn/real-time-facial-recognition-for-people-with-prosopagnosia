import logging
from typing import List, Optional
from common.schemas import FramePacket, RecognitionResult
from modules.detection.detector import FaceDetector
from modules.detection.alignment import align_face
from modules.embedding.embedder import FaceEmbedder
from modules.database.repository import IdentityRepository
from modules.recognition.identity_tracker import IdentityTracker
from modules.reconstruction.model_wrapper import FaceReconstructor
from modules.color_projection.projector import ColorProjector
from modules.pose_generation.renderer import PoseGenerator
from modules.depth.feature_embedding import build_depth_embedding

logger = logging.getLogger("face_ar_system.recognition")


class RecognitionPipeline:
    def __init__(
        self,
        detector: FaceDetector,
        embedder: FaceEmbedder,
        repository: IdentityRepository,
        tracker: Optional[IdentityTracker] = None,
        reconstructor: Optional[FaceReconstructor] = None,
        projector: Optional[ColorProjector] = None,
        pose_gen: Optional[PoseGenerator] = None
    ):
        self.detector = detector
        self.embedder = embedder
        self.repository = repository
        self.tracker = tracker or IdentityTracker()
        self.reconstructor = reconstructor or FaceReconstructor()
        self.projector = projector or ColorProjector()
        self.pose_gen = pose_gen or PoseGenerator(target_size=(112, 112))

    def process_frame(self, packet: FramePacket) -> List[RecognitionResult]:
        """Run RGB face recognition and fuse it with the live depth signature."""
        det_result = self.detector.detect(packet.rgb)
        if not det_result.boxes:
            return self.tracker.update([], [], [], packet.timestamp)

        raw_identities = []
        raw_confidences = []

        for bbox, landmarks in zip(det_result.boxes, det_result.landmarks):
            try:
                face_crop = align_face(packet.rgb, landmarks)
                embedding = self.embedder.embed(face_crop)

                # Build a distance-normalized facial-depth signature from the
                # same face. It is compared against the stored enrollment signature.
                depth_embedding = None
                try:
                    depth_embedding = build_depth_embedding(packet.depth, landmarks, bbox)
                except Exception as depth_err:
                    logger.warning(f"Depth feature extraction failed; using face-only match: {depth_err}")

                name, score = self.repository.search_nearest(embedding, depth_embedding)

                raw_identities.append(name)
                raw_confidences.append(score)
            except Exception as e:
                logger.error(f"Failed to process face in pipeline: {e}", exc_info=True)
                raw_identities.append(None)
                raw_confidences.append(0.0)

        return self.tracker.update(
            bboxes=det_result.boxes,
            identities=raw_identities,
            confidences=raw_confidences,
            timestamp=packet.timestamp
        )
