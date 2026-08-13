"""Depth-based facial geometry features used alongside ArcFace recognition."""

from __future__ import annotations

from typing import Optional
import numpy as np

from common.schemas import BBox, DepthEmbedding, Landmarks5pt


DEPTH_MODEL_VERSION = "Depth-Anything-V2-Metric-Indoor-Small-hf"
DEPTH_FEATURE_VERSION = "five-point-relative-depth-v1"


def _sample(depth: np.ndarray, x: float, y: float, radius: int = 3) -> float:
    h, w = depth.shape[:2]
    cx, cy = int(round(x)), int(round(y))
    x1, x2 = max(0, cx - radius), min(w, cx + radius + 1)
    y1, y2 = max(0, cy - radius), min(h, cy + radius + 1)
    patch = depth[y1:y2, x1:x2]
    valid = patch[np.isfinite(patch) & (patch > 0)]
    if valid.size == 0:
        raise ValueError("No valid depth around facial landmark")
    return float(np.median(valid))


def feature_points(landmarks: Landmarks5pt, bbox: BBox) -> np.ndarray:
    """Return left eye, right eye, nose, mouth center and estimated chin."""
    points = landmarks.points.astype(np.float32)
    mouth_center = (points[3] + points[4]) / 2.0
    chin = np.array([
        (bbox.xmin + bbox.xmax) / 2.0,
        bbox.ymin + 0.90 * (bbox.ymax - bbox.ymin),
    ], dtype=np.float32)
    return np.vstack([points[0], points[1], points[2], mouth_center, chin]).astype(np.float32)


def build_depth_embedding(
    depth: np.ndarray,
    landmarks: Landmarks5pt,
    bbox: BBox,
) -> DepthEmbedding:
    """Build a distance-normalized depth feature vector for one face.

    Raw camera distance is deliberately removed so moving closer to/farther from
    the webcam does not completely change the person's depth signature.
    The vector contains five normalized landmark depths plus four depths relative
    to the nose, giving a compact 9-D facial-depth signature.
    """
    points = feature_points(landmarks, bbox)
    depths = np.array([_sample(depth, x, y) for x, y in points], dtype=np.float32)

    scale = float(np.median(depths))
    if not np.isfinite(scale) or scale <= 1e-6:
        raise ValueError("Invalid depth scale for face")

    normalized = depths / scale
    nose_depth = depths[2]
    relative_to_nose = (depths[[0, 1, 3, 4]] - nose_depth) / scale

    vector = np.concatenate([normalized, relative_to_nose]).astype(np.float32)
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-8:
        raise ValueError("Could not normalize depth feature vector")
    vector /= norm

    return DepthEmbedding(
        vector=vector,
        model_version=DEPTH_MODEL_VERSION,
        feature_version=DEPTH_FEATURE_VERSION,
    )
