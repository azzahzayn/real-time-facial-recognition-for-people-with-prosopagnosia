from pydantic import BaseModel
from typing import Literal


class DatabaseConfig(BaseModel):
    db_path: str = "face_identities.db"
    # Legacy face-only threshold.
    similarity_threshold: float = 0.6
    match_strategy: Literal["min_distance", "centroid"] = "min_distance"

    # Multimodal recognition: 80% ArcFace + 20% depth geometry.
    face_weight: float = 0.80
    depth_weight: float = 0.20
    combined_similarity_threshold: float = 0.72
    # Depth must not rescue a clearly bad face match.
    face_gate_threshold: float = 0.45
