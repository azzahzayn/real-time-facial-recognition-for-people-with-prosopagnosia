# Command Line: from common import FramePacket, EventBus, setup_logger
"""
Description: Common package initialization module.
Purpose: Exports data schemas, asynchronous event bus, and logging utilities.
Contribution: Simplifies module imports across the face AR system.
"""
# Common package imports
from common.schemas import (
    CameraIntrinsics,
    FramePacket,
    BBox,
    Landmarks5pt,
    DetectionResult,
    PointCloud,
    FaceMesh,
    TexturedFaceMesh,
    Embedding,
    Identity,
    RecognitionResult
)
from common.event_bus import EventBus
from common.logging import setup_logger
