# pyrefly: ignore [missing-import]
import cv2
import numpy as np
import time
from typing import Optional
from common.schemas import FramePacket
from modules.capture.device_interface import Camera
from modules.capture.config import CameraConfig
from modules.depth.depth_anything_estimator import DepthAnythingEstimator


class WebcamCamera(Camera):
    def __init__(
        self,
        config: Optional[CameraConfig] = None,
        depth_estimator: Optional[DepthAnythingEstimator] = None,
    ):
        self.config = config or CameraConfig()
        self.cap = None
        self._started = False
        self.depth_estimator = depth_estimator

    def start(self) -> None:
        # Use the default OpenCV camera backend. This is intentionally
        # plain VideoCapture(0) because the user's physical webcam is
        # confirmed to open successfully with this exact call on Windows.
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            # Make sure the handle is released before reporting failure.
            self.cap.release()
            self.cap = None
            raise RuntimeError(
                "Could not open webcam index 0. The camera works with OpenCV "
                "VideoCapture(0), so check whether another application has "
                "claimed it or whether the camera became unavailable."
            )

        # Try to configure the resolution
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.height)
        self.cap.set(cv2.CAP_PROP_FPS, self.config.fps)

        # Read actual resolution set by hardware
        actual_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if actual_w > 0 and actual_h > 0:
            self.config.width = actual_w
            self.config.height = actual_h
            # Recalculate cx, cy dynamically
            self.config.cx = actual_w / 2.0
            self.config.cy = actual_h / 2.0

        # Load Depth Anything only once, not once per frame.
        if self.depth_estimator is None:
            self.depth_estimator = DepthAnythingEstimator()

        self._started = True

    def stop(self) -> None:
        if self.cap:
            self.cap.release()
            self.cap = None
        self._started = False

    def read(self) -> FramePacket:
        if not self._started or not self.cap:
            raise RuntimeError("WebcamCamera not started. Call start() first.")

        ret, frame = self.cap.read()
        if not ret:
            raise RuntimeError("Failed to read frame from webcam.")

        # OpenCV captures in BGR, convert to RGB.
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Estimate metric indoor depth from the same RGB camera frame.
        depth = self.depth_estimator.predict(rgb)

        return FramePacket(
            rgb=rgb,
            depth=depth,
            intrinsics=self.config.to_intrinsics(),
            timestamp=time.time(),
        )
