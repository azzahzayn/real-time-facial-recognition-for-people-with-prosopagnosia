# Command Line: from modules.capture import Camera, WebcamCamera, RealSenseCamera, MockCamera, FileReplayCamera
"""
Description: Frame and depth capture module initialization.
Purpose: Exports camera interfaces, configurations, hardware drivers, and simulator classes.
Contribution: Provides unified camera capture capabilities across physical hardware and synthetic inputs.
"""
from modules.capture.device_interface import Camera
from modules.capture.config import CameraConfig
from modules.capture.file_replay_camera import FileReplayCamera
from modules.capture.realsense_camera import RealSenseCamera
from modules.capture.mock_camera import MockCamera
from modules.capture.webcam_camera import WebcamCamera

