"""Visualization helpers for Depth Anything and facial-feature depth stability."""

from collections import deque
from typing import Dict, List, Tuple

import cv2
import numpy as np


FEATURE_NAMES = ["Left Eye", "Right Eye", "Nose", "Mouth", "Chin"]


class FeatureDepthStability:
    """Keeps a short history of five facial-feature depth measurements."""

    def __init__(self, history_size: int = 20):
        self.history_size = history_size
        self.history: Dict[str, deque] = {
            name: deque(maxlen=history_size) for name in FEATURE_NAMES
        }

    @staticmethod
    def _sample_depth(depth: np.ndarray, x: float, y: float, radius: int = 3) -> float:
        h, w = depth.shape[:2]
        cx, cy = int(round(x)), int(round(y))
        x1, x2 = max(0, cx - radius), min(w, cx + radius + 1)
        y1, y2 = max(0, cy - radius), min(h, cy + radius + 1)
        patch = depth[y1:y2, x1:x2]
        valid = patch[np.isfinite(patch) & (patch > 0)]
        if valid.size == 0:
            return float("nan")
        # Median is more stable than taking one pixel directly.
        return float(np.median(valid))

    def update(self, depth: np.ndarray, landmarks: np.ndarray) -> Dict[str, float]:
        """Add the current five feature depths and return current values."""
        values: Dict[str, float] = {}
        for name, (x, y) in zip(FEATURE_NAMES, landmarks):
            value = self._sample_depth(depth, x, y)
            values[name] = value
            if np.isfinite(value):
                self.history[name].append(value)
        return values

    def statistics(self, name: str) -> Tuple[float, float]:
        values = np.asarray(self.history[name], dtype=np.float32)
        if values.size == 0:
            return float("nan"), float("nan")
        return float(values.mean()), float(values.std())

    def reset(self) -> None:
        for values in self.history.values():
            values.clear()


def colorize_depth(depth: np.ndarray) -> np.ndarray:
    """Create a visually useful Inferno-style depth image.

    The visualization is normalized per frame for contrast. It is only a
    visualization; it does not change the metric depth stored in FramePacket.
    """
    valid = np.isfinite(depth) & (depth > 0)
    if not np.any(valid):
        return np.zeros((*depth.shape, 3), dtype=np.uint8)

    values = depth[valid]
    lo = float(np.percentile(values, 2))
    hi = float(np.percentile(values, 98))
    if hi <= lo:
        hi = lo + 1e-6

    normalized = np.zeros_like(depth, dtype=np.float32)
    normalized[valid] = 1.0 - np.clip((depth[valid] - lo) / (hi - lo), 0.0, 1.0)

    # Invert metric depth for display so closer surfaces appear brighter,
    # matching the intuitive presentation style used in monocular-depth demos.
    # OpenCV's INFERNO colormap gives the same kind of warm depth display
    # commonly used in Depth Anything demos.
    return cv2.applyColorMap((normalized * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)


def draw_feature_overlay(
    rgb: np.ndarray,
    landmarks: np.ndarray,
    values: Dict[str, float],
    stability: FeatureDepthStability,
    fps: float,
) -> np.ndarray:
    """Draw feature points, depth labels, and a stability HUD on an RGB frame."""
    frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).copy()

    # Dark translucent HUD panel.
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (330, 255), (20, 20, 20), -1)
    frame = cv2.addWeighted(overlay, 0.78, frame, 0.22, 0)

    cv2.putText(
        frame,
        "STAGE 5: DEPTH STABILITY",
        (22, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (0, 255, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"CPU FPS: {fps:.1f} | N={stability.history_size}",
        (22, 57),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (0, 230, 120),
        1,
        cv2.LINE_AA,
    )
    cv2.line(frame, (22, 68), (318, 68), (100, 100, 100), 1)

    cv2.putText(frame, "Feature        Current   Mean   StdDev", (22, 88),
                cv2.FONT_HERSHEY_SIMPLEX, 0.34, (210, 210, 210), 1, cv2.LINE_AA)

    # The camera depth is metric in this implementation, so show meters.
    y = 112
    for name in FEATURE_NAMES:
        current = values.get(name, float("nan"))
        mean, std = stability.statistics(name)
        current_s = f"{current:.2f}m" if np.isfinite(current) else "--"
        mean_s = f"{mean:.2f}" if np.isfinite(mean) else "--"
        std_s = f"{std:.2f}" if np.isfinite(std) else "--"
        cv2.putText(
            frame,
            f"{name:<11} {current_s:>6} {mean_s:>6} {std_s:>6}",
            (22, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.36,
            (0, 220, 255) if name == "Nose" else (230, 230, 230),
            1,
            cv2.LINE_AA,
        )
        y += 25

    cv2.putText(
        frame,
        "* depth values are estimated from RGB",
        (22, 239),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.30,
        (180, 180, 180),
        1,
        cv2.LINE_AA,
    )

    point_colors = [(255, 165, 0), (255, 165, 0), (0, 255, 255), (0, 165, 255), (0, 140, 255)]
    labels = ["Left Eye", "Right Eye", "Nose", "Mouth", "Chin"]
    # Use the five existing landmarks. The fifth point is represented by the
    # average mouth/chin position because the detector's schema stores only
    # two mouth corners, not a chin point.
    display_points = np.asarray(landmarks, dtype=np.float32).copy()
    if display_points.shape[0] >= 5:
        display_points[4] = (display_points[3] + display_points[4]) / 2.0

    for idx, ((x, y), label) in enumerate(zip(display_points, labels)):
        px, py = int(round(x)), int(round(y))
        cv2.circle(frame, (px, py), 5, point_colors[idx], -1)
        cv2.circle(frame, (px, py), 7, (0, 0, 0), 1)
        value = values.get(FEATURE_NAMES[idx], float("nan"))
        text = f"{label}: {value:.2f}m" if np.isfinite(value) else f"{label}: --"
        tx = min(max(px + 8, 5), frame.shape[1] - 150)
        ty = min(max(py - 5, 15), frame.shape[0] - 5)
        cv2.putText(frame, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.32,
                    (255, 255, 255), 1, cv2.LINE_AA)

    return frame


def draw_depth_header(depth_bgr: np.ndarray, fps: float) -> np.ndarray:
    """Add a title and FPS to the colorized depth window."""
    frame = depth_bgr.copy()
    cv2.putText(frame, f"CPU FPS: {fps:.1f}", (16, 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, "Depth Anything V2 - Colorized Depth Map", (16, frame.shape[0] - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (240, 240, 240), 1, cv2.LINE_AA)
    return frame
