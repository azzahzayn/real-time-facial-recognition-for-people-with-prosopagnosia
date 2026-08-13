"""Depth Anything V2 based monocular depth estimation for RGB webcam frames."""

from typing import Optional

import numpy as np
from PIL import Image


class DepthAnythingEstimator:
    """Estimate metric indoor depth from an RGB image using Depth Anything V2.

    The selected checkpoint is the Small indoor metric model. Unlike the usual
    relative-depth Depth Anything V2 checkpoint, this variant is fine-tuned for
    metric depth estimation and is therefore a better fit for the existing
    point-cloud back-projection code, which expects depth in meters.
    """

    MODEL_ID = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"

    def __init__(self, model_id: Optional[str] = None, device: Optional[str] = None):
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self.model_id = model_id or self.MODEL_ID
        self.device = device or self._select_device()

        self.processor = AutoImageProcessor.from_pretrained(self.model_id)
        self.model = AutoModelForDepthEstimation.from_pretrained(self.model_id)
        self.model = self.model.to(self.device).eval()

    @staticmethod
    def _select_device() -> str:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def predict(self, rgb: np.ndarray) -> np.ndarray:
        """Return an HxW float32 metric depth map in meters.

        Args:
            rgb: RGB uint8 image with shape (H, W, 3).

        Returns:
            float32 depth map with the same HxW resolution as the input.
        """
        if not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("rgb must be a NumPy array with shape (H, W, 3)")

        height, width = rgb.shape[:2]
        image = Image.fromarray(rgb.astype(np.uint8), mode="RGB")
        inputs = self.processor(images=image, return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}

        import torch
        import torch.nn.functional as F

        with torch.inference_mode():
            outputs = self.model(**inputs)
            predicted_depth = outputs.predicted_depth

            # Restore the prediction to the original camera-frame resolution.
            depth = F.interpolate(
                predicted_depth.unsqueeze(1),
                size=(height, width),
                mode="bicubic",
                align_corners=False,
            ).squeeze(1)

        depth_np = depth[0].detach().float().cpu().numpy()
        depth_np = np.nan_to_num(depth_np, nan=0.0, posinf=20.0, neginf=0.0)
        depth_np = np.clip(depth_np, 0.0, 20.0).astype(np.float32)
        return depth_np

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        return self.predict(rgb)
