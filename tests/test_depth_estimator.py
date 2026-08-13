import numpy as np
import pytest


def test_depth_estimator_requires_rgb_shape(monkeypatch):
    """Validate the estimator input contract without downloading the model."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from modules.depth.depth_anything_estimator import DepthAnythingEstimator

    estimator = object.__new__(DepthAnythingEstimator)
    with pytest.raises(ValueError):
        estimator.predict(np.zeros((100, 100), dtype=np.uint8))
