"""The device every segmentation job runs on: a GPU, or a loud failure, never a silent CPU."""

import pytest
import torch

from biahub.segmentation.devices import segmentation_device


def test_segmentation_device_cpu_when_not_requested():
    assert segmentation_device(gpu=False) == torch.device("cpu")


def test_segmentation_device_raises_instead_of_falling_back(monkeypatch):
    """An unusable GPU must fail loudly, not silently segment on the CPU."""

    def unavailable(*args, **kwargs):
        raise RuntimeError("CUDA error: all CUDA-capable devices are busy or unavailable")

    monkeypatch.setattr(torch, "zeros", unavailable)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")

    with pytest.raises(RuntimeError, match="Refusing to fall back to the CPU") as excinfo:
        segmentation_device(gpu=True)

    # The message has to carry enough to debug the node it happened on.
    assert "CUDA_VISIBLE_DEVICES='3'" in str(excinfo.value)
    assert "busy or unavailable" in str(excinfo.value)
