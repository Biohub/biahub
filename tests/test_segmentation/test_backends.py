"""biahub/segmentation: the backend registry and the hooks segment calls."""

import typing

import numpy as np


def test_every_backend_a_config_can_name_is_registered():
    from biahub.segmentation.backends import BACKENDS
    from biahub.settings import SegmentationModelConfig

    # SegmentationModelConfig = Annotated[Annotated[A, Tag] | Annotated[B, Tag] | ..., Discriminator]
    union = typing.get_args(SegmentationModelConfig)[0]
    classes = [typing.get_args(member)[0] for member in typing.get_args(union)]
    names = {typing.get_args(cls.model_fields["backend"].annotation)[0] for cls in classes}
    assert len(classes) >= 2
    assert names == set(BACKENDS)


def test_segment_stages_cellpose_weights_before_loading_the_model(fake_cellpose, monkeypatch):
    """Workers must copy the weights to scratch before cellpose is imported and loaded."""
    import biahub.segmentation.methods.cellpose as cellpose_method

    from biahub.segment import _segment_czyx, resolve_models
    from biahub.settings import SegmentationSettings

    calls = []
    real_load = cellpose_method.load_cellpose_model
    monkeypatch.setattr(
        cellpose_method, "stage_cellpose_weights", lambda: calls.append("stage")
    )
    monkeypatch.setattr(
        cellpose_method,
        "load_cellpose_model",
        lambda name, device: calls.append("load") or real_load(name, device),
    )
    settings = SegmentationSettings(
        models={"nuclei": {"pretrained_model": "cpsam_v2", "channels": ["c0"]}}
    )
    models = resolve_models(settings, ["c0"], scale=(1,) * 5, z_size=1)

    _segment_czyx(np.zeros((1, 1, 8, 8), np.float32), models, gpu=False)

    assert calls == ["stage", "load"]


def test_backend_hooks_take_models():
    """warm and stage take resolved models, like load / segment / check_plane."""
    import inspect

    from biahub.segmentation.backends import BACKENDS

    for name, backend in BACKENDS.items():
        for hook in ("warm", "stage", "load", "segment", "check_plane"):
            first = next(iter(inspect.signature(getattr(backend, hook)).parameters))
            assert first in ("model", "models", "czyx_data"), (name, hook, first)
