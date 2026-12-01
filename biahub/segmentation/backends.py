"""The segmentation backends ``biahub segment`` can run, keyed by a model's ``backend``.

Each backend provides the same hooks, so ``biahub/segment.py`` looks them up instead of
branching on the backend:

=================  ===========================  =============================================
hook               runs on                      does
=================  ===========================  =============================================
``check``          head node                    refuse a model that cannot run (name, extra,
                                                arguments) before anything is scaffolded
``warm``           head node, ``--init``        fetch the weights into the shared cache once
``stage``          worker, before the import    copy the weights to node-local scratch
``load``           worker, cached per process   build the model on a device
``segment``        worker, per timepoint        CZYX image -> (Z, Y, X) labels
``check_plane``    head node                    refuse a plane the model cannot segment
=================  ===========================  =============================================

``check`` takes the model as configured (a ``biahub.settings`` model: it runs before the
config is resolved against a plate); the other hooks take models resolved against the
input plate (``biahub.segment.ResolvedModel``), ``stage`` all of the backend's models in
the job. ``check_plane`` defaults to accepting every plane.

To add a backend: a module in ``methods/`` with these functions, its settings class in
``biahub/settings.py`` (with a ``backend`` literal and a ``Tag`` in
``SegmentationModelConfig``), and an entry in :data:`BACKENDS`.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from biahub.segmentation.methods import cellpose, microsam

if TYPE_CHECKING:
    import numpy as np
    import torch

    from biahub.segment import ResolvedModel


def _accept_every_plane(model: "ResolvedModel", y_size: int, x_size: int) -> None:
    return None


@dataclass(frozen=True)
class Backend:
    check: Callable[[Any], None]
    warm: Callable[["ResolvedModel"], Any]
    stage: Callable[[list["ResolvedModel"]], Any]
    load: Callable[["ResolvedModel", "torch.device"], Any]
    segment: Callable[["np.ndarray", "ResolvedModel", Any], "np.ndarray"]
    check_plane: Callable[["ResolvedModel", int, int], None] = _accept_every_plane


# --- cellpose 4


def _cellpose_check(model) -> None:
    cellpose.check_cellpose_model_name(model.pretrained_model)


def _cellpose_warm(model: "ResolvedModel"):
    return cellpose.warm_cellpose_weights(model.pretrained_model)


def _cellpose_stage(models: list["ResolvedModel"]):
    # cellpose stages its whole weights directory, whatever the models.
    return cellpose.stage_cellpose_weights()


def _cellpose_load(model: "ResolvedModel", device: "torch.device"):
    return cellpose.load_cellpose_model(model.pretrained_model, device)


# --- micro-sam 2


def _microsam_check(model) -> None:
    microsam.check_microsam_model(model.pretrained_model, model.engine, model.eval_args)


def _microsam_warm(model: "ResolvedModel"):
    return microsam.warm_microsam_weights(model.pretrained_model)


def _microsam_stage(models: list["ResolvedModel"]):
    return microsam.stage_microsam_weights([m.pretrained_model for m in models])


def _microsam_load(model: "ResolvedModel", device: "torch.device"):
    return microsam.load_microsam_model(model.pretrained_model, model.engine, device)


BACKENDS: dict[str, Backend] = {
    "cellpose": Backend(
        check=_cellpose_check,
        warm=_cellpose_warm,
        stage=_cellpose_stage,
        load=_cellpose_load,
        segment=cellpose.segment,
    ),
    "microsam": Backend(
        check=_microsam_check,
        warm=_microsam_warm,
        stage=_microsam_stage,
        load=_microsam_load,
        segment=microsam.segment,
        check_plane=microsam.check_plane,
    ),
}
