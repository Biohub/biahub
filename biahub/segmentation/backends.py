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

``check`` takes the configured model (``biahub.settings``); ``load``, ``segment`` and
``check_plane`` the model resolved against the input plate (``biahub.segment.ResolvedModel``);
``warm`` a ``pretrained_model``; ``stage`` the ``pretrained_model`` of every model of the
backend in the job.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from biahub.segmentation.methods import cellpose, microsam


@dataclass(frozen=True)
class Backend:
    check: Callable[[Any], None]
    warm: Callable[[str], Any]
    stage: Callable[[list[str]], Any]
    load: Callable[[Any, Any], Any]
    segment: Callable[[Any, Any, Any], Any]
    check_plane: Callable[[Any, int, int], None]


def _no_plane_check(model, y_size: int, x_size: int) -> None:
    return None


BACKENDS: dict[str, Backend] = {
    "cellpose": Backend(
        check=lambda model: cellpose.check_cellpose_model_name(model.pretrained_model),
        warm=cellpose.warm_cellpose_weights,
        # cellpose stages its whole weights directory, whatever the model names.
        stage=lambda pretrained_models: cellpose.stage_cellpose_weights(),
        load=lambda model, device: cellpose.load_cellpose_model(
            model.pretrained_model, device
        ),
        segment=cellpose.segment,
        check_plane=_no_plane_check,
    ),
    "microsam": Backend(
        check=lambda model: microsam.check_microsam_model(
            model.pretrained_model, model.engine, model.eval_args
        ),
        warm=microsam.warm_microsam_weights,
        stage=microsam.stage_microsam_weights,
        load=lambda model, device: microsam.load_microsam_model(
            model.pretrained_model, model.engine, device
        ),
        segment=microsam.segment,
        check_plane=microsam.check_plane,
    ),
}
