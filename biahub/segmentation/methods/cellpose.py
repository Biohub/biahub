"""The cellpose 4 backend of ``biahub segment``, and the problems it works around.

Two problems, both observed in one overnight run:

* cellpose resolves its own device in ``cellpose.core.assign_device``, which probes
  CUDA inside a bare ``except: pass`` and quietly returns the CPU whenever the probe
  fails. The CPU is ~130x slower, and nothing says which device was used.
* A cellpose 4 checkpoint is ~1.2 GB and lives in the user's home directory, which
  is an NFS export on Bruno. A per-position fan-out reads that one file from dozens
  of nodes at once.

The first is solved for every backend by :func:`biahub.segmentation.devices.segmentation_device`,
the second by ``warm_cellpose_weights`` (once, on the head node) and
``stage_cellpose_weights`` (per worker; the copy itself is :mod:`biahub.segmentation.staging`).

A third: cellpose 4 ignores ``model_type`` and falls back to ``cpsam_v2`` with only a
log warning when ``pretrained_model`` names a model it does not know.
``load_cellpose_model`` refuses unknown names instead.

A fourth: the cpdino models need the ``dinov3`` package, which only biahub's opt-in
``cpdino`` extra installs (it is not on PyPI and has its own licence). Without it cellpose
only logs "Could not import CPDINO" and fails when the model is built.
``check_cellpose_model_name`` stops at ``--init`` with the install command instead.

:func:`segment` runs a loaded model on one CZYX image (the backend's ``segment`` hook).
"""

import getpass
import importlib.util
import logging
import os
import sys

from pathlib import Path

import click
import numpy as np
import torch

from biahub.segmentation.staging import _copy_weight

logger = logging.getLogger(__name__)


def _cellpose_models_dir() -> Path:
    """Return the directory cellpose loads its weights from."""
    env_dir = os.environ.get("CELLPOSE_LOCAL_MODELS_PATH")
    return Path(env_dir) if env_dir else Path.home() / ".cellpose" / "models"


def stage_cellpose_weights() -> Path | None:
    """Cache the cellpose weights on node-local scratch and point cellpose at them.

    A cellpose 4 checkpoint is ~1.2 GB and lives under ``~/.cellpose/models``, which
    is an NFS export on Bruno. Every task ``torch.load``s it at startup, so a
    plate-wide fan-out reads that one file from dozens of nodes at once; five
    positions of a 291-position run died that way with ``OSError: [Errno 116] Stale
    file handle`` inside ``torch.load``. Copying the weights under ``$TMPDIR`` first
    reduces the burst to one sequential read per node, and every later task landing
    on the same node skips NFS entirely (``$TMPDIR`` is node-local scratch that
    outlives the job, so the cache is warm for the rest of the run).

    Call this BEFORE importing cellpose: ``cellpose.models`` reads
    CELLPOSE_LOCAL_MODELS_PATH into a module constant at import time, so a
    redirection afterwards has no effect. Weights cellpose has never downloaded
    cannot be staged either — see ``warm_cellpose_weights``.

    Returns
    -------
    Path or None
        The staging directory, or ``None`` if staging was skipped — nothing to copy,
        cellpose already imported, or the copy failed. Cellpose then reads its usual
        shared location, exactly as it did before.
    """
    source = _cellpose_models_dir()
    dest = Path(os.environ.get("TMPDIR", "/tmp")) / f"cellpose-models-{getpass.getuser()}"
    if dest == source:
        # Already staged in this process, e.g. a second position on one worker.
        return dest

    if "cellpose.models" in sys.modules:
        logger.warning(
            "cellpose was imported before staging, so its weights directory is "
            "already fixed at %s; reading them over the network instead.",
            source,
        )
        return None

    if not source.is_dir():
        return None

    try:
        weights = sorted(path for path in source.iterdir() if path.is_file())
        if not weights:
            return None
        dest.mkdir(parents=True, exist_ok=True)
        for weight in weights:
            _copy_weight(weight, dest / weight.name)
    except OSError as exc:
        logger.warning("Not staging cellpose weights from %s: %r", source, exc)
        return None

    os.environ["CELLPOSE_LOCAL_MODELS_PATH"] = os.fspath(dest)
    click.echo(f"Staged cellpose weights from {source} in {dest}")
    return dest


# Cellpose 4 models built on a DINOv3 backbone (cellpose.vit.CPDINO).
CPDINO_MODELS = ("cpdino", "cpdino-vitb")


def _dinov3_installed() -> bool:
    return "dinov3" in sys.modules or importlib.util.find_spec("dinov3") is not None


def check_cpdino_dependency(pretrained_model: str) -> None:
    """Raise if a cpdino model is requested and ``dinov3`` is not installed.

    ``dinov3`` comes only with the opt-in ``cpdino`` extra: it is not on PyPI and is
    released under Meta's DINOv3 License, so installing it is the user's choice.
    """
    if pretrained_model not in CPDINO_MODELS or _dinov3_installed():
        return
    raise ValueError(
        f"Cellpose model {pretrained_model!r} needs the dinov3 package. Install biahub's "
        "cpdino extra (from a biahub checkout: `uv sync --extra cpdino`), or install "
        "dinov3 into this environment with\n"
        "    pip install git+https://github.com/facebookresearch/dinov3\n"
        "(or `uv pip install ...`). dinov3 is released under the DINOv3 License "
        "(https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md), not an "
        "open-source licence: check that your use is allowed. cpsam_v2 needs no extra "
        "package."
    )


def check_cellpose_model_name(pretrained_model: str) -> None:
    """Raise if cellpose 4 cannot use ``pretrained_model``.

    Unknown names would be replaced by cpsam_v2; cpdino models also need ``dinov3``.

    Imports ``cellpose.models``: call it on the head node (``--init``) or after
    ``stage_cellpose_weights`` in a worker.
    """
    from cellpose import models

    if Path(pretrained_model).is_file():
        return
    known = [*models.MODEL_NAMES, *models.get_user_models()]
    if pretrained_model not in known:
        raise ValueError(
            f"Unknown cellpose model {pretrained_model!r}: not a file and not one of "
            f"{known}. Cellpose 4 dropped the cellpose 3 models (nuclei, cyto3, ...)."
        )
    check_cpdino_dependency(pretrained_model)


def load_cellpose_model(pretrained_model: str, device: torch.device):
    """Build a cellpose 4 model, failing on a model cellpose cannot find.

    ``pretrained_model`` is a built-in name (``cpsam_v2``, ``cpsam``, ``cpdino``,
    ``cpdino-vitb``), a user model installed through the cellpose GUI, or a path to
    weights. Cellpose itself would quietly substitute ``cpsam_v2`` for any other value,
    which is how ``model_type: nuclei`` ran Cellpose-SAM without anyone noticing.

    Call ``stage_cellpose_weights`` first: this imports ``cellpose.models``.
    """
    from cellpose import models

    check_cellpose_model_name(pretrained_model)

    # device overrides gpu and skips cellpose's own CPU-falling-back probe.
    model = models.CellposeModel(
        pretrained_model=pretrained_model, gpu=device.type != "cpu", device=device
    )
    click.echo(f"cellpose model: {model.pretrained_model} on {model.device}")
    return model


def warm_cellpose_weights(pretrained_model: str = "cpsam_v2") -> Path | None:
    """Ensure the shared weights cache is populated, downloading it if it is not.

    Meant for a step's ``--init``, which runs once on the head node before the
    per-position fan-out. This resolves the checkpoint the way ``CellposeModel``
    does and downloads it if it is missing, so it leaves the shared cache in the
    state ``stage_cellpose_weights`` needs: populated, and populated once rather
    than by every node in the fan-out — or, on a cluster whose compute nodes have no
    route to the internet, populated at all. Reading the checkpoint's index here
    also surfaces a truncated or non-checkpoint file once, at init, instead of in
    every worker.

    It does not build the model. ``CellposeModel`` would construct the whole network
    on the CPU (randomly initialised, then overwritten by the 1.2 GB checkpoint)
    with one torch thread per core, which ran a 16 s burst at ~2400 % CPU on the
    shared login node that hosts the Nextflow head, to check a file.

    Do NOT call this from a worker. It imports ``cellpose.models``, which freezes the
    directory cellpose loads weights from, leaving ``stage_cellpose_weights`` nothing
    to redirect.

    Returns
    -------
    Path or None
        The checkpoint cellpose resolved, or ``None`` if warming failed — cellpose
        missing, no network, no disk, an unreadable checkpoint. Workers then download
        it themselves, as they did before.
    """
    models_dir = _cellpose_models_dir()
    try:
        from cellpose import models as cp_models

        # A path is used as is; a built-in or GUI-installed name resolves into the
        # weights directory, downloaded if missing (cellpose's own resolution).
        if Path(pretrained_model).is_file():
            weights = Path(pretrained_model)
        else:
            weights = Path(cp_models.cache_model_path(pretrained_model))
        # Memory-maps the checkpoint and reads its keys: fails on a truncated or
        # non-checkpoint file without materialising 1.2 GB of tensors or a network.
        cp_models.get_backbone(str(weights))
    except Exception as exc:
        logger.warning("Could not warm the cellpose weights cache in %s: %r", models_dir, exc)
        return None

    click.echo(f"Cellpose weights ready: {weights}")
    return weights


def segment(czyx_data: np.ndarray, model, cellpose_model) -> np.ndarray:
    """Segment a CZYX image with a loaded cellpose model; returns (Z, Y, X) labels."""
    # Cellpose 4 refuses a z axis for 2D processing, so a 2D model gets the (C, Y, X)
    # plane of the Z=1 input and a 3D model the (C, Z, Y, X) stack. It also ignores
    # `channels` and keeps the first 3 channels it is given, so pass only the
    # configured ones.
    if model.is_3d:
        image, z_axis = czyx_data[model.channel_indices], 1
    else:
        image, z_axis = czyx_data[model.channel_indices, 0], None
    segmentation, _, _ = cellpose_model.eval(
        image, channel_axis=0, z_axis=z_axis, **model.eval_args
    )
    # Cellpose squeezes singleton axes; restore the (Z, Y, X) shape the output
    # plate expects (Z is 1 for a 2D model).
    return np.reshape(segmentation, image.shape[1:] if model.is_3d else (1, *image.shape[-2:]))
