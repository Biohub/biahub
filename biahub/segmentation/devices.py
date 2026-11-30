"""The torch device a segmentation job runs on, for every backend."""

import os

import torch


def segmentation_device(gpu: bool) -> torch.device:
    """Resolve the torch device for segmentation, refusing a silent CPU fallback.

    The backends then run on this device instead of choosing their own. Left to itself,
    cellpose (for example) picks its device in ``cellpose.core.assign_device``,
    which probes CUDA inside a bare ``except: pass`` and quietly returns the CPU
    whenever the probe fails — a transient CUDA init error on a busy node included.
    Nothing in the logs distinguishes the two devices, and on an A6000 against a
    1664x1193 frame the CPU is 130x slower (2.0 s vs 264 s per frame), so a
    three-minute task silently runs for hours. Probing here surfaces the real CUDA
    error and fails the task in seconds instead, which lets the caller (or the
    workflow) retry on a fresh allocation.

    Parameters
    ----------
    gpu : bool
        Whether GPU segmentation was requested.

    Returns
    -------
    torch.device
        ``cuda:0`` — the GPU SLURM allocated, via CUDA_VISIBLE_DEVICES — when
        ``gpu`` is set, ``cpu`` otherwise.

    Raises
    ------
    RuntimeError
        If ``gpu`` is set but CUDA cannot be used on this host.
    """
    if not gpu:
        return torch.device("cpu")

    device = torch.device("cuda:0")
    try:
        torch.zeros(1).to(device)
    except Exception as exc:
        raise RuntimeError(
            "GPU segmentation was requested but CUDA is unusable on this host "
            f"(CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}): {exc}. "
            "Refusing to fall back to the CPU, which is far slower (~130x for cellpose). "
            "Rerun on a node with a working GPU."
        ) from exc
    return device
