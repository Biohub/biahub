"""Segmentation library code: one module per backend (``methods/``) and what they share.

``biahub segment`` (the CLI, the label images in the plate, resume, resources, SLURM fan-out)
stays in ``biahub/segment.py``, which looks backends up in :mod:`biahub.segmentation.backends`.
The modules here do no plate (OME-Zarr) I/O, like ``biahub/tracking``.
"""
