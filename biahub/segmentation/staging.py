"""Copying model weights to node-local scratch, shared by the segmentation backends."""

import logging
import os
import shutil
import time

from pathlib import Path

logger = logging.getLogger(__name__)

# Attempts for each node-local cellpose weight copy. ESTALE on the NFS home export
# is transient and is the very thing staging exists to avoid, so retry the copy
# before giving up and reading the weights over NFS. See stage_cellpose_weights.
_STAGE_ATTEMPTS = 3


def _copy_weight(source: Path, dest: Path) -> None:
    """Copy ``source`` to ``dest``, skipping a copy that is already there.

    The bytes land on a private temporary name and are renamed into place, so tasks
    staging concurrently on the same node never read a half-written file and the
    loser of the race just overwrites with identical content. Weights are matched
    on size alone: they are ~1.2 GB and immutable once downloaded, so hashing them
    on every task would cost more than the read this function avoids.
    """
    if dest.is_file() and dest.stat().st_size == source.stat().st_size:
        return

    partial = dest.with_name(f".{dest.name}.{os.getpid()}.partial")
    for attempt in range(1, _STAGE_ATTEMPTS + 1):
        try:
            shutil.copyfile(source, partial)
            break
        except OSError as exc:
            partial.unlink(missing_ok=True)
            if attempt == _STAGE_ATTEMPTS:
                raise
            logger.warning("Retrying copy of %s to node-local scratch: %r", source, exc)
            time.sleep(attempt)
    os.replace(partial, dest)
