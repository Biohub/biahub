"""Compose two transform series that share a target into one between their moving channels.

Two channels of one store are acquired as separate stacks, so the sample can move between
them: at that timepoint one channel is offset from the other (on mantis v2 neuromast
timelapses, a twitch between the GFP and mCherry stacks). Registering one channel directly
onto the other is unreliable when they mark different structures (cell bodies against
membranes), but each channel registers well onto its own neighbouring frames. Stabilize
both onto their neighbours, then compose: per timepoint, the moving file's transform
(channel A -> common frame) followed by the inverse of the reference file's (channel B ->
common frame) maps channel A onto channel B.

>> biahub estimate-transform -m data.zarr/0/2/2 -c mcherry_neighbours.yml -o mch/transforms.yml
>> biahub estimate-transform -m data.zarr/0/2/2 -c gfp_neighbours.yml -o gfp/transforms.yml
>> biahub compose-transforms -c mch/transforms.yml -r gfp/transforms.yml -o mch_onto_gfp.yml
"""

from __future__ import annotations

from pathlib import Path

import click
import numpy as np

from biahub.cli.parsing import config_filepath, output_filepath
from biahub.core.transform import Transform
from biahub.settings import TransformEntry, TransformSettings, load_transform_settings
from biahub.utils.config import model_to_yaml


def _forward(entry: TransformEntry, direction: str) -> Transform:
    """Return an entry's matrix as a forward (moving -> target) transform."""
    t = Transform(np.asarray(entry.matrix, dtype=float))
    return t if direction == "forward" else t.invert()


def _compose_list(
    moving: list[TransformEntry],
    reference: list[TransformEntry],
    moving_settings: TransformSettings,
    reference_settings: TransformSettings,
    where: str,
) -> list[TransformEntry]:
    """Compose one list: inverse(reference at t) @ moving at t, for every moving timepoint."""
    ref_times = None if reference[0].t is None else {e.t: e for e in reference}
    out = []
    for entry in moving:
        if ref_times is None:
            ref = reference[0]
        elif entry.t is None:
            raise click.UsageError(
                f"{where}: the moving file holds one transform for every timepoint but the "
                "reference file one per timepoint; compose per-timepoint series"
            )
        elif entry.t not in ref_times:
            raise click.UsageError(
                f"{where}: timepoint {entry.t} is in the moving file but not in the reference "
                f"file (it has {sorted(ref_times)}); estimate both on the same time_indices"
            )
        else:
            ref = ref_times[entry.t]
        composed = _forward(ref, reference_settings.direction).invert() @ _forward(
            entry, moving_settings.direction
        )
        trusted = entry.status == "accepted" and ref.status == "accepted"
        out.append(
            TransformEntry(
                t=entry.t,
                matrix=composed.matrix.tolist(),
                status="accepted" if trusted else "unreliable",
                note=None
                if trusted
                else f"composed from a moving entry {entry.status} and a reference entry "
                f"{ref.status}",
            )
        )
    return out


def compose_transforms(
    moving: TransformSettings, reference: TransformSettings
) -> TransformSettings:
    """Map `moving`'s channels onto `reference`'s moving channel through their shared target.

    Both files must map their channel onto the same frame at each timepoint (e.g. each
    channel stabilized onto its own neighbours with `reference.frame: neighbours`, or both
    onto the first frame), on the same voxel grid. Per timepoint the result is
    inverse(reference) @ moving, written as forward matrices with reference frame 'cross'
    and the reference file's channel as the reference channel. An entry is `accepted` only
    when both inputs were; scores are not carried over (they do not compose).
    """
    for name, model in (("the moving file", moving), ("the reference file", reference)):
        if model.reference_frame == "previous":
            raise click.UsageError(
                f"{name} was estimated with reference frame 'previous': its matrices are "
                "chained onto the first frame, so the two files' targets differ at every "
                "step. Re-estimate with reference frame 'neighbours' or 'first'."
            )
        if model.reference_channel is not None:
            raise click.UsageError(
                f"{name} maps onto channel {model.reference_channel!r} of another store; "
                "compose stabilizations (each channel onto its own frames), not registrations"
            )
    if len(reference.moving_channels) != 1:
        raise click.UsageError(
            f"the reference file moves {reference.moving_channels}; it needs one channel, "
            "which becomes the composed file's reference channel"
        )
    if moving.reference_frame != reference.reference_frame:
        raise click.UsageError(
            f"the moving file was estimated onto frame {moving.reference_frame!r} and the "
            f"reference file onto {reference.reference_frame!r}: they share no target"
        )
    # Matrices are in voxels, so the two files must be on the same grid.
    if None not in (moving.voxel_size, reference.voxel_size) and (
        len(moving.voxel_size) != len(reference.voxel_size)
        or not np.allclose(moving.voxel_size, reference.voxel_size)
    ):
        raise click.UsageError(
            f"the moving file is on voxel size {moving.voxel_size}, the reference file on "
            f"{reference.voxel_size}; their matrices do not compose"
        )
    if moving.per_position != reference.per_position:
        raise click.UsageError(
            "one file holds a list per position and the other one shared list; estimate "
            "both on the same positions"
        )
    common = dict(
        direction="forward",
        moving_channels=moving.moving_channels,
        reference_channel=reference.moving_channels[0],
        method=f"composed: {moving.method} then inverse {reference.method}",
        reference_frame="cross",
        voxel_size=moving.voxel_size or reference.voxel_size,
    )
    if not moving.per_position:
        entries = _compose_list(moving.transforms, reference.transforms, moving, reference, "")
        return TransformSettings(**common, transforms=entries)
    missing = sorted(set(moving.positions) - set(reference.positions))
    if missing:
        raise click.UsageError(f"positions {missing} are in the moving file only")
    return TransformSettings(
        **common,
        positions={
            key: _compose_list(entries, reference.positions[key], moving, reference, key)
            for key, entries in moving.positions.items()
        },
    )


@click.command("compose-transforms")
@config_filepath()
@click.option(
    "--reference-transforms",
    "-r",
    required=True,
    type=click.Path(exists=True, dir_okay=False),
    help="Transforms file of the channel to map onto, estimated onto the same target as -c "
    "(e.g. both channels stabilized onto their neighbouring frames).",
)
@output_filepath()
def compose_transforms_cli(
    config_filepath: Path, reference_transforms: str, output_filepath: Path
) -> None:
    """Compose two transform series that share a target into one between their channels.

    -c maps channel A onto a target (e.g. its neighbouring frames), -r maps channel B onto
    the same target; the output maps A onto B at each timepoint, for `apply-transform`.
    Neither input is modified.

    >> biahub compose-transforms -c mch/transforms.yml -r gfp/transforms.yml -o mch_onto_gfp.yml
    """
    composed = compose_transforms(
        load_transform_settings(config_filepath), load_transform_settings(reference_transforms)
    )
    model_to_yaml(composed, output_filepath)
    n = (
        len(composed.transforms)
        if composed.transforms is not None
        else sum(len(v) for v in composed.positions.values())
    )
    click.echo(
        f"{n} composed transforms ({composed.moving_channels} onto "
        f"{composed.reference_channel!r}) saved to {Path(output_filepath).resolve()}"
    )
