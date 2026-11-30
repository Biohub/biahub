import click
import numpy as np
import pytest

from click.testing import CliRunner

from biahub.compose_transforms import compose_transforms, compose_transforms_cli
from biahub.core.transform import Transform
from biahub.settings import TransformEntry, TransformSettings, load_transform_settings
from biahub.utils.config import model_to_yaml


def _shift(dz=0.0, dy=0.0, dx=0.0):
    return Transform.from_translation([dz, dy, dx]).matrix.tolist()


def _neighbours(channel, shifts, **kw):
    """A stabilization of one channel onto its neighbouring frames: one matrix per timepoint."""
    entries = [TransformEntry(t=t, matrix=m, score=0.9) for t, m in shifts.items()]
    return TransformSettings(
        direction="forward",
        moving_channels=[channel],
        method="ants",
        reference_frame="neighbours",
        voxel_size=[1.0, 1.0, 0.17, 0.11, 0.11],
        transforms=entries,
        **kw,
    )


def test_composed_matrix_maps_the_moving_channel_onto_the_reference_channel():
    # the fish moved 2 voxels in y at t=5 (both channels see it) and mCherry was acquired
    # after a twitch: 3 more voxels in y and a mild shear for mCherry only
    shear = Transform(np.array([[1, 0, 0, 0], [0.05, 1, 0, 3.0], [0, 0, 1, 0], [0, 0, 0, 1]]))
    fish = Transform.from_translation([0.0, 2.0, 0.0])
    mch = _neighbours("mCherry", {4: _shift(), 5: (fish @ shear).matrix.tolist()})
    gfp = _neighbours("GFP", {4: _shift(), 5: fish.matrix.tolist()})

    out = compose_transforms(mch, gfp)

    assert out.direction == "forward" and out.reference_frame == "cross"
    assert out.moving_channels == ["mCherry"] and out.reference_channel == "GFP"
    np.testing.assert_allclose(out.entry_for(4).matrix, np.eye(4), atol=1e-12)
    # what is left is mCherry's own offset from GFP: the fish motion cancels
    np.testing.assert_allclose(out.entry_for(5).matrix, shear.matrix, atol=1e-12)
    points = np.array([[3.0, 10.0, 20.0], [8.0, 40.0, 5.0]])
    np.testing.assert_allclose(
        Transform(np.asarray(out.entry_for(5).matrix)).apply_points(points),
        fish.invert().apply_points((fish @ shear).apply_points(points)),
    )


def test_an_entry_is_accepted_only_when_both_inputs_were():
    mch = _neighbours("mCherry", {1: _shift(dy=1)})
    gfp = _neighbours("GFP", {1: _shift()})
    gfp.transforms[0].status = "unreliable"
    entry = compose_transforms(mch, gfp).transforms[0]
    assert entry.status == "unreliable" and "unreliable" in entry.note
    assert entry.score is None  # scores of different runs do not compose


def test_inverse_files_are_read_as_forward():
    mch = _neighbours("mCherry", {1: _shift(dy=4)})
    gfp = TransformSettings(
        **{**_neighbours("GFP", {1: _shift(dy=-1)}).model_dump(), "direction": "inverse"}
    )  # inverse of +1 in y
    np.testing.assert_allclose(compose_transforms(mch, gfp).transforms[0].matrix, _shift(dy=3))


@pytest.mark.parametrize(
    "change, message",
    [
        (dict(reference_frame="previous"), "previous"),
        (dict(reference_frame="first"), "share no target"),
        (dict(voxel_size=[1.0, 1.0, 0.3, 0.11, 0.11]), "voxel size"),
        (dict(reference_channel="Phase3D", reference_frame="cross"), "registrations"),
    ],
)
def test_files_that_do_not_share_a_target_are_refused(change, message):
    mch = _neighbours("mCherry", {1: _shift()})
    gfp = TransformSettings(**{**_neighbours("GFP", {1: _shift()}).model_dump(), **change})
    with pytest.raises(click.UsageError, match=message):
        compose_transforms(mch, gfp)


def test_a_timepoint_missing_from_the_reference_is_refused():
    mch = _neighbours("mCherry", {1: _shift(), 2: _shift()})
    gfp = _neighbours("GFP", {1: _shift()})
    with pytest.raises(click.UsageError, match="timepoint 2"):
        compose_transforms(mch, gfp)


def test_per_position_files_compose_position_by_position():
    mch = _neighbours("mCherry", {1: _shift(dy=2)}).model_dump()
    gfp = _neighbours("GFP", {1: _shift(dy=1)}).model_dump()
    for d in (mch, gfp):
        d["positions"] = {"0/2/2": d.pop("transforms")}
    out = compose_transforms(TransformSettings(**mch), TransformSettings(**gfp))
    np.testing.assert_allclose(out.entry_for(1, "0/2/2").matrix, _shift(dy=1))


def test_cli_writes_a_file_apply_transform_reads(tmp_path):
    mch_file, gfp_file, out_file = (
        tmp_path / "mch.yml",
        tmp_path / "gfp.yml",
        tmp_path / "o.yml",
    )
    model_to_yaml(_neighbours("mCherry", {3: _shift(dx=2)}), mch_file)
    model_to_yaml(_neighbours("GFP", {3: _shift()}), gfp_file)
    result = CliRunner().invoke(
        compose_transforms_cli, ["-c", str(mch_file), "-r", str(gfp_file), "-o", str(out_file)]
    )
    assert result.exit_code == 0, result.output
    out = load_transform_settings(out_file)
    assert out.reference_channel == "GFP"
    np.testing.assert_allclose(out.matrix_for(3, "forward"), _shift(dx=2))
