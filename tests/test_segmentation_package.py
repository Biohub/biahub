"""biahub/segmentation: the backend registry."""


def test_every_backend_a_config_can_name_is_registered():
    import typing

    from biahub.segmentation.backends import BACKENDS
    from biahub.settings import MicroSamModel, SegmentationModel

    names = {
        typing.get_args(cls.model_fields["backend"].annotation)[0]
        for cls in (SegmentationModel, MicroSamModel)
    }
    assert names == set(BACKENDS)
