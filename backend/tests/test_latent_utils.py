
import pytest

from backend.app.ml.latent_utils import (
    LATENTS_MEAN,
    LATENTS_STD,
    _get_statistics,
)


def test_latent_statistics_have_16_channels():
    assert len(LATENTS_MEAN) == 16
    assert len(LATENTS_STD) == 16


def test_latent_standard_deviations_are_positive():
    assert all(value > 0 for value in LATENTS_STD)


def test_get_statistics_rejects_wrong_dimensions():
    class FakeLatents:
        ndim = 4

    with pytest.raises(ValueError, match="Expected latents"):
        _get_statistics(FakeLatents())


def test_get_statistics_rejects_wrong_channel_count():
    class FakeLatents:
        ndim = 5

        class Shape:
            def __getitem__(self, index):
                return 8

        shape = Shape()

    with pytest.raises(ValueError, match="16 latent channels"):
        _get_statistics(FakeLatents())
