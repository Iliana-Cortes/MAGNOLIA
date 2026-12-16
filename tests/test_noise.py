import numpy as np
import pytest

import magnolia
from magnolia.noise import noise_covariance


def nightly_pairs(n_nights=60, seed=1):
    rng = np.random.default_rng(seed)
    time = np.sort(np.concatenate([np.arange(n_nights) * 1.0, np.arange(0, n_nights, 3) + 0.3]))
    return time, rng


def test_nightly_error_recovers_fractional_scatter():
    time, rng = nightly_pairs()
    flux = 10 * (1 + 0.03 * rng.normal(size=len(time)))
    lc = magnolia.LightCurve(time, flux, errors='nightly', line='Hβ')
    covariance, errors, info = noise_covariance([lc])
    assert info['nightly_error Hβ'] == pytest.approx(0.03, rel=0.25)
    assert np.allclose(errors[0], np.sqrt(np.diag(covariance)))


def test_same_spectra_covariance_only_within_group():
    time, rng = nightly_pairs()
    common = 0.03 * rng.normal(size=len(time))
    a = magnolia.LightCurve(time, 10 * (1 + common), errors='nightly', line='Hβ')
    b = magnolia.LightCurve(time, 5 * (1 + common + 0.01 * rng.normal(size=len(time))), errors='nightly',
                            filter=magnolia.supergaussian_filter('B5100', 5200, 60))
    covariance, _, info = noise_covariance([a, b])
    n = len(time)
    assert info['nightly_correlation Hβ-B5100'] > 0.9
    assert np.all(np.diag(covariance[:n, n:]) > 0)

    b.group = 'other'
    covariance, _, _ = noise_covariance([a, b])
    assert np.all(covariance[:n, n:] == 0)


def test_published_errors_on_the_diagonal():
    time, _ = nightly_pairs()
    lc = magnolia.LightCurve(time, np.ones(len(time)), np.full(len(time), 0.2), line='Hβ')
    covariance, _, _ = noise_covariance([lc])
    assert np.allclose(covariance, np.diag(np.full(len(time), 0.04)))
