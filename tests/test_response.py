import numpy as np
import pytest

import magnolia
from magnolia.response import line_flux_measurement, responses


def test_flat_power_law_band_sees_nu_one(simple_model):
    band = magnolia.supergaussian_filter('cont', 5600, 200)
    lc = magnolia.LightCurve(np.arange(10.0), np.ones(10), np.full(10, 0.1), filter=band)
    r = responses(simple_model, [lc], reference_line='Hβ')
    assert r['nu'][0] == pytest.approx(1.0, rel=1e-6)
    assert r['psi'][0] < 1e-12          # no line inside the band


def test_line_without_windows_is_the_line_flux(simple_model):
    lc = magnolia.LightCurve(np.arange(10.0), np.ones(10), np.full(10, 0.1), line='Hb')
    r = responses(simple_model, [lc], reference_line='Hβ')
    assert r['nu'][0] == 0.0
    assert r['psi'][0] == pytest.approx(1 + simple_model.redshift)


def test_line_measurement_recovers_gaussian_flux():
    wl = np.arange(4700.0, 5100.0, 0.5)
    flux = 2.0 + 0.001 * (wl - 4700) + 3.0 * np.exp(-0.5 * ((wl - 4900) / 10) ** 2)
    measured = line_flux_measurement(wl, flux, [(4800, 4820), (4980, 5000)], (4820, 4980))
    assert measured == pytest.approx(np.sqrt(2 * np.pi) * 3.0 * 10, rel=1e-3)


def test_line_windows_remove_the_continuum(simple_model):
    z = simple_model.redshift
    windows = magnolia.LineWindows.rest_frame([(4700, 4740), (5000, 5040)], (4760, 4960), z)
    lc = magnolia.LightCurve(np.arange(10.0), np.ones(10), np.full(10, 0.1), line='Hβ', windows=windows)
    r = responses(simple_model, [lc], reference_line='Hβ')
    assert abs(r['nu'][0]) < 1e-10                   # a flat continuum is subtracted exactly
    assert r['psi'][0] == pytest.approx(1 + z, rel=1e-3)


def test_broad_components_left_out(simple_model):
    model = simple_model
    model.components.loc[1] = ['Hβ', 'wing', 4861.0, 200.0, 0.1, True]      # sigma ~ 12 000 km/s
    assert len(model.variable_components(max_sigma_kms=9000)) == 1
    assert len(model.variable_components(max_sigma_kms=None)) == 2
