import numpy as np
import pandas as pd

import magnolia


def ou_sample(time, length_scale, rng):
    """Exact draw of a unit-amplitude OU process at sorted times."""
    x = np.empty(len(time))
    x[0] = rng.normal()
    for i in range(1, len(time)):
        rho = np.exp(-(time[i] - time[i - 1]) / length_scale)
        x[i] = rho * x[i - 1] + np.sqrt(1 - rho ** 2) * rng.normal()
    return x


def test_recovers_a_simulated_delay(simple_model, tmp_path):
    rng = np.random.default_rng(7)
    true_delay, length_scale = 6.0, 20.0
    fine = np.arange(-30, 120, 0.25)
    x = ou_sample(fine, length_scale, rng)

    t_cont = np.sort(rng.choice(np.arange(0, 90, 1.0), 70, replace=False))
    t_line = np.sort(rng.choice(np.arange(0, 90, 1.0), 60, replace=False)) + 0.1
    cont = 10 + 1.0 * np.interp(t_cont, fine, x)
    line = 5 + 2.0 * np.interp(t_line - true_delay, fine, x)
    e_cont, e_line = 0.01 * cont, 0.01 * line
    cont, line = cont + e_cont * rng.normal(size=70), line + e_line * rng.normal(size=60)

    band = magnolia.supergaussian_filter('cont', 5600, 200)
    lcs = [magnolia.LightCurve(t_cont, cont, e_cont, filter=band),
           magnolia.LightCurve(t_line, line, e_line, line='Hβ')]
    result = magnolia.fit(simple_model, lcs, delays=np.arange(0, 12.01, 0.5),
                          length_scales=magnolia.grid.length_scale_grid(5, 50, 6))

    assert abs(result.summary['observed']['mode'] - true_delay) <= 1.0
    assert np.isclose(result.posterior['probability'].sum(), 1.0)
    out = result.save(tmp_path / 'fit')
    assert (out / 'fit.json').exists() and len(pd.read_csv(out / 'grid.csv')) == 25 * 6


def test_spectral_model_and_filters_round_trip(simple_model, tmp_path):
    simple_model.to_csv(tmp_path / 'model.csv')
    back = magnolia.SpectralModel.from_csv(tmp_path / 'model.csv')
    assert back.redshift == simple_model.redshift and np.allclose(back.wavelength_obs, simple_model.wavelength_obs)
    pd.testing.assert_frame_equal(back.components, simple_model.components)

    f = magnolia.supergaussian_filter('X', 5000, 100)
    magnolia.write_filters([f, magnolia.builtin_filter('V')], tmp_path / 'filters.csv', header='test')
    filters = magnolia.read_filters(tmp_path / 'filters.csv')
    assert set(filters) == {'X', 'V'} and np.allclose(filters['X'].transmission, f.transmission)
    assert 'SDSS_g' in magnolia.available_filters()


def test_drop_and_line_windows(tmp_path):
    lc = magnolia.LightCurve(np.arange(10.0), np.arange(10.0) + 1, np.ones(10), line='Hβ')
    kept = lc.drop([3.01, 7.0])
    assert len(kept.time) == 8 and 3.0 not in kept.time and 7.0 not in kept.time
    assert len(lc.drop([]).time) == 10

    (tmp_path / 'w.csv').write_text('line,continuum1_min,continuum1_max,continuum2_min,continuum2_max,line_min,line_max\n'
                                    'Hβ,4850,4890,5175,5250,4900,5040\n')
    windows = magnolia.read_line_windows(tmp_path / 'w.csv')
    assert windows['Hβ'].continuum == ((4850.0, 4890.0), (5175.0, 5250.0)) and windows['Hβ'].line == (4900.0, 5040.0)
