import numpy as np
import pytest

from magnolia.fitting import mean_spectrum


def test_mean_spectrum():
    wave = np.linspace(4000, 7000, 50)
    spectra = [np.column_stack([wave, np.full(50, f), np.full(50, 0.1)]) for f in (1.0, 2.0, 3.0, 6.0)]
    w, flux, error = mean_spectrum(spectra)
    assert np.allclose(w, wave) and np.allclose(flux, 3.0) and np.allclose(error, 0.1 / 2)
    with pytest.raises(ValueError):
        mean_spectrum([spectra[0], spectra[1][:-1]])


def test_fit_spectrum_recovers_a_synthetic_spectrum(tmp_path):
    pytest.importorskip('qsofitmore')
    pytest.importorskip('matplotlib')
    import magnolia
    from magnolia.fitting import fit_spectrum

    z, gamma = 0.03, -1.2
    wave = np.arange(4300.0, 7200.0, 2.0)
    rest = wave / (1 + z)

    def gauss(center, sigma_kms, amplitude):
        sigma = center * sigma_kms / 299792.458
        return amplitude * np.exp(-0.5 * ((rest - center) / sigma) ** 2), np.sqrt(2 * np.pi) * amplitude * sigma

    # equivalent widths as in a typical Seyfert 1 (broad Hβ ~ 60 A, Hα ~ 250 A)
    lines = [gauss(4862.68, 1500, 40.0), gauss(4862.68, 150, 10.0), gauss(5008.24, 150, 60.0),
             gauss(4960.30, 150, 20.0), gauss(6564.61, 1500, 120.0), gauss(6564.61, 150, 30.0)]
    flux = 50 * (rest / 5100) ** gamma + sum(g for g, _ in lines)
    rng = np.random.default_rng(3)
    error = 0.01 * flux
    flux = flux + error * rng.normal(size=len(flux))

    fit = fit_spectrum(wave, flux, error, redshift=z, host_template=None, include_iron=False)
    model = fit.model
    assert model.gamma == pytest.approx(gamma, abs=0.05)
    assert model.line_flux('Hβ') == pytest.approx(lines[0][1] + lines[1][1], rel=0.05)
    assert model.line_flux('Hα') == pytest.approx(lines[4][1] + lines[5][1], rel=0.05)
    assert not model.components.loc[model.components['line'] == '[O III] 5007', 'variable'].any()

    fit.save(tmp_path / 'fit')
    back = magnolia.SpectralModel.from_csv(tmp_path / 'fit' / 'components.csv')
    assert back.b == pytest.approx(model.b) and np.allclose(back.wavelength_obs, wave)
    assert (tmp_path / 'fit' / 'fit.png').exists()


def test_fit_spectrum_keeps_the_matplotlib_style():
    pytest.importorskip('qsofitmore')
    pytest.importorskip('matplotlib')
    import os
    import subprocess
    import sys
    from pathlib import Path
    import magnolia
    # a fresh interpreter, so qsofitmore is imported (and sets its style) inside fit_spectrum
    code = ('import matplotlib, numpy as np; before = dict(matplotlib.rcParams)\n'
            'from magnolia.fitting import fit_spectrum\n'
            'try:\n    fit_spectrum(np.arange(3), np.ones(3), -np.ones(3), 0.0)\nexcept ValueError:\n    pass\n'
            'import qsofitmore\n'
            'changed = [k for k in before if matplotlib.rcParams[k] != before[k]]\n'
            'assert not changed, changed\n')
    env = {**os.environ, 'PYTHONPATH': str(Path(magnolia.__file__).parents[1])}
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, env=env)
    assert result.returncode == 0, result.stderr[-500:]


def test_read_spectrum_is_exact(tmp_path):
    from magnolia.fitting import read_spectrum
    rng = np.random.default_rng(0)
    values = rng.uniform(0, 10, (50, 3))
    values[:, 0] = np.sort(values[:, 0])
    np.savetxt(tmp_path / 's.txt', values, fmt='%.17g')
    with open(tmp_path / 's.csv', 'w') as f:
        f.write('# comment\nwavelength,flux,error\n')
        np.savetxt(f, values, fmt='%.17g', delimiter=',')
    for name in ('s.txt', 's.csv'):
        assert np.array_equal(np.column_stack(read_spectrum(tmp_path / name)), values)
