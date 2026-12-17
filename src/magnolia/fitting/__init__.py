"""
From a calibrated spectrum to the spectral model of the likelihood.

fit_spectrum decomposes one spectrum (e.g. the mean of the monitoring
spectra, mean_spectrum) with qsofitmore: power law + host galaxy (one BC03
template) + Fe II + Gaussian emission lines. It keeps from that fit what
the likelihood uses - the power law and the Gaussians, as a SpectralModel -
and the whole decomposition, for checking the fit.

    from magnolia.fitting import fit_spectrum, mean_spectrum, read_spectrum
    wave, flux, error = mean_spectrum(spectra)               # [(wave, flux, error), ...], or read_spectrum(file)
    result = fit_spectrum(wave, flux, error, redshift=0.0211, flux_unit=1e-15, instrumental_fwhm=12.5)
    result.save('arp151_fit')                                 # components.csv, decomposition.csv, fit.png
    model = result.model                                      # -> magnolia.fit(model, ...)

qsofitmore is an optional dependency, not on PyPI (pip install "magnolia[fit]" and then
pip install "qsofitmore @ git+https://github.com/rudolffu/qsofitmore.git@4c5f6e4"), under
the GPL-3.0; so is the module that extends it (magnolia.fitting.qsofit_host).
A spectral model fitted with any other code can be given to magnolia.fit
directly as a component table (magnolia.SpectralModel).

The procedure (Cortés et al., in prep.):
  1. preliminary fit, rest 4430-5550 A (4600-4750 masked): continuum, broad
     Hβ (2 Gaussians), narrow Hβ, [O III] 4959/5007 - the [O III] 5007
     width in A, if the spectrum covers that range;
  2. full fit over fit_range:
     continuum  power law + host + Fe II (qsofitmore's BG92 template);
     broad      Hγ, He II 4686, He I 5876: one Gaussian, sigma 600-6000 km/s;
                Hβ, Hα: core (600-3000 km/s) + wing (1500-15000 km/s);
     narrow     Hγ, [O III] 4363, Hβ, [O III] 4959/5007, [O I] 6300/6364,
                Hα, [N II] 6548/6583, [S II] 6716/6731 - Hβ and [O III]
                tied in velocity and width, the others held to the [O III]
                width in A within narrow_tolerance; doublet ratios fixed.
The variable components (those that respond to the continuum) are all the
Gaussians of Hγ, Hβ, Hα, He II and He I, narrow ones included.
"""

import contextlib
import io
import json
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..plotting import HITS, TINTS
from ..spectrum import C_KMS, SpectralModel

QSOFITMORE = 'qsofitmore @ git+https://github.com/rudolffu/qsofitmore.git@4c5f6e4'   # 1.2.2, tested
QSOFIT_UNIT = 1e-17              # erg/s/cm2/A: the flux unit qsofitmore's templates and bounds assume

LINE_COLUMNS = ['lambda', 'compname', 'minwav', 'maxwav', 'linename', 'ngauss', 'inisig', 'minsig',
                'maxsig', 'voff', 'vindex', 'windex', 'findex', 'fvalue']
# Widths in ln(lambda), (initial, min, max): sigma_v = c x value
BROAD_PRELIMINARY, NARROW_PRELIMINARY = (5e-3, 0.004, 0.05), (1e-3, 2.3e-4, 0.0017)
BROAD_CAPPED = (5e-3, 0.002, 0.02)       # 600-6000 km/s
BROAD_CORE = (3.5e-3, 0.002, 0.01)       # 600-3000 km/s
BROAD_WING = (8e-3, 0.005, 0.05)         # 1500-15000 km/s
NARROW_TIED = (1e-3, 2.3e-4, 0.0017)     # 69-510 km/s

# qsofitmore component -> (line, component label, variable)
COMPONENTS = {
    'Hg_br': ('Hγ', 'broad', True), 'Hg_na': ('Hγ', 'narrow', True),
    'OIII4363': ('[O III] 4363', 'narrow', False),
    'HeII4687_br': ('He II', 'broad', True),
    'Hb_br': ('Hβ', 'broad', True), 'Hb_brw': ('Hβ', 'wing', True), 'Hb_na': ('Hβ', 'narrow', True),
    'OIII4959c': ('[O III] 4959', 'narrow', False), 'OIII5007c': ('[O III] 5007', 'narrow', False),
    'HeI5876_br': ('He I', 'broad', True),
    'OI6302c': ('[O I] 6300', 'narrow', False), 'OI6365c': ('[O I] 6364', 'narrow', False),
    'Ha_br': ('Hα', 'broad', True), 'Ha_brw': ('Hα', 'wing', True), 'Ha_na': ('Hα', 'narrow', True),
    'NII6549c': ('[N II] 6548', 'narrow', False), 'NII6585c': ('[N II] 6583', 'narrow', False),
    'SII6718': ('[S II] 6716', 'narrow', False), 'SII6732': ('[S II] 6731', 'narrow', False),
}


def mean_spectrum(spectra):
    """
    Mean of spectra on one wavelength grid: [(wavelength, flux, error), ...]
    or an array (n_spectra, n_pixels, 3). The error of the mean is
    sqrt(sum error**2) / N. Returns (wavelength, flux, error).
    """
    spectra = [np.asarray(s, dtype=float) for s in spectra]
    spectra = [s.T if s.shape[0] == 3 and s.shape[1] != 3 else s for s in spectra]
    wavelength = spectra[0][:, 0]
    if not all(s.shape == spectra[0].shape and np.array_equal(s[:, 0], wavelength) for s in spectra):
        raise ValueError('the spectra are not on one wavelength grid - resample them first')
    stack = np.stack(spectra)
    return wavelength, stack[:, :, 1].mean(axis=0), np.sqrt(np.sum(stack[:, :, 2] ** 2, axis=0)) / len(stack)


def read_spectrum(path, wavelength='wavelength', flux='flux', error='error'):
    """
    (wavelength, flux, error) from a table: CSV with a header (columns by
    name), or a whitespace-separated file with three columns. Lines starting
    with '#' are comments. Numbers are read exactly (round trip), so a fit of
    the file repeats bit for bit.
    """
    if str(path).lower().endswith('.csv'):
        table = pd.read_csv(path, comment='#', float_precision='round_trip')
        return tuple(table[c].to_numpy(dtype=float) for c in (wavelength, flux, error))
    table = pd.read_csv(path, comment='#', sep=r'\s+', header=None, float_precision='round_trip')
    return tuple(table[k].to_numpy(dtype=float) for k in range(3))


def line_list(narrow_sigma_A=None, narrow_tolerance=0.15):
    """
    The qsofitmore line table of the full fit (see the module docstring).
    narrow_sigma_A: the [O III] 5007 width [A] the narrow lines are held to
    (None: free within the narrow range).
    """
    def narrow(lam):
        if narrow_sigma_A is None:
            return NARROW_TIED
        s = narrow_sigma_A / lam
        return s, s * (1 - narrow_tolerance), s * (1 + narrow_tolerance)

    rows = [
        (4341.68, 'Hg', 4300., 4420., 'Hg_br',       1, *BROAD_CAPPED,     0.005, 0, 0, 0, 0.005),
        (4341.68, 'Hg', 4300., 4420., 'Hg_na',       1, *narrow(4341.68),  0.002, 1, 1, 0, 0.001),
        (4364.44, 'Hg', 4300., 4420., 'OIII4363',    1, *narrow(4364.44),  0.002, 1, 1, 0, 0.001),
        (4687.02, 'Hb', 4640., 5100., 'HeII4687_br', 1, *BROAD_CAPPED,     0.003, 0, 0, 0, 0.001),
        (4862.68, 'Hb', 4640., 5100., 'Hb_br',       1, *BROAD_CORE,       0.01,  0, 0, 0, 0.01),
        (4862.68, 'Hb', 4640., 5100., 'Hb_brw',      1, *BROAD_WING,       0.01,  0, 0, 0, 0.005),
        (4862.68, 'Hb', 4640., 5100., 'Hb_na',       1, *NARROW_TIED,      0.01,  1, 1, 0, 0.002),
        (4960.30, 'Hb', 4640., 5100., 'OIII4959c',   1, *NARROW_TIED,      0.01,  1, 1, 1, 0.002),
        (5008.24, 'Hb', 4640., 5100., 'OIII5007c',   1, *NARROW_TIED,      0.01,  1, 1, 1, 0.006),
        (5877.29, 'HeI', 5800., 5960., 'HeI5876_br', 1, *BROAD_CAPPED,     0.003, 0, 0, 0, 0.001),
        (6302.05, 'OI', 6250., 6400., 'OI6302c',     1, *narrow(6302.05),  0.002, 1, 1, 1, 0.003),
        (6365.54, 'OI', 6250., 6400., 'OI6365c',     1, *narrow(6365.54),  0.002, 1, 1, 1, 0.001),
        (6564.61, 'Ha', 6400., 6800., 'Ha_br',       1, *BROAD_CORE,       0.01,  0, 0, 0, 0.05),
        (6564.61, 'Ha', 6400., 6800., 'Ha_brw',      1, *BROAD_WING,       0.01,  0, 0, 0, 0.02),
        (6564.61, 'Ha', 6400., 6800., 'Ha_na',       1, *narrow(6564.61),  0.002, 1, 1, 0, 0.002),
        (6549.85, 'Ha', 6400., 6800., 'NII6549c',    1, *narrow(6549.85),  0.002, 1, 1, 1, 0.001),
        (6585.28, 'Ha', 6400., 6800., 'NII6585c',    1, *narrow(6585.28),  0.002, 1, 1, 1, 0.003),
        (6718.29, 'Ha', 6400., 6800., 'SII6718',     1, *narrow(6718.29),  0.002, 1, 1, 0, 0.001),
        (6732.67, 'Ha', 6400., 6800., 'SII6732',     1, *narrow(6732.67),  0.002, 1, 1, 0, 0.001),
    ]
    return pd.DataFrame(rows, columns=LINE_COLUMNS)


PRELIMINARY_LINES = pd.DataFrame([
    (4862.68, 'Hb', 4640., 5100., 'Hb_br', 2, *BROAD_PRELIMINARY, 0.01, 0, 0, 0, 0.01),
    (4862.68, 'Hb', 4640., 5100., 'Hb_na', 1, *NARROW_PRELIMINARY, 0.01, 1, 1, 0, 0.002),
    (4960.30, 'Hb', 4640., 5100., 'OIII4959c', 1, *NARROW_PRELIMINARY, 0.01, 1, 1, 1, 0.002),
    (5008.24, 'Hb', 4640., 5100., 'OIII5007c', 1, *NARROW_PRELIMINARY, 0.01, 1, 1, 1, 0.006),
], columns=LINE_COLUMNS)


def fit_spectrum(wavelength, flux, error, redshift, flux_unit=QSOFIT_UNIT, instrumental_fwhm=None,
                 host_template='ssp_11Gyr_z05', include_iron=True, fit_range=None, narrow_tolerance=0.15,
                 lines=None, name='spectrum'):
    """
    Decompose a calibrated spectrum with qsofitmore (see the module docstring).

    Parameters
    ----------
    wavelength, flux, error : arrays
        Observed-frame wavelength [A], flux density and its 1-sigma error, in
        units of flux_unit erg/s/cm2/A. Not corrected for Galactic extinction
        (the light curves are not either).
    redshift : float
    flux_unit : float
        erg/s/cm2/A of one flux unit (e.g. 1e-15). Results are in the same unit.
    instrumental_fwhm : float, optional
        Observed-frame resolution [A]; the host template is broadened to it.
    host_template : str or None
        A BC03 template of qsofitmore/data/bc03 (e.g. 'ssp_11Gyr_z05'); None
        for no host galaxy.
    include_iron : bool
        Fit the optical Fe II template.
    fit_range : (min, max), optional
        Rest-frame range of the full fit [A]. Default: the spectrum, 5 A in
        from each end, within 4290-7000 A (the range of the line list).
    narrow_tolerance : float
        Narrow lines held to the [O III] 5007 width (A) within this fraction.
    lines : DataFrame, optional
        A qsofitmore line table (LINE_COLUMNS) instead of line_list(). Its
        components are variable if COMPONENTS says so, or if their name
        starts with Ha, Hb, Hg, Hd, HeI or HeII.
    name : str

    Returns
    -------
    SpectrumFit
    """
    import matplotlib

    # qsofitmore sets its own matplotlib style (serif Times New Roman, large
    # fonts) when first imported; rc_context puts the user's settings back
    with matplotlib.rc_context():
        try:
            from .qsofit_host import QSOFitHost, load_bc03_template
            from qsofitmore import QSOFitNew
            from qsofitmore.line_params_io import csv_to_fits
        except ImportError as error:
            raise ImportError(f'fit_spectrum needs qsofitmore ({error}); it is not on PyPI - install it with\n'
                              f'    pip install "{QSOFITMORE}"') from error

    wavelength, flux, error = (np.asarray(a, dtype=float) for a in (wavelength, flux, error))
    if not (wavelength.shape == flux.shape == error.shape) or np.any(np.diff(wavelength) <= 0):
        raise ValueError('wavelength, flux and error must be arrays of one length, wavelength increasing')
    if np.any(~np.isfinite(error)) or np.any(error <= 0):
        raise ValueError('the errors must be finite and positive')
    scale = flux_unit / QSOFIT_UNIT
    rest = wavelength / (1 + redshift)
    if fit_range is None:
        fit_range = (max(4290., rest[0] + 5.), min(7000., rest[-1] - 5.))
    host = (load_bc03_template(host_template, instrumental_fwhm or 0.0, redshift)
            if host_template is not None else None)

    with tempfile.TemporaryDirectory(prefix='magnolia_fit_') as work:

        def qsofit(table, wave_range, mask, label):
            path = Path(work) / f'{label}.fits'
            table.to_csv(path.with_suffix('.csv'), index=False)
            csv_to_fits(str(path.with_suffix('.csv')), str(path), wave_scale='log', velocity_units='lnlambda')
            common = dict(lam=wavelength, flux=flux * scale, err=error * scale, z=redshift, ra=0., dec=0.,
                          name=f'{name}_{label}', path=work)
            q = QSOFitHost(**common, host_template=host) if host is not None else QSOFitNew(**common)
            with contextlib.redirect_stdout(io.StringIO()):         # qsofitmore prints its tied-line lists
                q.Fit(name=f'{name}_{label}', deredden=False, wave_range=wave_range, wave_mask=mask,
                      decomposition_host=False, include_iron=include_iron, poly=host is not None, BC=False,
                      linefit=True, line_list_path=str(path), wave_scale='log', velocity_units='lnlambda',
                      MC=False, save_result=False, plot_fig=False, save_fig=False)
            return q

        # 1. the [O III] 5007 width, from a fit of the Hβ region
        narrow_sigma_A = None
        if lines is None and rest[0] + 5 <= 4430. and rest[-1] - 5 >= 5550.:
            q = qsofit(PRELIMINARY_LINES, (4430., 5550.), np.array([[4600., 4750.]]), 'preliminary')
            result = dict(zip(q.line_result_name, np.asarray(q.line_result)))
            narrow_sigma_A = float(result['OIII5007c_sigma']) / C_KMS * float(result['OIII5007c_peak'])

        # 2. the full fit, with the line complexes inside fit_range
        table = line_list(narrow_sigma_A, narrow_tolerance) if lines is None else pd.DataFrame(lines)
        inside = (table['minwav'] >= fit_range[0]) & (table['maxwav'] <= fit_range[1])
        dropped = sorted(set(table.loc[~inside, 'compname']))
        q = qsofit(table[inside], tuple(fit_range), None, 'full')

    return SpectrumFit._from_qsofit(q, wavelength, redshift, scale, {
        'name': name, 'redshift': redshift, 'flux_unit': flux_unit, 'fit_range_rest': list(fit_range),
        'host_template': host_template, 'instrumental_fwhm': instrumental_fwhm, 'include_iron': include_iron,
        'narrow_sigma_oiii_A': narrow_sigma_A, 'narrow_tolerance': narrow_tolerance,
        'complexes_outside_fit_range': dropped})


@dataclass
class SpectrumFit:
    """The result of fit_spectrum."""

    model: SpectralModel
    decomposition: pd.DataFrame = field(repr=False)
    info: dict

    @classmethod
    def _from_qsofit(cls, q, wavelength, redshift, scale, info):
        # qsofitmore's Gaussians are in ln(lambda), rest frame (flux x (1 + z)),
        # in QSOFIT_UNIT: 'scale' is the area in ln(lambda). To the model's units:
        # peak observed flux density in flux_unit, rest-frame sigma in A.
        to_user = 1 / ((1 + redshift) * scale)
        params = np.asarray(q.gauss_result, float).reshape(-1, 3)
        names = [n.replace('_scale', '') for n in q.gauss_result_name[0::3]]
        rows = []
        for qname, (area, log_center, log_sigma) in zip(names, params):
            base = qname.rsplit('_', 1)[0]
            line, label, variable = COMPONENTS.get(base, (base, '', _is_variable(base)))
            center = np.exp(log_center)
            rows.append({'line': line, 'component': label, 'center': center, 'sigma': center * log_sigma,
                         'amplitude': area / (np.sqrt(2 * np.pi) * log_sigma) * to_user, 'variable': variable,
                         'qsofit_name': base})
        conti = np.asarray(q.conti_fit.params, float)
        b = conti[6] / q.pl_pivot ** conti[7] * to_user
        model = SpectralModel(redshift=redshift, b=b, gamma=conti[7], components=pd.DataFrame(rows),
                              wavelength_obs=wavelength)

        x = q._x_axis(q.wave)
        line_models = {f'line_{n}': q.Onegauss(x, p) * to_user for n, p in zip(names, params)}
        lines = np.sum(list(line_models.values()), axis=0) if line_models else np.zeros_like(q.wave)
        host = getattr(q, 'f_host_model', None)
        decomposition = pd.DataFrame({
            'wavelength_obs': q.wave * (1 + redshift), 'flux': q.flux * to_user, 'error': q.err * to_user,
            'power_law': q.f_pl_model * to_user,
            'host': host * to_user if host is not None else 0.0,
            'fe_ii': q.f_fe_model * to_user, 'continuum': q.f_conti_model * to_user,
            **line_models, 'lines': lines, 'model': q.f_conti_model * to_user + lines})
        residual = (decomposition['flux'] - decomposition['model']) / decomposition['error']
        info = {**info, 'chi2_per_pixel': float(np.mean(residual ** 2)), 'b': model.b, 'gamma': model.gamma,
                'pixels': len(decomposition)}
        return cls(model=model, decomposition=decomposition, info=info)

    def save(self, directory, plot=True):
        """Write components.csv (the SpectralModel), decomposition.csv, fit.json and, with plot, fit.png."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.model.to_csv(directory / 'components.csv')
        self.decomposition.to_csv(directory / 'decomposition.csv', index=False, float_format='%.6e')
        with open(directory / 'fit.json', 'w', encoding='utf-8') as f:
            json.dump(self.info, f, indent=2, ensure_ascii=False)
        if plot:
            fig = self.plot()
            fig.savefig(directory / 'fit.png', dpi=120)
            import matplotlib.pyplot as plt
            plt.close(fig)
        return directory

    def plot(self, zooms=((4750., 5060.), (6450., 6780.))):
        """The decomposition, the residuals, and the line fits in rest-frame zooms (matplotlib figure)."""
        import matplotlib.pyplot as plt

        d, z = self.decomposition, self.model.redshift
        rest = d['wavelength_obs'] / (1 + z)
        zooms = [(lo, hi) for lo, hi in zooms if lo < rest.iloc[-1] and hi > rest.iloc[0]]
        fig = plt.figure(figsize=(12, 9 if zooms else 6))
        grid = fig.add_gridspec(3 if zooms else 2, max(len(zooms), 1), height_ratios=(2.2, 0.8, 1.8)[:3 if zooms else 2])
        ax, ax_res = fig.add_subplot(grid[0, :]), fig.add_subplot(grid[1, :])
        ax.plot(rest, d['flux'], color=HITS['dark_blue'], lw=0.6, label='data')
        ax.plot(rest, d['power_law'], color=HITS['cyan'], ls='--', lw=1.1, label=f'power law (γ = {self.model.gamma:.2f})')
        if np.any(d['host'] != 0):
            ax.plot(rest, d['host'], color=HITS['green'], lw=1.1, label=f"host ({self.info.get('host_template')})")
        ax.plot(rest, d['fe_ii'], color=HITS['yellow'], lw=1.1, label='Fe II')
        ax.plot(rest, d['model'], color=HITS['magenta'], lw=1.0, label='model')
        ax.set_ylim(0, 1.1 * np.percentile(d['flux'], 99.7))
        ax.set_ylabel(r'$F_\lambda$ (observed)')
        ax.legend(fontsize=8, ncol=5, frameon=False)
        ax.set_title(f"{self.info.get('name')} (z = {z})", loc='left', fontsize=10)
        ax_res.plot(rest, (d['flux'] - d['model']) / d['error'], color=HITS['dark_blue'], lw=0.5)
        ax_res.axhline(0, color=HITS['magenta'], lw=0.8)
        ax_res.set_ylabel('(data − model) / σ')
        ax_res.set_title(f"χ²/N = {self.info['chi2_per_pixel']:.2f}", loc='right', fontsize=8)
        line_columns = [c for c in d.columns if c.startswith('line_')]
        variable = dict(zip(self.model.components['qsofit_name'], self.model.components['variable'])) \
            if 'qsofit_name' in self.model.components else {}
        for column, (low, high) in enumerate(zooms):
            ax_zoom = fig.add_subplot(grid[2, column])
            window = ((rest > low) & (rest < high)).to_numpy()
            ax_zoom.plot(rest[window], (d['flux'] - d['continuum'])[window], color=HITS['dark_blue'], lw=0.7)
            for c in line_columns:
                ax_zoom.plot(rest[window], d[c][window], lw=0.9,
                             color=HITS['magenta'] if variable.get(c[5:].rsplit('_', 1)[0], False) else TINTS['green'][60])
            ax_zoom.plot(rest[window], d['lines'][window], color=HITS['dark_blue'], lw=1.2)
            ax_zoom.set_xlabel('Rest wavelength (Å)')
            ax_zoom.set_title('red: variable, green: constant, blue: all lines', loc='left', fontsize=8)
        for a in fig.axes:
            a.grid(color='0.92', lw=0.5)
        fig.tight_layout()
        return fig


def _is_variable(qsofit_name):
    """Balmer and helium lines respond; anything else (forbidden lines, Fe II, ...) is taken as constant."""
    return qsofit_name.lower().startswith(('ha', 'hb', 'hg', 'hd', 'hei'))
