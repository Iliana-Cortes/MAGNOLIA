"""
Spectral model of the AGN: a power law plus Gaussian emission lines.

    F(lambda_obs) = b * lambda_rest**gamma
                    + sum_j A_j * exp(-(lambda_rest - mu_j)**2 / (2 sigma_j**2))

with lambda_rest = lambda_obs / (1 + z). The amplitudes b and A_j are observed
flux densities; the centres mu_j and widths sigma_j are rest-frame Angstrom.

This is the only spectral model the likelihood uses. Only its shape matters:
the power-law slope gamma and the relative amplitudes, centres and widths of
the variable components fix how much continuum (nu) and line emission (psi)
each light curve sees (magnolia.response); the variable amplitudes themselves
are fitted to the light curves. Constant components of the spectrum (host
galaxy, Fe II, forbidden lines) do not enter: the per-light-curve offsets
absorb them. A full spectral fit (host, Fe II, ...) only has to deliver this
table - see magnolia.fitting.

The component table has one row per Gaussian:

    line       line name, e.g. 'Hβ' (ASCII aliases such as 'Hb' are accepted)
    component  free label, e.g. 'broad', 'wing', 'narrow'
    center     rest-frame centre [A]
    sigma      rest-frame standard deviation [A]
    amplitude  peak observed flux density
    variable   True for the components that respond to the continuum

Saved as CSV, with the redshift, the power law and the wavelength grid in
'# key: value' header lines (SpectralModel.to_csv).
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

C_KMS = 299792.458

COLUMNS = ['line', 'component', 'center', 'sigma', 'amplitude', 'variable']

LINE_ALIASES = {
    'ha': 'Hα', 'halpha': 'Hα', 'h_alpha': 'Hα',
    'hb': 'Hβ', 'hbeta': 'Hβ', 'h_beta': 'Hβ',
    'hg': 'Hγ', 'hgamma': 'Hγ', 'h_gamma': 'Hγ',
    'hd': 'Hδ', 'hdelta': 'Hδ', 'h_delta': 'Hδ',
    'heii': 'He II', 'he_ii': 'He II', 'he2': 'He II',
    'hei': 'He I', 'he_i': 'He I', 'he1': 'He I',
}


def line_name(name):
    """Canonical line name: 'Hb', 'hbeta', 'H_beta' -> 'Hβ'; other names unchanged."""
    key = str(name).strip()
    return LINE_ALIASES.get(key.lower().replace(' ', ''), key)


def gaussian_basis(wavelength, centers, sigmas):
    """Unit-peak Gaussians, one column per (centre, sigma): shape (len(wavelength), len(centers))."""
    wavelength = np.asarray(wavelength, dtype=float)[:, None]
    centers = np.asarray(centers, dtype=float)[None, :]
    sigmas = np.asarray(sigmas, dtype=float)[None, :]
    return np.exp(-0.5 * (wavelength - centers) ** 2 / sigmas ** 2)


@dataclass
class SpectralModel:
    """
    Power law + Gaussians model of one spectrum (see the module docstring).

    Parameters
    ----------
    redshift : float
    b, gamma : float
        Power law b * lambda_rest**gamma (b in observed flux-density units).
    components : DataFrame
        The component table (COLUMNS).
    wavelength_obs : array, optional
        Observed-frame wavelength grid [A] on which the band and line
        responses are integrated - normally that of the fitted spectrum. The
        responses only see the model inside it.
    """

    redshift: float
    b: float
    gamma: float
    components: pd.DataFrame
    wavelength_obs: np.ndarray = field(default=None, repr=False)

    def __post_init__(self):
        table = pd.DataFrame(self.components).copy()
        missing = {'line', 'center', 'sigma', 'amplitude'} - set(table.columns)
        if missing:
            raise ValueError(f'component table without column(s) {sorted(missing)}')
        if 'component' not in table:
            table['component'] = ''
        if 'variable' not in table:
            table['variable'] = True
        table['line'] = table['line'].map(line_name)
        table['component'] = table['component'].fillna('').astype(str)
        table['variable'] = table['variable'].map(_as_bool)
        for column in ('center', 'sigma', 'amplitude'):
            table[column] = table[column].astype(float)
        self.components = table[COLUMNS + [c for c in table.columns if c not in COLUMNS]].reset_index(drop=True)
        self.redshift, self.b, self.gamma = float(self.redshift), float(self.b), float(self.gamma)
        if self.wavelength_obs is not None:
            self.wavelength_obs = np.asarray(self.wavelength_obs, dtype=float)
            if np.any(np.diff(self.wavelength_obs) <= 0):
                raise ValueError('wavelength_obs must be strictly increasing')

    def __repr__(self):
        variable = self.components['variable']
        lines = ', '.join(dict.fromkeys(self.components.loc[variable, 'line']))
        return (f'SpectralModel(z={self.redshift}, b={self.b:.4g}, gamma={self.gamma:.4f}, '
                f'{len(self.components)} Gaussians, {int(variable.sum())} variable: {lines})')

    # ------------------------------------------------------------------ I/O

    @classmethod
    def from_csv(cls, path, redshift=None, wavelength_obs=None):
        """
        Read a component table written by to_csv (or any CSV with COLUMNS and
        '# b:' / '# gamma:' header lines). The redshift comes from the header
        unless given here. wavelength_obs: an array, or a path to a spectrum
        whose first column is the observed wavelength; otherwise the
        'wavelength_min/max/step' header entries, if present.
        """
        path = Path(path)
        header = _read_header(path)
        table = pd.read_csv(path, comment='#', float_precision='round_trip')
        if redshift is None:
            if 'redshift' not in header:
                raise ValueError(f'{path.name}: no "# redshift: ..." header line - pass redshift=')
            redshift = header['redshift']
        for key in ('b', 'gamma'):
            if key not in header:
                raise ValueError(f'{path.name}: no "# {key}: ..." header line')
        if isinstance(wavelength_obs, (str, Path)):
            wavelength_obs = np.loadtxt(wavelength_obs, ndmin=2)[:, 0]
        elif wavelength_obs is None and {'wavelength_min', 'wavelength_max', 'wavelength_step'} <= set(header):
            start, stop, step = (float(header[k]) for k in ('wavelength_min', 'wavelength_max', 'wavelength_step'))
            wavelength_obs = start + step * np.arange(int(round((stop - start) / step)) + 1)
        return cls(redshift=float(redshift), b=float(header['b']), gamma=float(header['gamma']),
                   components=table, wavelength_obs=wavelength_obs)

    def to_csv(self, path):
        """Write the component table, with the redshift, power law and wavelength grid in the header."""
        lines = [f'# redshift: {self.redshift!r}', f'# b: {self.b!r}', f'# gamma: {self.gamma!r}']
        if self.wavelength_obs is not None:
            step = np.diff(self.wavelength_obs)
            if np.allclose(step, step[0]):
                lines += [f'# wavelength_min: {float(self.wavelength_obs[0])!r}',
                          f'# wavelength_max: {float(self.wavelength_obs[-1])!r}',
                          f'# wavelength_step: {float(step[0])!r}']
        with open(path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines) + '\n')
            self.components.to_csv(f, index=False)

    # ------------------------------------------------------------ the model

    @property
    def sigma_kms(self):
        """Velocity dispersion of each component [km/s]."""
        return self.components['sigma'] / self.components['center'] * C_KMS

    def variable_components(self, max_sigma_kms=None):
        """
        The components that respond: variable, with flux, and - with
        max_sigma_kms - no broader than that velocity dispersion (very broad
        Gaussians that a fit uses to absorb continuum or Fe II).
        """
        table = self.components
        keep = table['variable'] & (table['amplitude'] > 0) & (table['sigma'] > 0)
        if max_sigma_kms is not None:
            keep &= self.sigma_kms <= max_sigma_kms
        return table[keep]

    def line_flux(self, line=None, max_sigma_kms=None):
        """
        Flux of a line's variable components (all variable components with
        line=None): the sum of sqrt(2 pi) A sigma, amplitude times rest-frame
        width (the observed-frame flux is (1 + z) times this). The fitted line
        amplitude w is expressed relative to it.
        """
        rows = self.variable_components(max_sigma_kms)
        if line is not None:
            rows = rows[rows['line'] == line_name(line)]
        return float(np.sum(np.sqrt(2 * np.pi) * rows['amplitude'] * rows['sigma']))

    def flux(self, wavelength_obs=None, variable_only=False):
        """Model flux density on wavelength_obs (default: the model's grid)."""
        wavelength_obs = self.grid(wavelength_obs)
        rest = wavelength_obs / (1 + self.redshift)
        rows = self.variable_components() if variable_only else self.components
        lines = gaussian_basis(rest, rows['center'], rows['sigma']) @ rows['amplitude'].to_numpy(float)
        return self.b * rest ** self.gamma + lines

    def grid(self, wavelength_obs=None):
        """wavelength_obs, or the model's own grid."""
        if wavelength_obs is not None:
            return np.asarray(wavelength_obs, dtype=float)
        if self.wavelength_obs is None:
            raise ValueError('the spectral model has no wavelength grid - set wavelength_obs')
        return self.wavelength_obs


def _read_header(path):
    header = {}
    with open(path, encoding='utf-8') as f:
        for line in f:
            if not line.startswith('#'):
                break
            key, sep, value = line[1:].partition(':')
            if sep:
                header[key.strip()] = value.strip()
    return header


def _as_bool(value):
    if isinstance(value, str):
        return value.strip().lower() in ('true', '1', 'yes', 'y')
    return bool(value)
