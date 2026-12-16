"""
Filter transmission curves and emission-line measurement windows.

Transmission curves are read from a file: one long-format table, a row per
wavelength of each filter,

    filter,wavelength,transmission
    V,4700.0,0.000
    V,4710.0,0.012
    ...

wavelength in observed-frame Angstrom; lines starting with '#' are comments.
read_filters returns {name: Filter}. Common bands ship with the package
(available_filters, builtin_filter). supergaussian_filter tabulates the
generalised-Gaussian shape of synthetic bands, to write such a file.
"""

from dataclasses import dataclass, field
from importlib import resources

import numpy as np
import pandas as pd


@dataclass
class Filter:
    """A tabulated transmission curve (observed-frame Angstrom)."""

    name: str
    wavelength: np.ndarray = field(repr=False)
    transmission: np.ndarray = field(repr=False)

    def __post_init__(self):
        self.name = str(self.name)
        self.wavelength = np.asarray(self.wavelength, dtype=float)
        self.transmission = np.asarray(self.transmission, dtype=float)
        order = np.argsort(self.wavelength)
        self.wavelength, self.transmission = self.wavelength[order], self.transmission[order]
        if len(self.wavelength) < 2 or self.transmission.max() <= 0:
            raise ValueError(f'filter {self.name!r}: needs at least two points and a positive transmission')
        if np.any(np.diff(self.wavelength) <= 0):
            raise ValueError(f'filter {self.name!r}: repeated wavelengths')

    def on(self, wavelength_obs):
        """Transmission on wavelength_obs, normalised to a peak of 1, zero outside the curve."""
        return np.interp(wavelength_obs, self.wavelength, self.transmission, left=0.0, right=0.0) \
            / self.transmission.max()

    def coverage(self, wavelength_obs, threshold=0.01):
        """True if wavelength_obs covers the whole curve above threshold x its peak."""
        above = self.wavelength[self.transmission >= threshold * self.transmission.max()]
        return wavelength_obs[0] <= above[0] and wavelength_obs[-1] >= above[-1]

    @property
    def mean_wavelength(self):
        """Transmission-weighted mean wavelength [A]."""
        return float(np.sum(self.transmission * self.wavelength) / np.sum(self.transmission))


def read_filters(path):
    """{name: Filter} from a long-format transmission file (filter, wavelength, transmission)."""
    table = pd.read_csv(path, comment='#', float_precision='round_trip')
    table.columns = [str(c).strip().lower() for c in table.columns]
    missing = {'filter', 'wavelength', 'transmission'} - set(table.columns)
    if missing:
        raise ValueError(f'{path}: no column(s) {sorted(missing)}')
    return {str(name): Filter(name, rows['wavelength'], rows['transmission'])
            for name, rows in table.groupby('filter', sort=False)}


def write_filters(filters, path, header=None):
    """Write Filters (a list or {name: Filter}) as a long-format transmission file."""
    filters = filters.values() if isinstance(filters, dict) else filters
    table = pd.concat([pd.DataFrame({'filter': f.name, 'wavelength': f.wavelength,
                                     'transmission': f.transmission}) for f in filters])
    with open(path, 'w', encoding='utf-8') as out:
        for line in (header or '').splitlines():
            out.write(f'# {line}\n')
        table.to_csv(out, index=False, float_format='%.8g')


def available_filters():
    """Names of the filters that ship with MAGNOLIA."""
    return list(_builtin())


def builtin_filter(name):
    """A filter that ships with MAGNOLIA (see available_filters)."""
    filters = _builtin()
    if name not in filters:
        raise KeyError(f'no built-in filter {name!r}; available: {", ".join(filters)}')
    return filters[name]


def _builtin():
    with resources.as_file(resources.files('magnolia') / 'data' / 'filters.csv') as path:
        return read_filters(path)


def supergaussian_filter(name, center, fwhm, wavelength=None, exponent=8, zero_tol=1e-4, step=0.5):
    """
    Tabulated generalised Gaussian T = exp(-ln2 |2 (lambda - center) / fwhm|**exponent),
    set to 0 below zero_tol (with a large exponent the band is nearly a top
    hat, whose tails would otherwise pick up flux far outside it). Observed-
    frame Angstrom. wavelength: the tabulation grid (default: multiples of
    step over where T > 0).
    """
    if wavelength is None:
        half = 0.5 * fwhm * (np.log(1 / zero_tol) / np.log(2)) ** (1 / exponent)
        wavelength = np.arange(np.floor((center - half) / step) - 1, np.ceil((center + half) / step) + 2) * step
    wavelength = np.asarray(wavelength, dtype=float)
    transmission = np.exp(-np.log(2) * np.abs((wavelength - center) / (0.5 * fwhm)) ** exponent)
    transmission[transmission < zero_tol] = 0.0
    return Filter(name, wavelength, transmission)


@dataclass
class LineWindows:
    """
    How an emission-line light curve was measured: a straight line through
    the mean flux of two continuum windows is subtracted and the rest is
    integrated between the line limits. Observed-frame Angstrom.
    """

    continuum: tuple
    line: tuple

    def __post_init__(self):
        self.continuum = tuple(tuple(map(float, w)) for w in self.continuum)
        self.line = tuple(map(float, self.line))
        if len(self.continuum) != 2 or any(len(w) != 2 for w in self.continuum) or len(self.line) != 2:
            raise ValueError('LineWindows: continuum = two (min, max) windows, line = (min, max)')

    @classmethod
    def rest_frame(cls, continuum, line, redshift):
        """Windows given in the rest frame, moved to the observed frame."""
        scale = 1 + redshift
        return cls([(a * scale, b * scale) for a, b in continuum], (line[0] * scale, line[1] * scale))


def read_line_windows(path):
    """
    {line: LineWindows} from a CSV with columns line, continuum1_min,
    continuum1_max, continuum2_min, continuum2_max, line_min, line_max
    (observed-frame A).
    """
    table = pd.read_csv(path, comment='#', float_precision='round_trip')
    return {row['line']: LineWindows([(row['continuum1_min'], row['continuum1_max']),
                                      (row['continuum2_min'], row['continuum2_max'])],
                                     (row['line_min'], row['line_max']))
            for _, row in table.iterrows()}
