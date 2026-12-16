"""Light curves: times, fluxes, errors, and how they were measured."""

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from .filters import Filter, LineWindows
from .spectrum import line_name

ERROR_MODELS = ('published', 'nightly')


@dataclass
class LightCurve:
    """
    One light curve.

    Parameters
    ----------
    time : array
        Observation times [d] (e.g. HJD or MJD; any origin, the same for all
        light curves of a fit).
    flux : array
    error : array, optional
        1-sigma errors; required with errors='published'.
    name : str
    filter : Filter, optional
        For a band (photometry, or a synthetic band measured on spectra).
    windows : LineWindows, optional
        For an emission line measured on spectra by subtracting a local
        continuum (see magnolia.response.line_flux_measurement).
    line : str, optional
        The emission line (e.g. 'Hβ'); without windows the light curve is
        taken as the line's own flux (no continuum).
    errors : 'published' or 'nightly'
        'published': the given errors, independent between epochs.
        'nightly': estimated from the scatter of pairs of epochs close in time
        (magnolia.noise), the given errors are not used.
    group : str
        Light curves with nightly errors in the same group are estimated
        together on their common epochs, and, with the same-spectra
        covariance, correlated within an epoch (e.g. a line and a synthetic
        band measured on the same spectra).
    """

    time: np.ndarray
    flux: np.ndarray
    error: np.ndarray = None
    name: str = ''
    filter: Filter = field(default=None, repr=False)
    windows: LineWindows = field(default=None, repr=False)
    line: str = None
    errors: str = 'published'
    group: str = 'spectra'

    def __post_init__(self):
        self.time = np.asarray(self.time, dtype=float)
        self.flux = np.asarray(self.flux, dtype=float)
        self.error = None if self.error is None else np.asarray(self.error, dtype=float)
        if self.line is not None:
            self.line = line_name(self.line)
        if not self.name:
            self.name = self.line or (self.filter.name if self.filter is not None else 'lightcurve')

        if self.errors not in ERROR_MODELS:
            raise ValueError(f'{self.name}: errors must be one of {ERROR_MODELS}, got {self.errors!r}')
        if (self.filter is None) == (self.windows is None and self.line is None):
            raise ValueError(f'{self.name}: give either a filter (band) or windows/line (emission line)')
        if self.filter is not None and self.windows is not None:
            raise ValueError(f'{self.name}: a filter and line windows - which one?')
        if self.time.shape != self.flux.shape or self.time.ndim != 1:
            raise ValueError(f'{self.name}: time and flux must be 1-D arrays of the same length')
        if self.errors == 'published':
            if self.error is None or self.error.shape != self.flux.shape:
                raise ValueError(f"{self.name}: errors='published' needs an error per point")
            if np.any(~np.isfinite(self.error)) or np.any(self.error <= 0):
                raise ValueError(f'{self.name}: errors must be finite and positive')
        if np.any(~np.isfinite(self.time)) or np.any(~np.isfinite(self.flux)):
            raise ValueError(f'{self.name}: non-finite times or fluxes')
        if len(self.time) < 5:
            raise ValueError(f'{self.name}: fewer than 5 points')

        order = np.argsort(self.time, kind='stable')
        self.time, self.flux = self.time[order], self.flux[order]
        if self.error is not None:
            self.error = self.error[order]

    @classmethod
    def from_file(cls, path, time='time', flux='flux', error='error', **kwargs):
        """
        Read a light curve from a table with time, flux and (optionally)
        error columns - by name, or by position (0, 1, 2) for files without a
        header. Comma-separated for .csv files, whitespace otherwise; lines
        starting with '#' are comments. Other keywords go to LightCurve.
        """
        positional = all(isinstance(c, int) for c in (time, flux)) and (error is None or isinstance(error, int))
        separator = ',' if str(path).lower().endswith('.csv') else r'\s+'
        table = pd.read_csv(path, comment='#', sep=separator, header=None if positional else 'infer',
                            float_precision='round_trip')
        if not positional:
            table.columns = [str(c).strip() for c in table.columns]
        err = table[error].to_numpy() if error is not None and error in table else None
        return cls(time=table[time].to_numpy(), flux=table[flux].to_numpy(), error=err, **kwargs)

    @property
    def kind(self):
        return 'band' if self.filter is not None else 'line'

    @property
    def baseline(self):
        return float(self.time[-1] - self.time[0])

    def to_frame(self):
        return pd.DataFrame({'lightcurve': self.name, 'time': self.time, 'flux': self.flux,
                             'error': self.error if self.error is not None else np.nan})

    def drop(self, times, tolerance=0.02):
        """A copy without the epochs within tolerance [d] of any of times (e.g. rejected spectra)."""
        times = np.atleast_1d(np.asarray(times, dtype=float))
        keep = np.ones(len(self.time), dtype=bool) if times.size == 0 else \
            np.abs(self.time[:, None] - times[None, :]).min(axis=1) > tolerance
        return replace(self, time=self.time[keep], flux=self.flux[keep],
                       error=None if self.error is None else self.error[keep])
