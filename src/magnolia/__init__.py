"""
MAGNOLIA: reverberation-mapping time delays from spectroscopic and
photometric light curves with a Gaussian process.

    import magnolia
    model = magnolia.SpectralModel.from_csv('components.csv')
    filters = magnolia.read_filters('filters.csv')
    continuum = magnolia.LightCurve.from_file('V.csv', filter=filters['V'])
    line = magnolia.LightCurve.from_file('hbeta.csv', line='Hβ', windows=magnolia.LineWindows(...))
    result = magnolia.fit(model, [continuum, line], n_jobs=-1)
    print(result)

Or from a YAML file: magnolia.Config.load('config.yaml').run(), or `magnolia run config.yaml`.
"""

__version__ = '0.1.0.dev0'

from .filters import (Filter, LineWindows, available_filters, builtin_filter, read_filters,  # noqa: E402
                      read_line_windows, supergaussian_filter, write_filters)
from .lightcurve import LightCurve  # noqa: E402
from .spectrum import SpectralModel  # noqa: E402
from .estimate import FitResult, fit  # noqa: E402
from .config import Config, ConfigError  # noqa: E402
from . import grid, iccf, likelihood, noise, response  # noqa: E402

__all__ = ['Filter', 'LineWindows', 'LightCurve', 'SpectralModel', 'FitResult', 'fit', 'Config', 'ConfigError', 'read_filters',
           'write_filters', 'read_line_windows', 'supergaussian_filter', 'available_filters', 'builtin_filter', '__version__']
