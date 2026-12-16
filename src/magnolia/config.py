"""
Fits described in a YAML file (the `magnolia` command: magnolia.cli).

    spectral_model: data/components.csv       # or `spectrum:` - fit one with qsofitmore first
    filters: data/filters.csv                 # transmission curves (built-in names work too)
    line_windows: data/line_windows.csv
    lightcurves:
      V:  {file: data/V.csv, filter: V}
      Hβ: {file: data/hbeta.csv, line: Hβ, errors: nightly}
    fits:
      - [V, Hβ]                               # driving, responding
    grid:
      delays: {min: 0, max: 20, points: 100}
    output: results

Relative paths are relative to the YAML file. TEMPLATE is a complete,
commented example (magnolia template).
"""

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__
from .estimate import fit as run_fit
from .filters import builtin_filter, read_filters, read_line_windows, LineWindows
from .grid import delay_grid, length_scale_grid
from .lightcurve import LightCurve
from .spectrum import SpectralModel, line_name

TEMPLATE = '''\
# MAGNOLIA configuration. Relative paths are relative to this file.
# Run it:   magnolia run config.yaml        Check it first:   magnolia check config.yaml

# --- The spectral model: a component table (power law + Gaussians, e.g. from
# magnolia fit-spectrum), with the redshift in its header ...
spectral_model: data/arp151_components.csv
# redshift: 0.02069                   # only if the table has none
# ... or a calibrated spectrum, fitted first with qsofitmore (see magnolia.fitting):
# spectrum:
#   file: data/arp151_mean_spectrum.csv   # wavelength (observed, A), flux, error
#   redshift: 0.02069
#   flux_unit: 1.0e-15                    # erg/s/cm2/A of one flux unit
#   instrumental_fwhm: 12.5               # observed frame, A
#   host_template: ssp_11Gyr_z05          # or null: no host galaxy

# --- How the light curves were measured
filters: data/arp151_filters.csv          # filter, wavelength, transmission; built-in names also work
line_windows: data/arp151_line_windows.csv

# --- The light curves: time, flux[, error] files (columns by name; see `columns`)
lightcurves:
  V:
    file: data/lightcurves/arp151_V.csv
    filter: V
    errors: published                     # the error column, as given
  Hβ:
    file: data/lightcurves/arp151_Hbeta.csv
    line: Hβ                              # windows from line_windows (or `windows:` here)
    errors: nightly                       # estimated from epochs at most 1.5 d apart
  # 5100A:
  #   file: data/lightcurves/arp151_5100A.csv
  #   filter: 5100A
  #   errors: nightly
  #   drop: data/arp151_outlier_nights.csv  # epochs to leave out (a file with a `time` column, or a list)
  #   group: spectra                      # nightly errors of one group: estimated together, correlated

# --- The fits: [driving, responding], or with options
fits:
  - [V, Hβ]
  # - {driving: V, responding: Hα, reference_line: Hα}

# --- Grids (observed frame). Default delays: 0 to half the time the two light curves share
grid:
  delays: {min: 0, max: 20, points: 100}
  length_scales: {min: 1, max: 100, points: 100}    # logarithmic

# --- Optional settings (defaults shown)
# max_sigma_kms: 9000                     # leave out broader spectral components
# w_bounds: [0.01, 100]                   # w searched within these factors of its start
# nightly: {max_gap: 1.5, clip: 5, same_night_tolerance: 0.02, same_spectra_covariance: true}
# iccf: {lags: [0, 20, 0.1], realisations: 1000, seed: 5}   # also the ICCF, for comparison
# plots: true                              # posterior.png and lightcurves.png (needs matplotlib)
n_jobs: -1                                # parallel jobs (-1: all cores)
output: results/arp151
'''

TOP_KEYS = {'spectral_model', 'redshift', 'spectrum', 'filters', 'line_windows', 'lightcurves', 'fits', 'grid',
            'max_sigma_kms', 'w_bounds', 'nightly', 'iccf', 'plots', 'n_jobs', 'output'}
SPECTRUM_KEYS = {'file', 'redshift', 'flux_unit', 'instrumental_fwhm', 'host_template', 'include_iron',
                 'fit_range', 'name'}
LIGHTCURVE_KEYS = {'file', 'filter', 'line', 'windows', 'errors', 'group', 'drop', 'columns', 'name'}
FIT_KEYS = {'driving', 'responding', 'reference_line', 'name', 'delays', 'length_scales'}
NIGHTLY_KEYS = {'max_gap', 'clip', 'same_night_tolerance', 'same_spectra_covariance'}
ICCF_KEYS = {'lags', 'realisations', 'seed', 'centroid_fraction'}


class ConfigError(ValueError):
    """A problem with a configuration file."""


@dataclass
class FitSpec:
    name: str
    driving: str
    responding: str
    reference_line: str = None
    delays: np.ndarray = None
    length_scales: np.ndarray = None


@dataclass
class Config:
    """A read and checked configuration: everything magnolia.fit needs, per fit."""

    path: Path
    raw: dict
    model: SpectralModel
    lightcurves: dict
    fits: list
    output: Path
    options: dict
    spectral_fit: object = None

    # --------------------------------------------------------------- reading

    @classmethod
    def load(cls, path, fit_spectrum=True, refit=False):
        """
        Read and check a YAML file. With a `spectrum:`, the spectrum is fitted
        here (if fit_spectrum) unless output/spectral_fit has it already (or refit).
        """
        import yaml

        path = Path(path).resolve()
        with open(path, encoding='utf-8') as f:
            raw = yaml.safe_load(f) or {}
        if not isinstance(raw, dict):
            raise ConfigError(f'{path.name}: expected a mapping of settings at the top level')
        _check_keys(raw, TOP_KEYS, 'the configuration')
        base = path.parent

        def resolve(value):
            return (base / value).resolve() if value is not None else None

        output = resolve(raw.get('output', 'results'))
        model, spectral_fit = _spectral_model(raw, resolve, output, fit_spectrum, refit)

        filters = read_filters(resolve(raw['filters'])) if raw.get('filters') else {}
        windows = read_line_windows(resolve(raw['line_windows'])) if raw.get('line_windows') else {}

        if not raw.get('lightcurves'):
            raise ConfigError('no lightcurves')
        lightcurves = {str(name): _lightcurve(str(name), spec, filters, windows, resolve)
                       for name, spec in raw['lightcurves'].items()}

        grid = raw.get('grid') or {}
        _check_keys(grid, {'delays', 'length_scales'}, 'grid')
        fits = [_fit_spec(item, lightcurves, grid) for item in (raw.get('fits') or [])]
        if not fits:
            raise ConfigError('no fits: give at least one [driving, responding] pair under `fits`')
        names = [f.name for f in fits]
        if len(set(names)) != len(names):
            raise ConfigError(f'two fits with the same name: {names}')

        nightly = raw.get('nightly') or {}
        _check_keys(nightly, NIGHTLY_KEYS, 'nightly')
        iccf = raw.get('iccf')
        if iccf is not None:
            iccf = {} if iccf is True else iccf
            _check_keys(iccf, ICCF_KEYS, 'iccf')
        options = {
            'max_sigma_kms': raw.get('max_sigma_kms', 9000.0),
            'w_bounds': tuple(raw.get('w_bounds', (0.01, 100.0))),
            'nightly': nightly, 'iccf': iccf, 'plots': bool(raw.get('plots', True)),
            'n_jobs': int(raw.get('n_jobs', -1)),
        }
        return cls(path=path, raw=raw, model=model, lightcurves=lightcurves, fits=fits, output=output,
                   options=options, spectral_fit=spectral_fit)

    # --------------------------------------------------------------- running

    def run(self, overwrite=False, n_jobs=None, verbose=0, log=print):
        """Run every fit; returns the summary table (also written to output/summary.csv)."""
        self.output.mkdir(parents=True, exist_ok=True)
        with open(self.output / 'config.yaml', 'w', encoding='utf-8') as f:
            f.write(f'# as read by magnolia {__version__} from {self.path}\n')
            f.write(self.path.read_text(encoding='utf-8'))

        rows = []
        for spec in self.fits:
            directory = self.output / spec.name
            if (directory / 'fit.json').exists() and not overwrite:
                log(f'{spec.name}: already in {directory} (--overwrite to run it again)')
                rows.append(_summary_row(spec, json.loads((directory / 'fit.json').read_text(encoding='utf-8'))))
                continue
            start = time.time()
            log(f'{spec.name}: {len(spec.delays) if spec.delays is not None else "default"} delays x '
                f'{len(spec.length_scales)} length scales ...')
            result = run_fit(self.model, [self.lightcurves[spec.driving], self.lightcurves[spec.responding]],
                             delays=spec.delays, length_scales=spec.length_scales,
                             reference_line=spec.reference_line, max_sigma_kms=self.options['max_sigma_kms'],
                             w_bounds=self.options['w_bounds'], n_jobs=n_jobs or self.options['n_jobs'],
                             verbose=verbose, **self.options['nightly'])
            result.save(directory)
            record = json.loads((directory / 'fit.json').read_text(encoding='utf-8'))
            if self.options['iccf'] is not None:
                record['iccf'] = _iccf(result, self.options['iccf'], directory)
                with open(directory / 'fit.json', 'w', encoding='utf-8') as f:
                    json.dump(record, f, indent=2, ensure_ascii=False)
            if self.options['plots']:
                _plots(result, directory, log)
            log(f'    {result}  ({time.time() - start:.0f} s)')
            rows.append(_summary_row(spec, record))

        summary = pd.DataFrame(rows)
        summary.to_csv(self.output / 'summary.csv', index=False)
        return summary

    def check(self, log=print):
        """Print what would be fitted - light curves, responses, noise, grids - without running the grids."""
        from .noise import noise_covariance
        from .response import responses

        log(f'{self.path.name}: {self.model}')
        for name, lc in self.lightcurves.items():
            how = f'filter {lc.filter.name}' if lc.filter is not None else (
                f'line {lc.line}' + (' (windows)' if lc.windows is not None else ' (no windows: line flux only)'))
            log(f'  {name:12s} {len(lc.time):4d} epochs, {lc.time.min():.2f}-{lc.time.max():.2f}, {how}, '
                f'errors {lc.errors}' + (f' (group {lc.group})' if lc.errors == 'nightly' else ''))
        for spec in self.fits:
            pair = [self.lightcurves[spec.driving], self.lightcurves[spec.responding]]
            r = responses(self.model, pair, reference_line=spec.reference_line or pair[1].line,
                          max_sigma_kms=self.options['max_sigma_kms'])
            _, _, info = noise_covariance(pair, **self.options['nightly'])
            nightly = ', '.join(f'{k.split(" ", 1)[1]} {v:.3f}' for k, v in info.items() if k.startswith('nightly'))
            delays = (f'{spec.delays[0]:g}-{spec.delays[-1]:g} d, {len(spec.delays)} points'
                      if spec.delays is not None else 'default (half the shared time span)')
            log(f'  fit {spec.name}: nu {r["nu"][0]:.4g} / {r["nu"][1]:.4g}, psi {r["psi"][0]:.4g} / '
                f'{r["psi"][1]:.4g}; delays {delays}, {len(spec.length_scales)} length scales'
                + (f'; nightly {nightly}' if nightly else ''))
        log(f'  output: {self.output}')


# ------------------------------------------------------------------ helpers

def _check_keys(mapping, allowed, where):
    if not isinstance(mapping, dict):
        raise ConfigError(f'{where}: expected a mapping, got {mapping!r}')
    unknown = set(mapping) - allowed
    if unknown:
        raise ConfigError(f'{where}: unknown setting(s) {sorted(unknown)}; allowed: {sorted(allowed)}')


def _spectral_model(raw, resolve, output, fit_spectrum, refit=False):
    if ('spectral_model' in raw) == ('spectrum' in raw):
        raise ConfigError('give either spectral_model (a component table) or spectrum (to fit one)')
    if 'spectral_model' in raw:
        try:
            return SpectralModel.from_csv(resolve(raw['spectral_model']), redshift=raw.get('redshift')), None
        except (OSError, ValueError) as error:
            raise ConfigError(f'spectral_model: {error}') from error

    spec = raw['spectrum']
    _check_keys(spec, SPECTRUM_KEYS, 'spectrum')
    for key in ('file', 'redshift'):
        if key not in spec:
            raise ConfigError(f'spectrum: no {key}')
    fitted = output / 'spectral_fit' / 'components.csv'
    if fitted.exists() and not refit:
        return SpectralModel.from_csv(fitted), None
    if not fit_spectrum:
        raise ConfigError(f'spectrum: not fitted yet ({fitted} does not exist) - magnolia run fits it')
    from .fitting import fit_spectrum as fit, read_spectrum
    wavelength, flux, error = read_spectrum(resolve(spec['file']))
    options = {k: v for k, v in spec.items() if k not in ('file', 'redshift')}
    if 'fit_range' in options:
        options['fit_range'] = tuple(options['fit_range'])
    result = fit(wavelength, flux, error, redshift=float(spec['redshift']), **options)
    result.save(fitted.parent)
    return result.model, result


def _lightcurve(name, spec, filters, windows, resolve):
    if not isinstance(spec, dict):
        raise ConfigError(f'lightcurves.{name}: expected a mapping, got {spec!r}')
    _check_keys(spec, LIGHTCURVE_KEYS, f'lightcurves.{name}')
    if 'file' not in spec:
        raise ConfigError(f'lightcurves.{name}: no file')
    kwargs = {'name': spec.get('name', name), 'errors': spec.get('errors', 'published')}
    if spec.get('group') is not None:
        kwargs['group'] = str(spec['group'])

    if spec.get('filter') is not None:
        if spec.get('line') is not None or spec.get('windows') is not None:
            raise ConfigError(f'lightcurves.{name}: a filter and a line - which one?')
        filter_name = str(spec['filter'])
        try:
            kwargs['filter'] = filters[filter_name] if filter_name in filters else builtin_filter(filter_name)
        except KeyError as error:
            raise ConfigError(f'lightcurves.{name}: filter {filter_name!r} is neither in the filters file '
                              f'({", ".join(filters) or "none given"}) nor built in') from error
    elif spec.get('line') is not None:
        line = line_name(spec['line'])
        kwargs['line'] = line
        if spec.get('windows') is not None:
            w = spec['windows']
            if not isinstance(w, dict) or set(w) != {'continuum', 'line'}:
                raise ConfigError(f'lightcurves.{name}.windows: {{continuum: [[min, max], [min, max]], '
                                  'line: [min, max]}')
            kwargs['windows'] = LineWindows(w['continuum'], w['line'])
        else:
            kwargs['windows'] = next((w for key, w in windows.items() if line_name(key) == line), None)
    else:
        raise ConfigError(f'lightcurves.{name}: give a filter (band) or a line')

    columns = spec.get('columns') or {}
    _check_keys(columns, {'time', 'flux', 'error'}, f'lightcurves.{name}.columns')
    try:
        lc = LightCurve.from_file(resolve(spec['file']), **columns, **kwargs)
    except (OSError, KeyError, ValueError) as error:
        raise ConfigError(f'lightcurves.{name}: {error}') from error

    drop = spec.get('drop')
    if drop is not None:
        times = (pd.read_csv(resolve(drop), comment='#', float_precision='round_trip')['time'].to_numpy()
                 if isinstance(drop, str) else np.atleast_1d(np.asarray(drop, dtype=float)))
        lc = lc.drop(times)
    return lc


def _grid(spec, kind):
    if spec is None:
        return None
    _check_keys(spec, {'min', 'max', 'points'}, f'grid.{kind}')
    if kind == 'delays':
        if 'max' not in spec:
            raise ConfigError('grid.delays: no max')
        return delay_grid(spec['max'], spec.get('min', 0.0), spec.get('points', 100))
    return length_scale_grid(spec.get('min', 1.0), spec.get('max', 100.0), spec.get('points', 100))


def _fit_spec(item, lightcurves, grid):
    if isinstance(item, (list, tuple)):
        if len(item) != 2:
            raise ConfigError(f'fits: {item!r} - a pair [driving, responding]')
        item = {'driving': item[0], 'responding': item[1]}
    _check_keys(item, FIT_KEYS, 'fits')
    for role in ('driving', 'responding'):
        if str(item.get(role)) not in lightcurves:
            raise ConfigError(f'fits: {role} {item.get(role)!r} is not one of the lightcurves ({", ".join(lightcurves)})')
    driving, responding = str(item['driving']), str(item['responding'])
    return FitSpec(name=str(item.get('name', f'{responding}_vs_{driving}')), driving=driving, responding=responding,
                   reference_line=item.get('reference_line'),
                   delays=_grid(item.get('delays', grid.get('delays')), 'delays'),
                   length_scales=_grid(item.get('length_scales', grid.get('length_scales')) or {}, 'length_scales'))


def _iccf(result, options, directory):
    from .iccf import iccf_fr_rss

    low, high, step = options.get('lags', (0, 20, 0.1))
    lags = np.arange(low, high + 0.5 * step, step)
    (driving, responding), (error_driving, error_responding) = result.lightcurves, result.errors
    out = iccf_fr_rss(driving.time, driving.flux, error_driving, responding.time, responding.flux, error_responding,
                      lags, n_realisations=options.get('realisations', 1000), seed=options.get('seed', 5),
                      centroid_fraction=options.get('centroid_fraction', 0.8))
    pd.DataFrame({'lag': out['lags'], 'r': out['r']}).to_csv(directory / 'iccf.csv', index=False)
    z = result.model.redshift
    keys = ('peak', 'r_max', 'centroid', 'centroid_median', 'centroid_low', 'centroid_high',
            'peak_median', 'peak_low', 'peak_high')
    return {'observed': {k: float(out[k]) for k in keys},
            'rest': {k: float(out[k]) / (1 if k == 'r_max' else 1 + z) for k in keys},
            'realisations': out['n_realisations'], 'lags': [float(low), float(high), float(step)]}


def _plots(result, directory, log):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        log('    no matplotlib: no plots (pip install "magnolia[plot]")')
        return
    from .plotting import plot_lightcurves, plot_posterior
    ax = plot_posterior(result)
    ax.figure.savefig(directory / 'posterior.png', dpi=130)
    axes = plot_lightcurves(result.lightcurves, errors=result.errors)
    axes[0].figure.savefig(directory / 'lightcurves.png', dpi=130)
    plt.close('all')


def _summary_row(spec, record):
    rest, observed = record['summary']['rest'], record['summary']['observed']
    row = {'fit': spec.name, 'driving': spec.driving, 'responding': spec.responding,
           **{f'delay_{k}_rest': v for k, v in rest.items()}, **{f'delay_{k}_observed': v for k, v in observed.items()},
           'best_delay_observed': record['best']['delay'], 'best_length_scale': record['best']['length_scale'],
           'b': record['best']['b'], 'w': record['best']['w']}
    if 'iccf' in record:
        iccf = record['iccf']['rest']
        row.update({'iccf_centroid_rest': iccf['centroid_median'], 'iccf_centroid_low_rest': iccf['centroid_low'],
                    'iccf_centroid_high_rest': iccf['centroid_high'], 'iccf_r_max': iccf['r_max']})
    return row
