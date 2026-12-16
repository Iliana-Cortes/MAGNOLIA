"""
magnolia.fit (module magnolia.estimate): the delay posterior of a responding light curve relative to a
driving (continuum) light curve, given one spectral model.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__
from .grid import delay_grid, delay_posterior, evaluate_grid, length_scale_grid, summarise
from .likelihood import Data, predict
from .noise import noise_covariance
from .response import responses

START_MIN_VARIANCE_FRACTION = 0.01


def fit(model, lightcurves, delays=None, length_scales=None, reference_line=None, max_sigma_kms=9000.0,
        w_bounds=(0.01, 100.0), max_gap=1.5, clip=5.0, same_night_tolerance=0.02,
        same_spectra_covariance=True, n_jobs=1, verbose=0):
    """
    Delay posterior of lightcurves[1] (responding) relative to lightcurves[0]
    (driving).

    Parameters
    ----------
    model : SpectralModel
        The spectrum's power law + Gaussians (magnolia.spectrum).
    lightcurves : [LightCurve, LightCurve]
        The driving light curve (e.g. a continuum band) first, the responding
        one (e.g. an emission line, or a band with line emission) second.
    delays : array, optional
        Delay grid [d, observed frame]. Default: 100 points from 0 to half the
        time span the two light curves share.
    length_scales : array, optional
        Length-scale grid [d]. Default: 100 points, logarithmic, 1-100 d.
    reference_line : str, optional
        The line w is the variable flux of (default: the responding light
        curve's line, else all variable components). Scale only.
    max_sigma_kms : float or None
        Spectral components broader than this are left out of the model.
    w_bounds : (low, high)
        w is searched within low-high times its starting value.
    max_gap, clip, same_night_tolerance, same_spectra_covariance :
        The nightly errors (magnolia.noise.noise_covariance).
    n_jobs : int
        Parallel jobs for the grid (joblib; -1: all cores).
    verbose : int
        joblib progress messages.

    Returns
    -------
    FitResult
    """
    lightcurves = list(lightcurves)
    if len(lightcurves) != 2:
        raise ValueError('fit takes two light curves: the driving one first, the responding one second')
    driving, responding = lightcurves

    # --- noise and responses
    covariance, errors, noise_info = noise_covariance(
        lightcurves, max_gap=max_gap, clip=clip, same_night_tolerance=same_night_tolerance,
        same_spectra_covariance=same_spectra_covariance)
    if reference_line is None and responding.line is not None:
        reference_line = responding.line
    response = responses(model, lightcurves, reference_line=reference_line, max_sigma_kms=max_sigma_kms)
    nu, psi = response['nu'], response['psi']
    if nu[0] == 0:
        raise ValueError(f'{driving.name} sees no continuum in the spectral model - it cannot drive the fit')
    if psi[1] == 0:
        raise ValueError(f'{responding.name} sees no variable line emission in the spectral model')

    # --- stacked data, times from the first observation
    time_origin = min(lc.time.min() for lc in lightcurves)
    data = Data(time=np.concatenate([lc.time for lc in lightcurves]) - time_origin,
                flux=np.concatenate([lc.flux for lc in lightcurves]), covariance=covariance,
                index=np.concatenate([np.full(len(lc.time), k) for k, lc in enumerate(lightcurves)]),
                nu=nu, psi=psi)

    b_start, w_start = starting_amplitudes(lightcurves, errors, nu, psi)

    # --- grids
    if delays is None:
        overlap = min(lc.time.max() for lc in lightcurves) - max(lc.time.min() for lc in lightcurves)
        if overlap <= 0:
            raise ValueError('the two light curves do not overlap in time')
        delays = delay_grid(0.5 * overlap)
    delays = np.asarray(delays, dtype=float)
    length_scales = length_scale_grid() if length_scales is None else np.asarray(length_scales, dtype=float)

    grid = evaluate_grid(data, delays, length_scales, b_start, w_start, w_bounds=w_bounds,
                         n_jobs=n_jobs, verbose=verbose)
    posterior = delay_posterior(grid)
    posterior.insert(1, 'delay_rest', posterior['delay'] / (1 + model.redshift))
    best = grid.loc[grid['nll'].idxmin()]

    settings = {
        'magnolia_version': __version__, 'redshift': model.redshift,
        'lightcurves': [{'name': lc.name, 'kind': lc.kind, 'errors': lc.errors, 'group': lc.group,
                         'points': len(lc.time)} for lc in lightcurves],
        'reference_line': reference_line, 'max_sigma_kms': max_sigma_kms, 'w_bounds': list(w_bounds),
        'nightly': {'max_gap': max_gap, 'clip': clip, 'same_night_tolerance': same_night_tolerance,
                    'same_spectra_covariance': same_spectra_covariance},
        'delays': [float(delays[0]), float(delays[-1]), len(delays)],
        'length_scales': [float(length_scales[0]), float(length_scales[-1]), len(length_scales)],
        'time_origin': float(time_origin),
    }
    return FitResult(
        model=model, lightcurves=lightcurves, data=data, errors=errors, grid=grid, posterior=posterior,
        summary={'rest': summarise(posterior['delay_rest'], posterior['probability']),
                 'observed': summarise(posterior['delay'], posterior['probability'])},
        best={'delay': float(best['delay']), 'length_scale': float(best['length_scale']),
              'b': float(best['b']), 'w': float(best['w']), 'nll': float(best['nll'])},
        start={'b': b_start, 'w': w_start},
        response={'nu': nu.tolist(), 'psi': psi.tolist(), 'reference_flux': response['reference_flux']},
        noise=noise_info, settings=settings)


def starting_amplitudes(lightcurves, errors, nu, psi):
    """
    Starting b and w from the variability of the data: b from the driving
    light curve's intrinsic scatter over its nu; w from what the continuum
    does not explain in the responding one (minus its continuum share,
    nu_1 / nu_0 times the driving light curve) over its psi. Intrinsic
    scatter: variance minus the mean noise variance, at least
    START_MIN_VARIANCE_FRACTION of the variance.
    """
    driving, responding = lightcurves
    ratio = nu[1] / nu[0]
    line_part = responding.flux - ratio * np.interp(responding.time, driving.time, driving.flux)

    def intrinsic_std(values, noise_variance):
        variance = np.var(values)
        return np.sqrt(max(variance - noise_variance, START_MIN_VARIANCE_FRACTION * variance))

    driving_std = intrinsic_std(driving.flux, np.mean(errors[0] ** 2))
    line_std = intrinsic_std(line_part, np.mean(errors[1] ** 2) + ratio ** 2 * np.mean(errors[0] ** 2))
    return float(driving_std / abs(nu[0])), float(line_std / abs(psi[1]))


@dataclass
class FitResult:
    """What magnolia.fit returns."""

    model: object = field(repr=False)
    lightcurves: list = field(repr=False)
    data: Data = field(repr=False)
    errors: list = field(repr=False)
    grid: pd.DataFrame = field(repr=False)
    posterior: pd.DataFrame = field(repr=False)
    summary: dict
    best: dict
    start: dict
    response: dict
    noise: dict
    settings: dict = field(repr=False)

    def __str__(self):
        s = self.summary['rest']
        return (f"{self.lightcurves[1].name} vs {self.lightcurves[0].name}: delay (rest frame) "
                f"mode {s['mode']:.2f} d, median {s['median']:.2f} "
                f"+{s['p84'] - s['median']:.2f} -{s['median'] - s['p16']:.2f} d")

    def predict(self, time=None, delay=None, length_scale=None, points=1000):
        """
        Model light curves at times `time` (default: points over the data,
        original time units), at the maximum-likelihood grid point unless
        delay / length_scale are given (b and w then re-optimised).
        """
        origin = self.settings['time_origin']
        if time is None:
            time = np.linspace(self.data.time.min(), self.data.time.max(), points) + origin
        time = np.asarray(time, dtype=float)
        if delay is None and length_scale is None:
            params = self.best
        else:
            from .likelihood import fit_amplitudes
            params = {'delay': self.best['delay'] if delay is None else delay,
                      'length_scale': self.best['length_scale'] if length_scale is None else length_scale}
            params.update(fit_amplitudes(self.data, params['length_scale'], params['delay'],
                                         self.start['b'], self.start['w'], tuple(self.settings['w_bounds'])))
        out = predict(self.data, params['b'], params['w'], params['length_scale'], params['delay'], time - origin)
        out['time'] = time
        return out

    def save(self, directory):
        """Write grid.csv, posterior.csv, lightcurves.csv, noise_covariance.csv and fit.json."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.grid.to_csv(directory / 'grid.csv', index=False)
        self.posterior.to_csv(directory / 'posterior.csv', index=False)
        pd.concat([lc.to_frame().assign(sigma=err, errors=lc.errors)
                   for lc, err in zip(self.lightcurves, self.errors)]).to_csv(directory / 'lightcurves.csv',
                                                                              index=False)
        np.savetxt(directory / 'noise_covariance.csv', self.data.covariance, delimiter=',')
        with open(directory / 'fit.json', 'w', encoding='utf-8') as f:
            json.dump({'summary': self.summary, 'best': self.best, 'start': self.start,
                       'response': self.response, 'noise': self.noise, 'settings': self.settings},
                      f, indent=2, ensure_ascii=False)
        return directory
