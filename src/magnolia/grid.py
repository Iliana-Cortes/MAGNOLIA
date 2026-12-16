"""
Grid evaluation of the likelihood over the delay and the length scale, and
the posterior of the delay.

At each (tau, l) b and w are optimised (likelihood.fit_amplitudes). With flat
priors on the grid, the posterior of the delay is the likelihood summed over
the length scales:

    P(tau) = sum_l L(tau, l) / sum_{tau, l} L(tau, l)
"""

import itertools

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.special import logsumexp

from .likelihood import fit_amplitudes


def delay_grid(maximum, minimum=0.0, points=100):
    """Linear delay grid [d, observed frame]."""
    return np.linspace(float(minimum), float(maximum), int(points))


def length_scale_grid(minimum=1.0, maximum=100.0, points=100):
    """Logarithmic length-scale grid [d]."""
    return np.logspace(np.log10(minimum), np.log10(maximum), int(points))


def evaluate_grid(data, delays, length_scales, b_start, w_start, w_bounds=(0.01, 100.0), n_jobs=1, verbose=0):
    """
    -ln L at every (delay, length_scale), with b and w optimised.

    Returns a DataFrame with columns delay, length_scale, b, w, nll (one row
    per grid point, delays outer, length scales inner).
    """
    points = list(itertools.product(np.asarray(delays, dtype=float), np.asarray(length_scales, dtype=float)))

    def evaluate(delay, length_scale):
        fit = fit_amplitudes(data, length_scale, delay, b_start, w_start, w_bounds)
        return {'delay': delay, 'length_scale': length_scale, **fit}

    rows = Parallel(n_jobs=n_jobs, verbose=verbose)(delayed(evaluate)(d, l) for d, l in points)
    return pd.DataFrame(rows, columns=['delay', 'length_scale', 'b', 'w', 'nll'])


def delay_posterior(grid):
    """P(delay) from a grid of evaluate_grid: DataFrame delay, log_probability, probability."""
    log_evidence = logsumexp(-grid['nll'])
    posterior = (grid.groupby('delay', sort=True)['nll']
                 .apply(lambda nll: logsumexp(-nll) - log_evidence)
                 .rename('log_probability').reset_index())
    posterior['probability'] = np.exp(posterior['log_probability'])
    return posterior


def summarise(delay, probability):
    """
    Mode, median and 16th/84th percentiles of a delay posterior on a grid
    (percentiles linearly interpolated in the cumulative distribution).
    """
    delay, probability = np.asarray(delay, dtype=float), np.asarray(probability, dtype=float)
    cumulative = np.cumsum(probability) / np.sum(probability)
    p16, median, p84 = np.interp([0.16, 0.5, 0.84], cumulative, delay)
    return {'mode': float(delay[np.argmax(probability)]), 'median': float(median),
            'p16': float(p16), 'p84': float(p84)}
