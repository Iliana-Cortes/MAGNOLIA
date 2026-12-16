'''
Interpolated cross-correlation function (ICCF) between two light curves, the
classical reverberation-mapping lag estimate (Gaskell & Peterson 1987; White
& Peterson 1994), with flux randomisation / random subset selection (FR/RSS)
uncertainties (Peterson et al. 1998, 2004).

Each light curve stays at its own times. At each lag, light curve 1 shifted
by +lag is correlated with light curve 2 interpolated to those times, and
light curve 2 shifted by -lag with light curve 1 interpolated; the two
Pearson coefficients are averaged. Only the points whose shifted time falls
inside the other light curve are used (no extrapolation).

Sign convention: a positive lag means light curve 2 lags light curve 1 - so
pass the continuum (driving) light curve first and the line second. Lags in
the units of the times, in the observed frame; divide by (1 + z) for the
rest frame.

Usage:
    from magnolia import iccf
    lags = np.arange(-10, 30.05, 0.1)
    result = iccf.iccf_fr_rss(t_cont, f_cont, e_cont, t_line, f_line, e_line, lags,
                              n_realisations=1000, seed=5)
    result['centroid'], result['centroid_low'], result['centroid_high']
'''

import numpy as np


def iccf(time_1, flux_1, time_2, flux_2, lags, min_points=3):
    '''
    Interpolated cross-correlation coefficient r(lag), light curve 2 lagging
    light curve 1 by lag.

    Parameters:
    -----------
    time_1, flux_1, time_2, flux_2 : array_like
        The two light curves, each sorted or not (sorted here).
    lags : array_like
        Lags to evaluate, same units as the times.
    min_points : int
        Fewest overlapping points for a coefficient; with fewer, that half
        of the average is left out (NaN where both are).

    Returns:
    --------
    r : ndarray, same length as lags
    '''

    time_1, flux_1 = _sorted(time_1, flux_1)
    time_2, flux_2 = _sorted(time_2, flux_2)

    r = np.full(len(lags), np.nan)

    for k, lag in enumerate(lags):
        r_12 = _overlap_correlation(time_1 + lag, flux_1, time_2, flux_2, min_points)
        r_21 = _overlap_correlation(time_2 - lag, flux_2, time_1, flux_1, min_points)
        if np.isfinite(r_12) or np.isfinite(r_21):
            r[k] = np.nanmean([r_12, r_21])

    return r


def peak_centroid(lags, r, centroid_fraction=0.8):
    '''
    (peak lag, r_max, centroid lag) of an ICCF. The centroid is the
    r-weighted mean lag over the contiguous lags around the peak with
    r >= centroid_fraction * r_max. NaNs when r is all NaN or r_max <= 0.
    '''

    lags = np.asarray(lags, dtype=float)
    r = np.asarray(r, dtype=float)

    if np.all(np.isnan(r)):
        return np.nan, np.nan, np.nan

    peak = int(np.nanargmax(r))
    r_max = r[peak]

    if r_max <= 0:
        return lags[peak], r_max, np.nan

    above = np.nan_to_num(r, nan=-np.inf) >= centroid_fraction * r_max
    start, stop = peak, peak

    while start > 0 and above[start - 1]:
        start -= 1

    while stop < len(r) - 1 and above[stop + 1]:
        stop += 1

    region = slice(start, stop + 1)
    centroid = np.sum(lags[region] * r[region]) / np.sum(r[region])

    return lags[peak], r_max, centroid


def fr_rss_realisation(time, flux, flux_err, rng):
    '''
    One FR/RSS realisation of a light curve: as many points drawn with
    replacement as it has, each drawn point kept once with its error divided
    by sqrt(times drawn) (Peterson et al. 2004), and every flux perturbed by
    a Gaussian of that error.
    '''

    time, flux, flux_err = (np.asarray(a, dtype=float) for a in (time, flux, flux_err))
    draws = rng.integers(0, len(time), len(time))
    unique, counts = np.unique(draws, return_counts=True)

    return time[unique], flux[unique] + rng.normal(0, flux_err[unique] / np.sqrt(counts))


def iccf_fr_rss(time_1, flux_1, err_1, time_2, flux_2, err_2, lags, n_realisations=1000,
                centroid_fraction=0.8, min_r_max=None, seed=None, percentiles=(15.87, 50, 84.13)):
    '''
    ICCF of two light curves (light curve 2 lagging 1) with FR/RSS
    uncertainties.

    Parameters:
    -----------
    time_*, flux_*, err_* : array_like
        The two light curves with their 1-sigma errors.
    lags : array_like
        Lag grid, units of the times (observed frame).
    n_realisations : int
        FR/RSS realisations; 0 for the ICCF alone.
    centroid_fraction : float
        Centroid over r >= centroid_fraction * r_max (0.8 is customary).
    min_r_max : float or None
        Realisations whose r_max is below this are left out of the
        distributions (e.g. 0.2); None keeps them all.
    seed : int or None
        Random seed of the realisations.
    percentiles : tuple
        Lower, middle and upper percentiles of the distributions
        (15.87 / 50 / 84.13: the median and +-1 sigma).

    Returns:
    --------
    dict with
        lags, r                      the ICCF of the data
        peak, r_max, centroid        from the data (peak_centroid)
        realisations                 ndarray (n_kept, 3): peak, r_max, centroid of
                                     each kept realisation
        n_realisations, n_kept
        peak_median, peak_low, peak_high,
        centroid_median, centroid_low, centroid_high
                                     the percentiles of the realisations
                                     (NaN without realisations)
    '''

    lags = np.asarray(lags, dtype=float)
    r = iccf(time_1, flux_1, time_2, flux_2, lags)
    peak, r_max, centroid = peak_centroid(lags, r, centroid_fraction)

    rng = np.random.default_rng(seed)
    realisations = []

    for _ in range(n_realisations):
        t_1, f_1 = fr_rss_realisation(time_1, flux_1, err_1, rng)
        t_2, f_2 = fr_rss_realisation(time_2, flux_2, err_2, rng)
        realisations.append(peak_centroid(lags, iccf(t_1, f_1, t_2, f_2, lags), centroid_fraction))

    realisations = np.array(realisations, dtype=float).reshape(-1, 3)

    if min_r_max is not None:
        realisations = realisations[realisations[:, 1] >= min_r_max]

    result = {
        'lags': lags, 'r': r, 'peak': peak, 'r_max': r_max, 'centroid': centroid,
        'realisations': realisations, 'n_realisations': n_realisations, 'n_kept': len(realisations),
    }

    for name, column in [('peak', 0), ('centroid', 2)]:
        values = realisations[:, column]
        values = values[np.isfinite(values)]
        low, median, high = np.percentile(values, percentiles) if len(values) else (np.nan,) * 3
        result.update({f'{name}_low': low, f'{name}_median': median, f'{name}_high': high})

    return result


def _sorted(time, flux):
    time, flux = np.asarray(time, dtype=float), np.asarray(flux, dtype=float)
    order = np.argsort(time)
    return time[order], flux[order]


def _overlap_correlation(shifted_time, flux, other_time, other_flux, min_points):
    '''Pearson r of flux with the other light curve interpolated to shifted_time, inside its range.'''

    inside = (shifted_time >= other_time[0]) & (shifted_time <= other_time[-1])

    if inside.sum() < min_points:
        return np.nan

    interpolated = np.interp(shifted_time[inside], other_time, other_flux)

    if np.std(flux[inside]) == 0 or np.std(interpolated) == 0:
        return np.nan

    return np.corrcoef(flux[inside], interpolated)[0, 1]
