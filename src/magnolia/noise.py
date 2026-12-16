"""
Noise covariance of the light curves of a fit.

Two error models, set per light curve (LightCurve.errors):

  published  the given 1-sigma errors, independent between epochs;
  nightly    estimated from the data: over a day or so the AGN barely varies,
             so the fractional differences of pairs of epochs at most max_gap
             days apart measure the epoch-to-epoch noise (photon noise,
             calibration, seeing). With frac_diff the pair differences after
             a clip at `clip` robust (MAD) sigmas,
                 S = Cov(frac_diff) / 2,
             and the covariance of light curve k is S_kk F_k(t)**2.

Light curves with nightly errors in the same group (e.g. a line and a
synthetic band measured on the same spectra) are estimated together on their
common epochs; with same_spectra_covariance their errors are correlated
within an epoch, Cov[F_k(t), F_k'(t)] = S_kk' F_k(t) F_k'(t).
"""

import numpy as np


def pair_fractional_differences(time, fluxes, max_gap=1.5, clip=5.0):
    """
    Fractional differences (F(t_j) - F(t_i)) / mean(F(t_i), F(t_j)) of
    consecutive epochs at most max_gap apart. Pairs with any light curve
    beyond clip robust (MAD) sigmas of the median are dropped.

    Parameters
    ----------
    time : array (n_epochs,)
    fluxes : array (n_epochs, n_lightcurves)

    Returns
    -------
    frac_diff : array (n_pairs, n_lightcurves)
    pairs : (i, j), the positions of the two epochs of each kept pair
    """
    time = np.asarray(time, dtype=float).ravel()
    fluxes = np.asarray(fluxes, dtype=float).reshape(len(time), -1)

    order = np.argsort(time)
    is_pair = np.diff(time[order]) <= max_gap
    if is_pair.sum() < 5:
        raise ValueError(f'only {is_pair.sum()} pairs of epochs within {max_gap} d - '
                         'too few for nightly errors (increase max_gap, or use published errors)')

    i, j = order[:-1][is_pair], order[1:][is_pair]
    frac_diff = (fluxes[j] - fluxes[i]) / (0.5 * (fluxes[i] + fluxes[j]))

    median = np.median(frac_diff, axis=0)
    robust_sigma = 1.4826 * np.median(np.abs(frac_diff - median), axis=0)
    keep = np.all(np.abs(frac_diff - median) <= clip * robust_sigma, axis=1)
    return frac_diff[keep], (i[keep], j[keep])


def nightly_covariance(time, fluxes, max_gap=1.5, clip=5.0):
    """
    Fractional epoch-to-epoch covariance S between light curves
    (sqrt(S_kk): light curve k's error as a fraction of its flux) and the
    number of pairs it comes from. See pair_fractional_differences.
    """
    frac_diff, _ = pair_fractional_differences(time, fluxes, max_gap=max_gap, clip=clip)
    return np.atleast_2d(np.cov(frac_diff, rowvar=False)) / 2, len(frac_diff)


def noise_covariance(lightcurves, max_gap=1.5, clip=5.0, same_night_tolerance=0.02,
                     same_spectra_covariance=True):
    """
    Covariance of the stacked light curves (in the order given).

    Parameters
    ----------
    lightcurves : list of LightCurve
    max_gap, clip : pairs of epochs for the nightly errors (days; robust sigmas)
    same_night_tolerance : float
        Epochs of two light curves closer than this [d] are the same epoch
        (e.g. the same spectrum).
    same_spectra_covariance : bool
        Correlate the nightly errors of a group within an epoch.

    Returns
    -------
    covariance : array (n, n)
    errors : list of arrays, the 1-sigma error of each light curve (sqrt of
             the diagonal)
    info : dict, what was measured (fractional errors, correlations, pairs)
    """
    sizes = [len(lc.time) for lc in lightcurves]
    offsets = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(int)
    covariance = np.diag(np.concatenate([lc.error ** 2 if lc.errors == 'published' else np.zeros(len(lc.time))
                                         for lc in lightcurves]))
    info = {}

    groups = {}
    for k, lc in enumerate(lightcurves):
        if lc.errors == 'nightly':
            groups.setdefault(lc.group, []).append(k)

    for group, members in groups.items():
        # the epochs of the first light curve, each other matched to its
        # epoch within same_night_tolerance; only the common epochs are used
        t_ref = lightcurves[members[0]].time
        common = np.ones(len(t_ref), dtype=bool)
        nearest = {}
        for k in members:
            t_k = lightcurves[k].time
            index = np.abs(t_ref[:, None] - t_k[None, :]).argmin(axis=1)
            common &= np.abs(t_k[index] - t_ref) < same_night_tolerance
            nearest[k] = index
        nearest = {k: index[common] for k, index in nearest.items()}

        S, n_pairs = nightly_covariance(
            t_ref[common], np.column_stack([lightcurves[k].flux[nearest[k]] for k in members]),
            max_gap=max_gap, clip=clip)
        info[f'group {group}'] = {'epochs': int(common.sum()), 'pairs': n_pairs}

        for a, k in enumerate(members):
            flux_k = lightcurves[k].flux
            block = offsets[k] + np.arange(sizes[k])
            covariance[block, block] = S[a, a] * flux_k ** 2
            info[f'nightly_error {lightcurves[k].name}'] = float(np.sqrt(S[a, a]))
            for b, k2 in enumerate(members[a + 1:], start=a + 1):
                correlation = S[a, b] / np.sqrt(S[a, a] * S[b, b])
                info[f'nightly_correlation {lightcurves[k].name}-{lightcurves[k2].name}'] = float(correlation)
                if same_spectra_covariance:
                    rows, columns = offsets[k] + nearest[k], offsets[k2] + nearest[k2]
                    covariance[rows, columns] = covariance[columns, rows] = \
                        S[a, b] * flux_k[nearest[k]] * lightcurves[k2].flux[nearest[k2]]

    try:
        np.linalg.cholesky(covariance)
    except np.linalg.LinAlgError as error:
        raise ValueError('the noise covariance is not positive definite') from error

    errors = np.split(np.sqrt(np.diag(covariance)), np.cumsum(sizes)[:-1])
    return covariance, errors, info
