"""
The MAGNOLIA likelihood.

Every light curve k is a mix of one latent continuum curve x(t) and its
delayed copy (magnolia.response):

    F_k(t) = alpha_k + b nu_k x(t) + w psi_k x(t - tau) + noise

x is a zero-mean Gaussian process with an Ornstein-Uhlenbeck (damped random
walk) kernel of unit amplitude, k(dt) = exp(-|dt| / l). Stacking all
observations y (each light curve at its own times), with C the matrix that
picks b nu_k x(t_i) and w psi_k x(t_i - tau) for observation i,

    y ~ N(G alpha, C K C^T + Sigma)

with G the light-curve membership of each observation and Sigma the noise
covariance (magnolia.noise). The offsets alpha are profiled out by
generalised least squares; b and w are optimised at each (tau, l) of the grid
(magnolia.grid).
"""

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import Bounds, minimize

JITTER = 1e-6       # added to the diagonal of the covariance, for numerical stability


def ou_kernel(t1, t2, length_scale, amplitude=1.0):
    """Ornstein-Uhlenbeck kernel amplitude**2 exp(-|t1 - t2| / length_scale), shape (len(t1), len(t2))."""
    t1, t2 = np.asarray(t1, dtype=float).ravel(), np.asarray(t2, dtype=float).ravel()
    return amplitude ** 2 * np.exp(-np.abs(t1[:, None] - t2[None, :]) / length_scale)


class Data:
    """
    The stacked light curves of a fit, as the likelihood needs them.

    Parameters
    ----------
    time : array (n,)       observation times, all light curves stacked
    flux : array (n,)
    covariance : array (n, n)   noise covariance
    index : array (n,) of int   light curve of each observation
    nu, psi : arrays (n_lightcurves,)
    """

    def __init__(self, time, flux, covariance, index, nu, psi):
        self.time = np.asarray(time, dtype=float)
        self.flux = np.asarray(flux, dtype=float)
        self.covariance = np.asarray(covariance, dtype=float)
        self.index = np.asarray(index, dtype=int)
        self.nu = np.asarray(nu, dtype=float)
        self.psi = np.asarray(psi, dtype=float)
        n = len(self.time)
        if self.flux.shape != (n,) or self.index.shape != (n,) or self.covariance.shape != (n, n):
            raise ValueError('time, flux, index and covariance do not match')
        self.n_lightcurves = len(self.nu)
        self.membership = (self.index[:, None] == np.arange(self.n_lightcurves)[None, :]).astype(float)

    def model_covariance(self, b, w, length_scale, delay, amplitude=1.0):
        """C K C^T + Sigma (+ JITTER on the diagonal)."""
        weights = np.concatenate([b * self.nu[self.index], w * self.psi[self.index]])
        latent_time = np.concatenate([self.time, self.time - delay])
        K = ou_kernel(latent_time, latent_time, length_scale, amplitude) * np.outer(weights, weights)
        n = len(self.time)
        # C = [diag(b nu), diag(w psi)]: C K C^T sums the four (n x n) blocks
        signal = K[:n, :n] + K[:n, n:] + K[n:, :n] + K[n:, n:]
        return signal + self.covariance + JITTER * np.eye(n)


def negative_log_likelihood(data, b, w, length_scale, delay, amplitude=1.0, return_offsets=False):
    """
    -ln L of the data at (b, w, length_scale, delay), with the offsets alpha
    of the light curves at their generalised-least-squares values.
    """
    covariance = data.model_covariance(b, w, length_scale, delay, amplitude)
    factor = cho_factor(covariance, lower=True, check_finite=False)

    G = data.membership
    alpha = np.linalg.solve(G.T @ cho_solve(factor, G, check_finite=False),
                            G.T @ cho_solve(factor, data.flux, check_finite=False))
    residual = data.flux - G @ alpha
    log_det = 2 * np.sum(np.log(np.diag(factor[0])))
    nll = 0.5 * (residual @ cho_solve(factor, residual, check_finite=False) + log_det
                 + len(residual) * np.log(2 * np.pi))
    return (nll, alpha) if return_offsets else nll


def fit_amplitudes(data, length_scale, delay, b_start, w_start, w_bounds=(0.01, 100.0), amplitude=1.0):
    """
    Optimise b and w at a fixed (length_scale, delay): Nelder-Mead from
    (b_start, w_start), with b >= 0 and w within w_bounds x w_start.

    Returns dict b, w, nll.
    """
    if b_start == 0 or w_start == 0:
        raise ValueError(f'b_start and w_start must be non-zero (got {b_start}, {w_start}): '
                         'the search bounds are relative to them')
    low, high = w_bounds
    bounds = Bounds(lb=[0.0, min(low * w_start, high * w_start)], ub=[np.inf, max(low * w_start, high * w_start)])

    def objective(x):
        return negative_log_likelihood(data, x[0], x[1], length_scale, delay, amplitude)

    result = minimize(objective, np.array([b_start, w_start]), method='Nelder-Mead', tol=1e-8, bounds=bounds)
    return {'b': float(result.x[0]), 'w': float(result.x[1]), 'nll': float(result.fun)}


def predict(data, b, w, length_scale, delay, time, amplitude=1.0):
    """
    The model light curves at times `time`, conditioned on the data.

    Returns dict with, for each light curve k (arrays (n_lightcurves, len(time))):
        mean, std    alpha_k + b nu_k x(t) + w psi_k x(t - tau) and its 1-sigma
        continuum    alpha share + b nu_k x(t)
        delayed      w psi_k x(t - tau)
    and offsets (alpha).
    """
    time = np.asarray(time, dtype=float).ravel()
    nll, alpha = negative_log_likelihood(data, b, w, length_scale, delay, amplitude, return_offsets=True)
    covariance = data.model_covariance(b, w, length_scale, delay, amplitude)
    factor = cho_factor(covariance, lower=True, check_finite=False)
    residual = cho_solve(factor, data.flux - data.membership @ alpha, check_finite=False)

    weights = np.concatenate([b * data.nu[data.index], w * data.psi[data.index]])
    latent_time = np.concatenate([data.time, data.time - delay])
    n = len(data.time)

    def latent(at):
        # covariance between x(at) and the observations, and the posterior mean of x(at)
        cross = ou_kernel(at, latent_time, length_scale, amplitude) * weights[None, :]
        cross = cross[:, :n] + cross[:, n:]
        return cross, cross @ residual

    cross_now, x_now = latent(time)
    cross_then, x_then = latent(time - delay)

    out = {key: np.zeros((data.n_lightcurves, len(time))) for key in ('mean', 'std', 'continuum', 'delayed')}
    for k in range(data.n_lightcurves):
        c, d = b * data.nu[k], w * data.psi[k]
        cross = c * cross_now + d * cross_then
        prior = amplitude ** 2 * (c ** 2 + d ** 2 + 2 * c * d * np.exp(-abs(delay) / length_scale))
        variance = prior - np.sum(cross * cho_solve(factor, cross.T, check_finite=False).T, axis=1)
        out['continuum'][k] = alpha[k] + c * x_now
        out['delayed'][k] = d * x_then
        out['mean'][k] = alpha[k] + c * x_now + d * x_then
        out['std'][k] = np.sqrt(np.clip(variance, 0, None))
    out['offsets'] = alpha
    return out
