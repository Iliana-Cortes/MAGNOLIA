import numpy as np
import pytest
from scipy.stats import multivariate_normal

from magnolia.likelihood import Data, negative_log_likelihood, ou_kernel, predict


def toy_data(seed=2):
    rng = np.random.default_rng(seed)
    t1, t2 = np.sort(rng.uniform(0, 50, 30)), np.sort(rng.uniform(0, 50, 25))
    time = np.concatenate([t1, t2])
    index = np.concatenate([np.zeros(30, int), np.ones(25, int)])
    flux = np.concatenate([10 + rng.normal(size=30), 3 + rng.normal(size=25)])
    covariance = np.diag(rng.uniform(0.01, 0.05, 55))
    return Data(time, flux, covariance, index, nu=[1.0, 0.05], psi=[0.0, 0.9])


def test_nll_matches_a_direct_gaussian():
    data = toy_data()
    b, w, l, tau = 0.8, 1.3, 12.0, 4.0
    nll, alpha = negative_log_likelihood(data, b, w, l, tau, return_offsets=True)

    weights = np.concatenate([b * data.nu[data.index], w * data.psi[data.index]])
    C = np.hstack([np.diag(weights[:55]), np.diag(weights[55:])])
    latent = np.concatenate([data.time, data.time - tau])
    cov = C @ ou_kernel(latent, latent, l) @ C.T + data.covariance + 1e-6 * np.eye(55)
    G = data.membership
    alpha_direct = np.linalg.solve(G.T @ np.linalg.solve(cov, G), G.T @ np.linalg.solve(cov, data.flux))
    expected = -multivariate_normal(G @ alpha_direct, cov).logpdf(data.flux)

    assert np.allclose(alpha, alpha_direct)
    assert nll == pytest.approx(expected, rel=1e-10)


def test_prediction_follows_precise_data():
    data = toy_data()
    data.covariance = np.eye(55) * 1e-6
    out = predict(data, 0.8, 1.3, 12.0, 4.0, data.time[:30])
    assert np.allclose(out['mean'][0], data.flux[:30], atol=1e-2)
    assert np.all(out['std'][0] < 0.05)
