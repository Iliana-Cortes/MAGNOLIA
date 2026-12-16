"""
How much continuum (nu) and line emission (psi) each light curve sees.

A light curve k is modelled as

    F_k(t) = alpha_k + b * nu_k * x(t) + w * psi_k * x(t - tau)

with x the latent continuum variability (a unit-amplitude GP), alpha_k a
constant offset, b and w the variable amplitudes of the continuum and of the
lines, tau the delay. nu_k and psi_k follow from the spectral model:

  band   the photon-weighted mean over the normalised transmission of the
         power law (nu) and of each unit-peak Gaussian (psi_j);
  line   the measurement that produced the light curve (LineWindows) applied
         to the power law and to each Gaussian: local continuum subtracted,
         integrated over the line limits;
  line without windows   the line's own Gaussians only (nu = 0).

psi is the sum of the per-Gaussian psi_j weighted by each component's
amplitude relative to the reference flux (SpectralModel.line_flux), so w is
the variable part of that flux.
"""

import warnings

import numpy as np

from ._compat import trapezoid
from .spectrum import gaussian_basis, line_name


def line_flux_measurement(wavelength_obs, flux, continuum_windows, line_limits):
    """
    Emission-line flux measured from a spectrum: a straight line through the
    mean flux of the two continuum windows is subtracted, and the rest is
    integrated between the line limits (e.g. Bentz et al. 2009).

    Linear in flux, so it applies to each model component on its own.

    Parameters
    ----------
    wavelength_obs : array (n,), increasing, observed frame [A]
    flux : array (n,) or (n, n_components)
    continuum_windows : two (min, max) pairs [A]
    line_limits : (min, max) [A]

    Returns
    -------
    float or array (n_components,), in flux-density units times A.
    """
    wavelength_obs = np.asarray(wavelength_obs, dtype=float)
    flux = np.asarray(flux, dtype=float)

    if len(continuum_windows) != 2:
        raise ValueError('continuum_windows must be two (min, max) pairs, one on each side of the line')

    centers, levels = [], []
    for window_min, window_max in continuum_windows:
        inside = (wavelength_obs >= window_min) & (wavelength_obs <= window_max)
        if not inside.any():
            raise ValueError(f'continuum window {window_min}-{window_max} A is outside the spectrum')
        centers.append(wavelength_obs[inside].mean())
        levels.append(flux[inside].mean(axis=0))

    slope = (levels[1] - levels[0]) / (centers[1] - centers[0])
    offset = wavelength_obs - centers[0]
    continuum = levels[0] + (np.multiply.outer(offset, slope) if flux.ndim > 1 else offset * slope)

    in_line = (wavelength_obs >= line_limits[0]) & (wavelength_obs <= line_limits[1])
    if in_line.sum() < 2:
        raise ValueError(f'line limits {line_limits[0]}-{line_limits[1]} A are outside the spectrum')

    return trapezoid((flux - continuum)[in_line], wavelength_obs[in_line], axis=0)


def band_response(model, filt, components):
    """(nu, psi_j) of a band seen through Filter filt; components: the Gaussians' rows."""
    wavelength_obs = model.grid()
    if not filt.coverage(wavelength_obs):
        warnings.warn(f'filter {filt.name!r} extends beyond the spectral model '
                      f'({wavelength_obs[0]:.0f}-{wavelength_obs[-1]:.0f} A observed): '
                      'its response only counts the part inside', stacklevel=3)
    rest = wavelength_obs / (1 + model.redshift)
    transmission = filt.on(wavelength_obs)
    weight = transmission / trapezoid(transmission * wavelength_obs, wavelength_obs)
    nu = trapezoid(weight * rest ** model.gamma * wavelength_obs, wavelength_obs)
    basis = gaussian_basis(rest, components['center'], components['sigma'])
    psi = trapezoid(weight[:, None] * basis * wavelength_obs[:, None], wavelength_obs, axis=0)
    return nu, psi


def line_response(model, windows, components):
    """(nu, psi_j) of a line light curve measured with LineWindows windows."""
    wavelength_obs = model.grid()
    rest = wavelength_obs / (1 + model.redshift)
    measure = dict(continuum_windows=windows.continuum, line_limits=windows.line)
    nu = line_flux_measurement(wavelength_obs, rest ** model.gamma, **measure)
    psi = line_flux_measurement(wavelength_obs, gaussian_basis(rest, components['center'], components['sigma']),
                                **measure)
    return nu, np.atleast_1d(psi)


def line_only_response(model, line, components):
    """(0, psi_j) of a line light curve without windows: its own Gaussians, fully integrated."""
    own = (components['line'] == line_name(line)).to_numpy()
    if not own.any():
        raise ValueError(f'no variable components of line {line!r} in the spectral model')
    return 0.0, np.where(own, (1 + model.redshift) * np.sqrt(2 * np.pi) * components['sigma'].to_numpy(), 0.0)


def responses(model, lightcurves, reference_line=None, max_sigma_kms=9000.0):
    """
    nu and psi of each light curve (see the module docstring).

    Parameters
    ----------
    model : SpectralModel
    lightcurves : list of LightCurve
    reference_line : str, optional
        The line whose variable flux w refers to (default: all variable
        components). It only sets the scale of w, not the likelihood.
    max_sigma_kms : float or None
        Leave out components broader than this velocity dispersion.

    Returns
    -------
    dict with nu, psi (one entry per light curve), reference_flux, and
    components (the variable components used).
    """
    components = model.variable_components(max_sigma_kms)
    if components.empty:
        raise ValueError('the spectral model has no variable components')
    reference_flux = model.line_flux(reference_line, max_sigma_kms)
    if reference_flux <= 0:
        raise ValueError(f'reference line {reference_line!r} has no variable flux in the spectral model')
    ratios = components['amplitude'].to_numpy(float) / reference_flux

    nu, psi = [], []
    for lc in lightcurves:
        if lc.filter is not None:
            nu_k, psi_j = band_response(model, lc.filter, components)
        elif lc.windows is not None:
            nu_k, psi_j = line_response(model, lc.windows, components)
        else:
            nu_k, psi_j = line_only_response(model, lc.line, components)
        nu.append(nu_k)
        psi.append(np.sum(ratios * psi_j))

    return {'nu': _clean(nu), 'psi': _clean(psi), 'reference_flux': reference_flux, 'components': components}


def _clean(values, rtol=1e-15):
    """Floating-point noise (|v| <= rtol x the largest |v|) set to exactly 0."""
    values = np.asarray(values, dtype=float)
    scale = np.max(np.abs(values)) if values.size else 0.0
    return np.where(np.abs(values) <= rtol * scale, 0.0, values) if scale > 0 else values
