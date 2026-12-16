# SPDX-License-Identifier: GPL-3.0-or-later
#
# This module subclasses qsofitmore (https://github.com/rudolffu/qsofitmore),
# which is distributed under the GNU General Public License v3.0. Unlike the
# rest of MAGNOLIA (MIT), this file is therefore distributed under the GPL-3.0:
# see licenses/GPL-3.0.txt. It is only imported by magnolia.fitting.fit_spectrum,
# with the optional dependency installed (pip install "magnolia[fit]").
'''
qsofitmore with a single-template host galaxy fitted as part of the
continuum, as in Hu et al. 2016 (ApJ 832, 197): one BC03 SSP spectrum
(11 Gyr, Z = 0.05 by default) times a free, non-negative amplitude, fitted
together with the power law and Fe II.

qsofitmore's own host option (decomposition_host=True) does something else:
before the fit it solves one unconstrained least-squares problem with
galaxy templates and 20 quasar eigenspectra (with BC03=True, the first five
.gz files of qsofitmore/data/bc03 in directory order), and subtracts the
galaxy part. QSOFitHost leaves that off.

How: qsofitmore's optional polynomial continuum (poly=True, parameters
pp[11:14] of the continuum model) is replaced by the host:
    host(lambda) = pp[11] * template(lambda),  pp[11] >= 0,
with pp[12], pp[13] fixed at 0. The template is normalised to 1 at
HOST_NORM_WAVE (rest frame), so pp[11] - 'POLY_a' in conti_result - is the
host flux density at 5100 A, in the flux units of the fit. After a fit the
host model is q.f_poly_model (q.f_host_model, same array).

The template is broadened to the instrumental resolution: a Gaussian of
FWHM sqrt(FWHM_inst^2 - FWHM_BC03^2) in the rest frame, FWHM_inst given in
the observed frame (12.5 A for LAMP 2008, Bentz et al. 2009). The stellar
velocity dispersion is not added (small against 12.5 A at these masses).

Limits:
  - Fit(poly=True) is needed (that switches the slot on); the class raises
    otherwise.
  - qsofitmore fits the continuum only in its fixed continuum windows
    (within 4430-5550 A: 4435-4640 and 5100-5535 A rest), then the lines on
    data - continuum; not one simultaneous fit as in Hu et al.
  - MC=True (qsofitmore's _conti_mc_lmfit) does not get the host bounds -
    use MC=False.
  - Written against qsofitmore 1.2.2 (lmfit backend): it overrides the
    private methods F_poly_conti and _fit_continuum_lmfit.
'''

import os

import numpy as np
from scipy.ndimage import gaussian_filter1d

import qsofitmore
from qsofitmore import QSOFitNew

BC03_DIR = os.path.join(os.path.dirname(qsofitmore.__file__), 'data', 'bc03')
BC03_FWHM = 3.0          # A, BC03 high-resolution spectra (3200-9500 A)
HOST_NORM_WAVE = 5100.   # A rest frame, where the template is set to 1

# Continuum parameters of qsofitmore used by the host (pp[11]) and fixed (pp[12], pp[13])
HOST_PARAM = 11
FIXED_PARAMS = (12, 13)
PL_SLOPE_PARAM = 7       # power-law slope (pp[6] its normalisation)


def load_bc03_template(template='ssp_11Gyr_z05', instrumental_fwhm=12.5, z=0.):
    '''
    (wave, flux) of a BC03 template of qsofitmore/data/bc03, rest frame,
    broadened to an observed-frame instrumental FWHM (A) at redshift z and
    normalised to 1 at HOST_NORM_WAVE.
    '''

    data = np.genfromtxt(os.path.join(BC03_DIR, f'{template}.spec.gz'))
    wave, flux = data[:, 0], data[:, 1]

    # the high-resolution part, on its uniform 1 A grid
    keep = (wave > 3200.) & (wave < 9500.)
    wave, flux = wave[keep], flux[keep]
    step = np.median(np.diff(wave))

    fwhm_rest = instrumental_fwhm / (1. + z)
    if fwhm_rest > BC03_FWHM:
        sigma_pix = np.sqrt(fwhm_rest ** 2 - BC03_FWHM ** 2) / (2. * np.sqrt(2. * np.log(2.))) / step
        flux = gaussian_filter1d(flux, sigma_pix)

    return wave, flux / np.interp(HOST_NORM_WAVE, wave, flux)


class QSOFitHost(QSOFitNew):
    '''
    QSOFitNew with the host galaxy as one template in the continuum fit.

    host_template : (wave, flux) from load_bc03_template, rest frame,
                    normalised to 1 at HOST_NORM_WAVE
    host_seed     : starting fraction of the 5100 A flux given to the host
    pl_slope      : None (free) or a value to fix the power-law slope at
                    (pp[7]; Hu et al.'s refined fit of each night takes it
                    from the mean spectrum)
    fixed_conti   : {index: value} of other continuum parameters to hold, e.g.
                    the optical Fe II of the mean spectrum, pp[3:6] (norm,
                    FWHM, shift)
    Everything else as QSOFitNew; call Fit(..., poly=True, decomposition_host=False).
    '''

    def __init__(self, *args, host_template, host_seed=0.3, pl_slope=None, fixed_conti=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.host_wave, self.host_flux = host_template
        self.host_seed = host_seed
        self.pl_slope = pl_slope
        self.fixed_conti = dict(fixed_conti or {})

    def Fit(self, *args, **kwargs):
        if not kwargs.get('poly', False):
            raise ValueError('QSOFitHost needs Fit(poly=True): the polynomial slot carries the host')
        if kwargs.get('decomposition_host', True):
            raise ValueError("QSOFitHost needs Fit(decomposition_host=False), not qsofitmore's own host")
        return super().Fit(*args, **kwargs)

    def F_poly_conti(self, xval, pp):
        '''Host galaxy: pp[0] x template (pp[1], pp[2] unused, fixed at 0).'''

        return pp[0] * np.interp(xval, self.host_wave, self.host_flux, left=0., right=0.)

    def _fit_continuum_lmfit(self, wave, flux, err, pp0, param_bounds):
        '''qsofitmore's lmfit continuum fit, with the host amplitude >= 0 and pp[12:14] fixed.'''

        from lmfit import minimize, Parameters

        pp0 = np.array(pp0, dtype=float)
        if pp0[HOST_PARAM] <= 0:
            near = np.abs(wave - HOST_NORM_WAVE) < 50.
            pp0[HOST_PARAM] = self.host_seed * np.median(flux[near] if near.sum() > 3 else flux)
        pp0[list(FIXED_PARAMS)] = 0.

        params = Parameters()
        n_params = len(pp0)
        for i in range(n_params):
            name = f'p{i}'
            params.add(name, value=float(pp0[i]))
            if param_bounds is not None and i < len(param_bounds):
                bound = param_bounds[i]
                if isinstance(bound, dict) and bound.get('limits') is not None:
                    low, high = bound['limits']
                    if low is not None:
                        params[name].set(min=float(low))
                    if high is not None:
                        params[name].set(max=float(high))
        params[f'p{HOST_PARAM}'].set(min=0.)
        for i in FIXED_PARAMS:
            params[f'p{i}'].set(value=0., vary=False)
        if self.pl_slope is not None:
            params[f'p{PL_SLOPE_PARAM}'].set(value=float(self.pl_slope), min=-np.inf, max=np.inf, vary=False)
        for i, value in self.fixed_conti.items():
            params[f'p{int(i)}'].set(value=float(value), min=-np.inf, max=np.inf, vary=False)

        def residual_func(pars, x, y, w):
            pp = np.array([pars[f'p{j}'].value for j in range(n_params)], dtype=float)
            return (y - self._f_conti_all(x, pp)) / w

        result = minimize(residual_func, params, args=(wave, flux, err), method='leastsq')

        class FitResult:
            pass

        fitres = FitResult()
        fitres.params = [result.params[f'p{i}'].value for i in range(n_params)]
        fitres.result = result
        fitres.success = bool(getattr(result, 'success', True))
        fitres.parinfo = param_bounds
        return fitres

    @property
    def f_host_model(self):
        '''Host galaxy model of the last fit, on self.wave.'''

        return self.f_poly_model
