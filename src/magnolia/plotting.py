"""
Quick-look figures (matplotlib, an optional dependency: pip install "magnolia[plot]").

    plot_spectral_model(model, filters, windows)   the model, the bands and the line windows
    plot_lightcurves(lightcurves)                  the light curves, one panel each
    plot_posterior(result)                         P(delay), with its mode and 16-84% interval
    plot_fit(result)                               the light curves with the model at the best grid point
"""

import numpy as np

from .spectrum import gaussian_basis


def _plt():
    import matplotlib.pyplot as plt
    return plt


def plot_spectral_model(model, filters=(), windows=None, ax=None):
    """
    The spectral model (observed frame): power law, variable and constant
    lines, with the transmission curves (scaled to the plot) and the line
    windows shaded. filters: Filters or {name: Filter}; windows: {line: LineWindows}.
    """
    plt = _plt()
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 4), layout='constrained')
    wave = model.grid()
    rest = wave / (1 + model.redshift)
    power_law = model.b * rest ** model.gamma
    table = model.components
    variable = table['variable'].to_numpy()
    lines = gaussian_basis(rest, table['center'], table['sigma']) * table['amplitude'].to_numpy()[None, :]
    ax.plot(wave, power_law, color='0.5', ls='--', lw=1, label=f'power law (γ = {model.gamma:.2f})')
    ax.plot(wave, power_law + lines.sum(axis=1), color='0.15', lw=0.8, label='all lines')
    ax.plot(wave, power_law + lines[:, variable].sum(axis=1), color='C3', lw=1, label='variable lines')
    top = ax.get_ylim()[1]
    filters = filters.values() if isinstance(filters, dict) else filters
    for k, f in enumerate(filters):
        transmission = f.on(wave)
        ax.fill_between(wave, 0, 0.25 * top * transmission, color=f'C{k % 10}', alpha=0.25, lw=0)
        ax.text(f.mean_wavelength, 0.26 * top, f.name, ha='center', va='bottom', fontsize=8)
    for name, w in (windows or {}).items():
        ax.axvspan(*w.line, color='C3', alpha=0.08, lw=0)
        for low, high in w.continuum:
            ax.axvspan(low, high, color='0.5', alpha=0.15, lw=0)
        ax.text(np.mean(w.line), 0.95 * top, name, ha='center', va='top', fontsize=8, color='C3')
    ax.set_xlabel('Observed wavelength (Å)')
    ax.set_ylabel(r'$F_\lambda$')
    ax.set_ylim(0, top)
    ax.legend(fontsize=8, frameon=False, loc='upper right' if not windows else 'center right')
    return ax


def _time_axis(times):
    origin = np.floor(np.min(times) / 1000) * 1000 if np.min(times) > 10000 else 0.0
    return origin, (f'time − {origin:.0f} (d)' if origin else 'time (d)')


def plot_lightcurves(lightcurves, axes=None, errors=None):
    """One panel per light curve (errors: optional list of error arrays, e.g. FitResult.errors)."""
    plt = _plt()
    if axes is None:
        _, axes = plt.subplots(len(lightcurves), 1, figsize=(9, 2.2 * len(lightcurves)), sharex=True,
                               layout='constrained')
    axes = np.atleast_1d(axes)
    origin, label = _time_axis(np.concatenate([lc.time for lc in lightcurves]))
    for k, (ax, lc) in enumerate(zip(axes, lightcurves)):
        error = errors[k] if errors is not None else lc.error
        ax.errorbar(lc.time - origin, lc.flux, yerr=error, fmt='o', ms=3, color='0.15', ecolor='0.6', lw=0.8)
        ax.set_ylabel(lc.name + (' (nightly errors)' if lc.errors == 'nightly' and errors is not None else ''),
                      fontsize=9)
    axes[-1].set_xlabel(label)
    return axes


def plot_posterior(result, ax=None, frame='rest', color='C0', label=None, interval=True):
    """P(delay) of a FitResult, with its mode (dashed) and the 16-84% interval shaded."""
    plt = _plt()
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 3.5), layout='constrained')
    column = 'delay_rest' if frame == 'rest' else 'delay'
    delay, probability = result.posterior[column], result.posterior['probability']
    summary = result.summary['rest' if frame == 'rest' else 'observed']
    if interval:
        ax.axvspan(summary['p16'], summary['p84'], color=color, alpha=0.15, lw=0)
    ax.plot(delay, probability, color=color, lw=1.5,
            label=label or f"{result.lightcurves[1].name}–{result.lightcurves[0].name}: "
                           f"{summary['median']:.2f} +{summary['p84'] - summary['median']:.2f} "
                           f"−{summary['median'] - summary['p16']:.2f} d")
    ax.axvline(summary['mode'], color=color, ls='--', lw=1)
    ax.set_xlabel(f"Delay ({'rest' if frame == 'rest' else 'observed'} frame, d)")
    ax.set_ylabel('P(delay)')
    ax.set_xlim(delay.min(), delay.max())
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=8, frameon=False)
    return ax


def plot_fit(result, axes=None, delay=None, length_scale=None, points=1000):
    """
    The light curves of a FitResult with the model (mean and 1-sigma band)
    at the maximum-likelihood grid point, or at delay / length_scale.
    """
    plt = _plt()
    lightcurves = result.lightcurves
    if axes is None:
        _, axes = plt.subplots(len(lightcurves), 1, figsize=(9, 2.4 * len(lightcurves)), sharex=True,
                               layout='constrained')
    axes = plot_lightcurves(lightcurves, axes=axes, errors=result.errors)
    prediction = result.predict(delay=delay, length_scale=length_scale, points=points)
    origin, _ = _time_axis(np.concatenate([lc.time for lc in lightcurves]))
    t = prediction['time'] - origin
    for k, ax in enumerate(axes):
        mean, std = prediction['mean'][k], prediction['std'][k]
        ax.plot(t, mean, color='C0', lw=1.2)
        ax.fill_between(t, mean - std, mean + std, color='C0', alpha=0.2, lw=0)
    used = {'delay': result.best['delay'] if delay is None else delay,
            'length_scale': result.best['length_scale'] if length_scale is None else length_scale}
    axes[0].set_title(f"model at delay {used['delay']:.2f} d (observed), length scale "
                      f"{used['length_scale']:.1f} d", loc='left', fontsize=9)
    return axes
