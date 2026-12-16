"""
Quick-look figures (matplotlib, an optional dependency: pip install "magnolia[plot]").

    plot_spectral_model(model, filters, windows)   the model, the bands and the line windows
    plot_lightcurves(lightcurves)                  the light curves, one panel each
    plot_posterior(result)                         P(delay), with its mode and 16-84% interval

Colours: the HITS palette (HITS full tones, TINTS[name][60/40/20] lighter shades).
"""

import numpy as np

from .spectrum import gaussian_basis

HITS = {'dark_blue': '#003063', 'cyan': '#0088c2', 'signal_blue': '#004f9f',
        'magenta': '#c3006b', 'yellow': '#ffcc00', 'green': '#019050'}
TINTS = {'cyan': {100: '#0088c2', 60: '#55b4dc', 40: '#98cde9', 20: '#cee6f5'},
         'magenta': {100: '#c3006b', 60: '#da7da6', 40: '#e7abc7', 20: '#f3d6e5'},
         'yellow': {100: '#ffcc00', 60: '#ffe07d', 40: '#ffeaad', 20: '#fff5d8'},
         'green': {100: '#019050', 60: '#89b77a', 40: '#b2cfa6', 20: '#d9e7d3'}}
CYCLE = [HITS[k] for k in ('dark_blue', 'cyan', 'magenta', 'yellow', 'green', 'signal_blue')]
FILTER_COLORS = [HITS[k] for k in ('cyan', 'green', 'yellow', 'magenta', 'signal_blue')]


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
    ax.plot(wave, power_law, color=HITS['cyan'], ls='--', lw=1, label=f'power law (γ = {model.gamma:.2f})')
    ax.plot(wave, power_law + lines.sum(axis=1), color=HITS['dark_blue'], lw=0.8, label='all lines')
    ax.plot(wave, power_law + lines[:, variable].sum(axis=1), color=HITS['magenta'], lw=1, label='variable lines')
    top = ax.get_ylim()[1]
    filters = filters.values() if isinstance(filters, dict) else filters
    for k, f in enumerate(filters):
        transmission = f.on(wave)
        ax.fill_between(wave, 0, 0.25 * top * transmission, color=FILTER_COLORS[k % len(FILTER_COLORS)], alpha=0.3, lw=0)
        ax.text(f.mean_wavelength, 0.26 * top, f.name, ha='center', va='bottom', fontsize=8)
    for name, w in (windows or {}).items():
        ax.axvspan(*w.line, color=TINTS['magenta'][20], lw=0)
        for low, high in w.continuum:
            ax.axvspan(low, high, color=TINTS['cyan'][20], lw=0)
        ax.text(np.mean(w.line), 0.95 * top, name, ha='center', va='top', fontsize=8, color=HITS['magenta'])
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
        ax.errorbar(lc.time - origin, lc.flux, yerr=error, fmt='o', ms=3, color=HITS['dark_blue'], ecolor=TINTS['cyan'][60], lw=0.8)
        ax.set_ylabel(lc.name + (' (nightly errors)' if lc.errors == 'nightly' and errors is not None else ''),
                      fontsize=9)
    axes[-1].set_xlabel(label)
    return axes


def plot_posterior(result, ax=None, frame='rest', color=HITS['magenta'], label=None, interval=True):
    """P(delay) of a FitResult, with its mode (dashed) and the 16-84% interval shaded under the curve."""
    plt = _plt()
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 3.5), layout='constrained')
    column = 'delay_rest' if frame == 'rest' else 'delay'
    delay, probability = result.posterior[column], result.posterior['probability']
    summary = result.summary['rest' if frame == 'rest' else 'observed']
    if interval:
        x, y = np.asarray(delay, dtype=float), np.asarray(probability, dtype=float)
        inside = (x > summary['p16']) & (x < summary['p84'])
        edges = np.array([summary['p16'], summary['p84']])
        x_fill = np.concatenate([edges[:1], x[inside], edges[1:]])
        y_fill = np.interp(x_fill, x, y)
        ax.fill_between(x_fill, y_fill, color=color, alpha=0.2, lw=0, zorder=3)
    ax.plot(delay, probability, color=color, lw=1.5, zorder=4,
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
