"""
The light-curve figures of the paper, as Bentz et al. (2009, Fig. 2): one block per source, its light curves
stacked on one time axis - Hβ, Hα, V, 5100 Å, M1, M2, M3 - each point a vertical error bar; two blocks per row,
at most three rows per page (13 sources: 5 + 4 + 4).

Exactly what the GP fitted (data/<calibration>/fits/: flux and the error of the fit):
  Hβ, Hα, V   from the line-vs-V fits
  5100 Å      from the Hβ-vs-5100 fit
  M1, M2      from the M1-vs-M2 fit; M3 from the M3-vs-M2 fit
(a source fitted in one line: the other line's fits). Recalibrated: a light curve no fit used from
data/recalibrated/lightcurves/, marked 'not fitted'.

Written (into MAGNOLIA_PAPER_FIGURES): lightcurves_observed_nightly_mean_qsofit_p1.pdf - _p3.pdf,
lightcurves_lick_recalibrated_0_20_p1.pdf
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as style  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

VERSIONS = {
    'observed': {'name': 'observed_nightly_mean_qsofit', 'sources': None},
    'recalibrated': {'name': 'lick_recalibrated_0_20', 'sources': ['MCG -06-30-15', 'Mrk 290', 'Mrk 202']},
}
N_COLUMNS = 2
ROWS_PER_PART = 3

LIGHTCURVES = ['Hβ', 'Hα', 'V', 'B5100', 'B1', 'B2', 'B3']
N_LINE_PANELS = 2
# Where each is read from: (configuration, line)
SOURCE_FIT = {'Hβ': ('lines_vs_V', 'Hβ'), 'Hα': ('lines_vs_V', 'Hα'), 'V': ('lines_vs_V', 'Hβ'),
              'B5100': ('lines_vs_B5100', 'Hβ'), 'B1': ('B1B3_vs_B2', 'Hβ'), 'B2': ('B1B3_vs_B2', 'Hβ'),
              'B3': ('B1B3_vs_B2', 'Hα')}
LINES = style.LINES

PANEL_HEIGHT_CM = 0.90
ROW_GAP_IN = 0.50
MARGIN_LEFT_IN = 0.62
MARGIN_RIGHT_IN = 0.06
MARGIN_BOTTOM_IN = 0.40
MARGIN_TOP_IN = 0.20
COLUMN_GAP_IN = 0.68
TIME_PAD = 3
ERROR_WIDTH = 0.8
LINE_Y_LABEL = '$F$ [$10^{-13}$\n' + r'erg s$^{-1}$ cm$^{-2}$]'
INSIDE_FRACTION = 0.18
Y_LABEL_X = -0.10
CONTINUUM_Y_LABEL = style.SPEC_FLUX_LABEL


def source_lightcurves(calibration, source):
    """{name: DataFrame(time, flux, sigma)} of one source, as fitted."""
    curves, not_fitted = {}, set()
    for name, (configuration, line) in SOURCE_FIT.items():
        fit_lines = [line] if name in LINES else [line, 'Hα' if line == 'Hβ' else 'Hβ']
        lc = None
        for fit_line in fit_lines:
            row = style.fit(calibration, source, fit_line, configuration)
            if row is not None:
                table = style.fit_table(row)
                if (table['lightcurve'] == style.PUBLIC[name]).any():
                    lc = table[table['lightcurve'] == style.PUBLIC[name]]
                    break
        if lc is None and calibration == 'recalibrated':
            table = style.lightcurves(calibration, source)
            column = style.PUBLIC[name]
            lc = pd.DataFrame({'HJD': table['HJD'], 'flux': table[column], 'error': table[f'{column}_error']})
            not_fitted.add(name)
        if lc is None:
            continue
        scale = style.LINE_PLOT_SCALE if name in LINES else 1.0
        curves[name] = pd.DataFrame({'time': lc['HJD'].to_numpy() - style.HJD_OFFSET,
                                     'flux': lc['flux'].to_numpy() * scale, 'sigma': lc['error'].to_numpy() * scale})
    return {'name': source, 'curves': curves, 'not_fitted': not_fitted}


def plot_panel(ax, name, lc):
    ax.errorbar(lc['time'], lc['flux'], yerr=lc['sigma'], fmt='none', ecolor=style.LIGHTCURVE_COLORS[name],
                elinewidth=ERROR_WIDTH, capsize=0)
    low, high = (lc['flux'] - lc['sigma']).min(), (lc['flux'] + lc['sigma']).max()
    pad = 0.12 * (high - low)
    ax.set_ylim(low - pad, high + pad)
    y_min, y_max = ax.get_ylim()
    candidates = matplotlib.ticker.MaxNLocator(4).tick_values(y_min, y_max)
    kept = [t for t in candidates if INSIDE_FRACTION <= (t - y_min) / (y_max - y_min) <= 1 - INSIDE_FRACTION]
    ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator(kept))
    ax.yaxis.set_minor_locator(matplotlib.ticker.AutoMinorLocator(2))
    ax.set_ylim(y_min, y_max)


def make_part(rows, name, time_range):
    n_rows = int(np.ceil(len(rows) / N_COLUMNS))
    block_height_in = PANEL_HEIGHT_CM * style.CM * len(LIGHTCURVES)
    fig_height_in = n_rows * block_height_in + (n_rows - 1) * ROW_GAP_IN + MARGIN_TOP_IN + MARGIN_BOTTOM_IN
    fig_width_in = style.TEXTWIDTH_IN
    fig = plt.figure(figsize=(fig_width_in, fig_height_in))
    panels_width_in = fig_width_in - MARGIN_LEFT_IN - MARGIN_RIGHT_IN - COLUMN_GAP_IN * (N_COLUMNS - 1)
    outer = fig.add_gridspec(
        n_rows, N_COLUMNS,
        hspace=ROW_GAP_IN / block_height_in, wspace=COLUMN_GAP_IN / (panels_width_in / N_COLUMNS),
        left=MARGIN_LEFT_IN / fig_width_in, right=1 - MARGIN_RIGHT_IN / fig_width_in,
        bottom=MARGIN_BOTTOM_IN / fig_height_in, top=1 - MARGIN_TOP_IN / fig_height_in,
    )
    for k, data in enumerate(rows):
        row, column = divmod(k, N_COLUMNS)
        cell = outer[row, column].subgridspec(len(LIGHTCURVES), 1, hspace=0)
        axes = []
        for j, lc_name in enumerate(LIGHTCURVES):
            ax = fig.add_subplot(cell[j], sharex=axes[0] if axes else None)
            axes.append(ax)
            if lc_name in data['curves']:
                plot_panel(ax, lc_name, data['curves'][lc_name])
            else:
                ax.text(0.5, 0.5, f'no {style.LIGHTCURVE_LABELS[lc_name]}', transform=ax.transAxes,
                        ha='center', va='center', fontsize=style.LEGEND_FONTSIZE, color='0.5')
            ax.set_xlim(*time_range)
            style.paper_ticks(ax)
            ax.tick_params(labelbottom=j == len(LIGHTCURVES) - 1)
            label = style.LIGHTCURVE_LABELS[lc_name] + (' (not fitted)' if lc_name in data['not_fitted'] else '')
            ax.text(0.015, 0.84, label, transform=ax.transAxes, ha='left', va='top', fontsize=style.FONTSIZE - 1,
                    bbox=dict(facecolor='white', edgecolor='none', alpha=0.8, pad=0.5))
        axes[0].set_title(style.source_name(data['name']), fontsize=style.FONTSIZE, pad=3)
        if row == n_rows - 1 or k + N_COLUMNS >= len(rows):
            axes[-1].set_xlabel(f'HJD - {style.HJD_OFFSET} [d]', fontsize=style.FONTSIZE)
        axes[0].set_ylabel(LINE_Y_LABEL, fontsize=style.FONTSIZE_YLABEL)
        axes[0].yaxis.set_label_coords(Y_LABEL_X, 1 - N_LINE_PANELS / 2)
        continuum_middle = (len(LIGHTCURVES) - N_LINE_PANELS) / 2
        axes[N_LINE_PANELS].set_ylabel(CONTINUUM_Y_LABEL, fontsize=style.FONTSIZE_YLABEL)
        axes[N_LINE_PANELS].yaxis.set_label_coords(Y_LABEL_X, 1 - continuum_middle)
    style.save(fig, name)


def make(calibration):
    v = VERSIONS[calibration]
    names = v['sources'] or [row['source'] for row in style.sources(calibration)]
    rows = [source_lightcurves(calibration, source) for source in names]
    times = pd.concat([lc['time'] for data in rows for lc in data['curves'].values()])
    time_range = (times.min() - TIME_PAD, times.max() + TIME_PAD)
    n_parts = int(np.ceil(len(rows) / (ROWS_PER_PART * N_COLUMNS)))
    for part, part_rows in enumerate(np.array_split(np.array(rows, dtype=object), n_parts), start=1):
        make_part(list(part_rows), f'lightcurves_{v["name"]}_p{part}', time_range)


if __name__ == '__main__':
    for calibration in sys.argv[1:] or VERSIONS:
        make(calibration)
