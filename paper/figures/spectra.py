"""
The mean and rms spectra of the paper: every source, two columns (7 + 6), each source two panels on one
wavelength axis -
  upper  the mean spectrum, with the model of it (power law, host, Fe II, lines, total;
         data/observed/spectral_models/<source>_model.csv)
  lower  the rms spectrum
the Hβ / Hα integration windows shaded (data/line_windows.csv). In the free slot under the shorter column the
transmission curves of the synthetic M1, M2, M3 (data/filters.csv) and of Johnson V (dashed; MAGNOLIA's built-in
filter). Observed frame, one wavelength range for all.

Written (into MAGNOLIA_PAPER_FIGURES): spectra_observed.pdf
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as style  # noqa: E402

import magnolia  # noqa: E402
import matplotlib.lines  # noqa: E402
import matplotlib.patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402

palette = style.MAGNOLIA
N_COLUMNS = 2
FONTSIZE, LEGEND_FONTSIZE, FONTSIZE_YLABEL, TICK_FONTSIZE = (style.FONTSIZE, style.LEGEND_FONTSIZE,
                                                             style.FONTSIZE_YLABEL, style.TICK_FONTSIZE)
# One slot of a column (a source's two panels and the gap below them)
SLOT_HEIGHT_CM = 3.1
MARGIN_LEFT_IN = 0.42
MARGIN_RIGHT_IN = 0.06
MARGIN_BOTTOM_IN = 0.40
MARGIN_TOP_IN = 0.30          # the legend
SOURCE_GAP_IN = 0.07
COLUMN_GAP_IN = 0.30
MEAN_RMS_RATIO = [2.2, 1]

SPEC_FLUX_LABEL = style.SPEC_FLUX_LABEL
DATA_COLOR = '0.45'
DATA_WIDTH = 0.6
MODEL_WIDTH = 0.6
BAND_COLORS = {'B1': palette['rosewood'], 'B2': palette['gold'], 'B3': palette['olive']}
V_COLOR = palette['gold']
LINE_COLORS = {'Hβ': palette['olive'], 'Hα': palette['rosewood']}
WINDOW_ALPHA = 0.25
# The model of the mean spectrum: (column of <source>_model.csv, color, style, legend label)
MODEL_PARTS = [
    ('power_law', palette['gold'], '--', 'power law'),
    ('host', palette['tan'], '-', 'host'),
    ('fe_ii', palette['olive'], '-', 'Fe II'),
    ('lines', palette['rosewood'], '-', 'lines'),
    ('model', palette['deep_leaf'], '-', 'total model'),
]


def source_data(source, calibration='observed'):
    """Mean and rms spectrum, the model of the mean, the integration windows (observed spectra only)."""
    row = style.source_row(source, calibration)
    model = style.spectral_model(calibration, source).rename(columns={'wavelength': 'wavelength_obs'})
    return {'name': source, 'z': float(row['z']), **style.spectra(calibration, source), 'model': model,
            'windows': style.line_windows(source) if calibration == 'observed' else {}}


def shade_windows(ax, windows):
    for line, (low, high) in windows.items():
        if line in LINE_COLORS:
            ax.axvspan(low, high, color=LINE_COLORS[line], alpha=WINDOW_ALPHA, linewidth=0, zorder=0)


def plot_mean(ax, data):
    model = data['model']
    shade_windows(ax, data['windows'])
    ax.plot(data['wave'], data['mean'], color=DATA_COLOR, linewidth=DATA_WIDTH, zorder=2)
    for column, color, linestyle, _ in MODEL_PARTS:
        ax.plot(model['wavelength_obs'], model[column], color=color, linestyle=linestyle, linewidth=MODEL_WIDTH,
                zorder=3)
    ax.set_ylim(0, 1.12 * np.nanmax(data['mean']))
    ax.text(0.02, 0.9, style.source_name(data['name']), transform=ax.transAxes, ha='left', va='top',
            fontsize=FONTSIZE - 1)


def plot_rms(ax, data):
    shade_windows(ax, data['windows'])
    ax.plot(data['wave'], data['rms'], color=DATA_COLOR, linewidth=DATA_WIDTH)
    ax.set_ylim(0, 1.2 * np.nanmax(data['rms']))
    ax.text(0.02, 0.84, 'rms', transform=ax.transAxes, ha='left', va='top', fontsize=LEGEND_FONTSIZE)


def plot_filters(ax, wave_range):
    """M1-M3 (filled) and Johnson V (dashed), peak-normalised."""
    wave = np.linspace(*wave_range, 1500)
    for name in ('B1', 'B2', 'B3'):
        f = style.band_filter(name)
        curve = magnolia.supergaussian_filter(name, f['center'], f['fwhm'], wavelength=wave).transmission
        color = BAND_COLORS[name]
        ax.plot(wave, curve, color=color, linewidth=0.9)
        ax.fill_between(wave, curve, color=color, alpha=0.2, linewidth=0)
        ax.text(f['center'], 0.45, style.BAND_LABELS[name], ha='center', va='center', fontsize=LEGEND_FONTSIZE)
    v = magnolia.builtin_filter('V')
    v_transmission = v.transmission / v.transmission.max()
    ax.plot(v.wavelength, v_transmission, color=V_COLOR, linewidth=0.9, linestyle='--')
    ax.text(v.wavelength[np.argmax(v_transmission)], 1.03, style.BAND_LABELS['V'], ha='center', va='bottom',
            fontsize=LEGEND_FONTSIZE)
    ax.set_ylim(0, 1.25)
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.5))
    ax.text(0.02, 0.92, 'Transmission', transform=ax.transAxes, ha='left', va='top', fontsize=FONTSIZE - 1)


def legend_handles():
    line = matplotlib.lines.Line2D
    return [
        line([], [], color=DATA_COLOR, linewidth=0.9, label='mean / rms spectrum'),
        *[line([], [], color=color, linestyle=linestyle, linewidth=0.9, label=label)
          for _, color, linestyle, label in MODEL_PARTS],
        matplotlib.patches.Patch(color=LINE_COLORS['Hβ'], alpha=WINDOW_ALPHA + 0.1, linewidth=0,
                                 label=r'H$\beta$ window'),
        matplotlib.patches.Patch(color=LINE_COLORS['Hα'], alpha=WINDOW_ALPHA + 0.1, linewidth=0,
                                 label=r'H$\alpha$ window'),
    ]


def make_figure(rows):
    n_slots = int(np.ceil(len(rows) / N_COLUMNS))
    columns = np.array_split(np.array(rows, dtype=object), N_COLUMNS)
    wave_range = (max(d['wave'].min() for d in rows), min(d['wave'].max() for d in rows))

    fig_width_in = style.TEXTWIDTH_IN
    fig_height_in = SLOT_HEIGHT_CM * style.CM * n_slots + MARGIN_TOP_IN + MARGIN_BOTTOM_IN
    fig = plt.figure(figsize=(fig_width_in, fig_height_in))
    panels_height_in = fig_height_in - MARGIN_TOP_IN - MARGIN_BOTTOM_IN - SOURCE_GAP_IN * (n_slots - 1)
    panels_width_in = fig_width_in - MARGIN_LEFT_IN - MARGIN_RIGHT_IN - COLUMN_GAP_IN * (N_COLUMNS - 1)
    outer = fig.add_gridspec(
        n_slots, N_COLUMNS,
        hspace=SOURCE_GAP_IN / (panels_height_in / n_slots), wspace=COLUMN_GAP_IN / (panels_width_in / N_COLUMNS),
        left=MARGIN_LEFT_IN / fig_width_in, right=1 - MARGIN_RIGHT_IN / fig_width_in,
        bottom=MARGIN_BOTTOM_IN / fig_height_in, top=1 - MARGIN_TOP_IN / fig_height_in,
    )
    for c, column in enumerate(columns):
        for slot, data in enumerate(column):
            cell = outer[slot, c].subgridspec(2, 1, height_ratios=MEAN_RMS_RATIO, hspace=0)
            ax_mean = fig.add_subplot(cell[0])
            ax_rms = fig.add_subplot(cell[1], sharex=ax_mean)
            plot_mean(ax_mean, data)
            plot_rms(ax_rms, data)
            ax_mean.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3, prune='lower'))
            ax_rms.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(2, prune='upper'))
            for ax in (ax_mean, ax_rms):
                ax.set_xlim(*wave_range)
                style.paper_ticks(ax)
                ax.tick_params(labelbottom=False)
            last = ax_rms
        if len(column) < n_slots:       # the free slot: the transmission curves
            ax_filters = fig.add_subplot(outer[n_slots - 1, c])
            plot_filters(ax_filters, wave_range)
            ax_filters.set_xlim(*wave_range)
            style.paper_ticks(ax_filters)
            last = ax_filters
        last.tick_params(labelbottom=True)
        last.set_xlabel(style.WAVELENGTH_LABEL, fontsize=FONTSIZE)

    fig.text(0.006, (MARGIN_BOTTOM_IN + (fig_height_in - MARGIN_TOP_IN - MARGIN_BOTTOM_IN) / 2) / fig_height_in,
             SPEC_FLUX_LABEL, rotation=90, ha='left', va='center', fontsize=FONTSIZE_YLABEL)
    fig.legend(handles=legend_handles(), loc='upper center', bbox_to_anchor=(0.5, 1.0), ncol=8,
               fontsize=LEGEND_FONTSIZE, frameon=False, handlelength=1.6, columnspacing=1.2, borderaxespad=0.15)
    style.save(fig, 'spectra_observed')


if __name__ == '__main__':
    make_figure([source_data(row['source']) for row in style.sources('observed')])
