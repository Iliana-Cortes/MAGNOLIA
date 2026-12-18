"""
The recalibrated lines of the paper: one block per source and line (MCG -06-30-15 Hβ and Hα, Mrk 290 Hβ,
Mrk 202 Hα), two per row:
  upper left    mean spectrum with the continuum of its model - power law (dashed), host + Fe II (solid)
  lower left    rms spectrum
  upper right   the modelled line light curve as the GP fitted it - flux and nightly error
  lower right   the line's fit on the mean spectrum: mean minus the model continuum, broad (solid) and narrow
                (dotted) Gaussians, their sum
The recalibrated spectra (data/recalibrated/). Panels as overview.py, the magnolia palette.

Written (into MAGNOLIA_PAPER_FIGURES): recalibrated_lines_lick_recalibrated_0_20.pdf
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as style  # noqa: E402
import spectra as spectra_figure  # noqa: E402
import overview  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

overview.configure('recalibrated', 'magnolia')
CALIBRATION = 'recalibrated'
SOURCE_LINES = [('MCG -06-30-15', 'Hβ'), ('Mrk 290', 'Hβ'), ('MCG -06-30-15', 'Hα'), ('Mrk 202', 'Hα')]

BLOCKS_PER_ROW = 2
BLOCK_GAP_IN = 0.10
TOP_STRIP_IN = 0.22
PANELS_IN = 2.02
BOTTOM_STRIP_IN = 0.34
ROW_GAP_IN = 0.10
MARGIN_TOP_IN = 0.02
MARGIN_BOTTOM_IN = 0.02
SIDE_LEFT_IN = 0.40
SIDE_RIGHT_IN = 0.52
INNER_GAP_IN = 0.08
WIDTH_RATIO = (1.5, 1)
MEAN_FRACTION = 0.62
LC_FIT_GAP_IN = 0.38
TIME_TICK_STEP = 20
TIME_PAD = 3

# The line fits' rest range (Hβ short of [O III] 4959, 5007, which would set the scale)
overview.ZOOM_REST = {'Hβ': (4740., 4945.), 'Hα': (6420., 6720.)}
overview.ZOOM_TO_WINDOWS = False
LC_HEADROOM = 0.40

SPECTRUM_LABEL = style.SPEC_FLUX_LABEL
LINE_LABEL = overview.LINE_FLUX_LABEL
PROFILE_LABEL = r'$\mathcal{F}_\lambda$ [$10^{-15}$ erg' + '\n' + r's$^{-1}$ cm$^{-2}$ $\mathrm{\AA}^{-1}$]'


def line_curve(source, line):
    """The line's light curve as fitted against V: time, flux (1e-13), sigma."""
    table = style.fit_table(style.fit(CALIBRATION, source, line, 'lines_vs_V'))
    lc = table[table['lightcurve'] == style.PUBLIC[line]]
    return pd.DataFrame({'time': lc['HJD'] - style.HJD_OFFSET, 'flux': lc['flux'] * style.LINE_PLOT_SCALE,
                         'sigma': lc['error'] * style.LINE_PLOT_SCALE})


def block_height():
    return TOP_STRIP_IN + PANELS_IN + BOTTOM_STRIP_IN


def block_width():
    return (style.TEXTWIDTH_IN - BLOCK_GAP_IN * (BLOCKS_PER_ROW - 1)) / BLOCKS_PER_ROW


def draw_block(fig, x0, top, spec, line, lc, time_range, wave_range):
    W, H = fig.get_size_inches()
    inner = block_width() - SIDE_LEFT_IN - SIDE_RIGHT_IN - INNER_GAP_IN
    spec_width = inner * WIDTH_RATIO[0] / sum(WIDTH_RATIO)
    right_width = inner - spec_width
    x_left = x0 + SIDE_LEFT_IN
    x_right = x_left + spec_width + INNER_GAP_IN
    panels_top = top - TOP_STRIP_IN

    # --- mean and rms ---
    mean_height = PANELS_IN * MEAN_FRACTION
    ax_mean, ax_rms = overview.stacked(fig, x_left, panels_top, spec_width, [mean_height, PANELS_IN - mean_height])
    overview.plot_mean(ax_mean, spec)
    spectra_figure.plot_rms(ax_rms, spec)
    ax_rms.texts[-1].remove()
    overview.name_in_frame(ax_mean, 'mean')
    overview.name_in_frame(ax_rms, 'rms')
    for ax in (ax_mean, ax_rms):
        ax.set_xlim(*wave_range)
        overview.ticks(ax, 'left')
        overview.inside_ticks(ax)
    ax_mean.tick_params(labelbottom=False)
    ax_rms.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5, prune='both'))
    overview.label_axes(ax_mean, SPECTRUM_LABEL, 'left', span_to=ax_rms)
    fig.text((x_left + spec_width / 2) / W, (panels_top + 0.04) / H, style.source_name(spec['name']), ha='center',
             va='bottom', fontsize=style.FONTSIZE)

    # --- line light curve and the line's fit ---
    lc_height = (PANELS_IN - LC_FIT_GAP_IN) / 2
    ax_lc, ax_fit = overview.stacked(fig, x_right, panels_top, right_width, [lc_height, lc_height],
                                     gaps=[LC_FIT_GAP_IN], share=False)
    overview.plot_lightcurve(ax_lc, line, lc)
    low, high = ax_lc.get_ylim()
    ax_lc.set_ylim(low, high + LC_HEADROOM * (high - low))
    ax_lc.set_xlim(*time_range)
    overview.ticks(ax_lc, 'right')
    overview.inside_ticks(ax_lc, n=4)
    ax_lc.tick_params(labelbottom=True, labeltop=False)
    ax_lc.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(TIME_TICK_STEP))
    ax_lc.xaxis.set_minor_locator(matplotlib.ticker.AutoMinorLocator(4))
    overview.label_axes(ax_lc, LINE_LABEL, 'right')
    fig.text((x_right + right_width / 2) / W, (panels_top - lc_height - overview.AXIS_TITLE_BELOW_IN) / H,
             f'HJD - {style.HJD_OFFSET} [d]', ha='center', va='top', fontsize=overview.AXIS_TITLE_FONTSIZE)

    overview.plot_line_fit(ax_fit, spec, line)
    overview.ticks(ax_fit, 'right')
    overview.inside_ticks(ax_fit)
    ax_fit.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3, prune='both'))
    overview.label_axes(ax_fit, PROFILE_LABEL, 'right')
    fig.text((x_left + inner / 2) / W, (panels_top - PANELS_IN - overview.AXIS_TITLE_BELOW_IN) / H,
             style.WAVELENGTH_LABEL, ha='center', va='top', fontsize=overview.AXIS_TITLE_FONTSIZE)


if __name__ == '__main__':
    rows = [(overview.load_spectra(source), line, line_curve(source, line)) for source, line in SOURCE_LINES]
    times = pd.concat([lc['time'] for _, _, lc in rows])
    time_range = (times.min() - TIME_PAD, times.max() + TIME_PAD)
    wave_range = (max(s['wave'].min() for s, *_ in rows), min(s['wave'].max() for s, *_ in rows))

    W = style.TEXTWIDTH_IN
    n_rows = int(np.ceil(len(rows) / BLOCKS_PER_ROW))
    H = MARGIN_TOP_IN + n_rows * block_height() + (n_rows - 1) * ROW_GAP_IN + MARGIN_BOTTOM_IN
    fig = plt.figure(figsize=(W, H))
    for k, (spec, line, lc) in enumerate(rows):
        row, column = divmod(k, BLOCKS_PER_ROW)
        draw_block(fig, column * (block_width() + BLOCK_GAP_IN),
                   H - MARGIN_TOP_IN - row * (block_height() + ROW_GAP_IN), spec, line, lc, time_range, wave_range)
    style.save(fig, 'recalibrated_lines_lick_recalibrated_0_20', dpi=150)
