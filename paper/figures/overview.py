"""
The light curves and spectra of every source, one block per source, two blocks side by side:
  upper left    5100 Å, V, M1, M2, M3 light curves (stacked, one time axis)
  upper right   Hβ, Hα light curves
  lower left    mean spectrum with the continuum of its model - power law (dashed), host + Fe II (solid) - and
                the rms spectrum below; the Hβ / Hα windows and the 5100 Å band shaded
  lower right   Hβ and Hα: the mean spectrum minus the model continuum, the broad (solid) and narrow (dotted)
                Gaussians and their sum
Light curves exactly as the GP fitted them (as lightcurves.py). Versions:
  original      the observed spectra; for the recalibrated lines (MCG -06-30-15 Hβ and Hα, Mrk 290 Hβ, Mrk 202
                Hα) the modelled line flux of the recalibrated spectra below the measured one
  recalibrated  the recalibrated spectra of those three sources, no V; the line column: each line integrated in
                its window above its modelled flux (the one fitted)
HITS palette. Arp 151 in a one-column figure of its own.

Written (into MAGNOLIA_PAPER_FIGURES): spectrum_and_lightcurves_observed_nightly_mean_qsofit_arp151.pdf,
_p1.pdf - _p3.pdf, spectrum_and_lightcurves_lick_recalibrated_0_20_p1.pdf
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as style  # noqa: E402
import spectra as spectra_figure  # noqa: E402
import lightcurves as lightcurve_figure  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

VERSIONS = {
    'original': {'calibration': 'observed', 'name': 'observed_nightly_mean_qsofit',
                 'continuum_curves': ['B5100', 'V', 'B1', 'B2', 'B3'], 'line_curves': ['Hβ', 'Hα'],
                 # the recalibrated lines: their modelled flux below the measured one
                 'model_lines': {'MCG -06-30-15': ('Hβ', 'Hα'), 'Mrk 290': ('Hβ',), 'Mrk 202': ('Hα',)},
                 'sources': None, 'standalone': ['Arp 151'], 'time_pad': 3, 'line_time_pad': 1, 'headroom': 0.45},
    'recalibrated': {'calibration': 'recalibrated', 'name': 'lick_recalibrated_0_20',
                     'continuum_curves': ['B5100', 'B1', 'B2', 'B3'],
                     'line_curves': ['Hβ', 'Hβ_model', 'Hα', 'Hα_model'], 'model_lines': {},
                     'sources': ['MCG -06-30-15', 'Mrk 290', 'Mrk 202'], 'standalone': [],
                     'time_pad': 1, 'line_time_pad': 1, 'headroom': 0.45},
}
SOURCES_PER_PAGE = 4
BLOCKS_PER_ROW = 2
FIT_OWN_SCALE = True
FIT_OWN_LINES = {'Hβ': ('line_Hb_',), 'Hα': ('line_Ha_', 'line_NII')}
ZOOM_REST = {'Hβ': (4760., 5040.), 'Hα': (6420., 6720.)}
ZOOM_TO_WINDOWS = True

# A block, inches. Vertical, top to bottom:
TITLE_IN = 0.20
LIGHTCURVE_ROW_IN = 2.05
TIME_AXIS_IN = 0.36
SPECTRUM_ROW_IN = 1.35
FIT_GAP_IN = 0.17
WAVELENGTH_AXIS_IN = 0.34
ROW_GAP_IN = 0.12
# Horizontal: y label + numbers | left panels | gap | right panels | numbers + y label
SIDE_IN = 0.49
INNER_GAP_IN = 0.10
LABEL_OFFSET_IN = 0.25
BLOCK_GAP_IN = 0.10
SPECTRUM_WIDTH_RATIO = (2.1, 1)
MEAN_RMS_RATIO = (1.8, 1)
MARGIN_TOP_IN = 0.04
MARGIN_BOTTOM_IN = 0.04

SCHEMES = {
    'magnolia': {
        'lightcurve': style.MAGNOLIA['deep_leaf'], 'data': spectra_figure.DATA_COLOR,
        'windows': spectra_figure.LINE_COLORS,
        'continuum': [(['power_law'], style.MAGNOLIA['gold'], '--'),
                      (['host', 'fe_ii'], style.MAGNOLIA['tan'], '-')],
        'broad': style.MAGNOLIA['rosewood'], 'narrow': style.MAGNOLIA['rosewood'], 'narrow_style': ':',
        'total': style.MAGNOLIA['deep_leaf'], 'model': style.MAGNOLIA['rosewood'],
        'continuum_window': style.MAGNOLIA['gold'],
    },
    'hits': {
        'lightcurve': style.HITS['dark_blue'], 'data': spectra_figure.DATA_COLOR,
        'windows': {'Hβ': style.TINTS['magenta'][40], 'Hα': style.TINTS['magenta'][40]},
        'continuum': [(['power_law'], style.HITS['yellow'], '--'),
                      (['host', 'fe_ii'], style.TINTS['yellow'][60], '-')],
        'broad': style.HITS['green'], 'narrow': style.HITS['green'], 'narrow_style': ':',
        'total': style.HITS['magenta'], 'model': style.HITS['cyan'],
        'continuum_window': style.TINTS['yellow'][40],
    },
}
WINDOW_ALPHA = spectra_figure.WINDOW_ALPHA
MARKER_SIZE = 2.4
ERROR_WIDTH = 0.5
INSIDE_FRACTION = 0.18
YLABEL_FONTSIZE = style.FONTSIZE_YLABEL - 0.5
AXIS_TITLE_FONTSIZE = style.FONTSIZE - 1
LINE_FLUX_LABEL = style.LINE_FLUX_LABEL
FLUX_DENSITY_LABEL = style.SPEC_FLUX_LABEL
SPECTRUM_LABEL = r'$\mathcal{F}_\lambda$'
LINE_PROFILE_LABEL = r'$\mathcal{F}_\lambda -$ continuum'
TIME_TICK_STEP = 40
AXIS_TITLE_BELOW_IN = 0.15
WINDOW_NAMES = {'Hβ': r'H$\beta$', 'Hα': r'H$\alpha$', 'B5100': r'5100 $\mathrm{\AA}$'}
WINDOW_LABEL_TOP = 0.92

# Set by configure(): the version's settings and the colors
VERSION = CALIBRATION = None
COLORS = CONTINUUM_PARTS = LIGHTCURVE_COLOR = None
CONTINUUM_CURVES = LINE_CURVES = None
HEADROOM = 0.45
LINE_TIME_RANGE = None
WINDOW_LABELS = False


def configure(version, scheme='hits'):
    global VERSION, CALIBRATION, COLORS, CONTINUUM_PARTS, LIGHTCURVE_COLOR, CONTINUUM_CURVES, LINE_CURVES, HEADROOM
    VERSION, CALIBRATION = version, VERSIONS[version]['calibration']
    COLORS = SCHEMES[scheme]
    CONTINUUM_PARTS, LIGHTCURVE_COLOR = COLORS['continuum'], COLORS['lightcurve']
    CONTINUUM_CURVES = VERSIONS[version]['continuum_curves']
    LINE_CURVES = VERSIONS[version]['line_curves']
    HEADROOM = VERSIONS[version]['headroom']


# %% =========================================================
# DATA
# ============================================================

def load_lightcurves(source):
    """{name: DataFrame(time, flux, sigma)} of one source, as fitted (as lightcurves.py)."""
    curves = {}
    for name, (configuration, line) in lightcurve_figure.SOURCE_FIT.items():
        lines = [line] if name in style.LINES else [line, 'Hα' if line == 'Hβ' else 'Hβ']
        lc = None
        for fit_line in lines:
            row = style.fit(CALIBRATION, source, fit_line, configuration)
            if row is not None:
                table = style.fit_table(row)
                if (table['lightcurve'] == style.PUBLIC[name]).any():
                    lc = table[table['lightcurve'] == style.PUBLIC[name]]
                    break
        if lc is None and VERSION == 'recalibrated' and name not in style.LINES:
            # a band neither line's fit used: its nightly error alone
            table = style.lightcurves(CALIBRATION, source)
            column = style.PUBLIC[name]
            lc = pd.DataFrame({'HJD': table['HJD'], 'flux': table[column], 'error': table[f'{column}_error']})
        if lc is None:
            continue
        scale = style.LINE_PLOT_SCALE if name in style.LINES else 1.0
        curves[name] = pd.DataFrame({'time': lc['HJD'].to_numpy() - style.HJD_OFFSET,
                                     'flux': lc['flux'].to_numpy() * scale, 'sigma': lc['error'].to_numpy() * scale})

    # the recalibrated lines: <line>_model the modelled flux (the fitted one), <line> (recalibrated version) the
    # flux integrated in the window
    if VERSION == 'recalibrated':
        wanted = {'Hβ': 'Hbeta_window', 'Hα': 'Halpha_window', 'Hβ_model': 'Hbeta', 'Hα_model': 'Halpha'}
    else:
        wanted = {f'{line}_model': style.PUBLIC[line] for line in VERSIONS[VERSION]['model_lines'].get(source, ())}
    if wanted:
        table = style.lightcurves('recalibrated', source)
        for name, column in wanted.items():
            curves[name] = pd.DataFrame({'time': table['HJD'].to_numpy() - style.HJD_OFFSET,
                                         'flux': table[column].to_numpy() * style.LINE_PLOT_SCALE,
                                         'sigma': table[f'{column}_error'].to_numpy() * style.LINE_PLOT_SCALE})
    line_curves = list(dict.fromkeys(c for name in LINE_CURVES for c in (name, f'{name}_model')
                                     if c in LINE_CURVES or (c in curves and VERSION == 'original')))
    return {'name': source, 'curves': curves, 'line_curves': line_curves}


def load_spectra(source):
    """Mean and rms, the model of the mean, the windows (none recalibrated), the 5100 Å band's extent."""
    data = spectra_figure.source_data(source, CALIBRATION)
    f = style.band_filter('B5100', source)
    data['continuum_window'] = (float(f['min']), float(f['max'])) if f is not None else None
    return data


# %% =========================================================
# PANELS
# ============================================================

def inside_ticks(ax, n=3):
    """y numbers only well inside the panel (or the one nearest its middle)."""
    y_min, y_max = ax.get_ylim()
    candidates = matplotlib.ticker.MaxNLocator(n).tick_values(y_min, y_max)
    kept = [t for t in candidates if INSIDE_FRACTION <= (t - y_min) / (y_max - y_min) <= 1 - INSIDE_FRACTION]
    if not kept:
        kept = [min(candidates, key=lambda t: abs(t - (y_min + y_max) / 2))]
    ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator(kept))
    ax.yaxis.set_minor_locator(matplotlib.ticker.AutoMinorLocator(2))
    ax.set_ylim(y_min, y_max)


def name_in_frame(ax, text):
    ax.text(0.02, 0.88, text, transform=ax.transAxes, ha='left', va='top', fontsize=style.LEGEND_FONTSIZE + 0.5)


def plot_lightcurve(ax, name, lc):
    ax.errorbar(lc['time'], lc['flux'], yerr=lc['sigma'], fmt='.',
                color=COLORS['model'] if name.endswith('_model') else LIGHTCURVE_COLOR,
                markersize=MARKER_SIZE, elinewidth=ERROR_WIDTH, capsize=0)
    low, high = (lc['flux'] - lc['sigma']).min(), (lc['flux'] + lc['sigma']).max()
    pad = 0.12 * (high - low)
    ax.set_ylim(low - pad, high + pad + HEADROOM * (high - low + 2 * pad))
    name_in_frame(ax, style.LIGHTCURVE_LABELS[name])


def shade_windows(ax, data):
    for line, (low, high) in data['windows'].items():
        if line in COLORS['windows']:
            ax.axvspan(low, high, color=COLORS['windows'][line], alpha=WINDOW_ALPHA, linewidth=0, zorder=0)
    if data.get('continuum_window'):
        ax.axvspan(*data['continuum_window'], color=COLORS['continuum_window'], alpha=WINDOW_ALPHA, linewidth=0,
                   zorder=0)


def plot_mean(ax, data):
    """The mean spectrum, the windows, the power law and host + Fe II of its model."""
    model = data['model']
    shade_windows(ax, data)
    ax.plot(data['wave'], data['mean'], color=COLORS['data'], linewidth=spectra_figure.DATA_WIDTH, zorder=2)
    for columns, color, linestyle in CONTINUUM_PARTS:
        ax.plot(model['wavelength_obs'], model[columns].sum(axis=1), color=color, linestyle=linestyle,
                linewidth=spectra_figure.MODEL_WIDTH + 0.2, zorder=3)
    ax.set_ylim(0, (1.32 if WINDOW_LABELS else 1.12) * np.nanmax(data['mean']))
    if WINDOW_LABELS:
        windows = dict(data['windows'])
        if data.get('continuum_window'):
            windows['B5100'] = data['continuum_window']
        for name, (low, high) in windows.items():
            ax.text((low + high) / 2, WINDOW_LABEL_TOP, WINDOW_NAMES[name], transform=ax.get_xaxis_transform(),
                    ha='center', va='top', rotation=90, fontsize=0.8 * style.LEGEND_FONTSIZE)


def plot_rms(ax, data):
    shade_windows(ax, data)
    ax.plot(data['wave'], data['rms'], color=COLORS['data'], linewidth=spectra_figure.DATA_WIDTH)
    ax.set_ylim(0, 1.2 * np.nanmax(data['rms']))


def plot_line_fit(ax, data, line):
    """The mean spectrum minus the model continuum, the line's Gaussians and their sum."""
    model, z = data['model'], data['z']
    if ZOOM_TO_WINDOWS and line in data['windows']:
        low, high = data['windows'][line]
    else:
        low, high = (x * (1 + z) for x in ZOOM_REST[line])
    m = model[(model['wavelength_obs'] >= low) & (model['wavelength_obs'] <= high)]
    residual = m['flux'] - m['continuum']
    ax.plot(m['wavelength_obs'], residual, color=COLORS['data'], linewidth=spectra_figure.DATA_WIDTH, zorder=2)
    for column in [c for c in model.columns if c.startswith('line_')]:
        if m[column].max() < 1e-3 * residual.max():
            continue
        broad = '_br' in column
        ax.plot(m['wavelength_obs'], m[column], color=COLORS['broad' if broad else 'narrow'],
                linewidth=spectra_figure.MODEL_WIDTH, linestyle='-' if broad else COLORS['narrow_style'], zorder=3)
    ax.plot(m['wavelength_obs'], m['lines'], color=COLORS['total'], linewidth=spectra_figure.MODEL_WIDTH, zorder=4)
    ax.axhline(0, color='0.7', linewidth=0.4, zorder=1)
    ax.set_xlim(low, high)
    top = residual.max()
    if FIT_OWN_SCALE:
        top = m[[c for c in m.columns if c.startswith(FIT_OWN_LINES[line])]].sum(axis=1).max() * 1.25 / 1.2
    ax.set_ylim(-0.1 * top, 1.2 * top)
    name_in_frame(ax, style.LIGHTCURVE_LABELS[line])


def stacked(fig, x0, y_top, width, heights, gaps=None, share=True):
    """Axes stacked top to bottom (gaps between them, inches), in inches from the page's bottom left."""
    W, H = fig.get_size_inches()
    gaps = gaps or [0] * (len(heights) - 1)
    axes, top = [], y_top
    for k, h in enumerate(heights):
        axes.append(fig.add_axes([x0 / W, (top - h) / H, width / W, h / H],
                                 sharex=axes[0] if axes and share else None))
        top -= h + (gaps[k] if k < len(gaps) else 0)
    return axes


def ticks(ax, side):
    style.add_tick_marks(ax, side, labelsize=style.TICK_FONTSIZE, length=2.5, minor=True, direction='in',
                         all_sides=True)


def label_axes(ax, text, side, span_to=None):
    """A y label on side, LABEL_OFFSET_IN from the axis, centred on ax (or on ax and span_to together)."""
    ax.set_ylabel(text, fontsize=YLABEL_FONTSIZE)
    ax.yaxis.set_label_position(side)
    position = ax.get_position()
    width_in = position.width * ax.figure.get_size_inches()[0]
    bottom = span_to.get_position().y0 if span_to is not None else position.y0
    y = ((position.y1 + bottom) / 2 - position.y0) / position.height
    x = -LABEL_OFFSET_IN / width_in if side == 'left' else 1 + LABEL_OFFSET_IN / width_in
    ax.yaxis.set_label_coords(x, y)
    ax.yaxis.label.set_va('bottom' if side == 'left' else 'top')


# %% =========================================================
# BLOCK AND PAGE
# ============================================================

def block_height():
    return TITLE_IN + LIGHTCURVE_ROW_IN + TIME_AXIS_IN + SPECTRUM_ROW_IN + WAVELENGTH_AXIS_IN


def block_width(fig_width=None, per_row=BLOCKS_PER_ROW):
    fig_width = fig_width or style.TEXTWIDTH_IN
    return (fig_width - BLOCK_GAP_IN * (per_row - 1)) / per_row


def draw_block(fig, x0, top, spec, lcs, time_range, wave_range, width):
    inner = width - 2 * SIDE_IN - INNER_GAP_IN
    x_left = x0 + SIDE_IN
    lc_width = inner / 2
    x_lc_right = x_left + lc_width + INNER_GAP_IN
    spec_width = inner * SPECTRUM_WIDTH_RATIO[0] / sum(SPECTRUM_WIDTH_RATIO)
    fit_width = inner - spec_width
    x_fit = x_left + spec_width + INNER_GAP_IN
    W, H = fig.get_size_inches()
    lc_top = top - TITLE_IN
    spec_top = lc_top - LIGHTCURVE_ROW_IN - TIME_AXIS_IN

    # --- light curves: continua left, lines right ---
    columns = []
    for x, names, side, span in ((x_left, CONTINUUM_CURVES, 'left', time_range),
                                 (x_lc_right, lcs['line_curves'], 'right', LINE_TIME_RANGE or time_range)):
        axes = stacked(fig, x, lc_top, lc_width, [LIGHTCURVE_ROW_IN / len(names)] * len(names))
        for ax, name in zip(axes, names):
            if name in lcs['curves']:
                plot_lightcurve(ax, name, lcs['curves'][name])
            ax.set_xlim(*span)
            ticks(ax, side)
            inside_ticks(ax, n=3)
            ax.tick_params(labelbottom=ax is axes[-1])
        axes[-1].xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(TIME_TICK_STEP))
        axes[-1].xaxis.set_minor_locator(matplotlib.ticker.AutoMinorLocator(4))
        columns.append(axes)
    label_axes(columns[0][0], FLUX_DENSITY_LABEL, 'left', span_to=columns[0][-1])
    label_axes(columns[1][0], LINE_FLUX_LABEL, 'right', span_to=columns[1][-1])
    fig.text((x_left + inner / 2) / W, (lc_top - LIGHTCURVE_ROW_IN - AXIS_TITLE_BELOW_IN) / H,
             f'HJD - {style.HJD_OFFSET} [d]', ha='center', va='top', fontsize=AXIS_TITLE_FONTSIZE)
    fig.text((x_left + inner / 2) / W, (top - TITLE_IN + 0.04) / H, style.source_name(spec['name']), ha='center',
             va='bottom', fontsize=style.FONTSIZE)

    # --- mean and rms spectrum (wide), Hβ / Hα fits (narrow) ---
    mean_height = SPECTRUM_ROW_IN * MEAN_RMS_RATIO[0] / sum(MEAN_RMS_RATIO)
    ax_mean, ax_rms = stacked(fig, x_left, spec_top, spec_width, [mean_height, SPECTRUM_ROW_IN - mean_height])
    plot_mean(ax_mean, spec)
    plot_rms(ax_rms, spec)
    name_in_frame(ax_mean, 'Mean')
    name_in_frame(ax_rms, 'RMS')
    for ax in (ax_mean, ax_rms):
        ax.set_xlim(*wave_range)
        ticks(ax, 'left')
        inside_ticks(ax)
    ax_mean.tick_params(labelbottom=False)
    label_axes(ax_mean, SPECTRUM_LABEL, 'left', span_to=ax_rms)
    ax_rms.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(6, prune='both'))

    fit_height = (SPECTRUM_ROW_IN - FIT_GAP_IN) / 2
    ax_hb, ax_ha = stacked(fig, x_fit, spec_top, fit_width, [fit_height, fit_height], gaps=[FIT_GAP_IN],
                           share=False)
    for ax, line in ((ax_hb, 'Hβ'), (ax_ha, 'Hα')):
        plot_line_fit(ax, spec, line)
        ticks(ax, 'right')
        inside_ticks(ax)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3, prune='both'))
    label_axes(ax_hb, LINE_PROFILE_LABEL, 'right', span_to=ax_ha)
    fig.text((x_left + inner / 2) / W, (spec_top - SPECTRUM_ROW_IN - AXIS_TITLE_BELOW_IN) / H,
             style.WAVELENGTH_LABEL, ha='center', va='top', fontsize=AXIS_TITLE_FONTSIZE)


def make_page(blocks, name, time_range, wave_range, W=style.TEXTWIDTH_IN, per_row=BLOCKS_PER_ROW):
    width = block_width(W, per_row)
    n_rows = int(np.ceil(len(blocks) / per_row))
    H = MARGIN_TOP_IN + n_rows * block_height() + (n_rows - 1) * ROW_GAP_IN + MARGIN_BOTTOM_IN
    fig = plt.figure(figsize=(W, H))
    for k, (spec, lcs) in enumerate(blocks):
        row, column = divmod(k, per_row)
        draw_block(fig, column * (width + BLOCK_GAP_IN), H - MARGIN_TOP_IN - row * (block_height() + ROW_GAP_IN),
                   spec, lcs, time_range, wave_range, width)
    style.save(fig, name)


def make(version, scheme='hits'):
    global LINE_TIME_RANGE, WINDOW_LABELS
    configure(version, scheme)
    v = VERSIONS[version]
    names = v['sources'] or [row['source'] for row in style.sources(CALIBRATION)]
    spectra = [load_spectra(source) for source in names]
    lightcurves = [load_lightcurves(source) for source in names]
    times = pd.concat([lc['time'] for data in lightcurves for name, lc in data['curves'].items()
                       if name in CONTINUUM_CURVES + LINE_CURVES])
    time_range = (times.min() - v['time_pad'], times.max() + v['time_pad'])
    # the line column over the spectra's nights only
    nights = pd.concat([lc['time'] for data in lightcurves for name, lc in data['curves'].items()
                        if name in data['line_curves']])
    LINE_TIME_RANGE = (nights.min() - v['line_time_pad'], nights.max() + v['line_time_pad'])
    wave_range = (max(s['wave'].min() for s in spectra), min(s['wave'].max() for s in spectra))

    blocks = []
    for spec, lcs in zip(spectra, lightcurves):
        if spec['name'] not in v['standalone']:
            blocks.append((spec, lcs))
            continue
        # one column wide, the line column over the source's own nights, the windows named
        shared_line_times = LINE_TIME_RANGE
        own = pd.concat([lcs['curves'][c]['time'] for c in lcs['line_curves'] if c in lcs['curves']])
        LINE_TIME_RANGE = (own.min() - v['line_time_pad'], own.max() + v['line_time_pad'])
        WINDOW_LABELS = True
        make_page([(spec, lcs)], f"spectrum_and_lightcurves_{v['name']}_{spec['name'].replace(' ', '').lower()}",
                  time_range, wave_range, W=style.COLUMNWIDTH_CM * style.CM, per_row=1)
        LINE_TIME_RANGE, WINDOW_LABELS = shared_line_times, False
    for page, start in enumerate(range(0, len(blocks), SOURCES_PER_PAGE), start=1):
        make_page(blocks[start:start + SOURCES_PER_PAGE], f"spectrum_and_lightcurves_{v['name']}_p{page}",
                  time_range, wave_range)


if __name__ == '__main__':
    for version in sys.argv[1:] or VERSIONS:
        make(version)
