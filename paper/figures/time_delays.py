"""
The time-delay figures of the paper: GP posteriors and ICCFs.

One block per source and line, two blocks per row. In a block, one row per configuration (the line against V,
against the 5100 Å band, M1 (Hβ) / M3 (Hα) against M2) and two columns, 3:1 wide:
  left   the GP delay posterior, marginalised over the length scale (results/.../*_posterior.csv); the interval
         and centroid of our ICCF (median and 15.87-84.13 percentiles of the FR/RSS realisations); in the V row the
         published LAMP ICCF centroid (Bentz et al.; data/literature_lags.csv) and, recalibrated, Hu et al. (2016)
  right  the ICCF r(delay) (results/.../*_iccf.csv)
Rest frame. Mrk 766 Hβ (fitted 0-30 d) is shown to 20 d observed, renormalised (DELAY_CUT_OBS).

Written (into MAGNOLIA_PAPER_FIGURES):
  time_delay_observed_nightly_mean_qsofit_arp151.pdf, _p1.pdf - _p3.pdf   every source, observed spectra
  time_delay_lines_lick_recalibrated_0_20.pdf                             the recalibrated lines, vs V
  time_delay_lines_lick_recalibrated_0_20_configurations.pdf              the same, every configuration
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as style  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402

# %% =========================================================
# CONFIGURATION
# ============================================================

CONFIGURATIONS = ['lines_vs_V', 'lines_vs_B5100', 'B1B3_vs_B2']
VERSIONS = {
    # every source, Hβ and Hα; one row of blocks per source
    'original': {'calibration': 'observed', 'name': 'observed_nightly_mean_qsofit', 'source_lines': None,
                 'configurations': CONFIGURATIONS},
    # the recalibrated lines, one block each, vs V only
    'recalibrated': {'calibration': 'recalibrated', 'name': 'lick_recalibrated_0_20',
                     'source_lines': [('MCG -06-30-15', 'Hβ'), ('MCG -06-30-15', 'Hα'),
                                      ('Mrk 290', 'Hβ'), ('Mrk 202', 'Hα')],
                     'configurations': ['lines_vs_V']},
}
VERSIONS['recalibrated_all'] = {**VERSIONS['recalibrated'], 'name': 'lick_recalibrated_0_20_configurations',
                                'configurations': CONFIGURATIONS}

# 'original': these sources a figure each, the others PAGE_SPLIT per page
STANDALONE = ['Arp 151']
PAGE_SPLIT = (4, 4, 4)

FONTSIZE = 9
# A block, cm: the name above it | one row per configuration | the lag numbers and title
NAME_CM = 0.45
PANEL_CM = 1.25
XAXIS_CM = 0.85
ROW_GAP_CM = 0.25
BLOCK_GAP_IN = 0.15
# Horizontal, inches: π label + numbers | GP | gap | ICCF | r numbers + label
SIDE_LEFT_IN = 0.50
SIDE_RIGHT_IN = 0.30
INNER_GAP_IN = 0.10
WIDTH_RATIO = (3, 1)
MARGIN_IN = 0.05
# points between a row name and the curve below it
CLEAR_PT = 3
# top of each probability axis, times the curve's maximum
YLIM_FACTOR = 1.15

# HITS palette: GP magenta; LAMP interval 40% yellow (line yellow); our ICCF interval 40% green (centroid dark
# blue); Hu et al. cyan; the ICCF curve grey
GP_COLOR = style.HITS['magenta']
GP_FILL_ALPHA = 0.35
LICK_COLOR = style.TINTS['yellow'][40]
LICK_LINE_COLOR = style.HITS['yellow']
LICK_ALPHA = 0.45
ICCF_SPAN_COLOR = style.TINTS['green'][40]
ICCF_SPAN_ALPHA = 0.45
ICCF_LINE_COLOR = style.HITS['dark_blue']
ICCF_COLOR = 'grey'
OTHER_LAG_COLOR = style.HITS['cyan']

PROBABILITY_LABEL = r'$\pi_i$'
TITLES = {
    'lines_vs_V': {'Hβ': r'H$\beta$–$V$', 'Hα': r'H$\alpha$–$V$'},
    'lines_vs_B5100': {'Hβ': r'H$\beta$–5100 $\mathrm{\AA}$', 'Hα': r'H$\alpha$–5100 $\mathrm{\AA}$'},
    'B1B3_vs_B2': {'Hβ': r'$M1$–$M2$', 'Hα': r'$M3$–$M2$'},
}
LICK_CONFIGURATION = 'lines_vs_V'
# Posteriors cut at an observed delay and renormalised: Mrk 766 Hβ (0-30 d) shown over 0-20 d
DELAY_CUT_OBS = {('observed', 'Mrk 766', 'Hβ'): 20}


# %% =========================================================
# DATA
# ============================================================

def distribution(calibration, source, line, configuration):
    """The posterior of a fit (cut at DELAY_CUT_OBS, renormalised), or None."""
    row = style.fit(calibration, source, line, configuration)
    if row is None:
        return None
    d = style.posterior(row)
    cut = DELAY_CUT_OBS.get((calibration, source, line))
    if cut is not None:
        d = d[d['delay_obs'] <= cut + 1e-9].copy()
        d['probability'] /= d['probability'].sum()
    return d


def delay_max(calibration, source, line, configurations):
    """End of the delay grid, rest frame, rounded up to whole days."""
    ends = [d['delay_rest'].max() for c in configurations
            if (d := distribution(calibration, source, line, c)) is not None]
    return float(np.ceil(max(ends))) if ends else 20.0


# %% =========================================================
# PANELS
# ============================================================

def add_tick_marks(ax):
    ax.set_axisbelow(False)
    ax.tick_params(bottom=True, top=True, left=True, right=True, direction='in', length=3, width=0.8,
                   labeltop=False, labelright=False, labelsize=FONTSIZE)
    ax.minorticks_on()
    ax.tick_params(which='minor', bottom=True, top=True, left=True, right=True, direction='in',
                   length=1.5, width=0.6)


def draw_fit(ax_gp, ax_iccf, calibration, source, line, configuration):
    d = distribution(calibration, source, line, configuration)
    if d is None:
        ax_gp.text(0.5, 0.5, 'not fitted', transform=ax_gp.transAxes, ha='center', va='center',
                   fontsize=FONTSIZE, color='grey')
        for ax in (ax_gp, ax_iccf):
            ax.tick_params(labelleft=False)
        return None
    probability = d['probability'].to_numpy()

    if configuration == LICK_CONFIGURATION:
        lick = style.literature_lag(source, line, 'observed')
        if lick is not None:
            value, lower, upper = lick
            ax_gp.axvspan(lower, upper, color=LICK_COLOR, alpha=LICK_ALPHA, linewidth=0, zorder=0.5)
            ax_gp.axvline(value, color=LICK_LINE_COLOR, linestyle=':', linewidth=1.1)
        other = style.literature_lag(source, line, 'recalibrated') if calibration == 'recalibrated' else None
        if other is not None:
            peak, lower, upper = other
            ax_gp.axvspan(lower, upper, color=OTHER_LAG_COLOR, alpha=0.15, linewidth=0)
            ax_gp.axvline(peak, color=OTHER_LAG_COLOR, linestyle='--', linewidth=1.1)

    ax_gp.fill_between(d['delay_rest'], probability, color=GP_COLOR, alpha=GP_FILL_ALPHA, linewidth=0, zorder=3)
    ax_gp.plot(d['delay_rest'], probability, color=GP_COLOR, linewidth=1.0, zorder=4)
    ax_gp.set_ylim(0, YLIM_FACTOR * probability.max())

    curve, summary = style.iccf(style.fit(calibration, source, line, configuration))
    centroid, low, high = (summary[f'iccf_centroid_{kind}_rest'] for kind in ('median', 'low', 'high'))
    ax_gp.axvspan(low, high, color=ICCF_SPAN_COLOR, alpha=ICCF_SPAN_ALPHA, linewidth=0, zorder=0)
    ax_gp.axvline(centroid, color=ICCF_LINE_COLOR, linestyle=':', linewidth=1.1)
    ax_iccf.plot(curve['lag_rest'], curve['r'], color=ICCF_COLOR, linewidth=0.9)
    return d


def make_room(ax, label, d):
    """Raise the top of ax until the posterior under the row name stays CLEAR_PT below it."""
    if d is None:
        return
    renderer = ax.figure.canvas.get_renderer()
    box = label.get_window_extent(renderer)
    pad = CLEAR_PT * ax.figure.dpi / 72
    inverse = ax.transData.inverted()
    x0 = inverse.transform((box.x0 - pad, box.y0))[0]
    x1 = inverse.transform((box.x1 + pad, box.y0))[0]
    delays = d['delay_rest']
    under = d.loc[(delays >= x0) & (delays <= x1), 'probability'].max()
    if not np.isfinite(under):
        return
    frame = ax.get_window_extent(renderer)
    fraction = (box.y0 - pad - frame.y0) / frame.height
    low, high = ax.get_ylim()
    if fraction < 0.2:
        return
    if under > low + fraction * (high - low):
        ax.set_ylim(low, low + (under - low) / fraction)


# %% =========================================================
# PAGES
# ============================================================

def block_height(configurations):
    return (NAME_CM + len(configurations) * PANEL_CM + XAXIS_CM) * style.CM


def draw_block(fig, x0, top, width, calibration, source, line, configurations, name=True):
    """One source and line: a row per configuration, GP (left) and ICCF (right); x0, top, width in inches."""
    W, H = fig.get_size_inches()
    inner = width - SIDE_LEFT_IN - SIDE_RIGHT_IN - INNER_GAP_IN
    gp_width = inner * WIDTH_RATIO[0] / sum(WIDTH_RATIO)
    iccf_width = inner - gp_width
    x_gp = x0 + SIDE_LEFT_IN
    x_iccf = x_gp + gp_width + INNER_GAP_IN
    panels_top = top - NAME_CM * style.CM
    panel = PANEL_CM * style.CM
    end = delay_max(calibration, source, line, configurations)

    gp_axes, iccf_axes = [], []
    for k, configuration in enumerate(configurations):
        y = panels_top - (k + 1) * panel
        ax_gp = fig.add_axes([x_gp / W, y / H, gp_width / W, panel / H], sharex=gp_axes[0] if gp_axes else None)
        ax_iccf = fig.add_axes([x_iccf / W, y / H, iccf_width / W, panel / H],
                               sharex=iccf_axes[0] if iccf_axes else None)
        for ax in (ax_gp, ax_iccf):
            add_tick_marks(ax)
            ax.set_xlim(0, end)
        d = draw_fit(ax_gp, ax_iccf, calibration, source, line, configuration)

        ax_gp.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3, prune='lower'))
        ax_gp.yaxis.set_minor_locator(matplotlib.ticker.AutoMinorLocator(2))
        label = ax_gp.text(0.03, 0.93, TITLES[configuration][line], transform=ax_gp.transAxes, ha='left',
                           va='top', fontsize=FONTSIZE - 1.5, zorder=5)
        make_room(ax_gp, label, d)

        ax_iccf.set_ylim(-0.6, 1.1)
        ax_iccf.set_yticks([0, 1])
        ax_iccf.yaxis.set_minor_locator(matplotlib.ticker.FixedLocator([-0.5, 0.5]))
        ax_iccf.tick_params(labelleft=False, labelright=True)
        ax_iccf.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(10))
        last = k == len(configurations) - 1
        for ax in (ax_gp, ax_iccf):
            ax.tick_params(labelbottom=last, labelsize=FONTSIZE - 1)
        gp_axes.append(ax_gp)
        iccf_axes.append(ax_iccf)

    middle = len(configurations) // 2
    gp_axes[middle].set_ylabel(PROBABILITY_LABEL, fontsize=FONTSIZE)
    iccf_axes[middle].set_ylabel(r'$r$', fontsize=FONTSIZE)
    iccf_axes[middle].yaxis.set_label_position('right')
    if name:
        fig.text((x_gp + gp_width / 2) / W, (panels_top + 0.04) / H, style.source_name(source), ha='center',
                 va='bottom', fontsize=FONTSIZE)
    fig.text((x_gp + inner / 2 + INNER_GAP_IN / 2) / W, (panels_top - len(configurations) * panel - 0.22) / H,
             r'Rest-frame lag $\Delta\tau$ [d]', ha='center', va='top', fontsize=FONTSIZE - 0.5)


def make_page(calibration, page_sources, lines, configurations, name, row_names=None):
    """Blocks two per row; row_names: one name per row, centred above it (None: each block its own)."""
    W = style.TEXTWIDTH_IN
    width = (W - BLOCK_GAP_IN) / 2
    height = block_height(configurations)
    n_rows = int(np.ceil(len(page_sources) / 2))
    H = 2 * MARGIN_IN + n_rows * height + (n_rows - 1) * ROW_GAP_CM * style.CM
    fig = plt.figure(figsize=(W, H))
    for k, (source, line) in enumerate(zip(page_sources, lines)):
        row, column = divmod(k, 2)
        top = H - MARGIN_IN - row * (height + ROW_GAP_CM * style.CM)
        draw_block(fig, column * (width + BLOCK_GAP_IN), top, width, calibration, source, line, configurations,
                   name=row_names is None or row_names[row] is None)
        if row_names is not None and row_names[row] is not None and column == 0:
            fig.text(0.5, (top - NAME_CM * style.CM + 0.04) / H, style.source_name(row_names[row]), ha='center',
                     va='bottom', fontsize=FONTSIZE)
    style.save(fig, name)


def make(version):
    v = VERSIONS[version]
    calibration, configurations = v['calibration'], v['configurations']
    if v['source_lines'] is not None:
        names = [n for n, _ in v['source_lines']]
        # a row of one source (both its lines): its name once, centred
        row_names = [names[k] if names[k:k + 2] == [names[k]] * 2 else None for k in range(0, len(names), 2)]
        make_page(calibration, names, [line for _, line in v['source_lines']], configurations,
                  f'time_delay_lines_{v["name"]}', row_names=row_names)
        return

    sources = [row['source'] for row in style.sources(calibration)]
    alone = [s for s in sources if s in STANDALONE]
    sources = [s for s in sources if s not in STANDALONE]
    if sum(PAGE_SPLIT) != len(sources):
        raise ValueError(f'PAGE_SPLIT {PAGE_SPLIT} is not the {len(sources)} sources')

    def pairs(page_sources, name):
        make_page(calibration, [s for s in page_sources for _ in style.LINES],
                  [line for _ in page_sources for line in style.LINES], configurations, name,
                  row_names=list(page_sources))

    for source in alone:
        pairs([source], f"time_delay_{v['name']}_{source.replace(' ', '').lower()}")
    starts = np.cumsum((0,) + PAGE_SPLIT)
    for page, (a, b) in enumerate(zip(starts[:-1], starts[1:]), start=1):
        pairs(sources[a:b], f"time_delay_{v['name']}_p{page}")


if __name__ == '__main__':
    for version in sys.argv[1:] or VERSIONS:
        make(version)
