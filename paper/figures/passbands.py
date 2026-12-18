"""
Arp 151: the mean spectrum (observed frame) above the passbands of the continuum light curves - the synthetic M1,
M2, M3 (data/filters.csv), Johnson V (dashed) and Johnson B (dash-dotted; MAGNOLIA's built-in filters). Hβ,
[O III] 5007, 5100 Å and Hα marked at the source's redshift. One column wide, HITS palette.

Written (into MAGNOLIA_PAPER_FIGURES): arp151_mean_spectrum_passbands.pdf
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as style  # noqa: E402
import spectra as spectra_figure  # noqa: E402

import magnolia  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

SOURCE = 'Arp 151'
# The marked features: rest wavelength (Å), the side of the line their name is on
MARKS = {r'H$\beta$': (4861.33, 'left'), '[O III]': (5006.84, 'left'), r'5100 $\mathrm{\AA}$': (5100.0, 'right'),
         r'H$\alpha$': (6562.80, 'right')}
MARK_OFFSET = 25
MARK_COLOR = '0.35'
# HITS palette: the synthetic bands blue to red (60% green, yellow, magenta), V dashed green, B dash-dotted cyan
spectra_figure.BAND_COLORS = {'B1': style.TINTS['green'][60], 'B2': style.HITS['yellow'], 'B3': style.HITS['magenta']}
spectra_figure.V_COLOR = style.HITS['green']
B_COLOR = style.HITS['cyan']

MEAN_HEIGHT_IN = 1.55
FILTER_HEIGHT_IN = 0.85
MARGIN_LEFT_IN = 0.45
MARGIN_RIGHT_IN = 0.06
MARGIN_TOP_IN = 0.04
MARGIN_BOTTOM_IN = 0.40


if __name__ == '__main__':
    data = spectra_figure.source_data(SOURCE)
    wave_range = (data['wave'].min(), data['wave'].max())

    W = style.COLUMNWIDTH_CM * style.CM
    H = MARGIN_TOP_IN + MEAN_HEIGHT_IN + FILTER_HEIGHT_IN + MARGIN_BOTTOM_IN
    fig = plt.figure(figsize=(W, H))
    width = (W - MARGIN_LEFT_IN - MARGIN_RIGHT_IN) / W
    ax_mean = fig.add_axes([MARGIN_LEFT_IN / W, (MARGIN_BOTTOM_IN + FILTER_HEIGHT_IN) / H, width, MEAN_HEIGHT_IN / H])
    ax_filters = fig.add_axes([MARGIN_LEFT_IN / W, MARGIN_BOTTOM_IN / H, width, FILTER_HEIGHT_IN / H], sharex=ax_mean)

    ax_mean.plot(data['wave'], data['mean'], color=spectra_figure.DATA_COLOR, linewidth=spectra_figure.DATA_WIDTH)
    ax_mean.set_ylim(0, 1.1 * data['mean'].max())
    spectra_figure.plot_filters(ax_filters, wave_range)
    ax_filters.texts[-1].remove()     # its 'Transmission': the y label here
    b = magnolia.builtin_filter('B')
    ax_filters.plot(b.wavelength, b.transmission / b.transmission.max(), color=B_COLOR, linewidth=0.9,
                    linestyle='-.')
    # B peaks below the spectra: its name inside, at their start
    ax_filters.text(wave_range[0] + 60, 1.03, style.BAND_LABELS['B'], ha='left', va='bottom',
                    fontsize=style.LEGEND_FONTSIZE)

    for name, (rest, side) in MARKS.items():
        observed = rest * (1 + data['z'])
        ax_mean.axvline(observed, color=MARK_COLOR, linestyle=':', linewidth=0.8, zorder=0)
        ax_mean.text(observed + (MARK_OFFSET if side == 'right' else -MARK_OFFSET), 0.96, name,
                     transform=ax_mean.get_xaxis_transform(), rotation=90, ha='left' if side == 'right' else 'right',
                     va='top', fontsize=style.LEGEND_FONTSIZE + 0.5)

    for ax in (ax_mean, ax_filters):
        ax.set_xlim(*wave_range)
        style.paper_ticks(ax)
    ax_mean.tick_params(labelbottom=False)
    ax_mean.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4, prune='lower'))
    ax_filters.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(500))
    ax_mean.set_ylabel(style.SPEC_FLUX_LABEL, fontsize=style.FONTSIZE_YLABEL)
    ax_filters.set_ylabel('Transmission', fontsize=style.FONTSIZE_YLABEL)
    ax_filters.set_xlabel(style.WAVELENGTH_LABEL, fontsize=style.FONTSIZE)
    fig.align_ylabels([ax_mean, ax_filters])
    style.save(fig, 'arp151_mean_spectrum_passbands', dpi=150)
