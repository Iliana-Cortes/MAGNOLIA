"""
Shared by the figure scripts: where the data and results are, the paper's style and palettes, and the readers.

The figures read data/ (light curves, spectra, spectral models, windows, filters, literature lags) and the
results of the fits: results/ (the paper's), or the folder in MAGNOLIA_PAPER_RESULTS (reproduce_all.py sets it to
its own). They are written to MAGNOLIA_PAPER_FIGURES (default: output/figures/).

Inside the figure scripts the light curves have the names of the paper's analysis: Hβ, Hα, V, B5100 (the
5100 Å band, F5100 in data/), B1, B2, B3 (M1, M2, M3 in data/); PUBLIC maps them to the names of data/.
"""
import os
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PAPER = Path(__file__).resolve().parents[1]
DATA = PAPER / 'data'
RESULTS = Path(os.environ.get('MAGNOLIA_PAPER_RESULTS', PAPER / 'results'))
OUTPUT = Path(os.environ.get('MAGNOLIA_PAPER_FIGURES', PAPER / 'output' / 'figures'))


# %% =========================================================
# PALETTES
# ============================================================

# The magnolia palette: fixed colors by name
MAGNOLIA = {
    'blush': '#F2CFC7', 'gold': '#D4A62A', 'rose': '#DC8F82', 'tan': '#B39F7C', 'olive': '#8A944C',
    'rosewood': '#9A675B', 'deep_leaf': '#3F5A2E',
}
# The HITS palette (full tones) and its tints (tone % -> color)
HITS = {'dark_blue': '#003063', 'cyan': '#0088c2', 'signal_blue': '#004f9f', 'magenta': '#c3006b',
        'yellow': '#ffcc00', 'green': '#019050'}
TINTS = {
    'cyan': {100: '#0088c2', 60: '#55b4dc', 40: '#98cde9', 20: '#cee6f5'},
    'magenta': {100: '#c3006b', 60: '#da7da6', 40: '#e7abc7', 20: '#f3d6e5'},
    'yellow': {100: '#ffcc00', 60: '#ffe07d', 40: '#ffeaad', 20: '#fff5d8'},
    'green': {100: '#019050', 60: '#89b77a', 40: '#b2cfa6', 20: '#d9e7d3'},
}


# %% =========================================================
# STYLE
# ============================================================

# The A&A \textwidth and \linewidth: every text prints at its set size
TEXTWIDTH_CM = 18.39738
COLUMNWIDTH_CM = 8.99872
CM = 1 / 2.54
TEXTWIDTH_IN = TEXTWIDTH_CM * CM

FONTSIZE = 9
LEGEND_FONTSIZE = 7
FONTSIZE_YLABEL = 8
TICK_FONTSIZE = 7

plt.rcParams.update({
    # the colours of seaborn's 'whitegrid' style (without its grid), as the paper's figures were made
    'text.color': '.15', 'axes.labelcolor': '.15', 'xtick.color': '.15', 'ytick.color': '.15',
    'axes.edgecolor': '.8', 'axes.axisbelow': True, 'lines.solid_capstyle': 'round',
    'patch.edgecolor': 'w', 'patch.force_edgecolor': True, 'xtick.bottom': False, 'ytick.left': False,
    'font.family': 'STIXGeneral',
    'mathtext.fontset': 'stix',
    'font.size': FONTSIZE,
    'axes.grid': False,
    'axes.prop_cycle': plt.cycler(color=list(MAGNOLIA.values())),
})

# No usetex: a no-break space, not LaTeX's '~'
SOURCE_NAMES = {'MCG -06-30-15': 'MCG\u00a0$-$06-30-15'}


def source_name(name):
    """A source's name as printed in the figures."""
    return SOURCE_NAMES.get(name, name)


SPEC_FLUX_LABEL = r'$\mathcal{F}_\lambda$ [$10^{-15}$ erg s$^{-1}$ cm$^{-2}$ $\mathrm{\AA}^{-1}$]'
LINE_FLUX_LABEL = r'$F$ [$10^{-13}$ erg s$^{-1}$ cm$^{-2}$]'
# Line fluxes are in 1e-15 erg/s/cm2 in data/, plotted in 1e-13
LINE_PLOT_SCALE = 1e-2
HJD_OFFSET = 2454000
WAVELENGTH_LABEL = r'Observed wavelength [$\mathrm{\AA}$]'

LIGHTCURVE_COLORS = {
    'Hβ': MAGNOLIA['olive'], 'Hα': MAGNOLIA['rosewood'], 'V': MAGNOLIA['gold'], 'B5100': MAGNOLIA['tan'],
    'B1': MAGNOLIA['rosewood'], 'B2': MAGNOLIA['gold'], 'B3': MAGNOLIA['olive'],
}
BAND_LABELS = {'B': r'$B$', 'V': r'$V$', 'B1': r'$M1$', 'B2': r'$M2$', 'B3': r'$M3$'}
LIGHTCURVE_LABELS = {'Hβ': r'H$\beta$', 'Hα': r'H$\alpha$', 'B5100': r'5100 $\mathrm{\AA}$',
                     'Hβ_model': r'H$\beta$ model', 'Hα_model': r'H$\alpha$ model', **BAND_LABELS}


def add_tick_marks(ax, y_side='left', labelsize=None, length=3, minor=False, direction='out', all_sides=False):
    """
    Tick marks on the x axis and on the y axis on y_side (only it labelled; x labels at the bottom).
    minor: minor ticks too; direction 'in': into the axes; all_sides: marks (no labels) on all four sides.
    """
    ax.set_axisbelow(False)  # ticks above shaded windows, fills and curves
    other_y_side = 'right' if y_side == 'left' else 'left'
    kwargs = dict(bottom=True, top=all_sides, left=all_sides or y_side == 'left',
                  right=all_sides or y_side == 'right', direction=direction, length=length, width=0.8,
                  labeltop=False)
    kwargs[f'label{y_side}'] = True
    kwargs[f'label{other_y_side}'] = False
    if labelsize is not None:
        kwargs['labelsize'] = labelsize
    ax.tick_params(**kwargs)
    if minor:
        ax.minorticks_on()
        ax.tick_params(which='minor', bottom=True, top=all_sides, left=all_sides or y_side == 'left',
                       right=all_sides or y_side == 'right', direction=direction, length=length * 0.5, width=0.6)


def paper_ticks(ax):
    """Inward ticks on all four sides, minor ticks, TICK_FONTSIZE numbers."""
    add_tick_marks(ax, 'left', labelsize=TICK_FONTSIZE, length=2.5, minor=True, direction='in', all_sides=True)


def save(fig, name, dpi=120):
    """Write OUTPUT/<name>.pdf."""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    out = OUTPUT / f'{name}.pdf'
    fig.savefig(out, transparent=True, dpi=dpi)
    plt.close(fig)
    print(f'    {out}')
    return out


# %% =========================================================
# DATA
# ============================================================

# The light curves: the names here -> data/
PUBLIC = {'Hβ': 'Hbeta', 'Hα': 'Halpha', 'V': 'V', 'B5100': 'F5100', 'B1': 'M1', 'B2': 'M2', 'B3': 'M3'}
LINES = ('Hβ', 'Hα')
# The configurations: the names here -> data/fits.csv
CONFIGURATION_NAMES = {'lines_vs_V': 'line vs V', 'lines_vs_B5100': 'line vs 5100', 'B1B3_vs_B2': 'M1/M3 vs M2'}


def read(path):
    return pd.read_csv(path, comment='#', float_precision='round_trip')


FITS = read(DATA / 'fits.csv')
SOURCES = read(DATA / 'sources.csv')
FILTERS = read(DATA / 'filters.csv')
LINE_WINDOWS = read(DATA / 'line_windows.csv')
LITERATURE_LAGS = read(DATA / 'literature_lags.csv')


def sources(calibration='observed'):
    """The sources of a calibration ('observed', 'recalibrated'), in the order of the paper: rows of sources.csv."""
    return [row for _, row in SOURCES[SOURCES['calibration'] == calibration].iterrows()]


def source_row(name, calibration='observed'):
    return SOURCES[(SOURCES['calibration'] == calibration) & (SOURCES['source'] == name)].iloc[0]


def fit(calibration, source, line, configuration):
    """The row of data/fits.csv of one fit (line: Hβ / Hα; configuration: lines_vs_V, ...), or None."""
    rows = FITS[(FITS['calibration'] == calibration) & (FITS['source'] == source)
                & (FITS['line'] == PUBLIC[line]) & (FITS['configuration'] == CONFIGURATION_NAMES[configuration])]
    return rows.iloc[0] if len(rows) else None


def fit_table(row):
    """The data file of a fit (data/<calibration>/fits/...): lightcurve, role, HJD, flux, error."""
    return read(DATA / row['file'])


def result_base(row):
    """<results>/<calibration>/<source>/<responding>_vs_<driving> of a fit."""
    return RESULTS / row['file'].replace('/fits/', '/').removesuffix('.csv')


def posterior(row):
    """The delay posterior of a fit: delay_obs, delay_rest, probability."""
    return read(f'{result_base(row)}_posterior.csv')


def iccf(row):
    """The ICCF of a fit: its curve (lag_obs, lag_rest, r) and its row of <results>/summary.csv."""
    summary = read(RESULTS / 'summary.csv').set_index('file')
    return read(f'{result_base(row)}_iccf.csv'), summary.loc[row['file']]


def lightcurves(calibration, source):
    """The light-curve file of a source (data/<calibration>/lightcurves/)."""
    return read(DATA / calibration / 'lightcurves' / f'{source_row(source, calibration)["file"]}.csv')


def spectra(calibration, source):
    """{'wave', 'mean', 'rms'} of a source (data/<calibration>/spectra/)."""
    stem = DATA / calibration / 'spectra' / source_row(source, calibration)['file']
    mean, rms = read(f'{stem}_mean.csv'), read(f'{stem}_rms.csv')
    if not np.array_equal(mean['wavelength'], rms['wavelength']):
        raise ValueError(f'{source}: mean and rms on different wavelengths')
    return {'wave': mean['wavelength'].to_numpy(), 'mean': mean['flux'].to_numpy(), 'rms': rms['flux'].to_numpy()}


def spectral_model(calibration, source):
    """The fit of the mean spectrum, every part (data/<calibration>/spectral_models/<source>_model.csv)."""
    return read(DATA / calibration / 'spectral_models' / f'{source_row(source, calibration)["file"]}_model.csv')


def line_windows(source):
    """{Hβ / Hα: (line_min, line_max)} of a source, observed frame."""
    rows = LINE_WINDOWS[LINE_WINDOWS['source'] == source]
    names = {v: k for k, v in PUBLIC.items()}
    return {names[r['line']]: (r['line_min'], r['line_max']) for _, r in rows.iterrows()}


def band_filter(name, source=None):
    """The row of data/filters.csv of a band (B1-B3: one for all; B5100: the source's)."""
    rows = FILTERS[(FILTERS['filter'] == PUBLIC[name]) & FILTERS['source'].isin(['all', source])]
    return rows.iloc[0] if len(rows) else None


def literature_lag(source, line, calibration='observed'):
    """(value, lower, upper) rest frame of a published lag (data/literature_lags.csv), or None."""
    rows = LITERATURE_LAGS[(LITERATURE_LAGS['source'] == source) & (LITERATURE_LAGS['line'] == PUBLIC[line])
                           & (LITERATURE_LAGS['calibration'] == calibration)]
    return None if rows.empty else tuple(rows[['tau_rest', 'lower_rest', 'upper_rest']].iloc[-1])
