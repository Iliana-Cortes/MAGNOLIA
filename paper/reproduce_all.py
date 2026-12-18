"""
Reproduce the results and figures of the MAGNOLIA LAMP 2008 paper (Cortés et al., in prep.).

    python reproduce_all.py                    every fit (GP + ICCF), compared with the paper, then the figures
    python reproduce_all.py --figures-only     the figures from the precomputed results (results/), ~1 min
    python reproduce_all.py --only "Arp 151"   the fits of one source (a name, or a data/.../fits/ file)
    python reproduce_all.py --quick            coarse grids: a test that everything runs (minutes), not the result

Each fit of data/fits.csv is run with MAGNOLIA from its data file (data/<calibration>/fits/), the spectral model,
the filters and the line windows. Its posterior and ICCF are written to <output>/results/ in the format of
results/, and compared with the paper's (results/): the largest difference of the posterior, and of the GP and ICCF
summaries, in <output>/comparison.csv. Fits already in <output> are not run again (--overwrite runs them again), so
an interrupted run can be resumed. The figures (<output>/figures/) are made from the new results; with
--figures-only from results/.
"""
import os

# one thread per process: the grid is parallel over its points (joblib); threaded linear algebra in every
# worker would only compete for the same cores
for _variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_variable, '1')

import argparse  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = HERE / 'data'
RESULTS = HERE / 'results'
LINES = {'Hbeta': 'Hβ', 'Halpha': 'Hα'}
FIGURES = ['time_delays.py', 'lightcurves.py', 'overview.py', 'spectra.py', 'recalibrated_lines.py',
           'passbands.py']
# A difference above these is reported (posterior: per grid point; summaries: days)
TOLERANCE_PROBABILITY = 1e-6
TOLERANCE_DAYS = 1e-3


def read(path):
    return pd.read_csv(path, comment='#', float_precision='round_trip')


def load_fit(row, data=DATA):
    """(spectral model, [driving, responding] LightCurves, reference line, delays, length scales, fit table)."""
    import magnolia

    calibration, source = row['calibration'], row['source']
    path = data / row['file']
    stem = path.parent.name
    model = magnolia.SpectralModel.from_csv(data / calibration / 'spectral_models' / f'{stem}_components.csv')
    table = read(path)
    filters = read(data / 'filters.csv')
    windows = read(data / 'line_windows.csv')

    def lightcurve(name):
        t = table[table['lightcurve'] == name]
        if name == 'V':           # the published photometry, with its published errors
            return magnolia.LightCurve(t['HJD'], t['flux'], t['error'], name='V',
                                       filter=magnolia.builtin_filter('V'), errors='published')
        if name in LINES:
            if calibration == 'recalibrated':       # the line's whole flux (its Gaussians): no windows
                return magnolia.LightCurve(t['HJD'], t['flux'], line=LINES[name], errors='nightly')
            w = windows[(windows['source'] == source) & (windows['line'] == name)].iloc[0]
            line_windows = magnolia.LineWindows([(w['continuum1_min'], w['continuum1_max']),
                                                 (w['continuum2_min'], w['continuum2_max'])],
                                                (w['line_min'], w['line_max']))
            return magnolia.LightCurve(t['HJD'], t['flux'], line=LINES[name], windows=line_windows, errors='nightly')
        f = filters[(filters['filter'] == name) & filters['source'].isin(['all', source])].iloc[0]
        return magnolia.LightCurve(t['HJD'], t['flux'], name=name, errors='nightly',
                                   filter=magnolia.supergaussian_filter(name, f['center'], f['fwhm']))

    lightcurves = [lightcurve(row['driving']), lightcurve(row['responding'])]
    reference = LINES.get(row['reference_line']) if isinstance(row['reference_line'], str) else None
    delays = magnolia.grid.delay_grid(row['delay_max_obs'], row['delay_min_obs'], row['delay_points'])
    length_scales = magnolia.grid.length_scale_grid(row['length_scale_min'], row['length_scale_max'],
                                                    row['length_scale_points'])
    return model, lightcurves, reference, delays, length_scales, table


def run_fit(row, redshift, n_jobs, quick):
    """The GP posterior and the ICCF of one fit, as the files of results/."""
    import magnolia

    model, lightcurves, reference, delays, length_scales, table = load_fit(row)
    if quick:
        delays, length_scales = delays[::5], length_scales[::10]
    result = magnolia.fit(model, lightcurves, reference_line=reference, delays=delays,
                          length_scales=length_scales, n_jobs=n_jobs)
    posterior = pd.DataFrame({'delay_obs': result.posterior['delay'], 'delay_rest': result.posterior['delay_rest'],
                              'probability': result.posterior['probability']})
    # the errors the GP estimated must be those of the data file
    error_difference = max(
        float(np.max(np.abs(err / table.loc[table['role'] == role, 'error'].to_numpy() - 1)))
        for err, role in zip(result.errors, ('driving', 'responding')))

    # ICCF: the two light curves with the errors of the data file, the paper's settings
    n_lags = int(round((row['iccf_lag_max_obs'] - row['iccf_lag_min_obs']) / row['iccf_lag_step_obs'])) + 1
    lags = np.linspace(row['iccf_lag_min_obs'], row['iccf_lag_max_obs'], n_lags)
    d, r = (table[table['role'] == role] for role in ('driving', 'responding'))
    iccf = magnolia.iccf.iccf_fr_rss(d['HJD'].to_numpy(), d['flux'].to_numpy(), d['error'].to_numpy(),
                                     r['HJD'].to_numpy(), r['flux'].to_numpy(), r['error'].to_numpy(), lags,
                                     n_realisations=20 if quick else int(row['iccf_realisations']),
                                     centroid_fraction=row['iccf_centroid_fraction'], seed=int(row['iccf_seed']))
    curve = pd.DataFrame({'lag_obs': lags, 'lag_rest': lags / (1 + redshift), 'r': iccf['r']})
    s = result.summary['rest']
    summary = {'gp_mode_rest': s['mode'], 'gp_median_rest': s['median'], 'gp_p16_rest': s['p16'],
               'gp_p84_rest': s['p84'], 'iccf_r_max': iccf['r_max'],
               **{f'iccf_{kind}_{part}_rest': iccf[f'{kind}_{part}'] / (1 + redshift)
                  for kind in ('centroid', 'peak') for part in ('median', 'low', 'high')},
               'iccf_n_kept': iccf['n_kept'], 'error_difference': error_difference}
    return posterior, curve, summary


def result_base(results, file):
    """results/<calibration>/<source>/<responding>_vs_<driving> of data/<calibration>/fits/<source>/<...>.csv."""
    return results / file.replace('/fits/', '/').removesuffix('.csv')


def compare(row, posterior, curve, summary, paper):
    """Largest differences to the paper's results of one fit."""
    base = result_base(RESULTS, row['file'])
    paper_posterior = read(f'{base}_posterior.csv')
    paper_curve = read(f'{base}_iccf.csv')
    same_grid = len(paper_posterior) == len(posterior) and np.allclose(paper_posterior['delay_obs'],
                                                                       posterior['delay_obs'])
    out = {'file': row['file'],
           'posterior_max_difference': (float(np.max(np.abs(posterior['probability'] - paper_posterior['probability'])))
                                        if same_grid else np.nan),
           'iccf_r_max_difference': (float(np.max(np.abs(curve['r'] - paper_curve['r'])))
                                     if len(curve) == len(paper_curve) else np.nan)}
    for key in ('gp_mode_rest', 'gp_median_rest', 'gp_p16_rest', 'gp_p84_rest', 'iccf_r_max',
                'iccf_centroid_median_rest', 'iccf_centroid_low_rest', 'iccf_centroid_high_rest'):
        out[f'{key}_paper'] = paper[key]
        out[f'{key}_difference'] = summary[key] - paper[key]
    out['error_difference'] = summary['error_difference']
    days = [abs(out[f'{k}_difference']) for k in ('gp_mode_rest', 'gp_median_rest', 'gp_p16_rest', 'gp_p84_rest',
                                                  'iccf_centroid_median_rest', 'iccf_centroid_low_rest',
                                                  'iccf_centroid_high_rest')]
    out['same_as_paper'] = bool(same_grid and out['posterior_max_difference'] < TOLERANCE_PROBABILITY
                                and max(days) < TOLERANCE_DAYS and out['iccf_r_max_difference'] < 1e-6)
    return out


def make_figures(results, output):
    """The figures of the paper (figures/*.py), from the results in results, into output."""
    output.mkdir(parents=True, exist_ok=True)
    environment = {**os.environ, 'MAGNOLIA_PAPER_RESULTS': str(results), 'MAGNOLIA_PAPER_FIGURES': str(output)}
    for script in FIGURES:
        print(f'  figures/{script}')
        subprocess.run([sys.executable, str(HERE / 'figures' / script)], check=True, env=environment)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--figures-only', action='store_true', help='the figures from the precomputed results/')
    parser.add_argument('--only', help='the fits of one source ("Arp 151") or one fit (a data/.../fits/ file)')
    parser.add_argument('--quick', action='store_true', help='coarse grids, 20 ICCF realisations: a test, not the result')
    parser.add_argument('--n-jobs', type=int, default=-1, help='parallel jobs per fit (default: all cores)')
    parser.add_argument('--output', type=Path, default=HERE / 'output', help='default: paper/output/')
    parser.add_argument('--overwrite', action='store_true', help='run again the fits already in the output')
    args = parser.parse_args()
    warnings.filterwarnings('ignore', module='magnolia')

    if args.figures_only:
        print(f'figures from {RESULTS} into {args.output / "figures"}')
        make_figures(RESULTS, args.output / 'figures')
        return

    fits = read(DATA / 'fits.csv')
    if args.only:
        only = args.only.replace(str(DATA) + os.sep, '').removeprefix('data/')
        fits = fits[(fits['source'] == args.only) | (fits['file'] == only)]
        if fits.empty:
            raise SystemExit(f'no fit of {args.only!r} in data/fits.csv')
    redshift = read(DATA / 'sources.csv').drop_duplicates('source').set_index('source')['z']
    paper = read(RESULTS / 'summary.csv').set_index('file')
    out_results = args.output / ('results_quick' if args.quick else 'results')
    print(f'{len(fits)} fits, results in {out_results}' + (' (--quick: coarse grids)' if args.quick else ''))

    rows, summaries, start = [], [], time.time()
    for k, row in enumerate(fits.to_dict('records'), start=1):
        base = result_base(out_results, row['file'])
        summary_file = Path(f'{base}_summary.csv')
        t0 = time.time()
        if summary_file.exists() and not args.overwrite:
            posterior, curve = read(f'{base}_posterior.csv'), read(f'{base}_iccf.csv')
            summary = read(summary_file).iloc[0].to_dict()
            note = 'done before'
        else:
            posterior, curve, summary = run_fit(row, redshift[row['source']], args.n_jobs, args.quick)
            base.parent.mkdir(parents=True, exist_ok=True)
            posterior.to_csv(f'{base}_posterior.csv', index=False)
            curve.to_csv(f'{base}_iccf.csv', index=False)
            pd.DataFrame([summary]).to_csv(summary_file, index=False)
            note = f'{time.time() - t0:.0f} s'
        summaries.append({key: row[key] for key in ('file', 'calibration', 'source', 'line', 'configuration')}
                         | {key: value for key, value in summary.items() if key != 'error_difference'})
        if args.quick:
            status = '(quick)'
        else:
            rows.append(compare(row, posterior, curve, summary, paper.loc[row['file']]))
            status = 'same as the paper' if rows[-1]['same_as_paper'] else 'DIFFERS from the paper'
        print(f'[{k}/{len(fits)}] {row["file"]:50s} GP median {summary["gp_median_rest"]:6.2f} d, '
              f'ICCF centroid {summary["iccf_centroid_median_rest"]:6.2f} d  {status}  ({note})', flush=True)

    print(f'{len(fits)} fits in {(time.time() - start) / 60:.1f} min')
    pd.DataFrame(summaries).to_csv(out_results / 'summary.csv', index=False)
    if rows:
        comparison = pd.DataFrame(rows)
        comparison.to_csv(args.output / 'comparison.csv', index=False)
        n_same = int(comparison['same_as_paper'].sum())
        print(f'{n_same} of {len(comparison)} fits as the paper (posterior to {TOLERANCE_PROBABILITY:g} per grid '
              f'point; GP and ICCF summaries to {TOLERANCE_DAYS:g} d): {args.output / "comparison.csv"}')

    if args.only and len(fits) < len(read(DATA / 'fits.csv')):
        print('--only: no figures (they need every fit; --figures-only makes them from results/)')
        return
    print(f'figures into {args.output / "figures"}')
    make_figures(out_results, args.output / ('figures_quick' if args.quick else 'figures'))


if __name__ == '__main__':
    main()
