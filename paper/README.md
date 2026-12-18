# Reproducing the paper

This folder reproduces the time delays and figures of the MAGNOLIA LAMP 2008 paper (Cortés et al., in prep.):
90 Gaussian-process fits of 13 AGN and their ICCFs. It holds the data of every fit, the paper's results, and one
script that runs MAGNOLIA on all of them, compares the results with the paper's and makes the figures.

## Install

```
git clone https://github.com/Iliana-Cortes/MAGNOLIA.git
cd MAGNOLIA
pip install -e ".[plot]"        # MAGNOLIA and matplotlib; Python >= 3.10
cd paper
```

## Run

```
python reproduce_all.py                    # every fit, the comparison with the paper, the figures
python reproduce_all.py --figures-only     # the figures from the paper's results (results/), ~1 min
python reproduce_all.py --only "Arp 151"   # the six fits of one source (or one fit: a data/.../fits/ file)
python reproduce_all.py --quick            # coarse grids: checks that everything runs, in a few minutes
```

`--n-jobs N` sets the cores per fit (default: all). The output goes to `output/` (`--output` to change it):

- `output/results/`: the posterior and ICCF of each fit, in the format of `results/`;
- `output/comparison.csv`: per fit, the largest difference to the paper (posterior, GP and ICCF summaries)
  and `same_as_paper`;
- `output/figures/`: the figures.

A fit already in `output/results/` is not run again, so an interrupted run can be resumed (`--overwrite` runs
everything again).

**Run time.** The full run takes about 2 hours on 16 cores: each fit evaluates the likelihood on 10 000 grid
points (100 delays × 100 length scales), in parallel, and runs 1000 ICCF realisations. Arp 151's six fits took
9 minutes on 16 cores, and all six matched the paper: posterior to 3e-11 per grid point, summaries to 5e-5 d.

## Files

```
reproduce_all.py        runs every fit, compares with results/, makes the figures
data/                   the data of every fit; see data/README.md
  fits.csv                one row per fit: its data file, light curves, errors, grids, ICCF settings
  sources.csv             the 13 sources: redshift, coordinates, epochs
  filters.csv             the filters of the 5100 Å band (F5100) and the synthetic bands M1, M2, M3
  line_windows.csv        the windows of the Hβ and Hα light curves
  literature_lags.csv     the published lags shown in the figures
  observed/               the 13 sources, from the public LAMP 2008 spectra
  recalibrated/           MCG -06-30-15, Mrk 290 and Mrk 202, from [O III]-recalibrated spectra
    lightcurves/            per source: every light curve and its errors
    fits/                   per fit: the two light curves and the errors, exactly as fitted
    spectra/                mean and rms spectra
    spectral_models/        the model of the mean spectrum (the GP's input, and every part for the figures)
results/                the paper's results
  summary.csv             per fit: GP delay (mode, median, 16th and 84th percentiles) and ICCF (r_max,
                          centroid and peak with their intervals), rest frame, days
  <calibration>/<source>/<responding>_vs_<driving>_posterior.csv
                          the delay posterior, marginalised over the length scale: delay_obs, delay_rest,
                          probability (per grid point, summing to 1)
  <calibration>/<source>/<responding>_vs_<driving>_iccf.csv
                          the ICCF: lag_obs, lag_rest, r
figures/                one script per figure type (run by reproduce_all.py); common.py: paths, style, readers
```

The figures, in `output/figures/`:

| file | |
|---|---|
| `time_delay_observed_nightly_mean_qsofit_arp151.pdf`, `_p1`–`_p3` | GP posteriors and ICCFs, every source |
| `time_delay_lines_lick_recalibrated_0_20.pdf`, `_configurations.pdf` | the same, recalibrated lines |
| `spectrum_and_lightcurves_observed_nightly_mean_qsofit_arp151.pdf`, `_p1`–`_p3` | light curves and spectra, every source |
| `spectrum_and_lightcurves_lick_recalibrated_0_20_p1.pdf` | the same, recalibrated spectra |
| `lightcurves_observed_nightly_mean_qsofit_p1`–`_p3.pdf`, `lightcurves_lick_recalibrated_0_20_p1.pdf` | the light curves |
| `spectra_observed.pdf` | mean and rms spectra, passbands |
| `recalibrated_lines_lick_recalibrated_0_20.pdf` | the recalibrated lines |
| `arp151_mean_spectrum_passbands.pdf` | Arp 151 and the passbands |

To use the results without running anything, read `results/summary.csv` and the posterior files directly; for
example, `figures/time_delays.py` plots them.
