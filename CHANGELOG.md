# Changelog

## 0.1.1

Adds a folder that reproduces the paper. The package code is the same as in 0.1.0, so delays computed
with 0.1.0 do not change.

- **`paper/`** reproduces the time delays and figures of Cortés et al. (in prep.):
  - the data of the 82 fits of the 13 LAMP 2008 sources: light curves with the errors used in the paper,
    filter curves, line windows, mean and rms spectra, spectral models;
  - the paper's results as text files: the delay posterior and ICCF of every fit, and `summary.csv`;
  - `reproduce_all.py`, which reruns every fit, compares it with the paper and makes the figures
    (`--figures-only`: the figures from the stored results, about a minute; the full run: about
    1.5-2 hours on 16 cores). See `paper/README.md`.
- **Tutorials.** Notebooks 02 and 03 and their configuration files use all 43 Arp 151 spectra, as the
  paper does; they used to leave out two outlier nights. `DROP_OUTLIERS = True` shows what leaving them
  out changes.
- **Citation.** The README and `CITATION.cff` give the Zenodo DOI.

## 0.1.0 (first release)

MAGNOLIA estimates reverberation-mapping time delays with a Gaussian process. It works
directly on calibrated spectroscopic and photometric light curves. Every light curve
(an emission line, a narrow continuum band or a broad photometric band) is modelled as a
mix of one latent continuum curve and its delayed copy. A model of a single spectrum fixes
that mix. The result is the posterior distribution of the delay.

This release is the code of Cortés et al. (in prep.), where it is applied to the LAMP 2008
sample.

### What it does

- **Delay posterior.** Fits a driving and a responding light curve together:
  - Each light curve k is α_k + b ν_k x(t) + w ψ_k x(t − τ), where x is an
    Ornstein-Uhlenbeck process.
  - The offsets α_k are profiled; b and w are optimised.
  - The posterior is evaluated on a grid of delays and length scales, then marginalised over
    the length scale.
  - It is reported as mode, median and 16th/84th percentiles, in the rest and observed
    frames.
- **Responses from one spectrum.** The weights ν (continuum) and ψ (delayed line flux) come
  from a spectral model: a power law plus Gaussian lines, with the variable lines flagged.
  - Bands use their transmission curves.
  - Lines use their measurement windows: a continuum fitted in two windows and the line
    integrated between its limits.
- **Two error models:**
  - **Published errors**, as given.
  - **Nightly errors**, estimated from epochs at most 1.5 d apart. Light curves measured on
    the same spectra get a joint error model, including the correlation of their errors.
- **Spectral fitting (optional).** `magnolia.fitting.fit_spectrum` builds the spectral model
  from a calibrated (e.g. mean) spectrum with [qsofitmore](https://github.com/rudolffu/qsofitmore):
  - power law, BC03 host galaxy, Fe II, and broad and narrow Gaussian lines;
  - narrow-line widths tied to [O III].
- **Filters.**
  - Built in: Johnson-Cousins UBVRI, SDSS ugriz, ZTF gri and Pan-STARRS grizy (from pyphot).
  - Your own transmission curves from a CSV file, or top-hat-like synthetic bands
    (`supergaussian_filter`).
- **ICCF.** The interpolated cross-correlation function with FR/RSS uncertainties, for
  comparison with the GP result.
- **Command line.** Describe the data and the fits in a YAML file:
  - `magnolia template` writes a commented example;
  - `magnolia check` shows the responses, nightly errors and grids before anything runs;
  - `magnolia run` runs the fits and skips those already done;
  - `magnolia fit-spectrum` fits the spectral model.
- **Outputs.** Each fit gets its own folder:
  - `grid.csv`, `posterior.csv`, `lightcurves.csv`, `noise_covariance.csv`, `fit.json`;
  - posterior and light-curve plots;
  - `summary.csv` with every fit.
- **Tutorials.** Arp 151 with the LAMP 2008 data, as notebooks and as configuration files.
  They reproduce the paper's delays:
  - Hβ and Hα against the V band;
  - against a 5100 Å band from the same spectra;
  - the line-dominated broad bands M1 and M3 against M2.

### Requirements

- Python ≥ 3.10, with numpy, scipy, pandas, joblib and PyYAML.
- Optional: matplotlib, for plots (`pip install "magnolia[plot]"`).
- Optional: qsofitmore, for the spectral fitting. It is not on PyPI; install it from GitHub
  (see the README).

### Known limitations

- Each fit takes two light curves: one driving and one responding.
- The posterior comes from a grid, not from sampling. The default delay range is 0 to half
  the time the two light curves overlap; set it to cover your expected delays.
- A filter that extends beyond the wavelength range of the spectral model only counts the
  overlapping part. MAGNOLIA warns when this happens.
- The qsofitmore fit depends slightly on the numpy/scipy versions. For Arp 151, weak
  components change by up to about 2%, with a negligible effect on the delays.

### License

GPL-3.0-or-later. The built-in filter curves come from pyphot (MIT).
