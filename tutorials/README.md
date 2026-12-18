# Tutorials: Arp 151

Four notebooks with the LAMP 2008 data of the Seyfert 1 galaxy Arp 151 (z = 0.02069), the
three configurations of Cortés et al. (in prep.) and the spectral model they share.

| Notebook | What it shows |
|---|---|
| [`00_spectral_model.ipynb`](00_spectral_model.ipynb) | From the mean spectrum to the spectral model (power law + Gaussian lines) with `magnolia.fitting.fit_spectrum`. Optional: the others read the result from `data/`. Needs `pip install "magnolia[fit]"`. |
| [`01_lines_vs_V.ipynb`](01_lines_vs_V.ipynb) | Hβ and Hα measured on the spectra against V-band photometry. |
| [`02_lines_vs_5100.ipynb`](02_lines_vs_5100.ipynb) | Hβ and Hα against a 5100 Å continuum band measured on the same spectra, with the correlated errors of the two. |
| [`03_M1_M3_vs_M2.ipynb`](03_M1_M3_vs_M2.ipynb) | Broad bands only: M1 (with Hβ) and M3 (with Hα) against M2 (continuum). |

## Running them

```bash
pip install -e "..[plot]" jupyterlab   # from this folder; for notebook 00 also "..[fit]" and qsofitmore (see ../README.md)
jupyter lab                            # or: jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 *.ipynb
```

Each fit evaluates a 100 x 100 grid of delays and length scales; on 16 cores that takes about a
minute (`N_JOBS = -1` uses every core). Results are written to `results/`.

The same fits from the command line, with the files in [`configs/`](configs/) (results in `results/cli/`):

```bash
cd configs
magnolia check 01_lines_vs_V.yaml
magnolia run 01_lines_vs_V.yaml      # also 02_lines_vs_5100.yaml, 03_M1_M3_vs_M2.yaml
```

## Data

All in `data/`; times are HJD, fluxes in units of 1e-15 erg/s/cm²/Å (bands, spectrum) or
1e-15 erg/s/cm² (lines), observed frame.

| File | Content |
|---|---|
| `arp151_mean_spectrum.csv` | Mean of the 43 scaled spectra of the LAMP 2008 release (Bentz et al. 2009), not corrected for Galactic extinction. |
| `arp151_components.csv` | The spectral model of that spectrum (notebook 00): power law and Gaussians, with the variable ones flagged. |
| `arp151_filters.csv` | Transmission curves: Johnson V; M1, M2, M3 and the 5100 Å band (synthetic photometry on the spectra). |
| `arp151_line_windows.csv` | Continuum windows and integration limits of the Hβ and Hα measurement (Bentz et al. 2009). |
| `arp151_outlier_nights.csv` | Two spectra with calibration jumps (2008 May 6 and 11). The paper keeps them; the notebooks can leave them out (`DROP_OUTLIERS`). |
| `lightcurves/arp151_V.csv` | V photometry of Walsh et al. (2009), with its published errors. |
| `lightcurves/arp151_Hbeta.csv`, `_Halpha.csv` | Hβ and Hα measured on each of the 43 spectra with those windows. |
| `lightcurves/arp151_5100A.csv`, `_M1.csv`, `_M2.csv`, `_M3.csv` | Synthetic photometry on each spectrum through the filters above. |

The light curves measured on the spectra have no error column: MAGNOLIA estimates their errors
from the scatter between spectra taken at most 1.5 d apart (`errors='nightly'`).

Notes:

* The V fluxes are those published by Walsh et al. (2009), corrected for Galactic extinction,
  while the spectra are not. A constant factor on a light curve is absorbed by its amplitude and
  offset in the fit and does not change the delay.
* The redshift, 0.02069, is the one of the analysis in Cortés et al. (in prep.).

## References

* Bentz, M. C., et al. 2009, ApJ, 705, 199 - LAMP 2008 spectra and Hβ lags.
* Bentz, M. C., et al. 2010, ApJ, 716, 993 - Hα (and other line) lags.
* Walsh, J. L., et al. 2009, ApJS, 185, 156 - LAMP 2008 photometry.
* Cortés, I., et al., in prep. - MAGNOLIA.
