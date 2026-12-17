
<p align="center">
  <img src="logo.png" alt="MAGNOLIA logo" width="300">
</p>

Reverberation-mapping time delays from spectroscopic and photometric light
curves with a Gaussian process.

MAGNOLIA models every light curve, whether an emission line, a narrow continuum
band or a broad photometric band, as a mix of one latent continuum curve and
its delayed copy. The mix is fixed by a model of a single spectrum: a power law
plus Gaussian emission lines. From the light curves and that spectral model it
gives the posterior distribution of the time delay.

> Status: under development (0.1.0.dev0).

## Installation

```bash
pip install "magnolia @ git+https://github.com/Iliana-Cortes/MAGNOLIA.git"
```

or, from a clone of this repository:

```bash
pip install -e .            # the package
pip install -e ".[plot]"    # with matplotlib, for the tutorials
pip install -e ".[fit]"     # to fit the spectral model from a spectrum, plus qsofitmore (not on PyPI):
pip install "qsofitmore @ git+https://github.com/rudolffu/qsofitmore.git@4c5f6e4"
```

## Quick start

From a calibrated spectrum (e.g. the mean of the monitoring spectra) to the spectral model:

```python
from magnolia.fitting import fit_spectrum, mean_spectrum

wave, flux, error = mean_spectrum(spectra)          # [(wavelength, flux, error), ...] on one grid
spectral_fit = fit_spectrum(wave, flux, error, redshift=0.0211, flux_unit=1e-15, instrumental_fwhm=12.5)
spectral_fit.save("spectral_fit")                    # components.csv, decomposition.csv, fit.png - check the fit!
```

From the spectral model and the light curves to the delay posterior:

```python
import magnolia

model = magnolia.SpectralModel.from_csv("spectral_fit/components.csv")   # power law + Gaussians, with redshift
filters = magnolia.read_filters("filters.csv")                   # filter, wavelength, transmission
continuum = magnolia.LightCurve.from_file("V.csv", filter=filters["V"])
line = magnolia.LightCurve.from_file(
    "hbeta.csv", line="Hβ", errors="nightly",
    windows=magnolia.LineWindows(continuum=[(4850, 4890), (5175, 5250)], line=(4900, 5040)))

result = magnolia.fit(model, [continuum, line], delays=magnolia.grid.delay_grid(20), n_jobs=-1)
print(result)
result.save("results/hbeta_V")
```

## Command line

The same, without Python: describe the data and the fits in a YAML file and run it.

```bash
magnolia template config.yaml        # a commented example to edit
magnolia check config.yaml           # what would be fitted: light curves, responses, nightly errors, grids
magnolia run config.yaml             # the fits; results in the `output` folder of the file
magnolia fit-spectrum mean.csv --redshift 0.0211 --flux-unit 1e-15 --instrumental-fwhm 12.5   # the spectral model only
```

```yaml
spectral_model: spectral_fit/components.csv   # or `spectrum: {file: mean.csv, redshift: ...}`: fitted first
filters: filters.csv                          # built-in names (V, SDSS g, ZTF r, ...) work as well
line_windows: line_windows.csv
lightcurves:
  V:  {file: V.csv, filter: V}                        # time, flux, error
  Hβ: {file: hbeta.csv, line: Hβ, errors: nightly}    # errors from the scatter between close epochs
fits:
  - [V, Hβ]                                           # driving, responding
grid:
  delays: {min: 0, max: 20, points: 100}              # observed frame, d
output: results
```

Each fit gets a folder (`grid.csv`, `posterior.csv`, `fit.json`, plots, optionally the ICCF) and
`summary.csv` lists all delays. Fits already done are skipped unless `--overwrite`. In Python:
`magnolia.Config.load("config.yaml").run()`.

See [`tutorials/`](tutorials/) for complete examples with the LAMP 2008 data of Arp 151
(notebooks, and the same fits as configuration files in [`tutorials/configs/`](tutorials/configs/)).

## Citing

If you use MAGNOLIA, please cite the paper (Cortés et al., in prep.) and the software; GitHub's
"Cite this repository" gives the reference from [CITATION.cff](CITATION.cff).

## License

MIT, see [LICENSE](LICENSE), except `src/magnolia/fitting/qsofit_host.py`, which extends
[qsofitmore](https://github.com/rudolffu/qsofitmore) and is therefore distributed under the
GPL-3.0 (see [licenses/GPL-3.0.txt](licenses/GPL-3.0.txt)). It is only used by the optional
spectral fitting stage (`magnolia.fitting.fit_spectrum`); the likelihood does not depend on it.

The built-in filter curves (`src/magnolia/data/filters.csv`) were exported from the
[pyphot](https://github.com/mfouesneau/pyphot) filter library, MIT licence, copyright (c) 2016
Morgan Fouesneau (see [licenses/pyphot-MIT.txt](licenses/pyphot-MIT.txt)).
