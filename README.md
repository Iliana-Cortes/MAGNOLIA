# MAGNOLIA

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
pip install -e .            # from a clone of this repository
pip install -e ".[plot]"    # with matplotlib, for the tutorials
```

## Quick start

```python
import magnolia

model = magnolia.SpectralModel.from_csv("components.csv")      # power law + Gaussians, with redshift
filters = magnolia.read_filters("filters.csv")                   # filter, wavelength, transmission
continuum = magnolia.LightCurve.from_file("V.csv", filter=filters["V"])
line = magnolia.LightCurve.from_file(
    "hbeta.csv", line="Hβ", errors="nightly",
    windows=magnolia.LineWindows(continuum=[(4850, 4890), (5175, 5250)], line=(4900, 5040)))

result = magnolia.fit(model, [continuum, line], delays=magnolia.grid.delay_grid(20), n_jobs=-1)
print(result)
result.save("results/hbeta_V")
```

See [`tutorials/`](tutorials/) for complete examples with the LAMP 2008 data of Arp 151.

## License

MIT, see [LICENSE](LICENSE).
