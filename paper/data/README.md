# LAMP 2008 light curves and spectra for the MAGNOLIA time-delay fits

This data set holds the light curves, mean and rms spectra and spectral models of the 13 AGN of the
Lick AGN Monitoring Project 2008 (LAMP 2008; Bentz et al. 2009; Walsh et al. 2009). They are exactly
the data used for the Gaussian-process (MAGNOLIA) time-delay fits of Cortés et al. (in prep.).
All of them were measured on the LAMP 2008 spectra:

- the Hβ and Hα line light curves,
- the 5100 Å continuum light curve (F5100),
- three synthetic broad bands (M1, M2, M3),
- the mean and rms spectra of the same spectra,
- the spectral model (power law + Gaussians) that the fits use to know how much continuum and
  line emission each light curve contains.

Every light curve comes with the errors the paper used. `fits/` holds, for each of the 82 GP fits of
the paper, a file with exactly the two light curves of that fit and their errors. For the line-vs-V
fits, that includes the published V photometry. The results of the fits are in `../results/`;
`../reproduce_all.py` repeats every fit with MAGNOLIA, compares it with them and makes the figures
(see `../README.md`).

## Contents

```
README.md
sources.csv           the sources: name, file name, redshift, coordinates, number of spectra, epochs
fits.csv              every fit of the paper: light curves, nightly errors, grids, ICCF settings
filters.csv           the filters of F5100, M1, M2, M3 (centre, FWHM, extent)
line_windows.csv      the windows of the observed Hβ and Hα light curves
literature_lags.csv   the published lags shown in the delay figures (Bentz et al.; Hu et al. 2016)
observed/             13 sources, from the public LAMP 2008 spectra
recalibrated/         MCG -06-30-15, Mrk 290, Mrk 202, from [O III]-recalibrated spectra
  lightcurves/<source>.csv
  fits/<source>/<responding>_vs_<driving>.csv     the data of one fit, as fitted
  spectra/<source>_mean.csv, <source>_rms.csv
  spectral_models/<source>_components.csv         the model the GP uses (MAGNOLIA format)
  spectral_models/<source>_model.csv              every part of the fit of the mean spectrum
```

All files are CSV; lines starting with `#` are comments (units, provenance). File names use the
source name with spaces replaced (`Arp_151`, `MCG-06-30-15`, `SBS_1116+583A`, ...; see `sources.csv`).

## The two sets of spectra

**observed/**: the public LAMP 2008 spectra (Bentz et al. 2009), as released: Lick 3-m Kast, scaled to a
common [O III] flux with the van Groningen & Wanders (1992) method, observed frame, not corrected for
Galactic extinction. Twelve spectra were left out after visual inspection, because data were missing
at 5900 Å and redward or segments were corrupted. No other spectra were rejected.

**recalibrated/**: for MCG -06-30-15, Mrk 290 and Mrk 202, the standard-star calibrated spectra,
corrected for Galactic extinction, and rescaled following Hu et al. (2016). Each spectrum is scaled so
that its [O III] λ5007 flux equals that of the mean spectrum. Spectra with S/N(5100 Å) < 40 are left
out. Here the line light curves (`Hbeta`, `Halpha`) are the flux of the line's Gaussians (broad +
narrow) in a fit of each spectrum. That fit holds every shape to the fit of the mean spectrum and fits
only the amplitudes. The paper fits MCG -06-30-15 (Hβ and Hα), Mrk 290 (Hβ) and Mrk 202 (Hα) from this
set, against V only. For completeness the files also hold the lines integrated in windows as in the observed set
(`Hbeta_window`, `Halpha_window`) and the light curves no fit uses (their errors: the nightly errors
of each alone; listed in each file's header).

## Light curves

`lightcurves/<source>.csv`, one row per spectrum:

| column | |
|---|---|
| `spectrum` | the spectrum in the LAMP 2008 release (`<source>.<MMDD>`) |
| `HJD` | heliocentric Julian date |
| `Hbeta`, `Halpha` | line flux, 1e-15 erg s⁻¹ cm⁻² |
| `F5100`, `M1`, `M2`, `M3` | mean flux density through the filter, 1e-15 erg s⁻¹ cm⁻² Å⁻¹ |
| `<name>_error` | its 1σ error, as used in the paper (same unit) |

- **Observed lines:** a straight continuum through the mean flux of two continuum windows is
  subtracted, and the rest is integrated over the line window (`line_windows.csv`). The windows
  are those of Bentz et al. (2009, 2010). Four sources have no published Hα light curve (IC 4218,
  MCG -06-30-15, Mrk 290, Mrk 871); their Hα windows were set in this work in the same way.
- **Bands:** the flux density is the mean over the band, weighted by the filter transmission
  (`filters.csv`):
  - T(λ) = exp(−ln 2 |2(λ − center)/FWHM|⁸), observed frame, set to zero below 10⁻⁴ of the peak
    (`magnolia.supergaussian_filter`);
  - M1, M2 and M3 are centred at 4800, 5784 and 6400 Å with FWHM 800, 1102 and 1100 Å;
  - F5100 is centred at rest-frame 5100 Å with a rest-frame FWHM of 60 Å, at the redshift of each
    source.

### Errors

The errors are the "nightly errors" of the paper: a constant fraction of the flux, estimated from the
data.

- **Estimate:** the scatter between pairs of spectra taken at most 1.5 d apart, with a 5σ (MAD) clip.
- **Light curves from the same spectra** (a line and a band, or two bands) are estimated together.
  Their errors are correlated within a spectrum: for one epoch, Cov = ρ σ_driving σ_responding.
  Different epochs are independent. ρ is given in `fits.csv` and in the header of each fit file.
- **Fit-dependent errors:** because each pair is estimated together, the same light curve can get a
  slightly different error in each of its fits. This happens for three of them, where the file then
  has one column per fit:
  - NGC 5548 F5100 (0.5 %): `F5100_error_with_Hbeta`, `F5100_error_with_Halpha`;
  - NGC 5548 M2 (1.7 %): `M2_error_with_M1`, `M2_error_with_M3`;
  - Mrk 290 F5100 (1.4 %): `F5100_error_with_Hbeta`, `F5100_error_with_Halpha`.

For the exact errors of a given fit, use its file in `fits/`.

**V band:** the line-vs-V fits use the published Johnson V photometry of Walsh et al. (2009), with
its published errors. It is corrected for Galactic extinction, as published; the spectra are not.
The V light curve of each line-vs-V fit is in its file in `fits/`. For SBS 1116+583A, Arp 151,
Mrk 1310, NGC 5548 and NGC 6814 the fits use every published V epoch.

## The fits: fits/

`<calibration>/fits/<source>/<responding>_vs_<driving>.csv` holds the data of one GP fit of the
paper, exactly as fitted:

- **Files per source:** `Hbeta_vs_V`, `Halpha_vs_V`, `Hbeta_vs_F5100`, `Halpha_vs_F5100`,
  `M1_vs_M2` (Hβ) and `M3_vs_M2` (Hα); recalibrated, the line-vs-V fits only.
- **Columns:** `lightcurve`, `role` (driving / responding), `HJD`, `flux`, `error` (1σ).
- **Header:** the correlation ρ of the two light curves' errors within a spectrum and the grids.

## Spectra

`spectra/<source>_mean.csv` and `_rms.csv` are made from exactly the spectra of
`lightcurves/<source>.csv`. Wavelengths are in Å (observed frame); flux and error are in
1e-15 erg s⁻¹ cm⁻² Å⁻¹.

- **mean:** error = sqrt(Σσᵢ²)/N, from the errors of the spectra.
- **rms:** standard deviation with N − 1; error = rms/sqrt(2(N − 1)).

## Spectral models

`spectral_models/<source>_components.csv` is the fit of the mean spectrum, in MAGNOLIA's format
(`magnolia.SpectralModel.from_csv`):

- **Header:** the redshift, the power law b λ_rest^γ (`b`, `gamma`) and the wavelength grid.
- **Rows:** one Gaussian each:
  - `center` and `sigma`: rest-frame Å;
  - `amplitude`: peak, 1e-15 erg s⁻¹ cm⁻² Å⁻¹, observed;
  - `variable`: True for the components that respond to the continuum (Balmer and helium lines).

The fits leave out components broader than 9000 km s⁻¹ (MAGNOLIA's default).

`spectral_models/<source>_model.csv` is the whole fit of the mean spectrum on its wavelength grid
(observed frame): the mean spectrum (`flux`), power law, host, Fe II, their sum (`continuum`), each
Gaussian (`line_<name>`), their sum (`lines`) and the total (`model`). The overview figures use it; the GP uses
only the power law and the Gaussians, as in `_components.csv`.

## fits.csv

One row per GP fit of the paper: 13 sources × 3 configurations × (Hβ, Hα) for the observed set (78), and
the 4 recalibrated lines against V.

| column | |
|---|---|
| `file` | its data, in `fits/` |
| `calibration` | `observed` or `recalibrated` |
| `source`, `line` | the line the fit measures the delay of (Hbeta, Halpha) |
| `configuration` | `line vs V`, `line vs 5100` (driving F5100), `M1/M3 vs M2` (M1 for Hβ, M3 for Hα, driving M2) |
| `driving`, `responding` | the two light curves |
| `reference_line` | for the band fits: the line the band's response is scaled to |
| `n_driving`, `n_responding` | epochs |
| `errors_driving` | `published` (V) or `nightly` |
| `nightly_error_driving`, `nightly_error_responding` | the nightly errors, fraction of the flux |
| `nightly_correlation` | ρ, their correlation within a spectrum (full precision in the fit file) |
| `nightly_nights`, `nightly_pairs` | spectra, and pairs at most 1.5 d apart, they were estimated from |
| `delay_min_obs`, `delay_max_obs`, `delay_points` | the delay grid, observed frame, d (linear) |
| `length_scale_min`, `length_scale_max`, `length_scale_points` | the length-scale grid, d (logarithmic) |
| `iccf_lag_min_obs`, `iccf_lag_max_obs`, `iccf_lag_step_obs` | the ICCF lags, observed frame, d |
| `iccf_realisations`, `iccf_seed`, `iccf_centroid_fraction` | FR/RSS realisations, their random seed, the centroid over r ≥ fraction × r_max |

The delay grids are:

- 0–20 d (observed frame), 100 points, for most fits;
- 0–30 d for Mrk 766 Hβ;
- 0 to half the spectroscopic baseline (33.5–34 d) for Hα of Mrk 766, IC 4218 and Mrk 871.

The length-scale grid is 1–100 d, 100 points. The ICCF lags run in steps of 0.1 d over the delay
grid, and over 0–34.5 d for the three Hα fits with longer grids.

## Repeating the fits

`../reproduce_all.py` (see `../README.md`) reads, for each row of `fits.csv`, the fit file, the
spectral model, `filters.csv` and `line_windows.csv`, runs MAGNOLIA on the fit's grids and the ICCF
with the settings of `fits.csv`, and compares both with `../results/`. Its function `load_fit` shows
how the files fit together.

All 82 fits were checked: the errors MAGNOLIA estimates from the fluxes equal the `error` column
(to ~1e-15); on random points of each grid the likelihood equals that of the paper's runs (to 1e-8);
the ICCF equals the paper's.

With your own code, use the `flux` and `error` columns of the fit file. For the fits of two light
curves from the same spectra, also use the within-spectrum correlation ρ from its header.

## Citation and licence

If you use these data, please cite Cortés et al. (in prep.). Please also cite Bentz et al. (2009) and
Walsh et al. (2009) for the LAMP 2008 spectra and photometry, and Hu et al. (2016) for the [O III]
recalibration method. Licence: CC BY 4.0.

- Bentz, M. C., et al. 2009, ApJ, 705, 199
- Bentz, M. C., et al. 2010, ApJ, 716, 993
- Hu, C., et al. 2016, ApJ, 832, 197
- van Groningen, E., & Wanders, I. 1992, PASP, 104, 700
- Walsh, J. L., et al. 2009, ApJS, 185, 156
