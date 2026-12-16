"""
The `magnolia` command.

    magnolia template [config.yaml]      write a commented example configuration
    magnolia check config.yaml           read it and show what would be fitted
    magnolia run config.yaml             run the fits (results in its `output` folder)
    magnolia fit-spectrum spectrum.csv --redshift Z [...]   the spectral model of one spectrum
"""

import argparse
import sys
import warnings
from pathlib import Path

from . import __version__


def main(argv=None):
    parser = argparse.ArgumentParser(prog='magnolia', description='Reverberation-mapping delays with a Gaussian process.')
    parser.add_argument('--version', action='version', version=f'magnolia {__version__}')
    commands = parser.add_subparsers(dest='command', required=True)

    template = commands.add_parser('template', help='write a commented example configuration')
    template.add_argument('path', nargs='?', help='file to write (default: print it)')

    check = commands.add_parser('check', help='read a configuration and show what would be fitted')
    check.add_argument('config')

    run = commands.add_parser('run', help='run the fits of a configuration')
    run.add_argument('config')
    run.add_argument('--overwrite', action='store_true', help='run fits whose results exist again (and refit the spectrum)')
    run.add_argument('--n-jobs', type=int, help='parallel jobs (overrides n_jobs of the configuration)')
    run.add_argument('--only', nargs='+', metavar='FIT', help='run only these fits (by name)')
    run.add_argument('--verbose', type=int, default=0, help='joblib progress messages (e.g. 5)')

    spectrum = commands.add_parser('fit-spectrum', help='fit a spectrum with qsofitmore: the spectral model')
    spectrum.add_argument('spectrum', help='wavelength (observed, A), flux, error: CSV with a header or 3 columns')
    spectrum.add_argument('--redshift', type=float, required=True)
    spectrum.add_argument('--flux-unit', type=float, default=1e-17, help='erg/s/cm2/A of one flux unit (default 1e-17)')
    spectrum.add_argument('--instrumental-fwhm', type=float, help='observed-frame resolution, A')
    spectrum.add_argument('--host-template', default='ssp_11Gyr_z05', help="BC03 template, or 'none'")
    spectrum.add_argument('--no-iron', action='store_true', help='no Fe II template')
    spectrum.add_argument('--output', default='spectral_fit', help='folder for components.csv, fit.png, ...')

    args = parser.parse_args(argv)
    format_warning = warnings.formatwarning
    warnings.formatwarning = lambda message, category, *args, **kwargs: f'{category.__name__}: {message}\n'
    try:
        return COMMANDS[args.command](args)
    except Exception as error:                 # a readable message, not a traceback, for input errors
        from .config import ConfigError
        if isinstance(error, (ConfigError, FileNotFoundError, ImportError)):
            print(f'magnolia {args.command}: {error}', file=sys.stderr)
            return 2
        raise
    finally:
        warnings.formatwarning = format_warning


def _template(args):
    from .config import TEMPLATE
    if args.path is None:
        print(TEMPLATE, end='')
    else:
        path = Path(args.path)
        if path.exists():
            print(f'magnolia template: {path} exists - not overwritten', file=sys.stderr)
            return 1
        path.write_text(TEMPLATE, encoding='utf-8')
        print(f'written: {path}')
    return 0


def _check(args):
    from .config import Config
    Config.load(args.config, fit_spectrum=False).check()
    return 0


def _run(args):
    import matplotlib
    matplotlib.use('Agg')
    from .config import Config, ConfigError
    config = Config.load(args.config, refit=args.overwrite)
    if args.only:
        unknown = set(args.only) - {f.name for f in config.fits}
        if unknown:
            raise ConfigError(f'--only: no fit(s) {sorted(unknown)}; the fits are {[f.name for f in config.fits]}')
        config.fits = [f for f in config.fits if f.name in args.only]
    summary = config.run(overwrite=args.overwrite, n_jobs=args.n_jobs, verbose=args.verbose)
    columns = ['fit', 'delay_mode_rest', 'delay_median_rest', 'delay_p16_rest', 'delay_p84_rest']
    print(summary[columns].round(3).to_string(index=False))
    print(f'results: {config.output}')
    return 0


def _fit_spectrum(args):
    import matplotlib
    matplotlib.use('Agg')
    from .fitting import fit_spectrum, read_spectrum
    wavelength, flux, error = read_spectrum(args.spectrum)
    result = fit_spectrum(wavelength, flux, error, redshift=args.redshift, flux_unit=args.flux_unit,
                          instrumental_fwhm=args.instrumental_fwhm,
                          host_template=None if args.host_template.lower() == 'none' else args.host_template,
                          include_iron=not args.no_iron, name=Path(args.spectrum).stem)
    directory = result.save(args.output)
    print(f"{result.model}\nchi2/N {result.info['chi2_per_pixel']:.2f}; written to {directory} - look at fit.png")
    return 0


COMMANDS = {'template': _template, 'check': _check, 'run': _run, 'fit-spectrum': _fit_spectrum}

if __name__ == '__main__':
    sys.exit(main())
