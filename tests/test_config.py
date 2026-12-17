import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip('yaml')

import magnolia  # noqa: E402
from magnolia import cli  # noqa: E402
from magnolia.config import TEMPLATE, Config, ConfigError  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / 'tutorials' / 'data'
CONFIGS = Path(__file__).resolve().parents[1] / 'tutorials' / 'configs'
if not DATA.is_dir():
    pytest.skip('needs the tutorial data of a clone of the repository', allow_module_level=True)

SMALL = f'''
spectral_model: {DATA}/arp151_components.csv
filters: {DATA}/arp151_filters.csv
line_windows: {DATA}/arp151_line_windows.csv
lightcurves:
  5100A: {{file: {DATA}/lightcurves/arp151_5100A.csv, filter: 5100A, errors: nightly,
          drop: {DATA}/arp151_outlier_nights.csv}}
  Hβ: {{file: {DATA}/lightcurves/arp151_Hbeta.csv, line: Hb, errors: nightly,
       drop: [2454593.764, 2454598.801]}}
fits:
  - [5100A, Hβ]
grid:
  delays: {{min: 2, max: 8, points: 4}}
  length_scales: {{min: 5, max: 20, points: 2}}
iccf: {{realisations: 5}}
plots: false
n_jobs: 1
output: out
'''


def write(tmp_path, text, name='config.yaml'):
    path = tmp_path / name
    path.write_text(text, encoding='utf-8')
    return path


def test_template_reads(tmp_path):
    """The template is a valid configuration (with its data paths pointed at the tutorial data)."""
    path = write(tmp_path, TEMPLATE.replace('data/', f'{DATA}/'))
    config = Config.load(path, fit_spectrum=False)
    assert [f.name for f in config.fits] == ['Hβ_vs_V']
    assert config.lightcurves['V'].errors == 'published' and config.lightcurves['Hβ'].windows is not None
    assert len(config.fits[0].delays) == 100 and config.output == tmp_path / 'results' / 'arp151'


@pytest.mark.parametrize('name', ['01_lines_vs_V', '02_lines_vs_5100', '03_M1_M3_vs_M2'])
def test_tutorial_configs_read(name):
    config = Config.load(CONFIGS / f'{name}.yaml', fit_spectrum=False)
    assert len(config.fits) == 2
    epochs = {lc.name: len(lc.time) for lc in config.lightcurves.values()}
    if name == '01_lines_vs_V':
        assert epochs == {'V': 78, 'Hβ': 43, 'Hα': 43}
    else:
        assert set(epochs.values()) == {41}                      # the two outlier spectra dropped


def test_run_matches_fit(tmp_path):
    path = write(tmp_path, SMALL)
    config = Config.load(path)
    assert config.lightcurves['Hβ'].line == 'Hβ' and len(config.lightcurves['Hβ'].time) == 41
    summary = config.run(log=lambda *a: None)

    lcs = [config.lightcurves['5100A'], config.lightcurves['Hβ']]
    direct = magnolia.fit(config.model, lcs, delays=magnolia.grid.delay_grid(8, 2, 4),
                          length_scales=magnolia.grid.length_scale_grid(5, 20, 2))
    directory = tmp_path / 'out' / 'Hβ_vs_5100A'
    grid = pd.read_csv(directory / 'grid.csv')
    np.testing.assert_allclose(grid['nll'], direct.grid['nll'], rtol=1e-12)
    assert summary.loc[0, 'delay_median_rest'] == pytest.approx(direct.summary['rest']['median'])
    record = json.loads((directory / 'fit.json').read_text(encoding='utf-8'))
    assert record['iccf']['realisations'] == 5 and (directory / 'iccf.csv').exists()
    assert 'iccf_centroid_rest' in summary and (tmp_path / 'out' / 'summary.csv').exists()
    assert (tmp_path / 'out' / 'config.yaml').exists()

    # a second run keeps the results
    before = (directory / 'fit.json').stat().st_mtime_ns
    again = config.run(log=lambda *a: None)
    assert (directory / 'fit.json').stat().st_mtime_ns == before
    pd.testing.assert_frame_equal(summary, again)


@pytest.mark.parametrize('change, message', [
    (('plots: false', 'plot: false'), 'unknown setting'),
    (('- [5100A, Hβ]', '- [5100A, Hγ]'), 'not one of the lightcurves'),
    (('filter: 5100A,', 'filter: 5100A, line: Hβ,'), 'a filter and a line'),
    (('filter: 5100A,', 'filter: Z99,'), 'neither in the filters file'),
    (('{min: 2, max: 8, points: 4}', '{min: 2, points: 4}'), 'no max'),
    (('arp151_components.csv', 'missing.csv'), 'spectral_model'),
])
def test_errors(tmp_path, change, message):
    path = write(tmp_path, SMALL.replace(*change))
    with pytest.raises(ConfigError, match=message):
        Config.load(path)


def test_cli(tmp_path, capsys):
    path = write(tmp_path, SMALL)
    assert cli.main(['check', str(path)]) == 0
    assert 'fit Hβ_vs_5100A' in capsys.readouterr().out
    assert cli.main(['run', str(path), '--only', 'Hβ_vs_5100A']) == 0
    assert 'delay_median_rest' in capsys.readouterr().out
    assert cli.main(['run', str(path), '--only', 'nope']) == 2
    assert 'no fit' in capsys.readouterr().err

    target = tmp_path / 'new.yaml'
    assert cli.main(['template', str(target)]) == 0 and target.read_text(encoding='utf-8') == TEMPLATE
    assert cli.main(['template', str(target)]) == 1                     # never overwritten

    bad = write(tmp_path, SMALL.replace('plots: false', 'plot: false'), 'bad.yaml')
    assert cli.main(['check', str(bad)]) == 2
    assert 'unknown setting' in capsys.readouterr().err
