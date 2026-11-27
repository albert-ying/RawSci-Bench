"""Prepare the fixed NEON water temperature evaluation windows."""

from collections import defaultdict
import csv
from datetime import date, timedelta
import gzip
from hashlib import file_digest
import json
from math import isfinite
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'source/aquatics-targets.csv.gz'
ORIGINS = (date(2026, 7, 29), date(2026, 10, 1))
MIN_UNITS = 20
HISTORY = range(-33, -3)
HORIZON = range(30)


def make_windows():
    by_site = defaultdict(dict)
    with gzip.open(DATA, mode='rt', newline='') as handle:
        for row in csv.DictReader(handle):
            if (row['project_id'] != 'neon4cast' or row['duration'] != 'P1D'
                    or row['variable'] != 'temperature' or row['observation'] in ('', 'NA')
                    or not isfinite(float(row['observation']))):
                continue
            values = by_site[row['site_id']]
            day = date.fromisoformat(row['datetime'][:10])
            if day in values:
                raise ValueError(f'Duplicate observation for {row["site_id"]} on {day}')
            values[day] = row['observation']

    for site, observations in sorted(by_site.items()):
        for origin in ORIGINS:
            history = [observations.get(origin + timedelta(days=i)) for i in HISTORY]
            future = [observations.get(origin + timedelta(days=i)) for i in HORIZON]
            if None not in history and None not in future:
                yield {
                    'id': f'{site}-{origin}',
                    'origin': origin.isoformat(),
                    'history': 'Day relative to forecast start, °C\n' + '\n'.join(
                        f'{i},{value}' for i, value in zip(HISTORY, history, strict=True)),
                    'future': json.dumps([[float(value)] * 2 for value in future]),
                    'persistence': json.dumps([[float(history[-1])] * 2 for _ in HORIZON]),
                }


def source_file(path):
    with path.open('rb') as handle:
        return {'path': path.relative_to(ROOT).as_posix(),
                'sha256': file_digest(handle, 'sha256').hexdigest()}


def main():
    if not DATA.is_file():
        raise SystemExit(f'Cannot proceed - required data file not found: {DATA}')
    records = list(make_windows())
    counts = {origin.isoformat(): 0 for origin in ORIGINS}
    for row in records:
        counts[row['origin']] += 1
    print(json.dumps({'complete_sites_by_origin': counts, 'eligible_units': len(records)}))
    if len(records) < MIN_UNITS:
        raise SystemExit(f'Need at least {MIN_UNITS} complete site-origins. See counts above.')
    with (ROOT / 'records.csv').open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)

    card = {
        'id': ROOT.name, 'title': 'NEON aquatic water temperature forecasts',
        'version': '1', 'domain': 'Earth, space and physical systems',
        'record_type': 'ecology', 'question': 'forecast', 'track': 'direct',
        'source': {
            'name': 'EFI NEON Ecological Forecasting Challenge',
            'url': 'https://projects.ecoforecast.org/neon4cast-docs/Aquatics.html',
            'data_url': ('https://sdsc.osn.xsede.org/bio230014-bucket01/challenges/targets/'
                         'project_id=neon4cast/duration=P1D/aquatics-targets.csv.gz'),
            'licence': 'NEON data use policy CC BY 4.0 with NEON attribution',
            'access': 'public', 'retrieved': '2026-11-25',
            'files': [source_file(DATA)],
        },
        'unit': 'A 30-day forecast at one freshwater site',
        'context': ('The observations are daily mean near-surface water temperatures in degrees Celsius. '
                    'Day 0 is the first day to forecast. The last measurement available is from day −4.'),
        'question_text': ('What are the forecast distributions for daily mean water temperature at '
                          'this site on days 0 through 29?'),
        'observations': [
            {'name': 'First forecast date', 'kind': 'value', 'column': 'origin'},
            {'name': 'Daily measurements', 'kind': 'text', 'column': 'history'},
        ],
        'target': {'column': 'future', 'type': 'structured', 'format': 'json', 'max_chars': 20000,
                   'instructions': ('Return a JSON array of 30 daily ensembles, ordered from day 0 '
                                    'to day 29. Each ensemble is an array of at least two equally weighted '
                                    'temperature values in degrees Celsius.')},
        'metric': {'id': 'native', 'name': 'Mean ensemble CRPS', 'direction': 'lower', 'best': 0,
                   'missing': 100.0, 'scorer': {'argv': ['python3', 'scorer.py'], 'aggregation': 'mean'}},
        'split': {
            'kind': 'adapter_defined', 'description': 'Fixed aquatic temperature windows after June 2026',
            'rule': ('For each site consider origins 2026-07-29 and 2026-10-01. Require observed daily '
                     'temperature on all offsets -33 to -4 and 0 to 29. '
                     'Sample without replacement when more than 40 site-origins qualify.'),
            'test_units_total': len(records), 'sample': min(40, len(records)), 'seed': 20261123,
        },
        'bars': {'floor': {'kind': 'last measured temperature at every horizon',
                           'answers': {'strategy': 'column', 'column': 'persistence'}},
                 'specialist': None, 'human': None},
        'comparability': ('Temperature-only option of the headline Aquatics task on post-June targets. '
                          'The source archive contains finalized observations. The 3-day gap '
                          'approximates documented target latency. The score re-implements the '
                          'published empirical CRPS formula of Jordan et al. (2019), equations '
                          '2–3, as documented in EFI Evaluation §6.1.1. Average equally across '
                          '30 complete horizons, then sites and origins. Invalid responses receive '
                          'the adapter penalty of 100 °C. EFI submissions may use additional inputs.'),
    }
    (ROOT / 'card.json').write_text(json.dumps(card, indent=2, ensure_ascii=False) + '\n',
                                     encoding='utf-8')


if __name__ == '__main__':
    main()
