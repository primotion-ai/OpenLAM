"""Read case definitions for the seven simulator benchmarks."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEXJOCOX = ROOT.parents[1] / 'dexhand-openlam' / 'dexjocox' / 'eval'
KEYS = {'libero':'suite task init_index', 'libero_plus':'suite task', 'libero_pro':'suite task init_index',
        'libero_ood':'suite task seed_id trial', 'robotwin':'condition task episode',
        'vlabench':'track task episode', 'dexjocox':'task hand trial'}


def read_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def check_cases(name, rows):
    seen = set()
    for row in rows:
        key = tuple(row[field] for field in KEYS[name].split())
        if key in seen:
            raise ValueError(f'Duplicate case in {name} {key}')
        seen.add(key)


def cases(name):
    root = DEXJOCOX if name == 'dexjocox' else ROOT
    rows = read_rows(root/'tasks'/f'{name}.csv')
    expected = json.loads((ROOT/'tasks/grids.json').read_text())[name]
    check_cases(name, rows)
    if len(rows) != expected:
        raise ValueError(f'Expected {expected} cases for {name}, found {len(rows)}')
    return rows
