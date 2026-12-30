"""Collect one complete run.py job grid. Refuse missing jobs and inconsistent case identities."""
import argparse
import csv
import json
import re
from collections import OrderedDict, defaultdict
from statistics import mean
from pathlib import Path

from run import FIELDS
from cases import KEYS, cases


GROUPS = {'libero':'suite', 'libero_plus':'perturbation', 'libero_pro':'suite',
          'libero_ood':'suite', 'robotwin':'condition', 'vlabench':'track', 'dexjocox':'task'}

def score(name, rows, replay=False):
    cells = defaultdict(lambda: defaultdict(list))
    excluded = 0
    for row in rows:
        group = row[GROUPS[name]]
        if name == 'libero_pro':
            group = {'swap': 'Position', 'task': 'Task'}[group.rsplit('_', 1)[-1]]
        cell = cells[group][row['task'] if name == 'vlabench' else 'all']
        value = row['success']
        if name == 'vlabench':
            alt = row['implicit_replay']
            if value == '':
                if replay:
                    value = alt
                else:
                    excluded += 1
                    continue
            elif alt != '':
                raise ValueError('Cannot replace a valid native outcome')
        if value not in ('0','1'):
            raise ValueError(f'Invalid success value in {name} {value!r}')
        cell.append(int(value))
    # VLABench weights tasks equally within a track, even when episode counts differ.
    if name == 'vlabench' and any(not v for tasks in cells.values() for v in tasks.values()):
        raise ValueError("VLABench needs a scored episode for each task")
    breakdown = {g: round(100 * mean(mean(v) for v in cells[g].values()), 6) for g in sorted(cells)}
    total = sum(sum(v) for group in cells.values() for v in group.values())
    n = len(rows) - excluded
    fraction = total/n if name == 'libero_plus' else mean(mean(mean(v) for v in c.values()) for c in cells.values())
    return dict(successes=total, scored=n, excluded=excluded, percent=round(100*fraction,6),
                group_percent=breakdown)


def require(value, what):
    if not value:
        raise ValueError(str(what))


def boolean(value):
    require(type(value) is bool, 'Missing binary outcome')
    return str(int(value))


def load(path):
    return json.loads(path.read_text())


def pro_identity(data):
    model, digest = data.get('model'), data.get('weights_sha256')
    require(model in ('baseline', 'p2'), 'Missing or unknown LIBERO-Pro model')
    require(isinstance(digest, str) and re.fullmatch('[0-9a-f]{64}', digest),
            'Missing or invalid LIBERO-Pro weights_sha256')
    return dict(model=model, weights_sha256=digest)


def group_rows(name, rows):
    grouped = OrderedDict()
    for row in rows:
        key = tuple(row[k] for k in FIELDS[name].split())
        grouped.setdefault(key, []).append(row)
    return grouped.values()


def parse(name, rows, data, replay=None):
    first = rows[0]
    # Retain only case identities from the grid. All outcomes come from the new files.
    for row in rows:
        row['success'] = ''
        if name == 'vlabench':
            row['implicit_replay'] = ''
    if name.startswith('libero'):
        suite = 'suite' if name in ('libero','libero_plus') else 'task_suite'
        require(data[suite] == first['suite'] and data['task_id']==int(first['task']), first)
        if name=='libero_ood':
            require(data['trial_seed_id']==int(first['seed_id']) and data['policy_seed']==7,first)
        if name in ('libero','libero_plus'):
            require(data['seed']==int(first['env_seed']),first)
        if name=='libero_pro':
            require(data['policy_seed']==20261223, first)
        require(len(data['trials'])==len(rows), first)
        for i,(row,trial) in enumerate(zip(rows,data['trials'])):
            require(trial['trial']==i,row)
            if name in ('libero_ood','libero_pro'):
                require(trial['seed']==int(row['env_seed']), row)
            if name in ('libero','libero_pro'):
                require(int(row['init_index'])==i+int(name=='libero_pro'), row)
            row['success']=boolean(trial['success'])
    elif name=='robotwin':
        mode = 'demo_clean' if first['condition']=='Clean' else 'demo_randomized'
        require(data['task']==first['task'] and data['mode']==mode, first)
        require(len(data['episodes'])==len(rows), first)
        for item,row in zip(data['episodes'],rows):
            require((item['episode'],item['seed'])==(int(row['episode']),int(row['scene_seed'])),row)
            row['success']=boolean(item['success'])
    elif name=='dexjocox':
        for a,b in [('task','task'),('hand','hand'),('trial','index'),('policy_seed','policy_seed'),('scene_seed','scene_seed')]:
            require(str(data[b])==first[a], first)
        first['success']=boolean(data['success'])
    else:
        def validate(item):
            ident = item['identity']
            require(item['status']=='complete',first)
            for k in ('track','task','episode','seed'):
                require(str(ident[k])==first[k],first)
        validate(data)
        require('physics' not in data['identity'],first)
        if data.get('official_excluded'):
            if replay:
                validate(replay)
                require(replay['identity']['physics']=='guarded_implicit',first)
                first['implicit_replay']=boolean(replay['result']['success'])
        else:
            require(replay is None, 'Replay for a valid native episode')
            first['success']=boolean(data['result']['success'])


def collect(work, name):
    rows=cases(name)
    if name in ('libero','libero_plus','libero_pro'):
        expected={'libero':20261230,'libero_plus':20261217,'libero_pro':20261223}[name]
        seed_file = 'pro_seed.json' if name=='libero_pro' else 'seed.json'
        receipt = load(work/'server'/seed_file)
        require(receipt['policy_seed']==expected, seed_file)
        if name == 'libero_pro':
            identity = pro_identity(receipt)
    for i, group in enumerate(group_rows(name, rows)):
        folder=work/f'job_{i:05d}'
        filename={'vlabench':'episode.json','dexjocox':'episode.json',
                  'libero_plus':'attempt/results.json'}.get(name,'results.json')
        replay=work/f'replay_{i:05d}'/'episode.json'
        try:
            data = load(folder/filename)
            if name == 'libero_pro':
                require(pro_identity(data) == identity, 'Model or weights_sha256 differs from pro_seed.json')
                for row in group:
                    row.update(identity)
            parse(name,group,data,load(replay) if replay.exists() else None)
        except (ValueError,KeyError,TypeError) as exc:
            raise ValueError(f'{folder} failed validation: {exc}') from exc
    return rows


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name',choices=KEYS)
    parser.add_argument('--out',type=Path,default=Path('runs'))
    opts=parser.parse_args()
    work=opts.out/opts.name
    rows=collect(work,opts.name)
    output=work/f'{opts.name}.csv'
    with output.open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {opts.name: score(opts.name, rows)}
    if opts.name == 'libero_pro':
        report[opts.name].update(pro_identity(rows[0]))
    if (opts.name == 'vlabench' and any(r['implicit_replay'] for r in rows)
            and all(r['success'] or r['implicit_replay'] for r in rows)):
        report['vlabench_implicit'] = score(opts.name, rows, replay=True)
    print(json.dumps(report, indent=2))
