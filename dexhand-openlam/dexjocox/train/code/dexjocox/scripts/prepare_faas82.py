"""Convert the official training_v1 bundle directly to the FAAS82 training format."""
import os
from pathlib import Path
import numpy as np
from faas82 import CONTRACT, FAAS82, ROT
from native80 import fit_quantile
from stage_io import CAMERAS, digest, lock, read, unpublished, write

SPLIT = Path(__file__).resolve().parents[1] / 'configs/official_all_train.json'


def sources(bundle):
    files = sorted((bundle / 'manifests').glob('*.json'))
    rows = [row for path in files for row in read(path)]
    keys = [f"{r['task']}/{r['hand']}/{r['scene_id']}" for r in rows]
    split_path = Path(os.environ.get('DEXJOCO_TRAIN_SPLIT') or SPLIT)
    split = read(split_path)
    if not isinstance(split, dict) or set(split.values()) != {'train'}:
        raise ValueError(f'Expected a nonempty mapping of episode IDs to "train": {split_path}')
    if len(set(keys)) != len(keys) or not set(split).issubset(keys):
        raise ValueError(f'Duplicate source IDs or missing selected episodes under {bundle}/manifests')
    if not os.environ.get('DEXJOCO_TRAIN_SPLIT') and set(split) != set(keys):
        raise ValueError('The official split must cover the full bundle. Specify DEXJOCO_TRAIN_SPLIT for custom data.')
    items = [(key, row) for key, row in zip(keys, rows) if key in split]
    if any(type(r['steps']) is not int or r['steps'] < 2 for _, r in items):
        raise ValueError('Each selected episode must contain at least one adjacent frame pair')
    info = dict(bundle=str(bundle), manifest_sha256={p.name: digest(p) for p in files},
                split_sha256=digest(split_path), episodes=len(items), train=len(items), val=0,
                representation='faas82_sided_v3_world_delta_rot6d',
                normalization='per_hand_train_quantile_q01_q99_rot6d_identity',
                faas_contract_sha256=digest(CONTRACT))
    return items, info


def convert(items, info, out):
    bundle = Path(info['bundle'])
    codecs, records, error = {}, [], 0.
    for i, (key, row) in enumerate(items):
        tensor, contract = bundle / row['tensor'], bundle / row['contract']
        if digest(tensor) != row['tensor_sha256'] or digest(contract) != row['contract_sha256']:
            raise ValueError(f'Source tensor or contract changed: {key}')
        hand, steps, videos = row['hand'], row['steps'], row['videos']
        instruction = read(contract)['instruction']
        if not instruction or 'front' not in videos or set(videos) - set(CAMERAS):
            raise ValueError(f'Invalid instruction or views: {key}')
        for v in videos.values():
            if (v['fps'] != 20 or v['frames'] != steps or v['effective_frames'] != steps
                    or (bundle / v['path']).stat().st_size != v['bytes']):
                raise ValueError(f'Invalid camera length or size: {key}/{v["path"]}')
        if hand not in codecs:
            codecs[hand] = FAAS82(hand)
        codec, payload = codecs[hand], {}
        with np.load(tensor, allow_pickle=False) as z:
            for kind in ('state', 'action'):
                x, m = z[kind], z[kind + '_mask']
                if len(x) != steps or m.shape != x.shape or not np.isfinite(x[m]).all():
                    raise ValueError(f'Invalid data at {key}/{kind}')
                payload[kind], payload[kind + '_mask'] = codec.encode(x, m, kind)
            restored = codec.decode_action(payload['action'], z['action_mask'])
            expected = np.where(z['action_mask'], z['action'], 0)
            np.testing.assert_allclose(restored, expected, atol=1e-10, rtol=1e-10)
            error = max(error, float(np.max(np.abs(restored - expected))))
        name = f'episode_{i:05d}.npz'
        np.savez_compressed(out / name, **payload)
        records.append(dict(episode=key, split='train', hand=hand, task=row['task'], steps=steps,
                            tensor=name, source_tensor=str(tensor), contract=str(contract),
                            videos=videos, prompt=f'Embodiment: {hand}. {instruction}',
                            source_sha256=row['tensor_sha256'], contract_sha256=row['contract_sha256']))
        if i % 100 == 0:
            print(f'FAAS82 {i}/{len(items)}', flush=True)
    stats = {}
    for hand in codecs:
        stats[hand] = {}
        for kind in ('state', 'action'):
            values, masks = [], []
            for row in records:
                if row['hand'] == hand:
                    with np.load(out / row['tensor'], allow_pickle=False) as z:
                        values.append(z[kind])
                        masks.append(z[kind + '_mask'])
            stats[hand][kind] = fit_quantile(np.concatenate(values), np.concatenate(masks), ROT)
    write(out / 'episodes.json', records)
    write(out / 'normalization.json', stats)
    write(out / 'receipt.json', dict(info, native_action_roundtrip_max_error=error))
    np.save(out / 'normalization_stats.npy', {'schema': 'dexjocox_per_hand_quantile_v1', 'groups': stats})


def prepare():
    root = Path(os.environ['DEXJOCO_PREPARED_ROOT'])
    bundle = Path(os.environ['DEXJOCO_BUNDLE']).resolve()
    items, info = sources(bundle)
    if (root / 'receipt.json').is_file():
        old = read(root / 'receipt.json')
        rows = read(root / 'episodes.json')
        if (any(old.get(k) != v for k, v in info.items() if k != 'bundle')
                or [r['episode'] for r in rows] != [key for key, _ in items]
                or any(r['steps'] != src['steps'] or r['videos'] != src['videos'] or r['split'] != 'train'
                       or r['source_sha256'] != src['tensor_sha256'] or r['contract_sha256'] != src['contract_sha256']
                       for r, (_, src) in zip(rows, items))
                or not all((root / r['tensor']).is_file() for r in rows)
                or not all((root / n).is_file() for n in ('normalization.json', 'normalization_stats.npy'))):
            raise ValueError(f'Incompatible FAAS82 cache, choose a new DEXJOCO_PREPARED_ROOT: {root}')
        print('Reusing FAAS82', root)
        return
    with lock(root), unpublished(root) as tmp:
        convert(items, info, tmp)
    print('Prepared FAAS82', root)


if __name__ == '__main__':
    prepare()
