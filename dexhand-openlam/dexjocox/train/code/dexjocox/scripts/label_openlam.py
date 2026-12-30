"""Generate three independent adjacent-frame teacher targets per transition."""
import hashlib
import os
from pathlib import Path

import numpy as np
import torch

from clean_teacher import REVISION, export, load_encoder, teacher_info
from la_data import LabelCache
from label_stats import prepare, validate
from stage_io import CAMERAS, digest, read, write
from teacher_video import episode_rgb


def location(out, row):
    key = hashlib.sha256(row['tensor'].encode()).hexdigest()[:24]
    return out / 'episodes' / (key + '.npy')


def contract(reader, teacher):
    return dict(teacher=teacher, teacher_revision=REVISION, cameras=list(CAMERAS),
                representation='posterior_mean', gap=1, hz=20, shape=[3, 7, 1024],
                dtype='float32', encoder_weights='bfloat16', episodes=len(reader.rows),
                dataset_sha256=digest(reader.root / 'episodes.json'))


def generate(model, device, reader, row, path, signature, batch):
    length = row['steps']
    tmp = path.with_suffix('.partial.npy')
    labels = np.lib.format.open_memmap(tmp, mode='w+', dtype=np.float32,
                                      shape=(length - 1, 3, 7, 1024))
    present = [c in row['videos'] for c in CAMERAS]
    for i, camera in enumerate(CAMERAS):
        if not present[i]:
            labels[:, i] = 0
            continue
        info = row['videos'][camera]
        video = reader.bundle / info['path']
        if digest(video) != info['sha256']:
            raise ValueError(f'Video differs from its manifest: {video}')
        rgb = episode_rgb(dict(path=str(video), bytes=info['bytes'],
                               mtime_ns=video.stat().st_mtime_ns, offset_seconds=0), length)
        for start in range(0, length - 1, batch):
            end = min(start + batch, length - 1)
            pairs = np.stack((rgb[start:end], rgb[start + 1:end + 1]), axis=1)
            tokens = model(torch.from_numpy(pairs).to(device)).cpu().numpy()
            if tokens.shape != (end - start, 7, 1024) or not np.isfinite(tokens).all():
                raise ValueError(f'Invalid posterior: {video}, transition {start}')
            labels[start:end, i] = tokens
        del rgb
    labels.flush()
    del labels
    tmp.replace(path)
    write(path.with_suffix('.json'), dict(tensor=row['tensor'], cameras=present,
                                         manifest=signature, sha256=digest(path)))


def check_complete(reader, out):
    path = out / 'manifest.json'
    if not path.is_file():
        if out.exists() and any(out.iterdir()):
            raise ValueError(f'Refusing to reuse unrecognized labels: {out}')
        return False
    old = read(path)
    ckpt = Path(os.environ['OPENLAM_TEACHER'])
    # A complete cache can be reused on a machine without the source checkpoint.
    teacher = teacher_info(ckpt) if ckpt.exists() else old['teacher']
    if any(old.get(k) != v for k, v in contract(reader, teacher).items()):
        raise ValueError(f'Dataset, camera layout or teacher mismatch. Use a fresh labels directory: {path}')
    if not (out / 'COMPLETE.json').exists() and not all(
            location(out, row).with_suffix('.json').is_file() for row in reader.rows):
        if old.get('format') != 'openlam_dexjoco_v1':
            raise ValueError(f'Use a separate directory for new labels: {out}')
        return False
    cache = LabelCache(out, reader, allow_receipts=True)
    # Historical all-receipt sets already have matching statistics in the package.
    stats = out / 'la_normalization.json'
    if not stats.exists() and old.get('format') != 'openlam_dexjoco_v1':
        stats = Path(os.environ['OPENWAM_LA_FROZEN_STATS'])
    if stats.exists():
        validate(read(stats), cache.signature, cache.layout)
        if old.get('format') == 'openlam_dexjoco_v1' and not (out / 'COMPLETE.json').exists():
            return False
        return True
    return False


def setup(reader, out):
    need_teacher = any(not location(out, row).with_suffix('.json').exists() for row in reader.rows)
    if need_teacher and not torch.cuda.is_available():
        raise RuntimeError('New OpenLAM labels require CUDA')
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / 'manifest.json'
    if not need_teacher:
        if not manifest.is_file():
            raise ValueError('Label receipts require their original manifest')
        return
    ckpt = Path(os.environ['OPENLAM_TEACHER'])
    teacher = teacher_info(ckpt)
    if manifest.exists():
        if read(manifest)['teacher'] != teacher:
            raise ValueError('Choose a new labels directory when changing teachers')
    else:
        if len({location(out, row) for row in reader.rows}) != len(reader.rows):
            raise ValueError('Duplicate episode IDs')
        write(manifest, dict(contract(reader, teacher), format='openlam_dexjoco_v1'))
    (out / 'episodes').mkdir(exist_ok=True)
    export(ckpt, out, teacher)


def finalize(reader, out):
    cache = LabelCache(out, reader, allow_receipts=True)
    os.environ.setdefault('OPENWAM_LA_STATS_WORKERS', '8')
    stats = prepare(cache, reader, out / 'la_normalization.json')
    print('LA transitions per camera', stats['transitions'], flush=True)
    write(out / 'COMPLETE.json', dict(passed=True, manifest_sha256=cache.signature,
                                      episodes=len(reader.rows)))


def label(reader, group):
    out = Path(os.environ['DEXJOCO_LA_LABELS'])
    batch = int(os.getenv('DEXJOCO_LABEL_BATCH', '64'))
    if batch < 1:
        raise ValueError('DEXJOCO_LABEL_BATCH must be positive')
    if group.once(check_complete, reader, out):
        cache = LabelCache(out, reader, allow_receipts=True)
        for row in reader.rows[group.rank::group.size]:
            cache.read_for_stats(row)
        group.wait()
        if group.rank == 0:
            print(f'Reusing {len(reader.rows)} verified label receipts and matching statistics', out, flush=True)
        return
    with group.writer(out):
        group.once(setup, reader, out)
        signature = digest(out / 'manifest.json')
        model = None
        for i, row in enumerate(reader.rows[group.rank::group.size]):
            path = location(out, row)
            receipt = path.with_suffix('.json')
            if receipt.exists():
                if read(receipt) != dict(tensor=row['tensor'], cameras=[c in row['videos'] for c in CAMERAS],
                                         manifest=signature, sha256=digest(path)):
                    raise ValueError(f'Invalid saved episode: {path}')
                continue
            if model is None:
                model = load_encoder(out, group.device)
            generate(model, group.device, reader, row, path, signature, batch)
            if i % 10 == 0:
                print(f'Label rank={group.rank} episode={row["tensor"]} local={i + 1}', flush=True)
        del model
        torch.cuda.empty_cache()
        group.wait()
        group.once(finalize, reader, out)
