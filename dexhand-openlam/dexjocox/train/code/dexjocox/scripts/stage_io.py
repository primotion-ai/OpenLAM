"""Shared, restart-safe I/O for the offline DexJoCo-X stages."""
import fcntl
import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

CAMERAS = ('front', 'wrist_left', 'wrist_right')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(data, indent=2) + '\n')
    tmp.replace(path)


@contextmanager
def lock(root):
    root.parent.mkdir(parents=True, exist_ok=True)
    with (root.parent / ('.' + root.name + '.lock')).open('a') as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f'Another job is writing {root}') from None
        yield


@contextmanager
def unpublished(root):
    """Publish only complete CPU stages, without replacing user data."""
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f'Incomplete or incompatible directory, choose a new path: {root}')
    with TemporaryDirectory(dir=root.parent, prefix='.' + root.name + '-') as tmp:
        yield Path(tmp)
        Path(tmp).rename(root)


def data_reader():
    from dataset_native80 import Native80Reader
    reader = Native80Reader(os.environ['DEXJOCO_PREPARED_ROOT'])
    rows = reader.rows
    if (reader.dim != 82 or not rows or len(reader) != sum(row['steps'] for row in rows)
            or reader.receipt.get('train', len(rows)) != len(rows)
            or len({row['tensor'] for row in rows}) != len(rows)
            or len({row['episode'] for row in rows}) != len(rows)):
        raise ValueError('FAAS82 dimensions, episode IDs or train split counts are inconsistent')
    if os.environ.get('DEXJOCO_TRAIN_SPLIT'):
        split = read(Path(os.environ['DEXJOCO_TRAIN_SPLIT']))
        if split != {row['episode']: 'train' for row in rows}:
            raise ValueError('Prepared data differs from DEXJOCO_TRAIN_SPLIT')
    for row in rows:
        views = row['videos']
        if (type(row['steps']) is not int or row['steps'] < 2 or 'front' not in views or set(views) - set(CAMERAS)
                or any(v['fps'] != 20 or v['frames'] != row['steps'] or v['effective_frames'] != row['steps']
                       for v in views.values())):
            raise ValueError(f"Camera or frame alignment mismatch: {row['episode']}")
    reader.bundle = Path(os.environ.get('DEXJOCO_BUNDLE') or reader.bundle)
    return reader
