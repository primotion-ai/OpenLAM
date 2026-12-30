"""Materialize FAAS82 normalized state, action and validity arrays."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import numpy as np

from native80 import normalize
from stage_io import digest, lock, read, unpublished, write


def build_frames(reader):
    root = Path(os.environ['DEXJOCO_FRAME_CACHE'])
    ids = {k: digest(reader.root / k) for k in ('episodes.json', 'normalization.json', 'receipt.json')}
    shape = (len(reader), 82)
    types = dict(state='f4', action='f4', state_mask='?', action_mask='?')
    if (root / 'complete.json').exists():
        if read(root / 'complete.json') != ids:
            raise ValueError(f'Frame cache belongs to another dataset: {root}')
        for key, dtype in types.items():
            data = np.load(root / (key + '.npy'), mmap_mode='r', allow_pickle=False)
            if data.shape != shape or data.dtype != dtype:
                raise ValueError(f'Invalid frame array: {key}')
        print('Reusing frame cache', root)
        return
    with lock(root), unpublished(root) as out:
        tables = {k: np.lib.format.open_memmap(out / (k + '.npy'), mode='w+', dtype=dt, shape=shape)
                  for k, dt in types.items()}

        def convert(i):
            row = reader.rows[i]
            idx = slice(0 if i == 0 else reader.ends[i - 1], reader.ends[i])
            with np.load(reader.root / row['tensor'], allow_pickle=False) as z:
                for k in ('action', 'state'):
                    mask = z[k + '_mask']
                    tables[k][idx] = normalize(z[k], mask, reader.stats[row['hand']][k])
                    tables[k + '_mask'][idx] = mask

        with ThreadPoolExecutor(8) as pool:
            list(pool.map(convert, range(len(reader.rows))))
        for table in tables.values():
            table.flush()
        write(out / 'complete.json', ids)
    print('Prepared frames', len(reader), root)
