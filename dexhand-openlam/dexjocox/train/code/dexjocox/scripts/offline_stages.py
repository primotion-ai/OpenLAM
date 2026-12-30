"""One worker per GPU, shared stage barriers, no per-node completion flags."""
from contextlib import contextmanager, nullcontext
from datetime import timedelta
import os
from pathlib import Path
import sys
import torch
import torch.distributed as dist

from stage_io import data_reader, lock

sys.path.insert(0, str(Path(os.environ['DEXJOCO_CODE_ROOT']) / 'benchmarks/dexjocox/la4096'))


class Group:
    def __init__(self):
        self.rank = dist.get_rank()
        self.size = dist.get_world_size()
        self.device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
        if torch.cuda.is_available():
            if torch.cuda.device_count() < int(os.environ['LOCAL_WORLD_SIZE']):
                raise RuntimeError('Requested more workers than visible GPUs')
            torch.cuda.set_device(self.device)

    def wait(self):
        dist.barrier()

    def once(self, fn, *args):
        # All ranks wait for rank zero to publish the result, including skip decisions.
        values = [fn(*args) if self.rank == 0 else None]
        dist.broadcast_object_list(values, src=0)
        return values[0]

    @contextmanager
    def writer(self, root):
        with lock(root) if self.rank == 0 else nullcontext():
            self.wait()
            yield
            self.wait()


def main(stage):
    dist.init_process_group('gloo', timeout=timedelta(hours=24))
    try:
        group = Group()
        if stage == '--all':
            from build_feature_cache import foundation
            from prepare_faas82 import prepare
            if torch.cuda.device_count() < int(os.environ['LOCAL_WORLD_SIZE']):
                raise RuntimeError('Not enough visible GPUs for --all')
            foundation()
            if not Path(os.environ['WAN_MODEL_ROOT']).is_dir():
                raise FileNotFoundError(os.environ['WAN_MODEL_ROOT'])
            group.once(prepare)
        reader = data_reader()
        if stage in ('--all', '--label'):
            from label_openlam import label
            label(reader, group)
        if stage in ('--all', '--cache'):
            from build_feature_cache import cache
            cache(reader, group)
        group.wait()
        if group.rank == 0:
            print('DexJoCo-X offline stages complete', stage, flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    if sys.argv[1:] not in (['--label'], ['--cache'], ['--all']):
        raise SystemExit('Expected --label, --cache or --all')
    main(sys.argv[1])
