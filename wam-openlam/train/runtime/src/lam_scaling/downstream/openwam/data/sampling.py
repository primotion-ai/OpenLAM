"""Preserve continuous-cache and Accelerate even-batch epoch sampling."""

import math

import numpy as np
import torch
from accelerate.data_loader import prepare_data_loader


def as_list(value):
    return value


def index_loader(n, micro, rank, world, seed=42):
    g = torch.Generator().manual_seed(seed)
    raw = torch.utils.data.DataLoader(
        range(n),
        batch_size=micro,
        shuffle=True,
        drop_last=False,
        collate_fn=as_list,
        generator=g,
        num_workers=0,
    )
    return prepare_data_loader(
        raw,
        device=torch.device("cpu"),
        num_processes=world,
        process_index=rank,
        split_batches=False,
        put_on_device=False,
        rng_types=[],
        even_batches=True,
        use_seedable_sampler=False,
    )


class EpochBatches:
    """Continuous shuffled full-cache passes; no redefinition of 10 epochs."""

    def __init__(self, n, start, end, global_batch, micro, rank, world, seed=42):
        (self.n, self.start, self.end) = (n, start, end)
        self.seed = seed
        (self.global_batch, self.micro, self.rank, self.world) = (global_batch, micro, rank, world)

    def __iter__(self):
        cached_epoch = -1
        perm = None
        for step in range(self.start, self.end):
            pos = step * self.global_batch
            remain = self.global_batch
            parts = []
            while remain:
                (epoch, offset) = divmod(pos, self.n)
                if epoch != cached_epoch:
                    perm = np.random.default_rng(self.seed + epoch).permutation(self.n)
                    cached_epoch = epoch
                take = min(remain, self.n - offset)
                parts.append(perm[offset : offset + take])
                pos += take
                remain -= take
            ids = np.concatenate(parts)
            local = self.global_batch // self.world
            ids = ids[self.rank * local : (self.rank + 1) * local]
            for i in range(0, local, self.micro):
                yield ids[i : i + self.micro].tolist()

    def __len__(self):
        return (self.end - self.start) * self.global_batch // self.world // self.micro


class OfficialEpochBatches:
    """Replay epoch shuffles and even batches; resume counts completed optimizer updates."""

    def __init__(self, n, start, end, global_batch, micro, rank, world, seed=42):
        if global_batch != micro * world:
            raise ValueError("Tail recipe requires accumulation=1")
        self.n, self.start, self.end, self.micro, self.rank, self.world, self.seed = (
            n,
            start,
            end,
            micro,
            rank,
            world,
            seed,
        )

    def __len__(self):
        return self.end - self.start

    def __iter__(self):
        loader = index_loader(self.n, self.micro, self.rank, self.world, self.seed)
        step = 0
        for epoch in range(math.ceil(self.end / len(loader))):
            loader.set_epoch(epoch)
            for ids in loader:
                if step >= self.end:
                    return
                if step >= self.start:
                    yield ids
                step += 1
