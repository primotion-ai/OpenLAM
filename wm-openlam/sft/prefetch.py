"""Decode a bounded number of future training windows in rank-local CPU memory."""

from concurrent.futures import ThreadPoolExecutor, wait

from .media import read


def decoded_windows(plan, root, batch, rank, world, first, last, align, depth, workers):
    """Yield the synchronous sample order, including each RNG after media sampling."""
    if depth < 0 or (depth and workers < 1):
        raise ValueError("Prefetch requires a nonnegative depth and positive worker count")
    slots = range(rank, ((batch + world - 1) // world) * world, world)
    cfg = plan.cfg

    def inputs(step):
        return [(slot, *plan.draw(step, min(slot, batch - 1), align)) for slot in slots]

    def decode(row, rng):
        frames, controls = read(row, root, cfg["frames"], cfg["size"], rng)
        return row, rng, frames, controls

    if depth == 0:
        for step in range(first, last + 1):
            for _, row, rng in inputs(step):
                yield decode(row, rng)
        return

    pending = {}
    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="rgb")

    def schedule(step):
        # Earlier steps enter the queue first. Start the slow videos first within each step.
        for slot, row, rng in sorted(inputs(step), key=lambda item: item[1]["source"] != "sekai"):
            pending[step, slot] = pool.submit(decode, row, rng)

    try:
        for step in range(first, min(first + depth, last + 1)):
            schedule(step)
        wait([pending[first, slot] for slot in slots])
        for step in range(first, last + 1):
            for slot in slots:
                yield pending.pop((step, slot)).result()
            if step + depth <= last:
                schedule(step + depth)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
