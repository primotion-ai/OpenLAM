"""Parallelize CPU preparation around the original RoboTwin video-cache writer."""
from collections import deque
from datetime import timedelta
import fcntl
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import importlib.util
import json
import os
from pathlib import Path
from queue import SimpleQueue
import sys


class EpisodePrefetch:
    """Decode independent episodes concurrently and return them in the original rank order."""

    def __init__(self, reader, jobs, receipt_dir, pool, workers, byte_budget):
        self.reader = reader
        self.pool = pool
        self.workers = workers
        self.byte_budget = byte_budget
        self.pending = deque()
        self.pending_bytes = 0
        self.jobs = (job for job in jobs
                     if not (receipt_dir / job[0][:2] / (job[0] + ".json")).is_file())
        self.next_job = next(self.jobs, None)
        self.started = False
        self.sources = reader.sources

    def refill(self):
        while self.next_job is not None and len(self.pending) < self.workers:
            _, length, _, key, views = self.next_job
            # Estimate the two decoded camera streams plus the assembled RGB canvases.
            # Admit at least one episode even when it is unusually long.
            size = length * 384 * 320 * 3 * 3
            if self.pending and self.pending_bytes + size > self.byte_budget:
                break
            future = self.pool.submit(self.reader.canvases, key, views)
            self.pending.append((key, size, future))
            self.pending_bytes += size
            self.next_job = next(self.jobs, None)

    def canvases(self, key, views):
        if not self.started:
            # Complete the original exact online-reader parity audit before sharing
            # its read-only index across decoder threads. Every PyAV call owns its container.
            if self.next_job is None or self.next_job[3] != key:
                raise RuntimeError(f"Unexpected first RoboTwin video job {key}")
            result = self.reader.canvases(key, views)
            self.started = True
            self.next_job = next(self.jobs, None)
        else:
            expected, size, future = self.pending.popleft()
            if expected != key:
                raise RuntimeError(f"RoboTwin video job order mismatch: expected {expected}, got {key}")
            result = future.result()
            self.pending_bytes -= size
        self.refill()
        return result


def prefetch_batches(batches, executor):
    """Stage one additional CPU window batch while the GPU encodes the current batch."""
    end = object()
    iterator = iter(batches)
    future = executor.submit(next, iterator, end)
    while True:
        batch = future.result()
        if batch is end:
            return
        future = executor.submit(next, iterator, end)
        yield batch


def decoder_initializer(workers):
    # A rank's allowed affinity can be larger than its cgroup CPU-time budget.
    # PyAV creates its codec threads inside the caller; inheriting one CPU avoids
    # a second fully parallel FFmpeg pool inside each parallel episode decoder.
    allowed = sorted(os.sched_getaffinity(0))
    cores = {}
    for cpu in allowed:
        topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        sibling_file = topology / "thread_siblings_list"
        siblings = sibling_file.read_text().strip() if sibling_file.is_file() else str(cpu)
        cores.setdefault(siblings, cpu)
    ordered = list(cores.values())
    ordered.extend(cpu for cpu in allowed if cpu not in ordered)
    assignments = SimpleQueue()
    for i in range(workers):
        assignments.put(ordered[i % len(ordered)])

    def pin():
        os.sched_setaffinity(0, {assignments.get_nowait()})
    return pin


