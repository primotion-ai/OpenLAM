"""Per-GPU CPU placement for the two LIBERO latent preprocessing stages."""
import ctypes
import json
import math
import os
from pathlib import Path


def _quota():
    """Tightest visible v2/v1 CPU bandwidth limit, in CPU equivalents."""
    memberships = [line.split(":", 2) for line in Path("/proc/self/cgroup").read_text().splitlines()]
    limits = []
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        before, after = line.split(" - ", 1)
        kind, _, options = after.split()[:3]
        if kind not in ("cgroup2", "cgroup") or (kind == "cgroup" and "cpu" not in options.split(",")):
            continue
        root, mount = map(Path, before.split()[3:5])
        if kind == "cgroup2":
            groups = [g for _, controllers, g in memberships if not controllers]
        else:
            groups = [g for _, controllers, g in memberships if "cpu" in controllers.split(",")]
        for g in groups:
            group = Path(g)
            path = mount / group.relative_to(root) if group.is_relative_to(root) else mount
            # A container may only expose its subtree through the root of the mount.
            while path.is_relative_to(mount):
                try:
                    if kind == "cgroup2":
                        quota, period = (path / "cpu.max").read_text().split()
                    else:
                        quota = (path / "cpu.cfs_quota_us").read_text()
                        period = (path / "cpu.cfs_period_us").read_text()
                    if quota != "max" and int(quota) > 0:
                        limits.append(int(quota) / int(period))
                except FileNotFoundError:
                    pass
                if path == mount:
                    break
                path = path.parent
    return min(limits) if limits else None


def _gpu_nodes(count):
    """Use CUDA's own visible device ordering, including remapped ordinals."""
    nodes = [-1] * count
    try:
        driver = ctypes.CDLL("libcuda.so.1")
        if driver.cuInit(0):
            return nodes
        for i in range(count):
            device = ctypes.c_int()
            bus = ctypes.create_string_buffer(32)
            if driver.cuDeviceGet(ctypes.byref(device), i) or driver.cuDeviceGetPCIBusId(bus, len(bus), device):
                continue
            domain, busnum, slot = bus.value.decode().lower().split(":")
            pci = f"{int(domain, 16):04x}:{busnum}:{slot}"
            file = Path("/sys/bus/pci/devices") / pci / "numa_node"
            if file.is_file():
                nodes[i] = int(file.read_text())
    except (OSError, AttributeError, ValueError):
        pass
    return nodes


def _cpu_topology(cpus):
    records = []
    for cpu in cpus:
        folder = Path("/sys/devices/system/cpu") / f"cpu{cpu}"
        node = next(folder.glob("node[0-9]*"), None)
        package = folder / "topology/physical_package_id"
        core = folder / "topology/core_id"
        records.append((int(node.name[4:]) if node else -1,
                        int(package.read_text()) if package.is_file() else 0,
                        int(core.read_text()) if core.is_file() else cpu, cpu))
    return sorted(records)


def _partition(records, gpu_nodes):
    """Assign local CPUs first, keep SMT siblings together when seats permit."""
    count = len(gpu_nodes)
    shares = [len(records) // count + (i < len(records) % count) for i in range(count)]
    masks = [set() for _ in gpu_nodes]
    available = {cpu for _, _, _, cpu in records}
    for local_only in (True, False):
        for i, node in enumerate(gpu_nodes):
            for cpu_node, _, _, cpu in records:
                if len(masks[i]) == shares[i]:
                    break
                if cpu in available and (not local_only or cpu_node == node):
                    available.remove(cpu)
                    masks[i].add(cpu)
    # Extremely small allocations must time-share between GPU workers.
    for i, mask in enumerate(masks):
        if not mask:
            mask.add(records[i % len(records)][3])
    return masks


def configure_worker():
    """Pin this torchrun worker and return its CPU budget for outer decode tasks."""
    rank = int(os.environ["LOCAL_RANK"])
    size = int(os.environ["LOCAL_WORLD_SIZE"])
    if size < 1 or not 0 <= rank < size:
        raise ValueError(f"Invalid local rank {rank}/{size}")
    inherited = os.sched_getaffinity(0)
    # Standard torchrun has one launcher per node. If an external launcher has
    # additionally pinned each worker, preserve its binding.
    parent_mask = os.sched_getaffinity(os.getppid())
    nodes = _gpu_nodes(size)
    common_mask = parent_mask if inherited < parent_mask else inherited
    masks = _partition(_cpu_topology(common_mask), nodes)
    assigned = masks[rank] if common_mask == inherited else inherited
    quota = _quota()
    capacity = len(common_mask) if quota is None else min(len(common_mask), math.ceil(quota))
    budget = min(len(assigned), max(1, capacity // size + (rank < capacity % size)))
    os.sched_setaffinity(0, assigned)
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    print(json.dumps(dict(event="latent_cpu_affinity", rank=int(os.environ.get("RANK", rank)),
                          local_rank=rank, local_world_size=size, gpu_numa=nodes[rank],
                          allowed_logical_cpus=len(common_mask), cpu_quota=quota,
                          cpu_ids=sorted(assigned), cpu_budget=budget, native_threads=1)), flush=True)
    return budget
