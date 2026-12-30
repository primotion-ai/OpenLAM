"""Verify both heterogeneous nodes can rendezvous and complete an NCCL collective."""
import datetime
import os
import torch
import torch.distributed as dist

local = int(os.environ['LOCAL_RANK'])
torch.cuda.set_device(local)
dist.init_process_group('nccl', timeout=datetime.timedelta(minutes=5))
world = dist.get_world_size()
rows = [None] * world
dist.all_gather_object(rows, (int(os.environ['GROUP_RANK']), int(os.environ['LOCAL_WORLD_SIZE'])))
nodes = {}
for node, size in rows:
    if node in nodes and nodes[node] != size:
        raise RuntimeError('Ranks disagree about their local GPU counts')
    nodes[node] = size
if world != 14 or sorted(nodes.values()) != [6, 8] or any(rows.count((node,size)) != size for node,size in nodes.items()):
    raise RuntimeError(f'Expected two nodes, 8 + 6 = 14 GPUs, got {rows}')
value = torch.tensor([dist.get_rank() + 1.], device='cuda')
dist.all_reduce(value)
if value.item() != 105:
    raise RuntimeError(f'NCCL reduction failed: {value}')
if dist.get_rank() == 0:
    print('PASS: 8 + 6 GPU workers connected; NCCL all-reduce = 105; global batch = 14 * 14 = 196', flush=True)
dist.barrier()
dist.destroy_process_group()
