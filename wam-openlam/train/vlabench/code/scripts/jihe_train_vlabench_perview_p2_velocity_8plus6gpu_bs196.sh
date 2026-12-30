#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
common=$(cd "$root/../../common" && pwd)
source "$common/runtime.sh"
export VLABENCH_WORK=${VLABENCH_WORK:-"$OPENLAM_DATA_ROOT/vlabench"}
export VLABENCH_DATA=${VLABENCH_DATA:-"$VLABENCH_WORK/dataset"}
export VLABENCH_LABELS=${VLABENCH_LABELS:-"$VLABENCH_WORK/labels"}
export OPENWAM_RUN_ROOT=${OPENWAM_RUN_ROOT:-"$OPENLAM_OUTPUT_ROOT/vlabench_14gpu_bs196_6000"}
export WANDB_DIR="$OPENWAM_RUN_ROOT"
export PYTHONPATH="$root:$PYTHONPATH"
recipe=(--recipe 14gpu-6000 --labels "$VLABENCH_LABELS")
case "${1:-}" in
 --inspect|--check-data|--help|-h) exec "$py" "$root/train.py" "${recipe[@]}" "$@" ;;
 train) shift ;;
esac
if [[ "${1:-}" == --dry-run ]]; then VLABENCH_GPUS_PER_NODE=${VLABENCH_GPUS_PER_NODE:-8}; fi
available_gpus=${VLABENCH_GPUS_PER_NODE:-$("$py" -c 'import torch; print(torch.cuda.device_count())')}
[[ "$available_gpus" == 8 || "$available_gpus" == 6 ]] || { echo 'Each container must expose 8 or 6 GPUs (VLABENCH_GPUS_PER_NODE can override detection for --dry-run).' >&2; exit 1; }
# The reference normalizer assumes homogeneous nodes. Validate shared rendezvous
# fields with that helper, but let torchrun gather the actual local worker counts.
topology=$("$py" - "$available_gpus" <<'PY'
import os, shlex, sys
sys.path.insert(0, os.environ['OPENWAM_MAIN'] + '/benchmarks/dexjocox/la4096')
from topology import platform_environment
base = dict(os.environ)
if base.get('VLABENCH_MASTER_ADDR'):
    # Two separately created containers can use these explicit common settings.
    rank = base['VLABENCH_NODE_RANK']
    address = base['VLABENCH_MASTER_ADDR']
    port = base.get('VLABENCH_MASTER_PORT', '29500')
    for key in ('NNODES','NPROC_PER_NODE','WORLD_SIZE','NODE_RANK','MASTER_ADDR','MASTER_PORT','GROUP_RANK','RANK'):
        base.pop(key, None)
        base.pop('PET_'+key, None)
    base.update(NNODES='2', NODE_RANK=rank, MASTER_ADDR=address, MASTER_PORT=port)
for key in ('WORLD_SIZE','PET_WORLD_SIZE','NPROC_PER_NODE','PET_NPROC_PER_NODE'):
    base.pop(key, None)
env = platform_environment(base, 2, int(sys.argv[1]))
for key in ('NODE_RANK','MASTER_ADDR','MASTER_PORT'):
    print(f'export {key}={shlex.quote(env[key])}')
PY
)
eval "$topology"
# Jihe may allocate 8 GPUs to both nodes. Launch the requested 8+6 workers
# explicitly rather than accidentally turning the batch-196 recipe into 16 ranks.
if [[ "$NODE_RANK" == 0 ]]; then local_gpus=8; else local_gpus=6; fi
if (( available_gpus < local_gpus )); then
 echo "Node $NODE_RANK needs $local_gpus visible GPUs, found $available_gpus; use the 8-GPU container as node 0." >&2
 exit 1
fi
echo "[VLABench launch] node=$NODE_RANK visible_gpus=$available_gpus workers=$local_gpus total_workers=14 global_batch=196 optimizer_steps=6000 warmup=300"
# Required for torchrun's rank assignment with heterogeneous local worker counts.
export TORCH_ELASTIC_WORKER_IDENTICAL=0
unset WORLD_SIZE PET_WORLD_SIZE NPROC_PER_NODE PET_NPROC_PER_NODE
args=(--nnodes=2 --nproc-per-node="$local_gpus" --node-rank="$NODE_RANK" --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT")
if [[ "${1:-}" == --dry-run ]]; then
 shift
 printf '%q ' "$py" -m torch.distributed.run "${args[@]}" "$common/communication_check.py"; printf '\n'
 printf '%q ' "$py" -m torch.distributed.run "${args[@]}" "$root/train.py" "${recipe[@]}" "$@"; printf '\n'; exit 0
fi
"$py" -m torch.distributed.run "${args[@]}" "$common/communication_check.py"
if [[ "${1:-}" == --check-communication ]]; then exit 0; fi
mkdir -p "$OPENWAM_RUN_ROOT"
exec "$py" -m torch.distributed.run "${args[@]}" "$root/train.py" "${recipe[@]}" "$@"
