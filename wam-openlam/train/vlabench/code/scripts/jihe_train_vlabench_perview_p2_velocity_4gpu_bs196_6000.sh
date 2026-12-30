#!/usr/bin/env bash
set -euo pipefail
# One node, four workers: 4 x microbatch 49 x accumulation 1 = global batch 196.
root=$(cd "$(dirname "$0")/.." && pwd)
source "$root/../../common/runtime.sh"
# This environment's large ZeRO-2 AdamW partitions produce invalid moments
# with expandable segments. Keep the standard allocator for this four-GPU run.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False
export VLABENCH_WORK=${VLABENCH_WORK:-"$OPENLAM_DATA_ROOT/vlabench"}
export VLABENCH_DATA=${VLABENCH_DATA:-"$VLABENCH_WORK/dataset"}
export VLABENCH_LABELS=${VLABENCH_LABELS:-"$VLABENCH_WORK/labels"}
export OPENWAM_RUN_ROOT=${OPENWAM_RUN_ROOT:-"$OPENLAM_OUTPUT_ROOT/vlabench_4gpu_bs196_6000"}
export WANDB_DIR="$OPENWAM_RUN_ROOT"
export PYTHONPATH="$root:$PYTHONPATH"
recipe=(--recipe 4gpu-6000 --labels "$VLABENCH_LABELS")
case "${1:-}" in
 --inspect|--check-data|--help|-h) exec "$py" "$root/train.py" "${recipe[@]}" "$@" ;;
 train) shift ;;
esac
nodes=${NNODES:-${PET_NNODES:-1}}
if [[ "$nodes" != 1 ]]; then
 echo 'This VLABench entry requires one node with four GPUs.' >&2; exit 1
fi
dist=(--standalone --nnodes=1 --nproc-per-node=4)
if [[ "${1:-}" == --dry-run ]]; then
 shift
 printf '%q ' "$py" -m torch.distributed.run "${dist[@]}" "$root/train.py" "${recipe[@]}" "$@"
 printf '\n'
 exit 0
fi
available_gpus=$("$py" -c 'import torch; print(torch.cuda.device_count())')
if (( available_gpus < 4 )); then
 echo "This VLABench entry needs four visible GPUs; found $available_gpus." >&2; exit 1
fi
export TORCH_ELASTIC_WORKER_IDENTICAL=1
unset WORLD_SIZE PET_WORLD_SIZE NPROC_PER_NODE PET_NPROC_PER_NODE
echo '[VLABench launch] nodes=1 workers=4 microbatch=49 accumulation=1 global_batch=196 optimizer_steps=6000 warmup=300'
mkdir -p "$OPENWAM_RUN_ROOT"
exec "$py" -m torch.distributed.run "${dist[@]}" "$root/train.py" "${recipe[@]}" "$@"
