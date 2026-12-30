#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
source "$root/../../common/runtime.sh"
export LIBERO_NODES=${LIBERO_NODES:-1}
[[ "$LIBERO_NODES" == 1 || "$LIBERO_NODES" == 2 ]] || { echo 'Expected 1 or 2 nodes x 8 GPUs.' >&2; exit 1; }
gpus=$((LIBERO_NODES * 8))
libero="$OPENLAM_DATA_ROOT/libero"
export OPENWAM_RUN_ROOT=${OPENWAM_RUN_ROOT:-"$OPENLAM_OUTPUT_ROOT/libero_${gpus}gpu_bs256_ep10"}
export LIBERO_RAW_ROOT=${LIBERO_RAW_ROOT:-"$libero/raw"}
export LIBERO_DATA_ROOT=${LIBERO_DATA_ROOT:-"$libero/native_delta_eef10"}
export LIBERO_VIDEO_CACHE=${LIBERO_VIDEO_CACHE:-"$libero/video"}
export LIBERO_TEACHER_CACHE=${LIBERO_TEACHER_CACHE:-"$libero/labels"}
export LIBERO_LA_ALIGNMENT=${LIBERO_LA_ALIGNMENT:-"$root/config/alignment.json"}
stats="$LIBERO_TEACHER_CACHE/la_stats.json"
if [[ ! -f "$stats" ]]; then stats="$root/config/la_stats.json"; fi
export LIBERO_LA_STATS=${LIBERO_LA_STATS:-"$stats"}
export PYTHONPATH="$root/adapter:$PYTHONPATH"
export WANDB_DIR="$OPENWAM_RUN_ROOT"
entry="$root/benchmarks/libero-plus/per_view_p2/train.py"
prepare="$root/adapter/prepare_data.py"
case "${1:-}" in
 --inspect|--check-data|--help|-h) exec "$py" "$entry" "$@" ;;
 --prepare-data) exec "$py" "$prepare" ;;
esac
if [[ "$LIBERO_NODES" == 1 ]]; then
 dist=(--standalone --nnodes=1)
else
 topology=$("$py" "$OPENWAM_MAIN/benchmarks/dexjocox/la4096/topology.py" --nodes 2)
 eval "$topology"
 dist=(--nnodes=2 --node-rank="$NODE_RANK" --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT")
fi
dry=0
if [[ "${1:-}" == --dry-run ]]; then dry=1; shift; fi
prepare_data=1
if [[ "${1:-}" == --train-only ]]; then prepare_data=0; shift; fi
if (( dry )); then
 if (( prepare_data )); then printf '%q ' "$py" "$prepare"; printf '\n'; fi
 printf '%q ' "$py" -m torch.distributed.run "${dist[@]}" --nproc-per-node=8 "$entry" "$@"
 printf '\n'
 exit 0
fi
if (( prepare_data )); then "$py" "$prepare"; fi
mkdir -p "$OPENWAM_RUN_ROOT"
exec "$py" -m torch.distributed.run "${dist[@]}" --nproc-per-node=8 "$entry" "$@"
