#!/usr/bin/env bash
# One invocation on each allocated node. No scheduler or background jobs.
set -euo pipefail
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
case "${1:-}" in
  libero)       entry=libero/code/scripts/jihe_train_libero_plus_perview_p2_velocity_16gpu_bs256.sh ;;
  vlabench)     entry=vlabench/code/scripts/jihe_train_vlabench_perview_p2_velocity_8plus6gpu_bs196.sh ;;
  vlabench-4)   entry=vlabench/code/scripts/jihe_train_vlabench_perview_p2_velocity_4gpu_bs196_6000.sh ;;
  robotwin)     entry=robotwin/code/scripts/jihe_train_robotwin_perview_p2_velocity_32gpu_bs256.sh ;;
  robotwin-16)  entry=robotwin/code/scripts/jihe_train_robotwin_perview_p2_velocity_16gpu_bs256.sh ;;
  dexjoco)      entry=../../dexhand-openlam/dexjocox/train/2/launch.sh ;;
  dexjoco-[1-6]|dexjoco-A[1-6]) entry=../../dexhand-openlam/dexjocox/train/${1: -1}/launch.sh ;;
  ''|-h|--help|--list)
    cat <<'HELP'
Usage: bash train.sh RECIPE [--dry-run | --inspect | --resume DIR]
  libero        2 x 8 GPUs, batch 256, 10690 updates
  vlabench      8 + 6 GPUs, batch 196, 6000 updates
  vlabench-4    1 x 4 GPUs, batch 196, 6000 updates
  robotwin      4 x 8 GPUs, batch 256, 10675 updates (build/reuse video cache)
  robotwin-16   2 x 8 GPUs, batch 256, 10675 updates (prebuilt cache)
  For the five recipes above, use --label [--stage plan|extract|stats|all|verify|probe|compare].
  See labeling/README.md or run bash train.sh libero --label --help.
  dexjoco       4 x 8 GPUs, batch 512, 10000 updates (A2, main)
                [--prepare-data|--label|--cache|--train-only|--all] [--dry-run]
                [--config FILE] [--num-gpus N] [--batch-size N] [KEY=VALUE ...]
  dexjoco-A1 through dexjoco-A6 select Table 17 presets (also dexjoco-1 through dexjoco-6)
Use --dry-run to print the launch commands without allocating GPUs.
HELP
    exit 0 ;;
  *) echo "Unknown recipe '$1'. Run bash train.sh --list." >&2; exit 2 ;;
esac
recipe=$1
shift
if [[ $recipe != dexjoco* && ${1:-} == --label ]]; then
    shift
    export PYTHONPATH="$repo:$repo/../..:$repo/runtime/openwam/model${PYTHONPATH:+:$PYTHONPATH}"
    export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
    exec "${OPENWAM_PYTHON:-python3}" -m labeling "${recipe%%-*}" "$@"
fi
# Sample rendezvous values are confined to command previews.
if [[ $recipe != dexjoco* && "${1:-}" == --dry-run ]]; then
    if [[ -z ${NODE_RANK:-}${PET_NODE_RANK:-}${GROUP_RANK:-}${RANK:-} ]]; then export NODE_RANK=0; fi
    export MASTER_ADDR=${MASTER_ADDR:-${PET_MASTER_ADDR:-train-master}}
    export MASTER_PORT=${MASTER_PORT:-${PET_MASTER_PORT:-29500}}
fi
exec bash "$repo/$entry" "$@"
