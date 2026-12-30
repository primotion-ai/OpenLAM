#!/usr/bin/env bash
set -euo pipefail
# Four 8-GPU nodes; global batch 256 = 32 GPUs x 8 samples x accumulation 1.
# Independent per-camera 7168 -> 4096 projections; modality-causal P2, LA loss 0.1.
# Submit as an independent 32-GPU job; use that job's own rendezvous settings.
root=$(cd "$(dirname "$0")/.." && pwd)
source "$root/../../common/runtime.sh"
rt="$root/adapter/rt"
lib="$root/adapter/lib"
data="$OPENLAM_DATA_ROOT/robotwin"
export OPENWAM_RUN_ROOT=${OPENWAM_RUN_ROOT:-"$OPENLAM_OUTPUT_ROOT/robotwin_32gpu_bs256_ep5"}
export ROBOTWIN_RAW_ROOT=${ROBOTWIN_RAW_ROOT:-"$data/demo_clean"}
export ROBOTWIN_PLAN=${ROBOTWIN_PLAN:-"$data/robotwin_official_gap1.jsonl"}
export ROBOTWIN_LA_CACHE=${ROBOTWIN_LA_CACHE:-"$data/labels"}
export ROBOTWIN_ACTION_CACHE=${ROBOTWIN_ACTION_CACHE:-"$data/eef_action"}
export ROBOTWIN_JITTER_ROOT=${ROBOTWIN_JITTER_ROOT:-"$data/jitter"}
export LIBERO_ADAPTER="$lib"
export PYTHONPATH="$root/openwam/model/latent_action:$rt:$lib:$PYTHONPATH"
export WANDB_DIR=${WANDB_DIR:-"$OPENWAM_RUN_ROOT"}
export ROBOTWIN_NODES=${NNODES:-${PET_NNODES:-4}}
export ROBOTWIN_GPUS_PER_NODE=${ROBOTWIN_GPUS_PER_NODE:-8}
if [[ "$ROBOTWIN_NODES" != 4 || "$ROBOTWIN_GPUS_PER_NODE" != 8 ]]; then
    echo "This launcher requires 4 nodes x 8 GPUs (32 GPUs total)." >&2
    exit 1
fi
if [[ -n ${ROBOTWIN_MICROBATCH:-} && "$ROBOTWIN_MICROBATCH" != 8 ]]; then
    echo "This launcher requires ROBOTWIN_MICROBATCH=8 (global batch 256)." >&2
    exit 1
fi
export ROBOTWIN_MICROBATCH=8
entry="$root/benchmarks/robotwin/per_view_p2/train.py"
if [[ "${1:-}" == --prepare-actions ]]; then
    exec "$py" "$rt/data_rt.py" --prepare
fi
dry_run=0
if [[ "${1:-}" == --dry-run ]]; then dry_run=1; shift; fi
mode=all
case "${1:-}" in
    --video-only) mode=video; shift ;;
    --train-only) mode=train; shift ;;
esac
for arg in "$@"; do
    case "$arg" in
        --inspect|--check-data|--check-data-all|--check-model|--check-architecture|--help|-h) exec "$py" "$entry" "$@" ;;
    esac
done
# Validate the same Jihe/PET rank and rendezvous variables as the LIBERO launcher.
if [[ "$ROBOTWIN_NODES" == 1 ]]; then
    dist=(--standalone --nnodes=1)
else
    topology=$("$py" - "$OPENWAM_MAIN" <<'PY'
import os, shlex, sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1]) / "benchmarks/dexjocox/la4096"))
from topology import platform_environment
env = platform_environment(os.environ, int(os.environ["ROBOTWIN_NODES"]), int(os.environ["ROBOTWIN_GPUS_PER_NODE"]))
for key in ("NODE_RANK", "MASTER_ADDR", "MASTER_PORT"):
    print(f"export {key}={shlex.quote(env[key])}")
PY
)
    eval "$topology"
    dist=(--nnodes="$ROBOTWIN_NODES" --node-rank="$NODE_RANK" --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT")
fi
run_stage() {
    if [[ "$dry_run" == 1 ]]; then
        printf '%q ' "$@"
        printf '\n'
    else
        "$@"
    fi
}
if [[ "$dry_run" != 1 ]]; then mkdir -p "$WANDB_DIR"; fi
if [[ "$mode" != train ]]; then
    for epoch in 0 1 2 3 4; do
        epoch_root="$ROBOTWIN_JITTER_ROOT/epoch_$epoch"
        cache="$epoch_root/robotwin_clean/video"
        if [[ -s "$cache/_SUCCESS.json" ]]; then
            echo "[RoboTwin] reuse video cache epoch $epoch: $cache"
            continue
        fi
        echo "[RoboTwin] prepare video cache epoch $epoch with 32 GPUs: $cache"
        run_stage env LATENT_OUTPUT_ROOT="$epoch_root" ROBOTWIN_JITTER_EPOCH="$epoch" ROBOTWIN_VIDEO_CACHE="$cache" \
        VIDEO_FORWARD_BATCH="${ROBOTWIN_VAE_FORWARD_BATCH:-256}" \
        OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
        "$py" -m torch.distributed.run "${dist[@]}" --nproc-per-node="$ROBOTWIN_GPUS_PER_NODE" \
            "$root/benchmarks/robotwin/video_cache/video_rt.py"
    done
fi
if [[ "$mode" == video ]]; then exit 0; fi
if [[ "$dry_run" == 1 ]]; then
    run_stage "$py" -m torch.distributed.run "${dist[@]}" --nproc-per-node="$ROBOTWIN_GPUS_PER_NODE" "$entry" "$@"
    exit 0
fi
exec "$py" -m torch.distributed.run "${dist[@]}" --nproc-per-node="$ROBOTWIN_GPUS_PER_NODE" "$entry" "$@"
