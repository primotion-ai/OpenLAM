#!/usr/bin/env bash
dexjocox_environment() {
    local code=$1 data
    # Retain the same OpenWAM runtime and default data and output locations.
    source "$code/../../../../wam-openlam/train/common/runtime.sh"
    python="$py"
    data="$OPENLAM_DATA_ROOT/dexjoco"
    export DEXJOCO_CODE_ROOT="$code"
    export DEXJOCO_BASE_ROOT="$code/dexjocox" OPENWAM_LA_PRESET=config
    export DEXJOCO_BUNDLE=${DEXJOCO_BUNDLE:-"$data/training_v1/bundle"}
    local teacher=clean-uniform-48gpu-1k-v2-qpeak35k-two50k/14B/step_00050000
    export OPENLAM_TEACHER=${OPENLAM_TEACHER:-"${OPENLAM_CHECKPOINT_ROOT:-$OPENLAM_DATA_ROOT}/$teacher"}
    export DEXJOCO_PREPARED_ROOT=${DEXJOCO_PREPARED_ROOT:-"$data/faas82"}
    export DEXJOCO_FEATURE_CACHE=${DEXJOCO_FEATURE_CACHE:-"$data/features_v1"}
    export DEXJOCO_FRAME_CACHE=${DEXJOCO_FRAME_CACHE:-"$data/faas82_frames_v2"}
    export DEXJOCO_LA_LABELS=${DEXJOCO_LA_LABELS:-"$data/labels"}
    export WAN_MODEL_ROOT=${WAN_MODEL_ROOT:-"$OPENLAM_DATA_ROOT/Wan2.2-TI2V-5B"}
    if [[ -z ${OPENWAM_LA_FROZEN_STATS:-} && -f "$DEXJOCO_LA_LABELS/la_normalization.json" ]]; then
        export OPENWAM_LA_FROZEN_STATS="$DEXJOCO_LA_LABELS/la_normalization.json"
    fi
    export OPENWAM_LA_FROZEN_STATS=${OPENWAM_LA_FROZEN_STATS:-"$code/presets/downstream/dexjocox-clean14b50k-gap1-train-moments.json"}
    export DEXJOCO_RUN_BASE=${DEXJOCO_RUN_BASE:-"$OPENLAM_OUTPUT_ROOT/dexjoco"}
    if [[ -n ${DEXJOCO_TRAIN_SPLIT:-} && ${DEXJOCO_TRAIN_SPLIT} != /* ]]; then
        echo 'Use an absolute path for DEXJOCO_TRAIN_SPLIT.' >&2
        exit 2
    fi
    local key
    for key in DEXJOCO_BUNDLE OPENLAM_TEACHER DEXJOCO_PREPARED_ROOT DEXJOCO_FEATURE_CACHE \
        DEXJOCO_FRAME_CACHE DEXJOCO_LA_LABELS OPENWAM_LA_FROZEN_STATS WAN_MODEL_ROOT DEXJOCO_RUN_BASE; do
        if [[ ${!key} != /* ]]; then
            echo "Use an absolute path for $key." >&2
            exit 2
        fi
    done
    unset OPENWAM_LA_CAMERAS
    export PYTHONPATH="$code:$code/../../../..:$PYTHONPATH"
    export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
    export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
    export DEXJOCO_ACCEL=1 WANDB_MODE=offline
    set -a
    source "$code/dexjocox/scripts/fast.env"
    set +a
}

dexjocox_experiment_environment() {
    local number=$1
    export DEXJOCO_CONFIG_DIR="$DEXJOCO_CODE_ROOT/../$number"
    export OPENWAM_RUN_ROOT=${OPENWAM_RUN_ROOT:-"$DEXJOCO_RUN_BASE/$number"}
    export WANDB_DIR="$OPENWAM_RUN_ROOT/wandb" WANDB_CACHE_DIR="$OPENWAM_RUN_ROOT/cache/wandb"
    export WANDB_DATA_DIR="$OPENWAM_RUN_ROOT/cache/wandb-data"
    export TORCHINDUCTOR_CACHE_DIR="$OPENWAM_RUN_ROOT/cache/torchinductor/$(hostname)"
    export TRITON_CACHE_DIR="$OPENWAM_RUN_ROOT/cache/triton/$(hostname)"
    export TORCH_EXTENSIONS_DIR="$OPENWAM_RUN_ROOT/cache/torch-extensions/$(hostname)"
}
