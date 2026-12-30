#!/usr/bin/env bash
# Sourced by all four post-training launchers. Keep inputs separate from results.
set -euo pipefail
package=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export OPENWAM_MAIN="$package/runtime"
export OPENLAM_DATA_ROOT=${OPENLAM_DATA_ROOT:-"$package/data"}
export OPENLAM_OUTPUT_ROOT=${OPENLAM_OUTPUT_ROOT:-"$package/outputs"}
export OPENWAM_FOUNDATION=${OPENWAM_FOUNDATION:-"$OPENLAM_DATA_ROOT/foundation"}
py=${OPENWAM_PYTHON:-python3}
for key in OPENLAM_DATA_ROOT OPENLAM_OUTPUT_ROOT OPENWAM_FOUNDATION OPENWAM_RUN_ROOT; do
    if [[ -n "${!key:-}" && "${!key}" != /* ]]; then
        echo "Use an absolute path for $key." >&2
        exit 2
    fi
done
export PYTHONPATH="$OPENWAM_MAIN:$OPENWAM_MAIN/src:$package/common${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} WANDB_MODE=${WANDB_MODE:-offline}
