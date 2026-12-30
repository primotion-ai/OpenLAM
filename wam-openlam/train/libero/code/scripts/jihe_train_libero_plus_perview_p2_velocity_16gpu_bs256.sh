#!/usr/bin/env bash
# Each of the two Jihe nodes runs this command once (8 GPU workers per node).
set -euo pipefail
export LIBERO_NODES=2
exec bash "$(dirname "$0")/jihe_train_libero_plus_perview_p2_velocity_8gpu_bs256.sh" "$@"
