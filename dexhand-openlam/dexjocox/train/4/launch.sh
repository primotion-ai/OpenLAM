#!/usr/bin/env bash
# Jihe: run this SAME command once per node. The default layout is 4 nodes with 8 GPUs each.
set -euo pipefail
experiment_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
exec bash "$experiment_dir/../code/scripts/jihe_train_dexjocox_ablation_32gpu.sh" 4 "$@"
