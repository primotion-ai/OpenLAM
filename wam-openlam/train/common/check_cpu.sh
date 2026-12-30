#!/usr/bin/env bash
# All checks here run without training data, a rendezvous or GPUs.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
source "$root/common/runtime.sh"
cd "$root"
export CUDA_VISIBLE_DEVICES=""
export OPENWAM_PYTHON="$py"
unset NODE_RANK RANK GROUP_RANK MASTER_ADDR MASTER_PORT NNODES WORLD_SIZE NPROC_PER_NODE
unset PET_NODE_RANK PET_MASTER_ADDR PET_MASTER_PORT PET_NNODES PET_WORLD_SIZE PET_NPROC_PER_NODE
unset VLABENCH_MASTER_ADDR VLABENCH_GPUS_PER_NODE
for recipe in libero robotwin robotwin-16 vlabench vlabench-4 dexjoco; do
    cmd=$(bash train.sh "$recipe" --dry-run)
    case "$recipe" in
        dexjoco) expected=$(sed -n 's/.*"gpus_per_node": \([0-9]*\).*/\1/p' <<<"$cmd") ;;
        vlabench) expected=8; [[ $cmd == *"--recipe 14gpu-6000"* ]] ;;
        vlabench-4) expected=4; [[ $cmd == *"--recipe 4gpu-6000"* ]] ;;
        *) expected=8 ;;
    esac
    [[ $cmd == *"--nproc-per-node=$expected"* ]]
    echo "PASS $recipe launch preview"
done
cmd=$(NODE_RANK=1 VLABENCH_GPUS_PER_NODE=8 bash train.sh vlabench --dry-run)
[[ $cmd == *"--nproc-per-node=6"* && $cmd == *"--recipe 14gpu-6000"* ]]
echo 'PASS VLABench second node launches 6 workers'
"$py" runtime/tests/check_dexjocox_perview_p2.py
"$py" vlabench/code/check_p2.py
unset DEXJOCO_NODES DEXJOCO_GPUS_PER_NODE
for stage in --prepare-data --label --cache --train-only --all; do
    cmd=$(bash train.sh dexjoco "$stage" --dry-run)
    case "$stage" in
        --prepare-data) [[ $cmd == *'prepare_faas82.py'* && $cmd != *'torch.distributed.run'* ]] ;;
        --label|--cache) [[ $cmd == *"offline_stages.py $stage"* && $cmd != *'/la4096/train.py'* ]] ;;
        --train-only) [[ $cmd == *'/la4096/train.py'* && $cmd != *'offline_stages.py'* ]] ;;
        --all) [[ $cmd == *'offline_stages.py --all'*'/la4096/train.py'* ]] ;;
    esac
    echo "PASS DexJoCo-X $stage launch preview"
done
if bash train.sh dexjoco --dry-run --cache --train-only >/dev/null 2>&1; then
    echo 'Conflicting DexJoCo-X stages accepted' >&2
    exit 1
fi
(
    code=$(cd "$root/../../dexhand-openlam/dexjocox/train/code" && pwd)
    source "$code/scripts/dexjocox_environment.sh"
    dexjocox_environment "$code"
    dexjocox_experiment_environment 2
    "$python" "$code/scripts/test_configuration.py"
)
