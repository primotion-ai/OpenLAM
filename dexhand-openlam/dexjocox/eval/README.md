# DexJoCo-X evaluation

Run from `dexhand-openlam/dexjocox/eval/`. The [task grid](tasks/dexjocox.csv) lists the hands, tasks, trials and seeds.

## 1. Preview the jobs

```bash
python run.py plan --count
python run.py client --job 0
```

## 2. Run the simulator

Set up the [policy and simulator environments](../../../wam-openlam/eval/README.md#1-prepare-the-environments) with the [pinned DexJoCo-X code](../../../wam-openlam/eval/dependencies.json). Open two terminals on the same machine and set these paths in both. Use a new output directory per run.

```bash
export DEXJOCOX_ROOT=/path/to/DexJoCo-X
export OUT="$HOME/openlam_runs/dexjocox_01"
```

In the policy environment, download the [DexJoCo-X policy](https://huggingface.co/primotion-ai/OpenLAM/tree/main/OpenLAM-OpenWAM-DexHand/dexjocox) with its configuration, statistics and tokenizer. The local `weights/` directory contains templates. Omit `--execute` to preview the launch.

```bash
hf download primotion-ai/OpenLAM \
  --include 'OpenLAM-OpenWAM-DexHand/dexjocox/*' --local-dir ../../../artifacts
python run.py serve --ckpt ../../../artifacts/OpenLAM-OpenWAM-DexHand/dexjocox/checkpoint_step_10000.safetensors \
  --out "$OUT" --gpu 0 --execute
```

In the simulator environment, wait for `$OUT/dexjocox/server/ready.json`. Run all jobs in Bash, then collect the results.

```bash
(
  set -e
  count=$(python run.py plan --count)
  for ((job=0; job<count; job++)); do
    python run.py client --job "$job" --out "$OUT" --gpu 0 --execute
  done
  python run.py collect --out "$OUT"
)
```

The collector checks the full grid and writes `$OUT/dexjocox/dexjocox.csv`. Stop the server with Ctrl+C.

See the [evaluation notices](../../../wam-openlam/eval/THIRD_PARTY.md) and [DexJoCo-X license and scope](licenses/).
