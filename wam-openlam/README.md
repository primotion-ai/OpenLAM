# OpenLAM for OpenWAM

For evaluation, download a policy and its supporting files, then install the simulator. Post-training also requires benchmark data and latent action labels.

DexJoCo-X uses the shared OpenWAM launchers. For physical hands, see the [Wuji guide](../dexhand-openlam/wuji/).

Run these commands in Bash from `wam-openlam/`. Replace example paths with absolute paths.

## 1. Preview without data or GPUs

With Python 3.11, list the training recipes, preview the LIBERO launch and count evaluation jobs.

```bash
bash train/train.sh --list
bash train/train.sh libero --dry-run
python eval/tools/run.py libero plan --count
```

## 2. Choose a policy

| Benchmark | Training recipe | Evaluation argument | Checkpoint under the selected model root |
|---|---|---|---|
| LIBERO, LIBERO-Plus, LIBERO-Pro, Modified LIBERO-OOD | `libero` | `libero`, `libero_plus`, `libero_pro`, `libero_ood` | `libero/checkpoint_step_10690.safetensors` |
| VLABench | `vlabench-4` | `vlabench` | `vlabench/checkpoint_step_6000.safetensors` |
| RoboTwin | `robotwin-16` | `robotwin` | `robotwin/checkpoint_step_10675.safetensors` |
| DexJoCo-X | `dexjoco` (A2) | `dexjocox` | `dexjocox/checkpoint_step_10000.safetensors` |

From `wam-openlam/`, use the Hugging Face CLI to download the policy for your benchmark. The example selects LIBERO. For VLABench, change `libero` in the pattern to `vlabench`. All four LIBERO suites use the same policy.

```bash
hf download primotion-ai/OpenLAM \
  --include 'OpenLAM-OpenWAM/libero/*' --local-dir ../artifacts
```

For RoboTwin, run this command from `wam-openlam/` to download `checkpoint_step_10675.safetensors` and its supporting files.

```bash
hf download primotion-ai/OpenLAM \
  --include 'OpenLAM-OpenWAM/robotwin/*' --local-dir ../artifacts
```

The model root is `../artifacts/OpenLAM-OpenWAM` for [LIBERO, VLABench and RoboTwin](https://huggingface.co/primotion-ai/OpenLAM/tree/main/OpenLAM-OpenWAM). [DexJoCo-X](../dexhand-openlam/dexjocox/eval/) uses `../artifacts/OpenLAM-OpenWAM-DexHand`. Append the checkpoint path in the table to the corresponding root. Keep the entire benchmark folder, including `config.yaml`, `normalization_stats.npy` and `tokenizer/google/umt5-xxl/`.

If you already have `wam-openlam/openlam_weights/<benchmark>/`, you can keep it in place and pass `--weights ./openlam_weights` to the server.

## 3. Evaluate a released policy

For LIBERO, set up separate Python environments for the policy server and simulator. The [evaluation guide](eval/README.md) lists dependencies, benchmark revisions and simulator settings.

**Both terminals** · Run from `wam-openlam/` on the same machine. Use one fresh output directory per evaluation.

```bash
export BENCH=libero GPU=0
export OUT="$HOME/openlam_runs/libero_01"
export LIBERO_ROOT=/path/to/LIBERO
```

**Terminal 1 — policy server.** Activate the policy environment and start the server. Omit `--execute` to preview the selected checkpoint and command.

```bash
python eval/tools/run.py "$BENCH" serve --weights ../artifacts/OpenLAM-OpenWAM \
    --gpu "$GPU" --out "$OUT" --execute
```

**Terminal 2 — simulator.** Activate the simulator environment. Once the server is ready, run all jobs in order. The loop stops if a job fails.

```bash
(
    set -e
    count=$(python eval/tools/run.py "$BENCH" plan --count)
    for ((job=0; job<count; job++)); do
        python eval/tools/run.py "$BENCH" client --job "$job" \
            --gpu "$GPU" --out "$OUT" --execute
    done
)
```

After all jobs finish, stop the server with Ctrl+C in terminal 1. Run the collector once in terminal 2 to write `$OUT/$BENCH/$BENCH.csv`.

```bash
python eval/tools/collect.py "$BENCH" --out "$OUT"
```

For another benchmark, change `BENCH`, `OUT` and the simulator paths in both terminals.

## 4. Post-train a policy

VLABench runs for 6,000 updates on either 14 GPUs (`vlabench`, split 8 + 6) or four GPUs (`vlabench-4`). The example below uses four GPUs. In a separate Python 3.11 environment, install PyTorch with CUDA support. You can preview the launch without training data.

```bash
python3 -m pip install -e ./train/runtime
export OPENWAM_PYTHON="$(command -v python3)"
bash train/train.sh --list
bash train/train.sh vlabench-4 --dry-run
```

Prepare OpenWAM Foundation and the VLABench dataset. Generate the episode plan and OpenLAM labels with the [labeling guide](train/labeling/), or reuse a compatible cache. The [training guide](train/README.md) covers the input layout, other recipes and how to resume.

```bash
export OPENLAM_DATA_ROOT=/path/to/openlam/data
export OPENWAM_FOUNDATION="$OPENLAM_DATA_ROOT/foundation"
export OPENWAM_RUN_ROOT=/path/to/runs/vlabench_01
bash train/train.sh vlabench-4 --check-data && \
    bash train/train.sh vlabench-4
```

Checkpoints are saved under `$OPENWAM_RUN_ROOT/checkpoints/`. To evaluate a saved policy, use the matching evaluation argument, choose a fresh `OUT` and replace `--weights ../artifacts/OpenLAM-OpenWAM` in the server command with `--ckpt /path/to/model/checkpoint_step_6000.safetensors`. Keep the configuration, statistics and tokenizer from that run alongside the checkpoint.

See the third-party notices for [evaluation](eval/THIRD_PARTY.md) and [training](train/THIRD_PARTY.md).
