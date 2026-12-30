# Run OpenWAM + OpenLAM evaluations

## 1. Prepare the environments

Run from `wam-openlam/eval/` in a full checkout. Use separate Python environments for the policy server and simulator. Install PyTorch with CUDA support and the policy dependencies listed in [environment_versions.json](environment_versions.json).

~~~bash
python -m pip install -r runtime/requirements-upstream.txt
~~~

Install the simulator and its assets following the upstream project instructions. Match the revisions in [dependencies.json](dependencies.json). In the client terminal, set the variables for the selected benchmark. Use absolute paths.

| BENCH | Model folder | Paths to set |
|---|---|---|
| libero | libero | LIBERO_ROOT pointing to the checkout containing libero/libero |
| libero_plus | libero | LIBERO_PLUS_PATH pointing to the separate LIBERO-Plus checkout |
| libero_pro | libero | LIBERO_PRO_ROOT pointing to the prepared runtime containing liberopro/liberopro, and VPP2_ROOT |
| libero_ood | libero | LIBERO_OOD_ROOT pointing to third_party/modified_libero, and VPP2_ROOT |
| vlabench | vlabench | VLABENCH_REPO pointing to the checkout containing VLABench/configs |
| robotwin | robotwin | ROBOTWIN_PATH pointing to the checkout containing envs and script |
| [dexjocox](../../dexhand-openlam/dexjocox/eval/) | dexjocox | DEXJOCOX_ROOT pointing to the checkout containing evaluation/ in both terminals |

For Pro and OOD, follow the [pinned VPP2 simulator instructions](https://github.com/xyleus1/physics-experts/blob/a103a1e1784d3e45014549a82238894d3ed85959/docs/libero.md) in the client environment. Set `VPP2_ROOT` to the [checkout](https://github.com/xyleus1/physics-experts/tree/a103a1e1784d3e45014549a82238894d3ed85959) containing `src/vpp2/`. For Pro, use the prepared `third_party/libero_pro_runtime/` directory as `LIBERO_PRO_ROOT`. For OOD, use the [modified LIBERO directory](https://github.com/QuanyiLi/pi0-text-latent/tree/587a6cbf64f16c7b87fa5805dc0ed934192239a4/third_party/modified_libero) as `LIBERO_OOD_ROOT`. With the VPP2 directory layout, set the variables for your chosen benchmark as follows.

```bash
export VPP2_ROOT=/absolute/path/to/physics-experts
# LIBERO-Pro
export LIBERO_PRO_ROOT="$VPP2_ROOT/third_party/libero_pro_runtime"
# Modified LIBERO-OOD
export LIBERO_OOD_ROOT="$VPP2_ROOT/third_party/pi0-text-latent/third_party/modified_libero"
```

For Plus, use [environment.yml](benchmarks/libero_plus/environment.yml) and check the [compatibility patch](benchmarks/libero_plus/patches/) before applying it to a clean checkout. Configure EGL for MuJoCo and Vulkan for RoboTwin.

## 2. Choose a checkpoint

[Download a policy](../../docs/WEIGHTS.md#2-simulation-policies) from the repository root, then return to `wam-openlam/eval/`. Pass the local `.safetensors` file to the server with `--ckpt`. Keep the checkpoint and its supporting files together.

~~~text
my_policy/
├── model.safetensors
├── config.yaml
├── normalization_stats.npy
└── tokenizer/
    └── google/umt5-xxl/
~~~

Match the OpenWAM architecture, camera order, action representation and statistics to the training run. The files under `weights/` are examples. Supply the model and tokenizer separately and load only trusted model directories.

Choose one checkpoint option.

- `--ckpt /path/to/my_policy/model.safetensors` selects one file.
- `--ckpt /path/to/my_policy` uses the only model file in the directory. If there are several files named `checkpoint_step_N.safetensors`, the highest numeric step wins. For a mixture of filenames, select one explicitly.
- `--weights /path/to/models --ckpt-name model.safetensors` selects a file from the benchmark folder in the table above. The default model root is `weights/` for the OpenWAM suites. DexJoCo-X uses its own [model directory](../../dexhand-openlam/dexjocox/eval/weights/). All four LIBERO suites share the `libero/` folder.

Use a fresh output directory for each checkpoint. Keep the same server for a run, including any VLABench replays. Only LIBERO-Pro checks the checkpoint identity across jobs.

## 3. Start the server

Set the benchmark, simulator paths, GPU and output directory in both terminals. Use absolute paths. Only the server needs the checkpoint.

~~~bash
export BENCH=libero GPU=0
export OUT=/path/to/runs/demo01
export LIBERO_ROOT=/path/to/LIBERO
python tools/run.py "$BENCH" plan --count
~~~

In the policy environment, preview the command by omitting `--execute`, then start the server.

~~~bash
python tools/run.py "$BENCH" serve --ckpt /path/to/my_policy/model.safetensors \
    --out "$OUT" --gpu "$GPU" --execute
~~~

Use the same `--port` in both terminals if changing the default port 8848. For DexJoCo-X, wait for `server/ready.json` under the benchmark output directory. Its client reads the assigned port from that file.

## 4. Run the client

Once the server is ready, launch the simulator jobs. Indices start at zero. Run `plan` without `--count` to list them.

~~~bash
set -e
count=$(python tools/run.py "$BENCH" plan --count)
for ((job=0; job<count; job++)); do
  python tools/run.py "$BENCH" client --job "$job" --out "$OUT" --gpu "$GPU" --execute
done
~~~

For VLABench, add `--implicit-replay` to the client command for a native episode marked as excluded in this run. Keep the same job number and output root. Normal failures remain in the score.

Modified LIBERO-OOD reads the [fixed trial order and seeds](tasks/libero_ood.csv). Its 90 client jobs run 50 trials each. See the [evaluation protocol](../../docs/DATASETS.md#4-robot-policies). DexJoCo-X reads the auxiliary noise schedule from [the DexJoCo-X seed file](../../dexhand-openlam/dexjocox/eval/configs/auxiliary_seeds.json). Each row contains the original 250 planning seeds for a policy seed, shared across tasks and hands. Each planning call still receives the simulator's original 80-dimensional action noise.

## 5. Collect the results

After all jobs finish, stop the server with Ctrl+C and run the collector once.

~~~bash
python tools/collect.py "$BENCH" --out "$OUT"
~~~

For VLABench, compute the success rate per task, average tasks equally within a track, then average the five tracks equally. This applies to both native and replay scores.

The collector writes `$OUT/$BENCH/$BENCH.csv` and prints the summary. It checks episode coverage and rejects duplicate task keys and invalid outcomes.

For LIBERO-Pro, the server identifies the loaded OpenWAM baseline (`baseline`) or OpenLAM policy (`p2`) and computes `weights_sha256` from the selected `.safetensors` file once at startup. Each client reads both fields from the live server and records them in `progress.json` and `results.json`. After the first successful inference, the server writes `$OUT/libero_pro/server/pro_seed.json`. The collector checks all 80 jobs against this receipt and includes both fields in the CSV and summary. It rejects mixed checkpoints and older receipts that lack a digest.

The bundled data loaders use BLAKE2s for non-model cache keys. The seven evaluations do not require training caches. Regenerate any such caches separately if reusing the loaders for training.
