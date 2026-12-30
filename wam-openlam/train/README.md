# OpenLAM post-training with OpenWAM

Start with OpenWAM Foundation and your benchmark data. Use the [LA labeling guide](labeling/) to generate LIBERO, RoboTwin and VLABench targets from original demonstrations. The DexJoCo-X launcher can generate labels and caches from the official training bundle.

## 1. Recipes

| Argument to `bash train.sh` | GPUs per node | Per GPU | Global batch | Updates | Warmup | LA tokens |
|---|---|---:|---:|---:|---:|---:|
| `libero` | 8 + 8 | 16 | 256 | 10,690 (10 epochs) | 535 | 64 |
| `vlabench` | 8 + 6 | 14 | 196 | 6,000 | 300 | 96 |
| `vlabench-4` | 4 | 49 | 196 | 6,000 | 300 | 96 |
| `robotwin` | 4 × 8 | 8 | 256 | 10,675 (5 epochs) | 534 | 96 |
| `robotwin-16` | 8 + 8 | 16 | 256 | 10,675 (5 epochs) | 534 | 96 |
| `dexjoco` | 4 × 8 | 16 | 512 | 10,000 | 500 | 96 |

Both VLABench recipes run for 6,000 updates. Choose `vlabench` for two nodes (8 + 6 GPUs) or `vlabench-4` for one four-GPU node. One LIBERO policy serves all four suites.

## 2. Environment and preview

Use Linux, Bash, Python 3.11 and an environment compatible with the training GPUs. The reference environment used PyTorch 2.7.1+cu128, torchvision 0.22.1+cu128, Accelerate 1.15.0 and DeepSpeed 0.18.9. The bundled OpenWAM package declares its Python dependencies in `runtime/pyproject.toml`. Install the CUDA build of PyTorch suited to the machine before installing the local package. Provide the system libraries required by OpenCV and the video codecs used by the datasets.

```bash
python3 -m pip install -e ./runtime
export OPENWAM_PYTHON="$(command -v python3)"
bash train.sh --list
bash train.sh libero --dry-run
NODE_RANK=1 bash train.sh vlabench --dry-run
bash common/check_cpu.sh
```

These previews and CPU tests need no training data. The CPU tests exercise the launch commands, attention masks, camera order, velocity targets, padding and model shapes. `--inspect` resolves an actual recipe. It reads the prepared data and labels for VLABench and the cache metadata for RoboTwin. DexJoCo-X uses Hydra composition and has a separate `--check` for data.

## 3. Shared inputs

Use absolute paths on all nodes. Defaults are `data/` and `outputs/` under this checkout. A benchmark-specific environment variable overrides its default location.

```bash
export OPENLAM_DATA_ROOT=/shared/openlam/data
export OPENLAM_OUTPUT_ROOT=/shared/openlam/runs
export OPENWAM_FOUNDATION="$OPENLAM_DATA_ROOT/foundation"
```

Provide an OpenWAM Foundation directory containing `config.yaml`, compatible `checkpoint_step_N.safetensors` weights and `tokenizer/google/umt5-xxl/`. The OpenWAM loader selects the highest numbered checkpoint in this directory. Use a separate directory to select a specific initialization. Keep the video preprocessing and VAE compatible with any reused video caches.

| Input relative to `OPENLAM_DATA_ROOT` | Override | Contents |
|---|---|---|
| `libero/raw` | `LIBERO_RAW_ROOT` | Four LeRobot sources referenced by `libero/code/config/alignment.json` |
| `libero/native_delta_eef10` | `LIBERO_DATA_ROOT` | Converted EEF10 data and statistics, 1,693 episodes and 273,465 windows |
| `libero/video` | `LIBERO_VIDEO_CACHE` | Video cache with manifest, completion marker and window arrays |
| `libero/labels` | `LIBERO_TEACHER_CACHE` | Two-camera posterior means, receipts and rank contracts |
| `vlabench/raw` | `VLABENCH_RAW` | Original primitive LeRobot v3 dataset for labeling |
| `vlabench` | `VLABENCH_WORK` | `vlabench_gap1.jsonl`, `data_audit.json` and the two subdirectories below |
| `vlabench/dataset` | `VLABENCH_DATA` | LeRobot dataset, camera videos and normalization statistics |
| `vlabench/labels` | `VLABENCH_LABELS` | Posterior means, receipts, rank contracts, completion marker and `la_stats.json` |
| `robotwin/demo_clean` | `ROBOTWIN_RAW_ROOT` | Original task folders with HDF5 episodes and instructions |
| `robotwin/robotwin_official_gap1.jsonl` | `ROBOTWIN_PLAN` | The exact episode plan used by the caches |
| `robotwin/labels` | `ROBOTWIN_LA_CACHE` | Label cache for the four recorded views, three used by the policy |
| `robotwin/eef_action` | `ROBOTWIN_ACTION_CACHE` | Per-plan EEF states, instructions, normalization and optional legacy LA statistics |
| `robotwin/jitter` | `ROBOTWIN_JITTER_ROOT` | `epoch_0` through `epoch_4`, each containing `robotwin_clean/video` |
| `dexjoco/training_v1/bundle` | `DEXJOCO_BUNDLE` | Official DexJoCo-X training bundle |
| `clean-uniform-48gpu-1k-v2-qpeak35k-two50k/14B/step_00050000` | `OPENLAM_TEACHER` | DexJoCo-X accepts a completed DCP or an OpenLAM Safetensors export. Set `OPENLAM_TEACHER` to the same directory as `OPENLAM_ENCODER` to share the released encoder across all four benchmarks. |
| `dexjoco/faas82` | `DEXJOCO_PREPARED_ROOT` | FAAS82 records (official split: 2,100 episodes and 933,865 windows) |
| `dexjoco/features_v1` | `DEXJOCO_FEATURE_CACHE` | Prepared video and text features, readable by the training user |
| `dexjoco/faas82_frames_v2` | `DEXJOCO_FRAME_CACHE` | State, action and mask arrays |
| `dexjoco/labels` | `DEXJOCO_LA_LABELS` | Label manifest, episode arrays, availability masks and receipts |
| `Wan2.2-TI2V-5B` | `WAN_MODEL_ROOT` | Wan assets used by the DexJoCo-X configuration |

### 3.1 What to prepare before launching

| Recipe | Supply in advance | Steps available in this checkout |
| --- | --- | --- |
| LIBERO | Raw sources, wrist repair and video cache | Run `--label` for both views. Convert raw sources with `--prepare-data`, or reuse the conversion with `--train-only`. |
| VLABench | Primitive dataset | Use `--label` to build the plan, audit, dataset view and labels. Run `--check-data` for native windows. |
| RoboTwin | Clean demonstrations | Run `--label` for the plan, labels and LA statistics. Build the numeric cache with `--prepare-actions`. The 32-GPU recipe can build video caches with `--video-only`. The 16-GPU recipe needs them in advance. |
| DexJoCo-X | Official bundle, an OpenLAM checkpoint and foundation assets, or compatible cached inputs | Convert, label and cache before SFT. |

Run `bash train.sh RECIPE --label` before SFT or provide an existing cache. See the [raw input requirements, distributed examples and validation commands](labeling/). Downloading a policy for evaluation does not provide these training inputs.

Cache manifests, plan identities and statistics bind arrays to episodes, views and training windows. Keep the original plans intact when moving a cache. The adapters resolve local file locations separately. Use `LIBERO_LA_ALIGNMENT`, `LIBERO_LA_STATS` and `OPENWAM_LA_FROZEN_STATS` to override the included LIBERO alignment, LIBERO moments and DexJoCo-X moments respectively.

## 4. DexJoCo-X from the official training bundle

The [DexJoCo-X training guide](../../dexhand-openlam/dexjocox/train/) covers the six experiments, official data, labels and caches. Preview the default with `bash train.sh dexjoco --dry-run`.

### 4.1 Custom DexJoCo-X training

Override the experiment defaults with a YAML patch or command-line arguments. Run this example from `wam-openlam/train/`.

```bash
bash train.sh dexjoco --all --config ../../dexhand-openlam/dexjocox/train/custom.example.yaml --dry-run
```

## 5. Running a recipe

Choose one command and run it once per host from `wam-openlam/train/`. Use the same paths, `MASTER_ADDR` and `MASTER_PORT` everywhere and assign each host a unique `NODE_RANK` starting at zero. The launchers also accept scheduler-provided `PET_*` variables.

```bash
bash train.sh libero
bash train.sh vlabench
bash train.sh vlabench-4
bash train.sh robotwin
bash train.sh robotwin-16
bash train.sh dexjoco
```

- **LIBERO** prepares or reuses converted data before training. `--prepare-data` runs conversion alone. `--train-only` uses an existing conversion without requiring raw source verification. `--check-data` reads the first, middle and final aligned training samples. Video and LA caches must already exist.
- **VLABench** launches eight workers on node 0 and six on node 1, even when both nodes expose eight GPUs. It checks NCCL before training. `--check-communication` stops after that check. The two-node run defaults to `$OPENLAM_OUTPUT_ROOT/vlabench_14gpu_bs196_6000`. Start a new run from Foundation if the previous run used a different schedule. The four-GPU variant keeps its original allocator setting. `--check-data` checks native video and action windows.
- **RoboTwin** builds missing seeded video caches on 32 GPUs. `--video-only` builds them without SFT. `--train-only` skips the build. To select one VAE file in a Foundation directory with several weights, set `ROBOTWIN_VAE_WEIGHTS`. The 16-GPU recipe requires existing video caches. Both support `--prepare-actions` for the numeric EEF cache, `--check-architecture`, `--check-data` and `--check-model`. The launcher reads `labels/la_stats.json` or the legacy `la_per_camera_<label-contract>.json` in the numeric cache directory.
- **DexJoCo-X** defaults to A2. Use `bash train.sh dexjoco-A4` (alias `dexjoco-4`) for [Table 17 preset A4](../../dexhand-openlam/dexjocox/train/README.md#1-experiments) or `--check` to test the packed collator with terminal transitions and a missing wrist camera.

## 6. Model and objective

The reported runs used OpenLAM-14B targets from update 50,000. For your own teacher, regenerate the labels and normalization statistics together and use a new run directory. Each adjacent frame pair gives a posterior mean of shape `7 × 1024` per camera. The training objective predicts velocity in the normalized teacher feature space. Each camera has a separate linear projection from 7,168 to 4,096 dimensions. Within each time step the cameras appear in the order below. A 32-step window has 32 action tokens.

| Benchmark | Ordered LA views |
|---|---|
| LIBERO | `observation.images.image`, `observation.images.wrist_image` |
| VLABench | `image`, `wrist_image`, `second_image` |
| RoboTwin | `cam_head`, `cam_left_wrist`, `cam_right_wrist` |
| DexJoCo-X | `front`, `wrist_left`, `wrist_right` |

P2 uses modality-causal attention. Video queries read video, LA queries read video and LA, and action queries read all three streams. The first-frame video mask is preserved. Invalid transitions are excluded from LA supervision. DexJoCo-X additionally tracks camera availability separately from supervision.

The main loss is `L_video + 0.1 L_LA + L_action`. The recipes use AdamW, peak learning rate `1e-4`, cosine decay to `1e-6`, betas `(0.9, 0.95)`, weight decay `0.01`, gradient clipping at `1.0`, BF16, ZeRO stage 2 and one microbatch per update per GPU.

## 7. Checkpoints

Set `OPENWAM_RUN_ROOT` to an independent absolute run directory to override the per-recipe default. Checkpoints are saved under its `checkpoints/` directory. Use the same recipe, topology and data for a resume. Select a run directory containing `config.yaml` and a complete `accel_state_step_*` with the optimizer state. A single weights file is insufficient for resuming optimizer updates. Full-state retention varies by recipe.

```bash
bash train.sh vlabench-4 --resume /shared/openlam/runs/example/checkpoints/RUN_TIMESTAMP
```

See [THIRD_PARTY.md](THIRD_PARTY.md) for source and redistribution notes.
