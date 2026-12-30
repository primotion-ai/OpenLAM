# Reproduce OpenWAM latent action labels

Run from `wam-openlam/train/`. These commands generate the auxiliary training targets for LIBERO, RoboTwin clean50 and VLABench primitive. Simulator evaluation uses a trained policy and does not require labels. The DexJoCo-X workflow has [its own launcher](../../../dexhand-openlam/dexjocox/train/).

## Inputs

Use the [training environment](../README.md#2-environment-and-preview) with Python 3.11 and install OpenLAM in the same environment. For labeling alone, install OpenLAM, PyAV, h5py, PyArrow and OpenCV. Use one OpenCV distribution. The reference extraction used PyTorch 2.7.1+cu128, FP32 weights, CUDA BF16 autocast and 512 pairs per forward.

```bash
python -m pip install -e ../..
# Only for a separate labeling environment without these libraries
python -m pip install 'av>=12,<18' h5py pyarrow opencv-python-headless
export OPENWAM_PYTHON="$(command -v python)"
export OPENLAM_DATA_ROOT=/shared/data/openlam
# If the download guide already set OPENLAM_ENCODER, keep that path.
export OPENLAM_ENCODER=${OPENLAM_ENCODER:-/shared/weights/OpenLAM-14B-Encoder/step_00050000}
```

Use the [OpenLAM-14B-Encoder export](../../../docs/WEIGHTS.md#12-openlam-14b-encoder-for-simulation-labels) from step 50,000. The source manifest SHA-256 recorded in `config.json` is `eae09cfc4d32941b271ab92d7884527a41804d9360b3f6aa02210763e75e9b26`. The loader checks the local shards against `SHA256SUMS`. Authenticate the checksum file before use. A policy checkpoint and its text tokenizer cannot serve as the teacher.

| Recipe | Raw input under `OPENLAM_DATA_ROOT` | Episodes | Recorded views | Arrays | Adjacent pairs |
|---|---|---:|---:|---:|---:|
| `libero` | `libero/raw` | 1,693 | 2 | 3,386 | 543,544 |
| `robotwin`, `robotwin-16` | `robotwin/demo_clean` | 2,500 | 4 | 10,000 | 2,185,572 |
| `vlabench`, `vlabench-4` | `vlabench/raw` | 5,000 | 3 | 15,000 | 1,710,303 |

- **LIBERO** uses four IPEC-COMMUNITY LeRobot v2.1 directories named `libero_{10,goal,object,spatial}_no_noops_1.0.0_lerobot` under `LIBERO_RAW_ROOT`. The [alignment](../libero/code/config/alignment.json) fixes the training order. Use the original front and wrist videos at 20 Hz. The goal episode 82 wrist AV1 stream was damaged. The reference run replaced this one video with the lossless RGB wrist frames from [physical-intelligence/libero episode 461](https://huggingface.co/datasets/physical-intelligence/libero/blob/a4336d589d589045d1c56423ffdf3b88a0e19b1f/data/chunk-000/episode_000461.parquet). Supply that file with `--repair-parquet` when planning, or set `LIBERO_REPAIR_VIDEO` to the recovered FFV1 file. Planning verifies the decoded RGB digest. State and actions remain unchanged.
- **RoboTwin** uses [RoboTwin2.0](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/tree/3dc3b798668feb99ac61cc9086d84cbcc3d79186) with `ROBOTWIN_RAW_ROOT/<task>/aloha_agilex/data/episode_*.hdf5` at 15 Hz. The bundled XPolicyLab decoder handles both marked and legacy JPEGs. Extract all four cameras. Only head, left wrist and right wrist contribute to policy statistics and supervision.
- **VLABench** uses the [primitive LeRobot v3 release](https://huggingface.co/datasets/VLABench/vlabench_primitive_ft_lerobot_video/tree/9846a2f6bead3873251dc4fe3079359d57326b7c) at 10 Hz. Set `VLABENCH_RAW` to the directory containing `data`, `videos` and `meta`. The planner checks physical episode and frame IDs across parquet shards. It writes `data_audit.json` and a separate writable `VLABENCH_DATA` view with symlinks for data and videos. Mount the sources at the same location on training hosts. The native loader builds the action normalizers on first use. LA statistics follow `image, wrist_image, second_image` even though the video files sort differently.

## Generate labels

Choose a new destination with roughly 16, 63 or 50 GB free respectively, plus room for metadata. Keep the same paths across stages. A single GPU can process all logical shards in order.

```bash
# Single-process examples. Each runs plan, extract and stats.
bash train.sh libero --label --repair-parquet /shared/episode_000461.parquet
bash train.sh robotwin --label
bash train.sh vlabench --label
```

For parallel extraction, run the planner once, run the workers on GPUs and finalize once after they exit successfully. This example uses eight local GPUs. For multiple nodes use the usual torchrun rendezvous options and a shared output directory.

```bash
bench=robotwin
bash train.sh "$bench" --label --stage plan
torchrun --standalone --nproc-per-node=8 --no-python bash train.sh "$bench" --label --stage extract
bash train.sh "$bench" --label --stage stats
bash train.sh "$bench" --label --stage verify
```

| Stage | Behavior |
|---|---|
| `plan` | Build an episode-camera JSONL. Check training membership, counts, lengths and camera coverage. |
| `extract` | Read original RGB and form ordered pairs within each episode-camera stream. Pack pairs, then scatter by stream and transition offset. Write atomic arrays, receipts and shard completion records. |
| `stats` | Require all shards. Check every array against its receipt and compute `train_moments_v1` with the training code. Publish `la_stats.json`, then `_SUCCESS.json`. |
| `verify` | Read only. Recheck every array and recompute statistics for exact comparison with `la_stats.json` or `--stats FILE`. |
| `probe` | Read only. Run the encoder on selected original pairs and compare to existing labels. |
| `compare` | Read only. Compare two full caches by episode and camera, including across different mount points. |

LIBERO and RoboTwin have 16 logical shards, VLABench has 8. Run at most that many worker processes. Each process loads one encoder. Use `--batch-size` to fit GPU memory and `--workers` to control concurrent decode streams. Restart an interrupted extraction with identical inputs and settings. The producer reuses a record only after checking its source metadata, receipt, shape, dtype, checksum and finite values. Use a fresh destination when the contract changes. A completed cache is protected from extraction.

### Files and training

The defaults are `libero/libero_gap1.jsonl`, `robotwin/robotwin_official_gap1.jsonl` or `vlabench/vlabench_gap1.jsonl` and `<benchmark>/labels/`. Use `ROBOTWIN_PLAN` or `VLABENCH_WORK` for the paths shared with SFT. Override the respective label directories with `LIBERO_TEACHER_CACHE`, `ROBOTWIN_LA_CACHE` or `VLABENCH_LABELS`. The CLI also supports `--raw`, `--plan` and `--labels` for individual commands.

Each label is a float32 posterior mean with shape `[frames - 1, 7, 1024]`. Model input is RGB divided by 255, resized to 224 square with bicubic interpolation, antialiasing, `align_corners=False` and clamping to [0, 1]. There is no temporal resampling, augmentation, cross-camera mixing or transition across an episode boundary. The reader applies padding and validity masks at window time.

```text
labels/
  contract.json
  contract_rank_<rank>.json
  _RANK_<rank>_SUCCESS.json
  posterior_mean/<prefix>/<record-id>.npy
  receipts/<prefix>/<record-id>.json
  la_stats.json
  _SUCCESS.json
```

The three [training launchers](../README.md#31-what-to-prepare-before-launching) read the new cache statistics automatically. Unset any stale `LIBERO_LA_STATS` override. Legacy LIBERO and RoboTwin stats paths remain available. Prepare policy inputs separately, including LIBERO's video cache and RoboTwin's action/video caches. These commands never start SFT.

## Compare with an earlier run

```bash
# Check a historical directory. Use its exact plan and normalization file.
bash train.sh libero --label --stage verify --plan /old/libero.jsonl \
  --labels /old/labels --stats libero/code/config/la_stats.json

# Use a new plan and compare selected pairs or the entire generated cache.
bash train.sh libero --label --stage probe --samples 3 --pairs 2 \
  --reference /old/labels --reference-plan /old/libero.jsonl
bash train.sh libero --label --stage compare \
  --reference /old/labels --reference-plan /old/libero.jsonl --max-abs 0
```

The probe covers each camera of the sampled episodes and the repaired wrist video. Supply `--device cpu` for a small FP32 diagnostic. CUDA uses BF16 autocast. The reports give maximum absolute error, mean absolute error, minimum cosine similarity and the number of identical records. Without `--max-abs` they are diagnostic. Set it to zero for strict numerical equality. Different kernels, devices and packed batch shapes can change the result.

If the same files are visible through another mount, `--path-map /local/prefix /original/prefix` during planning preserves recorded path strings. A copied or re-encoded source may have different timestamps or content. Generate a fresh plan in that case. The new producer records its own code and weight fingerprints. It does not reuse historical contract IDs. A matching plan or a successful read-only audit alone cannot prove equality of a new GPU run.

Run the CPU regression tests from this directory with `PYTHONPATH="$PWD/../..:$PWD/runtime/openwam/model" python -m unittest labeling.test_labeling`.
