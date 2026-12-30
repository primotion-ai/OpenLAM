# Datasets

[Pretraining](#1-pretraining) · [LARYBench](#2-larybench) · [Wan2.2](#3-wan22) · [Robot policies](#4-robot-policies) · [RGB-72K](#5-rgb-72k)

These are the sources used for training and evaluation. Request access from each publisher as needed.

## 1. Pretraining

For the 50k run, we sampled 72 million frame pairs from 21,968.19 hours of video across the 11 datasets below. The two frames in each pair come from the same camera about 0.4 seconds apart. See [video hours and frame pairs by source](PRETRAIN.md#3-source-proportions).

| Download | Notes |
| --- | --- |
| [EgoScale](https://www.egoscale.com/datasets) | The project offers sample videos. |
| [ABC-130k](https://huggingface.co/datasets/XDOF/ABC-130k) · [LeRobot conversion](https://huggingface.co/datasets/lerobot/abc_130k_v3_train) | YAM demonstrations. Accept the XDOF terms to get the original data. |
| [EgoStandard](https://huggingface.co/datasets/LightwheelAI/EgoStandard) · [Files](https://huggingface.co/buckets/LightwheelAI/EgoStandard) | Request access on the dataset page. |
| [PhysicalAI Human-1M 100K](https://huggingface.co/datasets/nvidia/PhysicalAI-Human-1M-100K) | Follow the dataset card to the full release. |
| [InternData-A1](https://huggingface.co/datasets/InternRobotics/InternData-A1) | A1-clean and A1-sim are two subsets of the same source. |
| [DROID](https://droid-dataset.github.io/droid/the-droid-dataset.html) | Choose the format for your data loader. |
| [ABot World Explorer](https://huggingface.co/datasets/acvlab/ABot-World-Explorer-500h) | Use `ABot-World-Explorer-500h` in the training pool. AgiBotWorld-Beta is a separate dataset used for evaluation. |
| [T-Rex](https://huggingface.co/datasets/zekaiwang/trex_dataset) | Robot manipulation videos. |
| [DexJoCo-X](https://huggingface.co/datasets/darenrenjian/DexJoCo-X) · [Code](https://github.com/dexjoco-x/DexJoCo-X-public) | Also used for dexterous hands. |
| [HOT3D](https://facebookresearch.github.io/hot3d/) | Aria training videos. |
| [ManiSkill](https://maniskill.readthedocs.io/en/latest/user_guide/datasets/demos.html) | PegInsertionSide demonstrations. |

## 2. LARYBench

[Benchmark files](https://huggingface.co/datasets/meituan-longcat/LARYBench/tree/main) · [Split metadata](https://github.com/meituan-longcat/LARYBench/tree/e7feaf1b72921ee2c34e489adb0f45faf356ecee/data) · [Upstream terms](https://github.com/meituan-longcat/LARYBench#license)

For evaluation, use the benchmark splits. The original regression datasets are [CALVIN](https://github.com/mees/calvin/tree/main/dataset) · [VLABench](https://github.com/OpenMOSS/VLABench) · [RoboCOIN](https://huggingface.co/RoboCOIN/datasets) · [AgiBotWorld-Beta](https://huggingface.co/datasets/agibot-world/AgiBotWorld-Beta).

From the OpenLAM root, install the evaluation dependencies and check out the benchmark once. If you already have this revision, reuse it.

```bash
python -m pip install -e '.[lary]'
git clone https://github.com/meituan-longcat/LARYBench.git upstream/LARYBench
git -C upstream/LARYBench checkout e7feaf1b72921ee2c34e489adb0f45faf356ecee
```

Choose one task. The first command checks the two CSVs and previews the number of archives. Add `--download` to fetch missing archives and check each SHA-256. Use `--verify` for an offline check.

```bash
python -m openlam.evaluation.larybench.download --task calvin
python -m openlam.evaluation.larybench.download --task calvin --download
python -m openlam.evaluation.larybench.download --task calvin --verify
```

| Task | Flag | Archives | Extracted media under `data/` |
| --- | --- | ---: | --- |
| CALVIN | `calvin` | 210 | `regression/calvin/train_stride5/` and `val_stride5/` |
| VLABench | `vlabench` | 115 | `regression/vlabench/` |
| RoboCOIN | `robocoin` | 149 | `regression/robocoin_10/` |
| AgiBotWorld-Beta | `agibotbeta` | 126 | `regression/agibot_45/` |
| Human actions | `human_1st` | 26 | `classification/` plus EgoDex and SSv2 |
| Robot actions | `robot_1st` | 289 | `classification/AgiBotWorld-Beta/` |

The script leaves compressed files in `data/archives/`. Extract them following the [benchmark layout](https://github.com/meituan-longcat/LARYBench/tree/e7feaf1b72921ee2c34e489adb0f45faf356ecee). Preserve the file paths in the CSVs.

Human action classification also needs [Something-Something V2](https://www.qualcomm.com/developer/software/something-something-v-2-dataset/downloads) and [EgoDex](https://github.com/apple-aiml-research/ml-egodex). Set `SSV2_ROOT` to the directory containing the `.webm` files and `EGODEX_ROOT` to the directory containing `part1/` and the other parts. Install `ffmpeg` on your `PATH`.

Run this block from the OpenLAM root. The upstream tool reads its seed and metadata CSVs relative to the LARYBench checkout. The subshell keeps the clips in OpenLAM's `data/classification/` and leaves your working directory unchanged.

```bash
(
  output="$PWD/data/classification"
  ssv2=$(cd "${SSV2_ROOT:?Set SSV2_ROOT}" && pwd) || exit 1
  egodex=$(cd "${EGODEX_ROOT:?Set EGODEX_ROOT}" && pwd) || exit 1
  cd upstream/LARYBench || exit 1
  python utils/prepare_ssv2_egodex.py \
    --ssv2-root "$ssv2" --egodex-root "$egodex" \
    --output-dir "$output" --workers 16
)
```

[Metadata SHA-256](../openlam/evaluation/larybench/metadata.sha256) · [Archive SHA-256](../openlam/evaluation/larybench/archives.sha256) · [Run LARYBench](../openlam/README.md#2-larybench-evaluation)

## 3. Wan2.2

| Download | Notes |
| --- | --- |
| [Open X-Embodiment](https://github.com/google-deepmind/open_x_embodiment) | Robot demonstrations from multiple platforms. |
| [RT-1](https://huggingface.co/datasets/lerobot-raw/fractal20220817_data_raw/tree/main) · [TFDS](https://github.com/tensorflow/datasets/blob/master/docs/catalog/fractal20220817_data.md) | Fractal 20220817 with robot actions. |
| [nuScenes](https://www.nuscenes.org/download) | Driving sequences. |
| [Sekai downloader](https://github.com/Lixsp11/sekai-codebase/tree/main/dataset_downloading) · [Project](https://github.com/Lixsp11/sekai-codebase) | Follow the project instructions for video access. |
| [MiraData](https://huggingface.co/datasets/TencentARC/MiraData) · [Project](https://github.com/mira-space/MiraData) | The training run used a 93K subset. |
| [UniWM](https://huggingface.co/datasets/fly1113/UniWM_Dataset/tree/main) · [ViNT and GNM](https://github.com/robodhruv/visualnav-transformer#data-wrangling) | Navigation videos including Go Stanford, RECON and SCAND. |
| [Gameplay](https://huggingface.co/datasets/shuaishuaicdp/gameplay-dataset-strict/tree/main/gameplay_only_qwen35) | Selected clips from the gameplay_only_qwen35 folder. |

## 4. Robot policies

| Task | Data and environments |
| --- | --- |
| OpenWAM | [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) · [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus) · [LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO) · [Modified LIBERO-OOD](https://github.com/QuanyiLi/pi0-text-latent/tree/587a6cbf64f16c7b87fa5805dc0ed934192239a4/third_party/modified_libero) · [RoboTwin](https://robotwin-platform.github.io/) · VLABench |
| YAM and Piper | [Three-camera manifest](robot/pi05_manifest.json) |
| Wuji physical hands | [Three-camera manifest](robot/wuji_manifest.json) |
| DexJoCo-X simulation | [Training bundle layout](../dexhand-openlam/dexjocox/train/README.md#2-official-training-bundle) |

Use your own synchronized recordings for the [10 physical tasks](robot/real_robot.csv). The [real-robot guide](REAL_ROBOT.md) explains the episode formats and labeling steps for YAM, Piper and Wuji.

**Modified LIBERO-OOD** · Follow the [simulator setup](../wam-openlam/eval/README.md#1-prepare-the-environments) and the [paper4500 protocol](../wam-openlam/eval/benchmarks/libero_ood/ood_protocol.py). Run 10 tasks per suite (Spatial, Object and Goal), three seeds per task and 50 trials per seed in the [recorded order](../wam-openlam/eval/tasks/libero_ood.csv). Report the 4,500 trials separately from LIBERO-Plus and LIBERO-PRO.

## 5. RGB-72K

Hugging Face hosts the [ordered index of 72,000 frame pairs](https://huggingface.co/primotion-ai/OpenLAM/resolve/main/evaluation/rgb72k/pairs.csv.gz), [source counts and access links](https://huggingface.co/primotion-ai/OpenLAM/blob/main/evaluation/rgb72k/sources.csv) and [cache block checksums](https://huggingface.co/primotion-ai/OpenLAM/blob/main/evaluation/rgb72k/blocks.csv). Download all three files with the Hugging Face CLI.

```bash
hf download primotion-ai/OpenLAM --include 'evaluation/rgb72k/*' --local-dir artifacts
```

Use the zero-based `row` in `artifacts/evaluation/rgb72k/pairs.csv.gz` to align results with the evaluation order. Each row identifies two frames (`f0`, `f1`) from the same recording and camera. The index spans 1,206 distinct `group_id` values and 13 source labels. The table combines `AgiBot-Beta-clean` (1,127 pairs) and `AgiBot-Beta-local` (1 pair) under AgiBotWorld-Beta.

| Source | Pairs | Source | Pairs |
| --- | ---: | --- | ---: |
| EgoScale samples | 22,309 | ABC-130k | 12,940 |
| EgoStandard | 11,440 | Human1M | 10,474 |
| InternData-A1 (clean) | 8,719 | InternData-A1 (simulation) | 2,491 |
| DROID | 2,263 | AgiBotWorld-Beta | 1,128 |
| T-Rex | 182 | DexJoCo-X | 46 |
| HOT3D | 6 | ManiSkill | 2 |

The original RGB frame cache is not distributed. Match `recording_key` and `camera` against your local recordings. For A1-sim and EgoScale, `recording_key` is `sha256:` followed by the SHA-256 digest of the original UTF-8 identifier. Some publishers provide only sample recordings or require an access agreement.

To download a file from a supported upstream Hugging Face dataset, set `FILE` to its path within that dataset. The command records the revision and SHA-256.

```bash
python -m openlam.data.rgb72k --source a1 --file "$FILE"
```

If you already have the original cache, use `block_start` and `row_in_block` to locate each pair. The 144 SHA-256 digests in `blocks.csv` match the [GitHub checksum list](../openlam/data/rgb72k.sha256). Each block holds 500 pairs of little-endian float32 RGB frames shaped `[500, 2, 3, 224, 224]`. Set `RGB72K_DIR` to the directory containing the original `.f32` files and verify them locally.

```bash
python -m openlam.data.rgb72k --verify "$RGB72K_DIR"
```

To prepare a new local set, start with ordered RGB frames from one held-out recording and timestamps in seconds. Keep local results separate from the 72,000-pair evaluation.

```bash
python -m openlam.data.prepare rgb.npy seconds.npy heldout.npy --interval 0.4 --tolerance 0.05
```
