# Model weights

The table uses local paths. Check the [model repository](https://huggingface.co/primotion-ai/OpenLAM/tree/main) for available releases. For YAM, Piper or Wuji, [download the complete policy directory](REAL_ROBOT.md#13-download-a-policy). Inference needs no teacher.

| Model | Local directory | Use |
| --- | --- | --- |
| OpenLAM-1B | `artifacts/OpenLAM-1B/step_00010000/` | Extract latent actions |
| OpenLAM-3B | `weights/OpenLAM-3B/` | Extract latent actions |
| OpenLAM-7B | `weights/OpenLAM-7B/` | Extract latent actions |
| OpenLAM-14B | `weights/OpenLAM-14B/` | Extract latent actions |
| OpenLAM-14B-Encoder | `weights/OpenLAM-14B-encoder/` | Extract features without a decoder |
| OpenLAM-Wan-Main | `weights/OpenLAM-Wan-main/` | Transfer motion with Wan2.2 |

## 1. Pick a checkpoint

The reported 1B, 3B, 7B and 14B runs use checkpoints at 10,000 and 50,000 updates. Downstream steps are counted separately. For example, the joint Wan model trains for 3,000 updates.

For a new experiment, use your own compatible OpenLAM checkpoint. To reproduce an experiment, use its original teacher. The main real-robot runs use 14B-50k. If the teacher has no public export yet, use the matching local training checkpoint and [export it](#4-export-a-trusted-checkpoint). An encoder-only export is sufficient for labeling. A full export also includes the decoder.

Point the loader to the directory containing `config.json`, `model.safetensors.index.json`, every listed shard and `SHA256SUMS`. Check the hashes against a trusted manifest.

```python
from openlam.inference import load_model

teacher = load_model("weights/OpenLAM-14B-encoder", encoder_only=True, check=True)
```

### 1.1 1B example for LARYBench

Run this from the repository root with the Hugging Face CLI. The [CALVIN example](../openlam/evaluation/README.md) uses the 10k checkpoint. The [reported scores](RESULTS.md#1-larybench) use 50k. To use that checkpoint, replace `step_00010000` with `step_00050000` in the download, checksum and evaluation commands.

```bash
hf download primotion-ai/OpenLAM \
  --include 'OpenLAM-1B/step_00010000/*' --local-dir artifacts
(cd artifacts/OpenLAM-1B/step_00010000 && sha256sum -c SHA256SUMS)
```

### 1.2 OpenLAM-14B encoder for simulation labels

Download the FP32 encoder from the [50k release](https://huggingface.co/primotion-ai/OpenLAM/tree/363ef8d698fbb6bac43b93d9e165292d5f1e7010/OpenLAM-14B-Encoder/step_00050000). Run this from the repository root. The same directory works for all four benchmarks.

```bash
hf download primotion-ai/OpenLAM --revision 363ef8d698fbb6bac43b93d9e165292d5f1e7010 \
  --include 'OpenLAM-14B-Encoder/step_00050000/*' --local-dir artifacts
export OPENLAM_ENCODER="$PWD/artifacts/OpenLAM-14B-Encoder/step_00050000"
export OPENLAM_TEACHER="$OPENLAM_ENCODER"
(cd "$OPENLAM_ENCODER" && sha256sum -c SHA256SUMS)
```

Keep these variables set when following the [OpenWAM labeling guide](../wam-openlam/train/labeling/) or [DexJoCo-X training guide](../dexhand-openlam/dexjocox/train/). The expected SHA-256 of `SHA256SUMS` for this revision is `d3a33a74cd98c0f906adfb4ec17be7e56fad44691013d5d9c52e41805c50c641`.

## 2. Simulation policies

Keep each policy's checkpoint, `config.yaml`, `normalization_stats.npy` and `tokenizer/google/umt5-xxl/` together. From the repository root, download one folder and point the server to its checkpoint. This LIBERO example previews the server command.

```bash
hf download primotion-ai/OpenLAM \
  --include 'OpenLAM-OpenWAM/libero/*' --local-dir artifacts
python wam-openlam/eval/tools/run.py libero serve \
  --ckpt artifacts/OpenLAM-OpenWAM/libero/checkpoint_step_10690.safetensors
```

The [OpenWAM guide](../wam-openlam/README.md#2-choose-a-policy) lists all four folder names, training steps and local paths. For DexJoCo-X, use `OpenLAM-OpenWAM-DexHand/dexjocox/` for A2 and [dexjocox_ablation](https://huggingface.co/primotion-ai/OpenLAM/tree/main/OpenLAM-OpenWAM-DexHand/dexjocox_ablation) for A1 and A3–A6. See the [Table 17 training presets](../dexhand-openlam/dexjocox/train/README.md#1-experiments). All four LIBERO suites share the same checkpoint.

## 3. Match the format to the workflow

| Workflow | Input |
| --- | --- |
| LARYBench and real-robot labeling | OpenLAM export directory with `config.json`, shard index, weights and checksums |
| Wan training or reference transfer | [Full or encoder-only OpenLAM export](WORLD_MODEL.md#11-check-the-teacher) |
| [LIBERO, RoboTwin and VLABench labeling](../wam-openlam/train/labeling/) | Released OpenLAM-14B encoder at 50k, selected by `OPENLAM_ENCODER` |
| [DexJoCo-X offline labeling](../dexhand-openlam/dexjocox/train/README.md#2-official-training-bundle) | OpenLAM encoder-only or full Safetensors export, or a completed distributed checkpoint, selected by `OPENLAM_TEACHER` |
| Wuji offline prediction | Policy directory with the weight file named in `run.json`, matching configuration, statistics and local tokenizer |

## 4. Export a trusted checkpoint

Start with a committed distributed LAM checkpoint or the joint state from a Wan run. Only use checkpoints from a trusted source. Authenticate the LAM `files.json` digest or the Wan file digest against your training receipt. For your own training run, record the digest when training finishes, e.g. `sha256sum runs/3B/step_00050000/files.json`. Use that value for `LAM_MANIFEST_SHA256`. The exporter checks every file against that manifest, including the DCP shards. Keep the original checkpoint intact and specify a fresh destination.

```bash
python -m openlam.export lam runs/3B/step_00050000 weights/OpenLAM-3B --sha256 "$LAM_MANIFEST_SHA256"
python -m openlam.export encoder runs/14B/step_00050000 weights/OpenLAM-14B-encoder --sha256 "$TEACHER_MANIFEST_SHA256"
python -m openlam.export wan runs/wan-main/step_00003000.pt weights/OpenLAM-Wan-main --sha256 "$WAN_FILE_SHA256"
```

The exporter preserves FP32 parameters, splits at tensor boundaries, reopens each shard, compares the entire set of tensor names and values, and publishes the directory after validation. Optimizer states and RNG snapshots are omitted. Check the exported `SHA256SUMS` against a trusted copy before loading. The LAM loader also validates every key and shape.

```bash
cd weights/OpenLAM-3B
sha256sum -c SHA256SUMS
```

The video model receives all DiT and conditioning parameters from the joint export. Generation requires the <a href="https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B/tree/921dbaf3f1674a56f47e83fb80a34bac8a8f203e"><img src="assets/huggingface.svg" alt="Hugging Face" width="21" align="absmiddle"> pinned upstream config and VAE</a>. A teacher is required for training and for video transfer. Native-command inference can run without a teacher.
