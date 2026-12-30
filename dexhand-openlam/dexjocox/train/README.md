# DexJoCo-X training

Follow the [OpenWAM training guide](../../../wam-openlam/train/README.md) to install the runtime and set the data paths. Run the commands below from `dexhand-openlam/dexjocox/train/`. Each numbered directory contains a Hydra configuration and a launcher. Choose `1/launch.sh` through `6/launch.sh` to run a specific experiment.

Preview the default recipe without training data or GPUs.

```bash
bash 2/launch.sh --dry-run
```

## 1. Experiments

The directory number matches [Table 17 and Figure 23](https://primotion-ai.github.io/OpenLAM/OpenLAM.pdf#page=35). For example, `bash 4/launch.sh --dry-run` previews A4. From the repository root, use `bash wam-openlam/train/train.sh dexjoco-A4 --dry-run` or the numeric alias `dexjoco-4`.

| Table 17 | Config | LA width | Attention | LA coefficient |
|---|---|---:|---|---:|
| A1 | [1](1/config.yaml) | 2,048 | modality_causal | 0.1 |
| A2 (main) | [2](2/config.yaml) | 4,096 | modality_causal | 0.1 |
| A3 | [3](3/config.yaml) | 4,096 | video_la_mutual | 0.1 |
| A4 | [4](4/config.yaml) | 4,096 | full_mutual | 0.1 |
| A5 | [5](5/config.yaml) | 4,096 | video_la_mutual | 1.0 |
| A6 | [6](6/config.yaml) | 4,096 | modality_causal | 1.0 |

On Hugging Face, [dexjocox](https://huggingface.co/primotion-ai/OpenLAM/tree/main/OpenLAM-OpenWAM-DexHand/dexjocox) contains A2. The other five presets have matching A-numbered directories under [dexjocox_ablation](https://huggingface.co/primotion-ai/OpenLAM/tree/main/OpenLAM-OpenWAM-DexHand/dexjocox_ablation).

A2 is the default. It uses 32 GPUs, 16 windows per GPU and one microbatch per update for 10,000 updates. The [schedule comparison](../../../docs/POLICIES.md#5-dexjoco-x) covers the earlier 1,024-window run.

The default uses gradient checkpointing for all 30 layers. To match the recovery runs for experiments 3–6, set `DEXJOCO_REMAT_LAYERS=18` on every host.

## 2. Official training bundle

Set `OPENLAM_TEACHER` to an absolute directory. All six experiments use the same [offline labeler](code/dexjocox/scripts/clean_teacher.py).

- For Hugging Face, follow the [14B encoder download instructions](../../../docs/WEIGHTS.md#12-openlam-14b-encoder-for-simulation-labels). The labeler also accepts a full FP32 OpenLAM export. Keep `config.json`, `model.safetensors.index.json`, all listed shards and `SHA256SUMS` together. Verify the checksum list against a trusted copy.
- For a distributed checkpoint (DCP), use the completed directory containing `_SUCCESS`, `metadata.json`, `files.json` and `shards/`.

The labeler verifies the chosen weights before building the BF16 cache. The export's `source_manifest_sha256` identifies the original DCP. Switching between trusted exports of the same training checkpoint preserves the teacher identity used by existing label receipts.

The reported run used OpenLAM-14B at step 50,000. You can use your own 1B, 3B, 7B or 14B checkpoint at any training step. When changing teachers, choose a new `DEXJOCO_LA_LABELS` directory and fit new statistics. If you already have compatible labels and caches, follow the `--train-only` path below.

Prepare the DexJoCo-X `training_v1/bundle`, your OpenLAM checkpoint, OpenWAM Foundation and the Wan assets. The bundle must include `manifests/*.json` and the episode directories they reference, with tensors, contracts and videos. Reserve about 300 GB of writable space for conversion, labels, the encoder cache and frozen features, in addition to the inputs and training checkpoints.

```bash
export DEXJOCO_BUNDLE=/shared/dexjocox/data/training_v1/bundle
# Keep the path from the download guide, or supply a local DCP directory.
export OPENLAM_TEACHER=${OPENLAM_TEACHER:-/shared/checkpoints/14B/step_00050000}
export WAN_MODEL_ROOT=/shared/models/Wan2.2-TI2V-5B
export OPENWAM_FOUNDATION=/shared/models/foundation

# Run the individual stages in order.
bash 2/launch.sh --prepare-data
bash 2/launch.sh --label
bash 2/launch.sh --cache
bash 2/launch.sh --train-only
```

To run all four stages, launch once per host on a shared filesystem with network access for Gloo and the training process group. The default uses eight GPUs per host. Append `--dry-run` to preview any stage.

```bash
bash 2/launch.sh --all
```

- `--prepare-data` runs once on CPU. It verifies the official split, converts the physical state, action and masks to FAAS82 and fits per-hand training quantiles. The original videos remain in the bundle.
- `--label` reads the prepared episode list and original videos. The loader checks the teacher inventory and exports its encoder and mean head to `encoder_bf16.pt` in the labels directory. Each available camera contributes one float32 posterior mean of shape `7 × 1024` per consecutive 20 Hz frame pair. Missing cameras have zero targets and a false availability mask. The stage fits `labels/la_normalization.json` over valid training transitions. The trainer selects it before the bundled historical statistics unless `OPENWAM_LA_FROZEN_STATS` is explicitly set.
- `--cache` reads the prepared data, original videos and Foundation weights. It builds normalized physical arrays, umT5 prompt embeddings and Wan VAE features for all selected windows. Each window uses nine frames at offsets 0, 4, ..., 32. The official split produces 7,296 shards of up to 128 windows each.
- `--train-only` preserves the original training entry and checks the packed inputs before SFT. For a training restart, use `--train-only --resume DIR` on the same topology. Calling `bash 2/launch.sh` also selects training only.
- `--all` runs the CPU conversion on rank zero, distributes labeling and caching, and waits for completion before starting SFT. Rerunning an interrupted offline stage reuses matching completed episodes or video shards. Use fresh paths for incompatible caches. For read-only historical labels, keep their corresponding FAAS82 manifest and statistics together.

By default, the bundle must match the [official training split](code/dexjocox/configs/official_all_train.json). To select a different set of episodes, export `DEXJOCO_TRAIN_SPLIT` as the absolute path to a JSON object mapping each selected `task/hand/scene_id` to `"train"`. Use fresh prepared data, label, frame, feature and run directories. Keep valid transitions for all three cameras across the split so the normalizer can fit each view. Counts come from the selected episodes. A preview before data preparation reports `null` for totals that require the dataset length.

Standalone `--label` and `--cache` start one worker per GPU and default to a single GPU. Set `DEXJOCO_GPUS_PER_NODE` and, for distributed runs, `DEXJOCO_NODES` and the rendezvous variables. To fit GPU memory, adjust `DEXJOCO_LABEL_BATCH` (64 frame pairs) or `DEXJOCO_CACHE_BATCH` (16 windows). Neither changes the SFT batch.

## 3. Custom DexJoCo-X training

The launcher starts from the selected experiment. A `--config` [YAML patch](custom.example.yaml) overrides its defaults, and command-line arguments take precedence. A file with a Hydra `defaults` list selects a complete configuration. Relative paths start in the launch directory.

```bash
# Print the merged YAML or preview the two torchrun commands without writing training output.
bash 2/launch.sh --inspect --config custom.example.yaml
bash 2/launch.sh --all --config custom.example.yaml --dry-run

# Use existing caches. Set a fresh run directory for each new training job.
export OPENWAM_RUN_ROOT=/shared/openlam/runs/dexjoco-custom
bash 2/launch.sh --train-only --config custom.example.yaml \
    --learning-rate 3e-5 --la-loss-weight 0.3 training.weight_decay=0.02
```

The equivalent command for the unmodified example patch uses eight GPUs and a nominal global batch of 512.

```bash
bash 2/launch.sh --train-only --num-gpus 8 --batch-size 16 \
    --gradient-accumulation-steps 4 --max-steps 20000 --save-steps 1000 \
    --learning-rate 5e-5 --la-loss-weight 0.2
```

- `--nodes` and `--gpus-per-node` describe a uniform layout. `--num-gpus` is the total across nodes. For a specific layout, use both explicit layout flags. For example, `--nodes 2 --gpus-per-node 4` uses four workers on each of two nodes. The job allocation and rendezvous variables must agree with the requested layout. `--all` uses that layout for both offline GPU stages and training.
- `--batch-size` counts samples per GPU per micro-batch. Multiply it by total GPUs and `--gradient-accumulation-steps` for the nominal global batch. Accelerate can finish a shorter accumulation at an epoch boundary.
- For DexJoCo-X, `--max-steps`, `--save-steps` and checkpoint numbers count optimizer updates. Logs also retain the micro-batch counter `global_step` for sampler recovery. An override of `--num-epochs` alone clears the inherited step limit. Setting both limits stops at the first reached. `training.save_at_epoch_ends=[]` removes the extra fifth-epoch checkpoint. Setting `save_steps` to zero disables checkpoint writes.
- `--attention-mode` accepts `modality_causal`, `video_la_mutual` or `full_mutual`. With `auto` fields, the launcher derives the compatible attention mask, LA projection name, FFN size and run name. The three camera slots, teacher representation, FAAS82 and joint attention dimensions remain checked. LA weight zero removes the direct LA loss while retaining the branch.
- Use `--help` to list named flags. Existing fields also accept `--set training.adam_betas=[0.9,0.98]` or `training.lr_min_ratio=0.02`. Quote values with shell metacharacters. The launcher rejects unknown fields and duplicate CLI assignments. The training workers load the validated configuration from `$OPENWAM_RUN_ROOT/launch/node<RANK>.yaml`.
- For a resume, provide the same experiment and overrides with `--resume DIR`. The launcher checks the saved optimizer state configuration and the data layout. A new GPU layout or training budget should use a fresh run.

See the [OpenWAM training notices](../../../wam-openlam/train/THIRD_PARTY.md) and the [DexJoCo-X license and scope](licenses/).
