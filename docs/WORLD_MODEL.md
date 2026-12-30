# OpenLAM-conditioned Wan2.2

[Training recipe](../wm-openlam/recipe.json) · [Conditioning and loss](../wm-openlam/sft/model.py)

## 1. Inputs

Install `python -m pip install -e '.[world]'`. Obtain <a href="https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B/tree/921dbaf3f1674a56f47e83fb80a34bac8a8f203e"><img src="assets/huggingface.svg" alt="Hugging Face" width="21" align="absmiddle"> Wan2.2-TI2V-5B at revision 921dbaf</a>. Place the model under `weights/Wan2.2-TI2V-5B/`. Preserve its configuration, DiT shards, shard map and `Wan2.2_VAE.pth`. Use a full or encoder-only [OpenLAM export](WEIGHTS.md) as the frozen teacher.

### 1.1 Check the teacher

The reported runs used OpenLAM-14B at 50,000 updates. For a new run, you can use your own OpenLAM checkpoint at any training step. The encoder must return seven 1,024-dimensional posterior-mean slots per transition. Use the same teacher for training and reference transfer so the slots have the same meaning.

Set the teacher path in both commands below to your export directory. Training verifies its files and checks that the same teacher is used on resume. Native commands and zero conditioning need no teacher at inference time.

### 1.2 Prepare the catalog

The [sampler](../wm-openlam/sft/plan.py) draws OXE at 24%, RT-1 at 16%, and nuScenes, Sekai, MiraData, gameplay RGB and navigation RGB at 12% each. Each draw uses a deterministic seed derived from the step and global batch slot. All configured sources must be present.

Prepare one JSON object per training clip in a local catalog. Each record contains `source`, `split`, `length` and the relevant media fields below. Use `train` for training and reserve independent recordings for evaluation. Paths are relative to `--media`. See [media.py](../wm-openlam/sft/media.py) and [dataset sources](DATASETS.md).

| Source | Reader input |
|---|---|
| `oxe` | `path` to unit RGB float32 NPY, shape `[T,3,256,256]` |
| `rt1` | `path` to the TFRecord file and `offset` to the selected episode |
| `nuscenes` | `sequence` of timestamp, relative image path and pose `[x,y,z,qw,qx,qy,qz]` per frame |
| `sekai`, `mira93k`, `gameplay_rgb` | Video `path` with optional ZIP `member` |
| `navigation_rgb` | Archive `path`, `trajectory` and ordered `image_offsets` triples of frame number, byte offset and length |

## 2. Training

Set `NODE_RANK`, `MASTER_ADDR` and `MASTER_PORT` before launching on each host. The recipe uses 32 windows per update, each with 17 frames at 256 × 256. AdamW runs for 3,000 updates with cosine decay from 1e-5. The frozen teacher sees 16 transitions at 224 × 224. The VAE stays frozen. Training updates the DiT, slot projection, command branches and motion head.

```bash
torchrun --nnodes=2 --nproc-per-node=8 --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
  -m wan_openlam.train --variant main \
  --wan weights/Wan2.2-TI2V-5B --teacher weights/OpenLAM-14B-encoder \
  --catalog data/train.jsonl --media data --out runs/wan-main
```

Use `--variant ablation-a` with a separate output directory to mask reference-video conditioning while retaining native commands, classifier-free dropout and motion supervision. The loss combines future latent flow MSE with 0.05 times the motion loss, which is Smooth L1 plus 0.1 times cosine distance. Each update uses 0.2 native-command probability where available and 0.1 dropout.

Use `--until-step` to stop early and `--resume runs/wan-main/step_00000500.pt` to resume a compatible run. New training writes one full state per save interval. Budget roughly 60 GB per full checkpoint at this scale.

## 3. Rollout and evaluation

Use RGB NPY clips of shape `[17,256,256,3]` for both the target and reference. Keep OXE windows as little-endian `float32` in `[0, 1]` and other windows as `uint8` in `[0, 255]`. The [evaluation loader](../wm-openlam/evaluation/README.md) scales only `uint8` clips. The sampler receives the first target frame and the selected conditions. Future target frames are only used for scoring. Each run writes a float32 `prediction.npy` and a `results.json` containing per-frame and average metrics.

```bash
python -m wan_openlam.evaluation.rollout \
  --wan weights/Wan2.2-TI2V-5B --weights weights/OpenLAM-Wan-main \
  --target data/target.npy --reference data/reference.npy \
  --teacher weights/OpenLAM-14B-encoder --out outputs/transfer --verify
```

Replace the reference and teacher flags with `--commands data/controls.npy --head rt1` for native actions, or `--zero` for the zero-condition control. The default recipe trains the RT-1 and nuScenes command heads. New exports list the trained heads in `config.json`. Native inputs contain 16 commands, each of width 7 for RT-1 or 6 for nuScenes. Use a new output directory each time. The defaults are seed 42, 50 denoising steps and guidance 3.

PSNR, SSIM and LPIPS-VGG are evaluated on the 16 future frames. LPIPS requires its own VGG weights. Use `--generate-only` to omit scoring. Keep native, transfer and zero-condition results separate.
