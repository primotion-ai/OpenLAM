# OpenLAM-Wan-Main

OpenLAM-Wan-Main predicts 16 frames from a starting image and either a reference video or a sequence of robot commands.

Run the examples from the repository root. The Python package is `wan_openlam`.

## 1. Training

Check the teacher export, prepare the seven-source catalog and set the distributed training variables. Follow the [Wan2.2 guide](../docs/WORLD_MODEL.md) for setup and motion transfer. Run this command on each training host.

```bash
python -m pip install -e '.[world]'
torchrun --nnodes=2 --nproc-per-node=8 --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
  -m wan_openlam.train --variant main \
  --wan weights/Wan2.2-TI2V-5B --teacher weights/OpenLAM-14B-encoder \
  --catalog data/train.jsonl --media data --out runs/wan-main
```

## 2. Evaluation

On RT-1, compare the prediction with the recording for the same controls.

```bash
python -m wan_openlam.evaluation.rollout \
  --wan weights/Wan2.2-TI2V-5B --weights weights/OpenLAM-Wan-main \
  --target data/target.npy --head rt1 --commands data/controls.npy \
  --out outputs/rt1
```

Find PSNR, SSIM and LPIPS in `outputs/rt1/results.json`. See [reference results](../docs/RESULTS.md#2-world-model).
