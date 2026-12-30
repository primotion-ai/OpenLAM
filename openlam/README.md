# OpenLAM

OpenLAM learns how a scene changes by looking at two frames from the same camera. Once trained, the encoder can describe a movement without seeing the robot's controls.

## 1. Pretraining

[Prepare your videos and choose the data mix](../docs/PRETRAIN.md#1-prepare-a-recording), then try one training step on a single GPU. Run these commands from the repository root.

```bash
python -m pip install -e .
torchrun --standalone --nproc-per-node=1 -m openlam.pretrain \
  --tier 1B --pool pool.json --mix mix.json --out runs/small \
  --batch 2 --micro 1 --steps 2 --until 1
```

## 2. LARYBench evaluation

The CALVIN probe predicts robot controls from the encoded actions. Lower MSE is better.

[Prepare CALVIN](../docs/DATASETS.md#2-larybench) and [download the 1B checkpoint](../docs/WEIGHTS.md#11-1b-example-for-larybench). This example uses step 10,000. The published results use step 50,000.

```bash
python -m openlam.evaluation.larybench \
  --weights artifacts/OpenLAM-1B/step_00010000 --dataset calvin \
  --upstream upstream/LARYBench --metadata upstream/LARYBench/data \
  --media data --out outputs/calvin
```

Read the score in `outputs/calvin/result.json`. See the [six-task guide](evaluation/larybench/) and [reference scores](../docs/RESULTS.md#1-larybench).

## 3. Extract latent actions

Use [OpenLAM-14B-Encoder](../docs/WEIGHTS.md) to extract motion from two frames taken about 0.4 seconds apart by the same camera.

```bash
python -m openlam.inference weights/OpenLAM-14B-encoder \
  before.png after.png outputs/pair --encoder-only --device cpu
```

Use a new output directory. `outputs/pair/actions.npy` contains seven 1,024-dimensional action vectors.

With a full checkpoint, omit `--encoder-only` to also save `reconstruction.png`.
