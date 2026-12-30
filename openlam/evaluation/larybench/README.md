# LARYBench evaluation

The adapter exports OpenLAM features and runs the official probes in a separate working copy. Prepare a clean [LARYBench](https://github.com/meituan-longcat/LARYBench) checkout and the [evaluation data](../../../docs/DATASETS.md#2-larybench).

## 1. Run the CALVIN example

From the repository root, [download the 1B checkpoint at step 10,000](../../../docs/WEIGHTS.md#11-1b-example-for-larybench). Skip the clone if you already have the pinned checkout. Prepare the CALVIN videos before running the probe.

```bash
git clone https://github.com/meituan-longcat/LARYBench.git upstream/LARYBench
git -C upstream/LARYBench checkout e7feaf1b72921ee2c34e489adb0f45faf356ecee
python -m pip install -e '.[lary]'
python -m openlam.evaluation.larybench \
  --weights artifacts/OpenLAM-1B/step_00010000 --upstream upstream/LARYBench \
  --metadata upstream/LARYBench/data --media data --dataset calvin \
  --readout mean --batch 8 --out outputs/lary-1B-calvin
```

## 2. Datasets and splits

Use the official CSVs named `<dataset>_metadata_<split>.csv`. Preserve row order and the original relative image, action and video paths. The resolver expects `regression/` and `classification/` under the media root. For the regression folders it selects `calvin/<split>_stride5`, `vlabench`, `robocoin_10` and `agibot_45`. The adapter validates split counts in [protocol.json](protocol.json). Use a new output directory for each dataset and model.

| Dataset | Splits | Native metric |
|---|---|---|
| `calvin`, `vlabench` | train, val | Selected epoch normalized absolute action MSE, stride 5 |
| `robocoin`, `agibotbeta` | seen_train, seen_val | Selected epoch normalized absolute action MSE, strides 10 and 45 |
| `human_1st`, `robot_1st` | train, val | Final epoch Top-1 in percent, 123 and 54 classes |

### Validation protocol

We follow the [official LARYBench splits](https://github.com/meituan-longcat/LARYBench/tree/e7feaf1b72921ee2c34e489adb0f45faf356ecee/data).

### Classification coverage

The pinned [latent-action loader](https://github.com/meituan-longcat/LARYBench/blob/e7feaf1b72921ee2c34e489adb0f45faf356ecee/classification/src/datasets/video_dataset.py#L398-L483) drops incomplete validation batches on each of 8 GPUs (256 examples per GPU). Keep the full metadata in its original order. The distributed sampler shuffles rows, so trimming the end of a CSV would change the evaluated examples.

| Classification task | Indexed | Full batches of 2,048 | Scored | Unscored |
| --- | ---: | ---: | ---: | ---: |
| Composite Human (`human_1st`) | 195,690 | 95 | 194,560 | 1,130 |
| Composite Robot (`robot_1st`) | 161,527 | 78 | 159,744 | 1,783 |

In `result.json`, `rows.val` and `indexed_validation_rows` count exported features. `validation_rows` is the Top-1 denominator, checked against `native_confusion_matrix_rows`. `unscored_validation_rows` counts the difference. Earlier exports used `validation_rows` for the index size. The published Top-1 values use the native epoch-20 scores.

## 3. Probes and readouts

The pinned protocol runs 20 epochs. Classification uses 8 GPUs and a batch size of 256 per GPU. Nine frames produce eight directed transitions. The regression probes use an MLP. Use `--features-only` to stop before launching a probe. The normal mode writes `result.json` and `probe.log` beside the features.

- `auto` (default) selects `mean` for continuous models and `vq` for the two vector-quantized checkpoints.
- `mean` exports all posterior means in slot order. Each NPZ contains a `tokens` array with shape `[K,d]` for regression or `[8,K,d]` for classification. Standard checkpoints use `K=7` and `d=1024`.
- `vq` exports the seven 1,024-dimensional vectors selected from the 256-entry codebook. The probe receives the vectors in slot order. The integer code IDs are available separately via `model.actions(patches)`.
- `rp1024` is a separate 14B readout. It takes features before the posterior head, flattens 7 × 5,760 values and applies a fixed random-sign projection with seed 20261204. Use it for the projected regression protocol and keep its results separate from the posterior-mean run.

## 4. OpenLAM-3B ablations (Tables 4 and 5)

Use the [3B exports](https://huggingface.co/primotion-ai/OpenLAM/tree/main/OpenLAM-3B) and the [four regression datasets](../../../docs/DATASETS.md#2-larybench). The commands below assume the pinned checkout and installation from section 1. The loader reads each checkpoint's `config.json` and checks the complete shard index, tensor names, shapes and dtypes before dropping the decoder for probing.

| Table | Directory under `OpenLAM-3B/` | Regression tokens | Readout |
|---|---|---|---|
| 4 | `ablations/slots/1x1024/step_00010000` | 1 × 1024 | mean |
| 4 | `ablations/slots/7x128/step_00010000` | 7 × 128 | mean |
| 4 | `ablations/slots/7x256/step_00010000` | 7 × 256 | mean |
| 5 | `ablations/vq/step_00005000` | 7 × 1024 | vq |
| 5 | `ablations/vq/step_00010000` | 7 × 1024 | vq |
| 4 and 5 | `step_00010000` | 7 × 1024 | mean |
| 5 | `step_00005000` | 7 × 1024 | mean |

Start with a single entry or run the five controls in Bash. Each model and dataset needs a fresh output directory.

```bash
set -e
for run in ablations/slots/{1x1024,7x128,7x256}/step_00010000 \
           ablations/vq/step_{00005000,00010000}
do
  folder="OpenLAM-3B/$run"
  hf download primotion-ai/OpenLAM --include "$folder/*" --local-dir artifacts
  (cd "artifacts/$folder" && sha256sum -c SHA256SUMS)
  for ds in calvin vlabench robocoin agibotbeta
  do
    python -m openlam.evaluation.larybench \
      --weights "artifacts/$folder" --dataset "$ds" --readout auto \
      --upstream upstream/LARYBench --metadata upstream/LARYBench/data \
      --media data --batch 8 --out "outputs/lary-3b/$run/$ds"
  done
done
```

For continuous references, use `step_00005000` and `step_00010000` as the two values of `run`. Keep the same input frames, preprocessing, CUDA BF16 autocast and probe settings for every model. For each row, average the four unrounded `val_seen_mse` values in the corresponding `result.json` files. Each value comes from the epoch with the lowest validation MSE over 20 epochs. The VQ run uses half the continuous learning rate after step 5,000.
