# LARYBench evaluation

## 1. Run CALVIN

From the repository root, [prepare CALVIN](../../docs/DATASETS.md#2-larybench) and [download the 1B checkpoint](../../docs/WEIGHTS.md#11-1b-example-for-larybench). Point `--weights` to the step directory containing `config.json`.

```bash
python -m openlam.evaluation.larybench \
  --weights artifacts/OpenLAM-1B/step_00010000 --upstream upstream/LARYBench \
  --media data --metadata upstream/LARYBench/data --dataset calvin \
  --readout mean --out outputs/lary-1B-calvin
```

## 2. Read the result

Read `outputs/lary-1B-calvin/result.json` for the score. The [LARYBench guide](larybench/) covers all six tasks and the separate 14B projected readout.
