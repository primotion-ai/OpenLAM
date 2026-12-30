# Wuji physical hands

The [real-robot guide](../../docs/REAL_ROBOT.md) covers the OpenWAM revision, tokenizer, demonstration labels and fine-tuning. The Wuji package installs as `wuji_openlam`.

## 1. Offline inference

From the repository root, set `WUJI` to the downloaded policy directory or `runs/wuji-p2/update_00005000` for the example training run. Check the weight filename in `run.json`. Each observation needs synchronized camera frames, availability flags and a 58-coordinate state.

```bash
python -m wuji_openlam.wuji_offline --weights "$WUJI" --input data/wuji/ep0 \
  --frame 0 --output artifacts/wuji-actions.npy
```

The 80-channel policy produces a decoded 32 × 58 array for offline inspection. On the physical hands, both policies use 20 denoising steps and execute all 32 predicted actions before replanning. See [execution and replay](../../docs/EXECUTION.md#13-wuji) for the host interface and calibration requirements.

## 2. Evaluation

Use a separate [JSONL trial log](../../docs/POLICIES.md#1-trial-format) per checkpoint with `"benchmark": "Wuji"`.

```bash
python -m openlam.evaluation.trials --benchmark Wuji --trials wuji.jsonl
```
