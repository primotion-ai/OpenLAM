# OpenLAM-π0.5

Train a separate π0.5 policy for each YAM or Piper task. At inference time the policy uses camera images, robot state and a task instruction.

See the [real-robot guide](../docs/REAL_ROBOT.md) for setup, checkpoints, labeling and offline prediction.

## 1. Training

In the OpenPI environment, prepare a [three-camera manifest](../docs/REAL_ROBOT.md#22-label-data-and-train) for one task. Run both commands from the repository root.

```bash
# Label one YAM task with OpenLAM
python -m vla_openlam.prepare --manifest data/yam/manifest.json \
  --weights weights/OpenLAM-14B-encoder --device cuda --batch 8 \
  --output artifacts/yam-prepared

# Fine-tune π0.5 for 3,000 updates
python -m vla_openlam.sft --platform yam \
  --manifest data/yam/manifest.json --prepared artifacts/yam-prepared \
  --foundation models/pi05_base --tokenizer models/paligemma_tokenizer.model \
  --projection independent --la-weight 0.1 --steps 3000 --save-every 3000 \
  --output runs/yam-p2
```

For Piper, use its own manifest and fresh output paths. Set `--platform piper --steps 6000 --save-every 6000`.

## 2. Evaluation

The policy predicts 50 controls. YAM uses the first 40. Piper takes 40 new targets after the confirmed prefix and synchronizes the joints and grippers. See [execution and replay](../docs/EXECUTION.md) for timing details.

```bash
python -m openlam.evaluation.trials --benchmark YAM --trials yam.jsonl
python -m openlam.evaluation.trials --benchmark Piper --trials piper.jsonl
```

Use one [JSONL trial log](../docs/POLICIES.md#1-trial-format) per platform and checkpoint. The shortcut `python -m vla_openlam.evaluate --trials yam.jsonl` scores YAM only.
