# DexJoCo-X simulation

DexJoCo-X uses one 82-channel policy for seven simulated hands. Each hand uses only its own joints.

For the 80-channel physical hand policy, see [Wuji](../wuji/).

## 1. Training

From the repository root, set the [data and checkpoint paths](train/README.md#2-official-training-bundle) for all seven hands. Run this command once on each of four hosts with eight GPUs each. Add `--dry-run` to preview the stages.

```bash
bash dexhand-openlam/dexjocox/train/2/launch.sh --all
```

## 2. Evaluation

Run the [simulator](eval/) or score previously recorded JSONL trials by hand and task.

The policy predicts 32 controls and replans after eight.

```bash
python -m dexhand_openlam.evaluate --trials dexjocox.jsonl
```

See [trial format](../../docs/POLICIES.md#1-trial-format) for the JSONL fields.
