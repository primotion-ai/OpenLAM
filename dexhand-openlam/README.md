# OpenLAM for dexterous hands

DexJoCo-X uses one policy for seven simulated hands. Wuji uses one policy per physical task.

| Platform | Training | Evaluation | Python package |
| --- | --- | --- | --- |
| [DexJoCo-X simulation](dexjocox/) | [Six experiments](dexjocox/train/) | [Simulator and score collection](dexjocox/eval/) | `dexhand_openlam` |
| [Wuji hardware](wuji/) | [Data, labels and fine-tuning](../docs/REAL_ROBOT.md#3-wuji) | [Offline inference](wuji/wuji_offline.py) and [replay](../docs/EXECUTION.md#13-wuji) | `wuji_openlam` |

Install OpenLAM from the repository root in the environment for your platform. The simulation launchers also need the shared `wam-openlam/` runtime.

## 1. Preview a simulation

Run both commands from the repository root. The first needs the [OpenWAM training environment](../wam-openlam/train/README.md#2-environment-and-preview). The second only needs Python. Both work without data, checkpoints or GPUs.

```bash
bash dexhand-openlam/dexjocox/train/2/launch.sh --dry-run
python dexhand-openlam/dexjocox/eval/run.py plan --count
```

The evaluation grid contains 840 jobs.

## 2. Paths and checkpoints

Training data defaults to `wam-openlam/train/data/` and outputs to `wam-openlam/train/outputs/`. For evaluation, pass the checkpoint path to `--ckpt`. Keep its configuration, statistics and tokenizer alongside it.
