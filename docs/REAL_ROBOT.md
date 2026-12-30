# OpenLAM on physical robots

[Task settings](robot/real_robot.csv) · [YAM scaling IDs](robot/yam_scaling.csv) · [Execution and replay](EXECUTION.md)

Choose a policy for the robot and task. You need a teacher to label demonstrations for +LAM training. At inference time the policy uses the observation, instruction and its own normalization statistics. The examples below save predictions offline and do not move the robot.

| Robot | Downstream model | Tasks | Policy update | Horizon | Latent positions with OpenLAM |
| --- | --- | --- | ---: | ---: | ---: |
| YAM | π0.5 | Insert a tube, plug in a cable, fold a box, cap a pen and place it in a holder | 3,000 | 50 | 150 |
| Piper | π0.5 | Stack blocks and sort ducks | 6,000 | 50 | 150 |
| Wuji | OpenWAM | Hang a cup, bag a milk tea cup, insert a plug, insert a tube | 5,000 | 32 | 96 |

Teacher and policy updates are counted separately. For example, SC01 uses a 1B teacher at step 10,000 and a YAM policy at step 3,000. SC17 and SC18 form the main comparison for the pen task.

## 1. Installation and downloads

Run the commands from the OpenLAM repository root. Use a separate Python environment for each policy family. In particular, the π0.5 checks and OpenWAM use different Transformers releases.

### 1.1 π0.5 for YAM and Piper

Install OpenLAM with `python -m pip install -e .` in your [OpenPI environment](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/README.md#installation) with the matching openpi-client, JAX, Flax NNX, Orbax and TensorStore. Use `python -m pip install -e '.[test]'` to run the CPU tests. The [π0.5 CPU versions](robot/pi05-cpu.txt) record the environment used to trace the policy. For GPU SFT, use the matching CUDA build of JAX and the original foundation tokenizer. See the [openpi license](notices/openpi-LICENSE.txt) and [Gemma Terms](notices/Gemma-Terms.txt).

### 1.2 OpenWAM for Wuji

Both setups below use the same [OpenWAM revision](https://github.com/OpenWAM-Official/OpenWAM/tree/74457862cd39f4f0147e99eced627931a5617ed1). Check it out once, then choose the CPU or training setup. Keep the two environments separate. See the [OpenWAM license](notices/OpenWAM-LICENSE.txt).

```bash
OPENWAM_SRC="$PWD/../OpenWAM-7445786"
git clone --no-checkout https://github.com/OpenWAM-Official/OpenWAM.git "$OPENWAM_SRC"
git -C "$OPENWAM_SRC" checkout --detach 74457862cd39f4f0147e99eced627931a5617ed1
```

**CPU checks** use a small native OpenWAM model and synthetic inputs. The [CPU requirements](robot/openwam-cpu.txt) pin Transformers 5.5.4, Diffusers 0.38.0 and Pillow 12.3.0 within [OpenWAM’s version ranges](https://github.com/OpenWAM-Official/OpenWAM/blob/74457862cd39f4f0147e99eced627931a5617ed1/pyproject.toml). Use the source tree directly for these tests to avoid installing CUDA training tools.

```bash
python3.12 -m venv .venv-wuji-cpu
. .venv-wuji-cpu/bin/activate
python -m pip install -r docs/robot/openwam-cpu.txt -e .
python -m pip check
export PYTHONPATH="$OPENWAM_SRC"
python -c "import openwam, wuji_openlam.policy"
python -m pytest -q openlam/checks/check_robot_openwam_native.py
```

Expect five tests to pass. If the module is skipped, check that `$OPENWAM_SRC/openwam` exists and that the import above succeeds.

**GPU training** needs a separate Linux environment with a compatible NVIDIA driver, CUDA, NCCL and a C compiler for DeepSpeed. The commands use the [upstream CUDA 12.8 example](https://github.com/OpenWAM-Official/OpenWAM/blob/74457862cd39f4f0147e99eced627931a5617ed1/README.md#native-python-environment). Start in a fresh shell and install the full upstream package for training.

```bash
OPENWAM_SRC="$PWD/../OpenWAM-7445786"
python3.12 -m venv .venv-wuji
. .venv-wuji/bin/activate
python -m pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e "$OPENWAM_SRC" -e . \
  transformers==5.5.4 diffusers==0.38.0 Pillow==12.3.0
python -m pip check
python -m wuji_openlam.sft --help
```

Use an 80-channel foundation with `config.yaml` beside the weights. Place the matching UMT5 files under `tokenizer/google/umt5-xxl/` in each directory that needs text encoding. Full training uses DeepSpeed ZeRO-2.

### 1.3 Download a policy

Choose a row in the [policy index](https://huggingface.co/primotion-ai/OpenLAM/blob/main/index.csv). Each row identifies one released policy. The task, ablation and scaling tables also describe experiments whose checkpoints may be unavailable.

| Platform | Task folder | Main pair |
| --- | --- | --- |
| YAM or Piper | `OpenLAM-Pi05/yam_<task>` or `OpenLAM-Pi05/piper_<task>` | `baseline/` and `lam/` |
| Wuji | `OpenLAM-OpenWAM/wuji_<task>` | `baseline/` and `lam/` |

The example downloads the YAM tube policy with OpenLAM. To switch models, change `POLICY` to the exact `directory` from another row, including the variant for a scaling or ablation run. The command reads the corresponding `revision` from the index. This keeps the weights, configuration, normalization statistics and `run.json` together.

```bash
POLICY=OpenLAM-Pi05/yam_tube/lam
(
  set -e
  hf download primotion-ai/OpenLAM index.csv --local-dir artifacts
  REV=$(python - "$POLICY" <<'PY'
import csv, sys
with open("artifacts/index.csv", newline="") as f:
    rows = [row for row in csv.DictReader(f) if row["directory"] == sys.argv[1]]
if len(rows) != 1 or not rows[0]["revision"]:
    raise SystemExit("Choose one published directory from artifacts/index.csv")
print(rows[0]["revision"])
PY
  )
  hf download primotion-ai/OpenLAM --revision "$REV" --local-dir artifacts --include 'licenses/*.txt'
  hf download primotion-ai/OpenLAM --revision "$REV" --local-dir artifacts --include "$POLICY/*"
  cd "artifacts/$POLICY"
  sha256sum -c SHA256SUMS
)
```

Use the `hf` CLI from `huggingface_hub`. On macOS, replace `sha256sum -c SHA256SUMS` with `shasum -a 256 -c SHA256SUMS`. Keep the selected revision and a trusted copy of the checksums. A policy runs without its labeling teacher.

### 1.4 Choose a teacher for labeling

To reproduce a +LAM run, match the model size and step in the `teacher` column. For new runs, you can use your own compatible OpenLAM export. The main experiments use OpenLAM-14B at step 50,000. If the checkpoint is missing from the Hub, use a verified [local export](WEIGHTS.md#1-pick-a-checkpoint). Changing teachers requires new labels and statistics. Pure baselines skip labeling.

```bash
TEACHER=weights/OpenLAM-14B-encoder
```

## 2. YAM and Piper

### 2.1 Offline prediction

For each observation supply `state.npy` and the three RGB arrays below. Use the same arm order and units as the training task. The prompt and quantiles come from the policy directory. The command produces one 50 × 14 absolute action chunk.

```bash
python -m vla_openlam.infer --weights "artifacts/$POLICY" \
  --tokenizer models/paligemma_tokenizer.model --input data/yam/ep0 \
  --frame 0 --output artifacts/yam-actions.npy
```

### 2.2 Label data and train

Use one [manifest](robot/pi05_manifest.json) per task. Give every synchronized episode its own directory. Split episodes before computing statistics. For the pen task, include complete demonstrations of both steps. Each training trajectory needs at least 50 samples, and the training split must supply at least 128 full windows.

| Array in each episode | Shape | Meaning |
| --- | --- | --- |
| `base_0_rgb.npy`, `right_wrist_0_rgb.npy`, `left_wrist_0_rgb.npy` | Each `[T,H,W,3]` | RGB bytes in this camera order |
| `state.npy` | `[T,14]` | Two sets of six joints followed by a gripper |
| `actions.npy` | `[T,14]` | Absolute commands, same order as state |

Joint angles are in radians. Grippers use [0, 1] on YAM and [0, 0.1] metres on Piper. The loader subtracts the observed joint positions from all 50 actions and leaves grippers at indices 6 and 13 absolute. It normalizes with training quantiles and pads the vectors to 32 channels.

Select the [labeling teacher](#14-choose-a-teacher-for-labeling) before running this example. A full or encoder-only export works. Point `--foundation` at the original π0.5 directory containing `params/`.

```bash
python -m vla_openlam.prepare --manifest data/yam/manifest.json \
  --weights "$TEACHER" --output artifacts/yam-prepared --device cuda --batch 8

CUDA_VISIBLE_DEVICES=0,1 python -m vla_openlam.sft \
  --platform yam --manifest data/yam/manifest.json --prepared artifacts/yam-prepared \
  --foundation models/pi05_base --tokenizer models/paligemma_tokenizer.model \
  --projection independent --la-weight 0.1 --steps 3000 --save-every 3000 \
  --decay-steps 20000 --save-training-state --output runs/yam-p2
```

Use one JAX process. Full SFT uses a global batch of 128, 500 warmup steps, a peak learning rate of 2e-5 and EMA 0.99. Each 7 × 1,024 teacher representation is projected to 2,048 dimensions before adding noise. Each camera contributes one latent position per control step. Actions can read valid latent tokens. Latent tokens cannot read actions. Each suffix block is internally bidirectional.

For the two insertion tasks, use B0–B6 from the [ablation table](robot/yam_ablation.csv). All six OpenLAM variants can share one prepared dataset. For YAM tube insertion, use the same demonstration segments, train/validation split and training-set normalization statistics for B0 through B6. Use a fresh output directory per run. Independent projections start from distinct copies of the same initial values. `--record-initialization` writes a step-zero comparison record for an OpenLAM run. The pure π0.5 baseline uses `--projection none --la-weight 0` and can be prepared by omitting `--weights`. Scaling runs require their own labels for each teacher.

For Piper use its data and `--platform piper --steps 6000 --save-every 6000`.  Evaluation uses the policy updates in the table above. 

Training exports EMA parameters under `step_00003000/` or `step_00006000/`. The optional training state is separate. For a continuation pass `--resume` with an explicit training-state update directory in place of `--foundation` and keep the training recipe and device count fixed. For a portable weight file, run the following and retain the matching configuration, statistics and run metadata.

```bash
python -m vla_openlam.portable --params runs/yam-p2/step_00003000/params \
  --output runs/yam-p2/step_00003000/model.safetensors
```

## 3. Wuji

The [Wuji hand modules](../dexhand-openlam/wuji/) use the same OpenWAM latent-action layers as the other adapters. They are installed as `wuji_openlam`.

### 3.1 Offline prediction

Set `WUJI` to the policy directory. It must contain `run.json`, `config.yaml`, `normalization_stats.json` and the file named by `weight_file` in `run.json`. [Check the weights](#33-check-wuji-weights) and install the local tokenizer before running inference. One observation produces a 32 × 58 array of absolute flange and finger coordinates. Both the baseline and +LAM [execute all 32 policy steps before replanning](EXECUTION.md#13-wuji).

```bash
python -m wuji_openlam.wuji_offline --weights "$WUJI" --input data/wuji/ep0 \
  --frame 0 --output artifacts/wuji-actions.npy
```

### 3.2 Label data and train

Set `TEACHER` as described in [Choose a teacher for labeling](#14-choose-a-teacher-for-labeling) for +LAM runs. Each episode in the [manifest](robot/wuji_manifest.json) contains synchronized frames. Use `rgb.npy` of shape `[T,3,H,W,3]`, boolean `available.npy` and integer source `frame_index.npy` of shape `[T,3]`, and `state.npy` and `action.npy` of shape `[T,58]`. The camera order is top, left wrist, right wrist. Mark missing wrists unavailable and keep the slot black. Each hand contributes translation, a six-dimensional rotation and 20 finger coordinates. Preserve the native order of the two 29-dimensional halves. Use contiguous segments of at least 33 frames. Split at gaps without observations.

```bash
FOUNDATION=models/openwam/model.safetensors
python -m wuji_openlam.prepare_wuji --profile wuji_three \
  --manifest data/wuji/manifest.json --foundation "$FOUNDATION" \
  --output artifacts/wuji --device cuda --batch-size 4

python -m wuji_openlam.label_wuji --profile wuji_three \
  --manifest data/wuji/manifest.json --cache artifacts/wuji/manifest.json \
  --weights "$TEACHER" --device cuda --batch-size 4

torchrun --standalone --nproc-per-node=4 -m wuji_openlam.sft \
  --profile wuji_three --foundation "$FOUNDATION" \
  --manifest artifacts/wuji/manifest.json --micro-batch 32 \
  --save-every 5000 --output runs/wuji-p2
```

The video branch samples nine frames at offsets 0, 4, …, 32. Labels use adjacent frames with valid observations at both endpoints. The policy uses 32 × 3 latent positions, a 4,096-wide expert and a velocity loss coefficient of 0.1. The reported run used a global batch of 128, 1,000 warmup updates, a peak learning rate of 1e-4 and a 20,000-update schedule. Inference uses 20 denoising steps.

For the baseline, omit the labeling command and pass `--baseline` to the SFT command with a fresh output directory. The baseline retains native OpenWAM video/action attention. The P2 mask isolates the video prefix and permits action queries to attend to the latent block. The comparison therefore includes changes to both the attention pattern and the latent representation.

### 3.3 Check Wuji weights

The `weight_file` field in `run.json` identifies the weights for that directory. Keep the matching `config.yaml` next to them. The examples below check +LAM policies. Add `--baseline` for a pure OpenWAM policy.

**Local SFT export.** The training command above writes `model.safetensors` in the update directory.

```bash
WUJI=runs/wuji-p2/update_00005000
python -m wuji_openlam.check_weights --profile wuji_three \
  --checkpoint "$WUJI/model.safetensors"
```

**Hugging Face release.** For a downloaded Wuji policy, set `POLICY` to its directory relative to `artifacts/`. The 5,000-step bundles use the original checkpoint filename.

```bash
WUJI="artifacts/$POLICY"
python -m wuji_openlam.check_weights --profile wuji_three \
  --checkpoint "$WUJI/checkpoint_step_5000.safetensors"
```

The checker compares parameter names and shapes using the safetensors header. Verify the downloaded file contents separately with `SHA256SUMS`.

## 4. Checks and scope

Run `python -m vla_openlam.check_shapes` in the π0.5 environment to trace all three policy graphs. These checks do not validate hardware behavior. The host supplies the robot drivers, calibration, demonstrations and device supervisor.
