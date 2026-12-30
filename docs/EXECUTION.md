# Real-robot inference and execution

Use the [real-robot guide](REAL_ROBOT.md) to download a policy and generate the first action array. You can reuse the loaded policy across observations. Deployment needs no labeling teacher.

| Platform | Decoder output | Reference handed to the controller | Implementation |
| --- | --- | --- | --- |
| YAM | 50 × 14 | 40 bounded joint and gripper targets at 30 Hz | [π0.5 sampler](../vla-openlam/infer.py) · [YAM window](../vla-openlam/execute.py) |
| Piper | 50 × 14 | 40 new targets on a shared joint and aperture clock, with variable ticks per target | [Prefix conditioning](../vla-openlam/piper_prefix.py) · [P2 sampler](../vla-openlam/joint_model.py) · [Timing](../vla-openlam/piper_timing.py) |
| Wuji | 32 × 58 | All 32 absolute palm and finger references before replanning | [OpenWAM sampler](../dexhand-openlam/wuji/wuji_offline.py) · [Calibrated handoff](../dexhand-openlam/wuji/execute.py) |

The [reference builder and handoff loop](../openlam/execution.py) operate on synchronized observations. The CLI writes replay files only. No command here enables motors, resets a robot, opens a network service or contacts a camera. The host controller owns calibration, collision checking, IK, motion limits, braking, hardware watchdogs and operator stop. Never stream a raw policy prediction directly to a motor.

## 1. Replay one decoded chunk

Use the output from `vla_openlam.infer` or `wuji_openlam.wuji_offline`. The more general `wuji_openlam.infer` returns normalized 80-channel actions and needs decoding first. The input and control snapshots must describe one observation from the same station.

```bash
python -m openlam.execution --platform yam --actions artifacts/yam-actions.npy \
  --control snapshots/yam.npz --output artifacts/yam-reference.npz
python -m openlam.execution --platform piper --actions artifacts/piper-actions.npy \
  --control snapshots/piper.npz --output artifacts/piper-reference.npz
python -m openlam.execution --platform wuji --actions artifacts/wuji-actions.npy \
  --control snapshots/wuji.npz --output artifacts/wuji-reference.npz
```

Create the numeric `.npz` with `numpy.savez` and the field names below. Each output path must be new. All step indices are zero-based except for Piper sender ticks, where tick zero is the outgoing hold.

### 1.1 YAM

Supply `nominal_limits` and `driver_limits`, each shaped `[12,2]` with minimum and maximum angles in radians. The joint order is left six then right six. The two allowed ranges must overlap for every joint. The adapter clips the executed prefix to this intersection and clips grippers at indices 6 and 13 to `[0,1]`. The return fields are `targets` and `time_s`.

### 1.2 Piper

Supply `hold` shaped `[2,14]` for the confirmed stationary position and velocity, and `limits` shaped `[4,14]` for lower bound, upper bound, speed and acceleration. Joint positions use radians. Both grippers use metres in `[0,0.1]`. Use the receiver's measured stroke and limits.

The four released Piper policies cover [block stacking and duck sorting](REAL_ROBOT.md), each with a baseline and an OpenLAM checkpoint at 6,000 updates. All four use the same synchronized trajectory path without task-specific grasp overrides.

The planner keeps all 40 bounded target knots, adjusts the time between them and inserts intermediate samples. The `position` and `velocity` arrays include the incoming hold and an eleven-tick stationary tail. `step_ticks` identifies the 40 targets within the arrays. `gripper_apertures` follows the same time grid as the arms. A receiver may use the tail when no new reference is ready.

On a fresh stationary observation, omit `committed`. For an overlapping prediction, use the confirmed send cursor at capture time. Count unsent **model knots**, excluding interpolated ticks. If one to ten remain, the corresponding control prefix is fixed during denoising. All three LA streams remain free. For a prefix of length `k`, the planner consumes rows `k` through `k+39`. It rejects disagreement with the committed prefix. When more than ten steps remain, obtain a later observation. After the final send, take a fresh observation without a prefix.

```python
from vla_openlam.execute import sent_prefix, piper_window

# previous is the Window already accepted by the receiver.
prefix = sent_prefix(previous, sent_cursor=cursor_at_capture,
                     sequence=receipt_sequence, expected_sequence=previous_sequence)
raw = policy.predict(state, images, seed=seed, committed=prefix)
next_window = piper_window(raw, hold=next_hold, limits=limits, committed=prefix)
```

`cursor_at_capture` comes from successful sends on the same monotonic clock as the images. A nominal frame rate cannot establish it. Recheck the sequence, committed targets, observation age and acceptance deadline at the receiver. For offline replay, pass the identical prefix file as `--committed prefix.npy` to `vla_openlam.infer` and include `committed` in the control archive.

### 1.3 Wuji

Both OpenWAM and OpenWAM + OpenLAM use 20 denoising steps to predict 32 actions. On the physical hands, the controller executes all 32 policy steps before the next observation and replan (Table 28). The replay archive stores `model_steps=32` and `palm58` with shape `[32,58]`.

The station's synchronous 2× mode (`sync_2x`) interpolates the references into 64 controller frames in a typical window. The station handles interpolation and motion checks. Pass the 32 references to the controller only once. A stop or rejected window interrupts execution.

Supply `camera`, `mount` and `wrist`, each `[2,4,4]`, and `landmarks` shaped `[2,21,3]`. Use rigid transforms for camera from arm base, flange from wrist and the measured wrist in camera coordinates. All translations in the control archive are metres. The output `palm58` keeps the two sets of 20 finger angles in radians and transforms the predicted flanges into optical palm poses. Each rotation stores column zero followed by column one.

`snapshot` accepts the station kinematics interface, 14 measured arm angles in degrees followed by 40 finger angles in radians, and synchronized optical landmarks. It checks the anchor against forward kinematics. SDK flange translations in millimetres are converted to metres exactly once. Use the camera and mount calibration from the same station as the measured feedback. The receiver handles disabled axes, joint limits and IK feasibility.

## 2. Keep a policy resident

```python
from vla_openlam.infer import Policy

policy = Policy(weights, tokenizer, platform="yam")
actions = policy.predict(state, images, seed=7000)
```

Use `platform="piper"` for Piper. `images` is a dictionary of HWC uint8 RGB arrays named `base_0_rgb`, `right_wrist_0_rgb` and `left_wrist_0_rgb`. `state` contains the two six-joint vectors followed by their respective grippers. Use the exact task prompt and training statistics bundled with the policy.

```python
from wuji_openlam.wuji_offline import Policy
from wuji_openlam.execute import snapshot, wuji_window

policy = Policy(weights, device="cuda")
state, control = snapshot(ik, measured54, landmarks)
actions = policy.predict(state, images, visible, seed=42)
window = wuji_window(actions, **control)
```

Here `images` has shape `[3,H,W,3]` in top, left wrist, right wrist order. `visible` contains three boolean flags. Keep missing views masked. The Wuji sampler caches the task embedding and runs twenty denoising steps per observation.

## 3. Acknowledged control windows

`openlam.execution.run_windows` is a finite synchronous loop for a host that already provides observation, validation, execution, hold and stop callbacks. The loop requests a fresh observation after each acknowledgement. A host using Piper prefetch can call the prefix functions above while the previous window runs.

```python
from openlam.execution import Sample, run_windows

def observe():
    frame = station.synchronized_snapshot()
    return Sample(frame.monotonic_time, frame.policy_inputs, frame.control_inputs)

completed = run_windows(
    policy, observe, station.validate_and_execute_window,
    count=window_budget, seed=initial_seed, max_age_s=station.max_age_s,
    stopped=station.stopped, hold=station.hold,
)
```

The `station` object in this integration example is provided by the host. `policy_inputs` supplies the keyword arguments of `Policy.predict` except `seed`. `control_inputs` supplies the reference builder's calibration and limits. The submit callback takes a `Window` and the capture timestamp. It must return `True` only after the complete window is confirmed. Stop requests and stale observations block further submissions. The loop calls `hold` on every exit after starting. A separate device watchdog is necessary during blocking operations.

## 4. Check without hardware

```bash
python -m pytest -q openlam/checks/check_robot_execution.py
python -m pytest -q openlam/checks/check_robot_pi05_native.py
```

The first command checks the three reference builders, clipping, sender history, retiming and failure handling on synthetic inputs. The second uses the OpenPI environment and small model dimensions to exercise training, restoration and prefix sampling. These checks do not establish performance or safety on a particular robot.

For completed trials, reuse the [shared trial format](POLICIES.md#1-trial-format) and [trial aggregator](../openlam/evaluation/trials.py). Use one file per checkpoint and platform. The values of `benchmark` are `YAM`, `Piper` and `Wuji`.

```bash
python -m openlam.evaluation.trials --benchmark YAM --trials yam.jsonl
python -m openlam.evaluation.trials --benchmark Piper --trials piper.jsonl
python -m openlam.evaluation.trials --benchmark Wuji --trials wuji.jsonl
```
