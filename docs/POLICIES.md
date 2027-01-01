# Robot policies

For YAM, Piper and Wuji, start with the [real-robot guide](REAL_ROBOT.md) and the [task settings](robot/real_robot.csv). See [execution and replay](EXECUTION.md) for the controller interface.

## 1. Trial format

From the repository root, run `python -m pip install -e .`. Save one JSON object per line in a separate file for each checkpoint and benchmark.

```json
{"benchmark":"LIBERO","task":"pick_up_the_bowl","episode":0,"success":true}
```

Use an integer episode number and a boolean outcome. Keep every attempt, including failures. Number episodes uniquely within a task, including across seeds. Add a `track` for VLABench and a `hand` for DexJoCo-X. For VLABench, average the task success rates within each track, then average the five track rates. The examples below illustrate the log format.

## 2. OpenWAM

The [OpenWAM guide](../wam-openlam/) covers training inputs, simulator jobs and scoring. All four LIBERO suites share one model directory. Use a fresh output directory for each run.

Preview LIBERO from the repository root.

```bash
bash wam-openlam/train/train.sh libero --dry-run
python wam-openlam/eval/tools/run.py libero plan --count
```

## 3. YAM

Install OpenLAM with `python -m pip install -e .` in an [openpi](https://github.com/Physical-Intelligence/openpi) environment with JAX, Flax NNX and Optax. Use `recipe("independent", 0.1)` and a batch of 128. Order the views as overhead, right wrist, left wrist. Supply each view’s teacher features in `targets[camera]["physical_latent_action"]`. See the [π0.5 training example](../vla-openlam/README.md#1-training).

Train one policy per task with a separate projection for each view and a latent action loss weight of 0.1. Use the same demonstrations for the baseline. For `pen`, each demonstration must include capping the pen and placing it in the holder. The [main comparison](robot/yam_scaling.csv) uses SC17 (π0.5 + OpenLAM) and SC18 (π0.5).

| YAM task | Training demonstrations | Validation demonstrations |
| --- | ---: | ---: |
| Test tube insertion (`tube`) | 90 | 10 |
| Plug insertion (`socket`) | 128 | 14 |
| Carton folding (`paperbox`) | 64 | 7 |
| Pen capping and placement (`pen`) | 89 | 10 |

For all four YAM tasks, use the checkpoint saved after 3,000 fine-tuning updates. Run 20 trials per policy per task. Record one binary outcome per trial using the success criteria in [Appendix B.3](https://arxiv.org/abs/2612.49308). Count timeouts as failures and log equipment faults separately.

The scorer groups older YAM logs using `plug_insertion` under `socket`. Episode IDs must be unique across both names.

```json
{"benchmark":"YAM","task":"socket","episode":0,"success":true}
```

## 4. Piper and Wuji

| Platform | Tasks | Update | Policy |
| --- | --- | ---: | --- |
| Piper | Stack blocks and sort ducks | 6,000 | π0.5 |
| Wuji | Hang a cup, bag a milk tea cup, insert a plug, insert a tube | 5,000 | [OpenWAM](../dexhand-openlam/wuji/) |

Use the platform name exactly as shown in the `benchmark` field. The scorer reads completed episodes from the [trial logs](#1-trial-format).

```bash
python -m openlam.evaluation.trials --benchmark Piper --trials piper.jsonl
python -m openlam.evaluation.trials --benchmark Wuji --trials wuji.jsonl
```

## 5. DexJoCo-X

The [DexJoCo-X guide](../dexhand-openlam/dexjocox/) covers all six experiments and simulator evaluation.

For the standalone hand adapter, run `python -m pip install -e '.[wam]'` from the repository root in the [OpenWAM environment](https://github.com/OpenWAM-Official/OpenWAM#installation). Use `FAAS82WithLA` for training and `LAInferencePolicy` for sampling. Order the views as front, left wrist and right wrist. Pass `targets` of shape `[B, 32, 21504]` and `valid` of shape `[B, 32, 3, 2]`. The two flags record whether the view is present and whether its target contributes to the loss.

We train on 2,100 demonstrations across seven hand types. OpenLAM-14B-Encoder labels adjacent frames at 20 Hz from three cameras. The policy represents each hand in a shared 82-dimensional action space and masks unused joints.

The [default preset A2](../dexhand-openlam/dexjocox/train/2/config.yaml) uses 32 GPUs × 16 windows per GPU for 10,000 updates. The earlier run used 1,024 windows for 5,000 updates. Both schedules process 5,120,000 windows, with 33 frames and 32 transitions per window. Use the update number from the matching recipe when selecting a checkpoint.

```json
{"benchmark":"DexJoCo-X","hand":"hand_1","task":"grasp","episode":0,"success":true}
```
