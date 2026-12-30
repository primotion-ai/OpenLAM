<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/title-en-dark.svg">
    <img alt="OpenLAM: A Latent Action Foundation Model for World Modeling and Robot Control" src="docs/assets/title-en-light.svg" width="100%">
  </picture>
</p>

<h3 align="center">
  <a href="https://primotion-ai.github.io/OpenLAM/OpenLAM.pdf"><img src="docs/assets/arxiv.svg" alt="" width="22" align="absmiddle">&#8239;<strong>Tech&nbsp;Report</strong></a> &nbsp;
  <a href="https://primotion-ai.github.io/OpenLAM/"><img src="docs/assets/website.svg" alt="" width="22" align="absmiddle">&#8239;<strong>Website</strong></a> &nbsp;
  <a href="#4-models"><img src="docs/assets/favicon.svg" alt="" width="22" align="absmiddle">&#8239;<strong>Models</strong></a> &nbsp;
  <a href="https://huggingface.co/primotion-ai"><img src="docs/assets/huggingface.svg" alt="" width="22" align="absmiddle">&#8239;<strong>Hugging&nbsp;Face</strong></a> &nbsp;
  <a href="#6-community"><img src="docs/assets/wechat.svg" alt="" width="22" align="absmiddle">&#8239;<strong>WeChat</strong></a>
</h3>

**OpenLAM** encodes motion between two video frames as seven vectors. We pretrain OpenLAM on 72 million RGB frame pairs sampled from 21,968.19 hours of video without using robot command labels. We use these vectors to transfer motion across scenes and teach robots to insert plugs and fold cartons.

https://github.com/user-attachments/assets/9823b65f-cd0f-4138-9d2f-ec3debbf2cfb

<p align="center">
  <a href="docs/assets/openlam-overview.pdf"><img src="docs/assets/openlam-overview.png" width="100%" alt="Figure 1. OpenLAM pretraining, latent actions and results for world models, simulation and real robots."></a>
</p>

## 1. News

- **[2026/12/28]** 🎬 The project page is live with motion transfer and robot demos.
- **[2026/12/28]** 🤖 We released the OpenWAM, π0.5 and dexterous hand adapters.
- **[2026/12/26]** 🚀 We released OpenLAM pretraining, LARYBench evaluation and Wan2.2 training code. 

## 2. Installation

### 2.1 Python environment

Use Python 3.11 or 3.12 and PyTorch 2.7 or later. The examples below use Linux and Python 3.11.

```bash
git clone https://github.com/primotion-ai/OpenLAM.git
cd OpenLAM
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

For GPU runs, the last command should print `True`. Install the extras for your task.

| Task | Installation |
| --- | --- |
| LARYBench | `python -m pip install -e '.[lary]'` |
| Wan2.2 | `python -m pip install -e '.[world]'` |
| OpenWAM | Use separate [training](wam-openlam/train/README.md) and [evaluation](wam-openlam/eval/README.md) environments. |
| Wuji | Use the OpenWAM revision and tokenizer in the real-robot guide (section 5). |
| DexJoCo-X adapter | Run `python -m pip install -e '.[wam]'` in the [OpenWAM environment](https://github.com/OpenWAM-Official/OpenWAM#installation). |
| π0.5 | Run `python -m pip install -e .` in the [openpi environment](https://github.com/Physical-Intelligence/openpi#installation). |

### 2.2 GPUs

The table gives rough runtimes on B200 GPUs after data preparation. For fine-tuning and evaluation, you can also use other compatible GPUs with enough memory. The pretraining example uses one GPU. Feature extraction and trial scoring can run on a CPU.

| Training & evaluation | B200s | Est. time | Robot policies | B200s | Est. time |
| --- | ---: | ---: | --- | ---: | ---: |
| OpenLAM pretraining (50k steps) | 48 | ~48&nbsp;hours | OpenWAM on LIBERO (10,690 steps) | 16 | 3–4&nbsp;h |
| LARYBench (6 tasks, cached features) | 8 | ~1&nbsp;h | π0.5 on YAM (tube insertion, 3k steps) | 8 | ~45&nbsp;min |
| Wan2.2 fine-tuning (3k steps) | 16 | ~2&nbsp;h | DexJoCo-X (5k steps) | 32 | ~2&nbsp;h&nbsp;40&nbsp;min |

Pretraining time varies by model size (1B–14B). OpenWAM uses 4–32 GPUs depending on the recipe. We estimated LIBERO runtime from the first 1,385 steps. The DexJoCo-X estimate covers the [earlier 5k run](docs/POLICIES.md#5-dexjoco-x) with a global batch of 1,024.

## 3. Data

| Stage | Data | Scale |
| --- | --- | --- |
| OpenLAM pretraining | Human activities, real robot demonstrations and simulation | 11 datasets, 21,968.19 hours of video, [72 million frame pairs over 50k steps](docs/PRETRAIN.md#3-source-proportions) |
| LARYBench | Robot controls and action labels | 4 regression and 2 classification tasks |
| Wan2.2 fine-tuning | Manipulation, driving, navigation, gameplay and open-domain video | 1,536,000 frame pairs from 7 sources |
| Robot policies | LIBERO, RoboTwin, VLABench, DexJoCo-X and physical robots | 7 simulated hand types and 10 tasks reported for YAM, Piper and Wuji |

[Datasets and downloads](docs/DATASETS.md) · [Sample frames](https://primotion-ai.github.io/OpenLAM/#datasets)

## 4. Models

OpenLAM comes in four sizes (1B, 3B, 7B and 14B). For feature extraction, use **OpenLAM-14B-Encoder**.

### 4.1 Quick start

Use [OpenLAM-14B-Encoder](docs/WEIGHTS.md) to extract motion from two frames taken about 0.4 seconds apart by the same camera.

```bash
python -m openlam.inference weights/OpenLAM-14B-encoder \
  before.png after.png outputs/pair --encoder-only --device cpu
```

Use a new output directory. `outputs/pair/actions.npy` contains seven 1,024-dimensional action vectors.

### 4.2 Pretraining

After [preparing the frame pairs and data mix](docs/PRETRAIN.md), run one update from the repository root.

```bash
torchrun --standalone --nproc-per-node=1 -m openlam.pretrain \
  --tier 1B --pool pool.json --mix mix.json --out runs/small \
  --batch 2 --micro 1 --steps 2 --until 1
```

### 4.3 LARYBench evaluation

OpenLAM-14B achieved **66.60%** average Top-1 accuracy on the two classification tasks and **0.32** average MSE on the four control tasks.

| Method | <sub>Human</sub> | <sub>Robot</sub> | Avg.&nbsp;↑ | <sub>CALVIN</sub> | <sub>VLA<br>Bench</sub> | <sub>Robo<br>COIN</sub> | <sub>AgiBot</sub> | Avg.&nbsp;↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MVP‑LAM | 16.78% | 19.89% | 18.34% | 0.85 | 0.77 | 0.98 | 1.00 | 0.90 |
| UniVLA | 19.08% | 18.56% | 18.82% | 0.82 | 0.74 | 0.94 | 0.97 | 0.87 |
| LAPA | 14.61% | 23.64% | 19.13% | 0.96 | 0.95 | 0.96 | 1.00 | 0.97 |
| villa‑X | 17.80% | 29.90% | 23.85% | 0.86 | 0.72 | 0.94 | 0.97 | 0.87 |
| LAPA‑SigLIP2 | 54.74% | 29.44% | 42.09% | 0.57 | 0.30 | 0.86 | 0.88 | 0.65 |
| LAPA‑MAGVIT2 | 59.70% | 29.53% | 44.62% | 0.59 | 0.36 | 0.80 | 0.83 | 0.65 |
| LAPA‑DINOv2 | 55.86% | 34.19% | 45.03% | 0.55 | 0.26 | 0.85 | 0.86 | 0.63 |
| FLUX.2‑dev | 46.12% | 44.36% | 45.24% | 0.25 | **0.04** | 0.47 | 0.62 | 0.35 |
| LAPA‑DINOv3 | 64.19% | 27.04% | 45.62% | 0.50 | 0.25 | 0.82 | 0.84 | 0.60 |
| CLAP | 37.79% | 55.71% | 46.75% | 0.64 | 0.31 | 0.79 | 0.68 | 0.61 |
| DreamDojo | 54.22% | 50.55% | 52.39% | 0.47 | 0.24 | 0.93 | 0.93 | 0.65 |
| DiLA | 65.43% | 62.50% | 63.97% | 0.58 | 0.37 | 0.88 | 0.84 | 0.67 |
| **OpenLAM‑14B&nbsp;&nbsp;(Ours)** | **67.34%** | **65.86%** | **66.60%** | **0.24** | 0.08 | **0.46** | **0.50** | **0.32** |

We used the 50k checkpoint and the seen splits for RoboCOIN and AgiBotWorld-Beta. Classification uses complete batches of 2,048. Top-1 covers 194,560 of 195,690 indexed Composite Human examples and 159,744 of 161,527 indexed Composite Robot examples. See the [full comparison](https://primotion-ai.github.io/OpenLAM/larybench.html) for per-task rankings and evaluation settings.

Follow the [LARYBench guide](openlam/evaluation/larybench/) to prepare the data. Place the checkpoint in `weights/OpenLAM-14B/` and run the six tasks below.

```bash
for task in calvin vlabench robocoin agibotbeta human_1st robot_1st; do
  python -m openlam.evaluation.larybench \
    --weights weights/OpenLAM-14B --dataset "$task" \
    --upstream upstream/LARYBench --metadata upstream/LARYBench/data \
    --media data --out "outputs/14B/$task"
done
```

Each task saves its score to `outputs/14B/<task>/result.json`.

## 5. Model adaptation

| Adaptation | Model | Benchmark |
| --- | --- | --- |
| World model | [OpenLAM-Wan-Main](wm-openlam/) | RT-1, nuScenes, MIND |
| World action (WAM) | [OpenLAM-OpenWAM](wam-openlam/) | LIBERO, LIBERO-Plus,<br>LIBERO-Pro, LIBERO-OOD,<br>RoboTwin 2.0, VLABench |
| Robot policy (VLA) | [OpenLAM-π0.5](vla-openlam/) | YAM and Piper |
| Dexterous hands | [OpenLAM-OpenWAM-DexHand](dexhand-openlam/) | DexJoCo-X and Wuji |

See the [real-robot guide](docs/REAL_ROBOT.md) for YAM, Piper and Wuji setup, policy downloads, training and offline inference.

### 5.1 World model · Wan2.2

OpenLAM-Wan-Main takes a starting image and either a reference video or robot commands. It predicts the next 16 frames.

**Prediction from recorded commands.** Wan + OpenLAM predicts 16 frames on each of 40 clips per dataset. The four baselines from OneLA use a different resolution. PSNR is in dB and LPIPS uses VGG features.

<table>
  <thead>
    <tr><th rowspan="2">Method</th><th colspan="3">RT-1</th><th colspan="3">nuScenes</th></tr>
    <tr><th>PSNR ↑</th><th>SSIM ↑</th><th>LPIPS ↓</th><th>PSNR ↑</th><th>SSIM ↑</th><th>LPIPS ↓</th></tr>
  </thead>
  <tbody>
    <tr><td>OLaF</td><td align="right">18.78</td><td align="right"><strong>0.785</strong></td><td align="right">0.321</td><td align="right">15.92</td><td align="right">0.601</td><td align="right">0.525</td></tr>
    <tr><td>OneLA</td><td align="right">17.78</td><td align="right">0.771</td><td align="right">0.338</td><td align="right">16.13</td><td align="right"><strong>0.625</strong></td><td align="right">0.533</td></tr>
    <tr><td>DiLA</td><td align="right">17.28</td><td align="right">0.734</td><td align="right">0.370</td><td align="right">15.49</td><td align="right">0.604</td><td align="right">0.538</td></tr>
    <tr><td>AdaWorld</td><td align="right">17.16</td><td align="right">0.743</td><td align="right">0.367</td><td align="right">10.08</td><td align="right">0.208</td><td align="right">0.801</td></tr>
    <tr><td><strong>Wan&nbsp;+&nbsp;OpenLAM</strong></td><td align="right"><strong>19.40</strong></td><td align="right">0.737</td><td align="right"><strong>0.232</strong></td><td align="right"><strong>21.00</strong></td><td align="right">0.589</td><td align="right"><strong>0.310</strong></td></tr>
  </tbody>
</table>

**Cross-scene transfer on MIND.** Both methods use the same 48 first-person and 48 third-person pairs. Wan + OpenLAM uses the 500-step checkpoint. Imaging quality is scored out of 100.

<table>
  <thead>
    <tr><th rowspan="2">Method</th><th colspan="3">Imaging quality ↑</th><th colspan="3">Translation NRMSE ↓</th><th colspan="3">Rotation RPE (°) ↓</th></tr>
    <tr><th>1st</th><th>3rd</th><th>Avg.</th><th>1st</th><th>3rd</th><th>Avg.</th><th>1st</th><th>3rd</th><th>Avg.</th></tr>
  </thead>
  <tbody>
    <tr><td>O²LaF</td><td align="right">49.02</td><td align="right">58.62</td><td align="right">53.82</td><td align="right">0.641</td><td align="right">0.402</td><td align="right">0.521</td><td align="right"><strong>2.353</strong></td><td align="right"><strong>0.807</strong></td><td align="right"><strong>1.580</strong></td></tr>
    <tr><td><strong>Wan&nbsp;+&nbsp;OpenLAM</strong></td><td align="right"><strong>61.34</strong></td><td align="right"><strong>61.18</strong></td><td align="right"><strong>61.26</strong></td><td align="right"><strong>0.475</strong></td><td align="right"><strong>0.232</strong></td><td align="right"><strong>0.353</strong></td><td align="right">3.478</td><td align="right">0.932</td><td align="right">2.205</td></tr>
  </tbody>
</table>

**Training** · Prepare the teacher and data catalog, set the distributed training variables and run this command on each host. See the [Wan2.2 guide](docs/WORLD_MODEL.md) for setup and motion transfer.

```bash
torchrun --nnodes=2 --nproc-per-node=8 --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
  -m wan_openlam.train --variant main \
  --wan weights/Wan2.2-TI2V-5B --teacher weights/OpenLAM-14B-encoder \
  --catalog data/train.jsonl --media data --out runs/wan-main
```

**Evaluation** · On RT-1, compare the predicted video with the recording for the same robot commands.

```bash
python -m wan_openlam.evaluation.rollout \
  --wan weights/Wan2.2-TI2V-5B --weights weights/OpenLAM-Wan-main \
  --target data/target.npy --head rt1 --commands data/controls.npy \
  --out outputs/rt1
```

### 5.2 World action model · OpenWAM

**Simulation success (%)** · [Per-task results](docs/RESULTS.md#3-simulation)

| LIBERO | Success ↑ | LIBERO-Plus | Success ↑ |
| --- | ---: | --- | ---: |
| ABot-M0.5 | **99.4** | Qwen-RobotManip | **89.0** |
| OpenWAM-α | 99.3 | ACoT-VLA | 86.6 |
| Being-H0.7 | 99.2 | π0.5 | 84.4 |
| Qwen-RobotManip | 99.1 | ABot-M0.5 | 83.4 |
| π0.5 | 96.9 | OpenWAM-α | 69.2 |
| **OpenWAM&nbsp;+&nbsp;OpenLAM** | **99.4** | **OpenWAM&nbsp;+&nbsp;OpenLAM** | 71.0 |

| LIBERO-Pro | Success ↑ | LIBERO-OOD | Success ↑ |
| --- | ---: | --- | ---: |
| OpenWAM | 22.9 | π0.5 | **26.8** |
| π0.5 | 11.0 | OpenWAM | 15.8 |
| AtomVLA | 6.3 | Cosmos-Policy | 10.5 |
| **OpenWAM&nbsp;+&nbsp;OpenLAM** | **23.6** | **OpenWAM&nbsp;+&nbsp;OpenLAM** | 20.5 |

| RoboTwin 2.0 | Success ↑ | VLABench | Success ↑ |
| --- | ---: | --- | ---: |
| OpenWAM-α | 69.0 | Xiaomi-Robotics-1 | 59.1 |
| Qwen-RobotManip | 67.9 | OpenWAM-α | 58.9 |
| GigaBrain-0.7 | 67.4 | ERVLA | 53.2 |
| π0.5 | 58.4 | π0.5 | 48.1 |
| **OpenWAM&nbsp;+&nbsp;OpenLAM** | **70.1** | **OpenWAM&nbsp;+&nbsp;OpenLAM** | **61.3** |

**Training** · Prepare the foundation model, LIBERO data and [OpenLAM labels](wam-openlam/train/labeling/). Run the command from the repository root on each training host. Add `--dry-run` to preview it.

```bash
bash wam-openlam/train/train.sh libero
```

**Evaluation** · Download the LIBERO checkpoint and set `LIBERO_ROOT` as described in the OpenWAM guide above. To try the first task, run these commands from the repository root in two terminals on the same machine. Both must use the same fresh output directory.

```bash
# Terminal 1 (policy environment)
python wam-openlam/eval/tools/run.py libero serve \
  --ckpt artifacts/OpenLAM-OpenWAM/libero/checkpoint_step_10690.safetensors \
  --out outputs/libero_01 --execute

# Terminal 2 (simulator environment), once the server is ready
python wam-openlam/eval/tools/run.py libero client --job 0 \
  --out outputs/libero_01 --execute
```

Omit `--execute` to preview both commands.

### 5.3 Vision-language-action model · π0.5

**Real-robot success in standard scenes (%).** Each policy ran 20 trials per task. The average covers only the six tasks shown in [Figure 17](docs/site/assets/figures/standard.png) (four on YAM and two on Piper), with equal weight for each task. [Results](docs/RESULTS.md#4-real-robots)

<table>
  <thead>
    <tr><th rowspan="2">Method</th><th colspan="4">YAM</th><th colspan="2">Piper</th><th rowspan="2">Avg. ↑</th></tr>
    <tr><th>Insert tube</th><th>Insert plug</th><th>Fold box</th><th>Cap pen</th><th>Sort ducks</th><th>Stack blocks</th></tr>
  </thead>
  <tbody>
    <tr><td>π0.5</td><td align="right">25</td><td align="right"><strong>85</strong></td><td align="right">80</td><td align="right">20</td><td align="right">60</td><td align="right">55</td><td align="right">54.2</td></tr>
    <tr><td><strong>π0.5&nbsp;+&nbsp;OpenLAM</strong></td><td align="right"><strong>80</strong></td><td align="right"><strong>85</strong></td><td align="right"><strong>100</strong></td><td align="right"><strong>50</strong></td><td align="right"><strong>65</strong></td><td align="right"><strong>90</strong></td><td align="right"><strong>78.3</strong></td></tr>
  </tbody>
</table>

**Training** · In the OpenPI environment, prepare a [three-camera manifest](docs/REAL_ROBOT.md#22-label-data-and-train) for one task. Run both commands from the repository root.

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

**Evaluation** · Use one [JSONL trial log](docs/POLICIES.md#1-trial-format) per platform and checkpoint.

```bash
python -m openlam.evaluation.trials --benchmark YAM --trials yam.jsonl
python -m openlam.evaluation.trials --benchmark Piper --trials piper.jsonl
```

### 5.4 Dexterous hands · Wuji and DexJoCo-X

#### 5.4.1 Wuji hardware

**Wuji success (%).** Across four tasks with 20 trials per policy per task, average success rose from 40% to 60%.

| Method | Return tube | Insert plug | Hang mug | Pack milk tea | Avg. ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| OpenWAM | 15 | 10 | 85 | 50 | 40 |
| **OpenWAM&nbsp;+&nbsp;OpenLAM** | **35** | **45** | **95** | **65** | **60** |

**Training** · After [labeling the synchronized camera views](docs/REAL_ROBOT.md#32-label-data-and-train), fine-tune OpenWAM on four GPUs.

```bash
torchrun --standalone --nproc-per-node=4 -m wuji_openlam.sft \
  --profile wuji_three --foundation models/openwam/model.safetensors \
  --manifest artifacts/wuji/manifest.json --micro-batch 32 \
  --save-every 5000 --output runs/wuji-p2
```

**Evaluation** · Use `wuji_openlam.wuji_offline` for offline inference. To [replay recorded observations](docs/EXECUTION.md#13-wuji), use the station calibration. Score completed trials with the command below.

```bash
python -m openlam.evaluation.trials --benchmark Wuji --trials wuji.jsonl
```

#### 5.4.2 DexJoCo-X simulation

**Success across seven hands (%) ↑**

| Method | Microwave | Photo | Unlock | Hammer | Bucket | Hanoi | Avg. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Being-H0.5 (Native) | 36.00 | 51.43 | 22.57 | 57.14 | 77.43 | 37.14 | 46.95 |
| Being-H0.5 (FAAS) | 33.86 | 56.71 | 32.29 | 52.14 | 80.00 | 31.00 | 47.67 |
| OpenWAM | **75.00** | **75.00** | **55.71** | 61.43 | 87.86 | 70.71 | 70.95 |
| **OpenWAM&nbsp;+&nbsp;OpenLAM** | 67.86 | 69.29 | 54.29 | **65.71** | **96.43** | **76.43** | **71.67** |

**Training** · Set the [data and checkpoint paths](dexhand-openlam/dexjocox/train/README.md#2-official-training-bundle) for all seven hands. Run this command once on each of four hosts with eight GPUs each. Add `--dry-run` to preview the stages.

```bash
bash dexhand-openlam/dexjocox/train/2/launch.sh --all
```

**Evaluation** · Run the [simulator](dexhand-openlam/dexjocox/eval/). For saved JSONL trials, count successes and attempts by hand and task.

```bash
python -m dexhand_openlam.evaluate --trials dexjocox.jsonl
```

## 6. Community

Scan with WeChat to join the OpenLAM discussion group.

<a href="docs/assets/openlam_wechat.jpg"><img src="docs/assets/openlam_wechat.jpg" width="240" alt="OpenLAM WeChat group QR code"></a>

## 7. Citation

```bibtex
@misc{tang2026openlam,
  title        = {{OpenLAM}: A Latent Action Foundation Model for World Modeling and Robot Control},
  author       = {Tang, Zuojin and Peng, Yunchuan and You, Jingzhou and Guo, Zeyu and
               Liu, Yechi and Cui, Renwen and Lang, Siyi and Luo, Feifan and
               He, Haisen and Jiao, Tiancai and Bai, Yifan and Bu, Xizhou and
               Liu, Bin and Ma, De and Lai, Zhengqin and Meng, Xinpan and
               Liu, Haoyun and Liu, Zihao and Dong, Songlin and Cheng, De and
               Kang, Zhijie and Zhang, Hanqi and Huang, Chunsen and Zhang, Gangcheng and
               Chang, Xinyuan and Ma, Zhiheng and Pan, Gang},
  year         = {2026},
  month        = dec,
  howpublished = {Technical report},
  url          = {https://primotion-ai.github.io/OpenLAM/OpenLAM.pdf}
}
```
