<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/title-zh-dark.svg">
    <img alt="OpenLAM：面向世界建模与机器人控制的潜在动作基础模型" src="assets/title-zh-light.svg" width="100%">
  </picture>
</p>

<h3 align="center">
  <a href="https://primotion-ai.github.io/OpenLAM/OpenLAM.pdf"><img src="assets/arxiv.svg" alt="" width="22" align="absmiddle">&#8239;<strong>技术报告</strong></a> &nbsp;
  <a href="https://primotion-ai.github.io/OpenLAM/"><img src="assets/website.svg" alt="" width="22" align="absmiddle">&#8239;<strong>网站</strong></a> &nbsp;
  <a href="#4-模型"><img src="assets/favicon.svg" alt="" width="22" align="absmiddle">&#8239;<strong>模型</strong></a> &nbsp;
  <a href="https://huggingface.co/primotion-ai"><img src="assets/huggingface.svg" alt="" width="22" align="absmiddle">&#8239;<strong>Hugging&nbsp;Face</strong></a> &nbsp;
  <a href="#6-交流"><img src="assets/wechat.svg" alt="" width="22" align="absmiddle">&#8239;<strong>微信群</strong></a>
</h3>

**OpenLAM** 用七个向量表示两帧画面之间的动作。我们从 21,968.19 小时的视频中采样 7,200 万对 RGB 帧用于预训练，训练时不使用机器人控制指令标签。世界模型用这些向量将动作迁移到新场景，机器人则从中学习连接电源、折纸盒等任务。

https://github.com/user-attachments/assets/9823b65f-cd0f-4138-9d2f-ec3debbf2cfb

<p align="center">
  <a href="assets/openlam-overview.pdf"><img src="assets/openlam-overview.png" width="100%" alt="图 1　OpenLAM 预训练、潜在动作表示及世界模型、仿真和真机评测结果。"></a>
</p>

## 1. 动态

- **[2026/12/28]** 🎬 项目网站上线，展示了动作迁移和真机实验。
- **[2026/12/28]** 🤖 发布 OpenWAM、π0.5 和灵巧手适配代码。
- **[2026/12/26]** 🚀 发布 OpenLAM 预训练、LARYBench 评测和 Wan2.2 训练代码。

## 2. 环境安装

### 2.1 Python 环境

需要 Python 3.11 或 3.12 和 PyTorch 2.7 及以上版本。以下以 Linux 和 Python 3.11 为例。

```bash
git clone https://github.com/primotion-ai/OpenLAM.git
cd OpenLAM
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

使用 GPU 时，最后一条命令应输出 `True`。按任务选装依赖。

| 任务 | 安装方式 |
| --- | --- |
| LARYBench | `python -m pip install -e '.[lary]'` |
| Wan2.2 | `python -m pip install -e '.[world]'` |
| OpenWAM | 分别配置[训练](../wam-openlam/train/README.md)和[评测](../wam-openlam/eval/README.md)环境。 |
| Wuji 真机 | 按第 5 节真机指南安装指定版本的 OpenWAM 和分词器。 |
| DexJoCo-X 适配器 | 在 [OpenWAM 环境](https://github.com/OpenWAM-Official/OpenWAM#installation)中执行 `python -m pip install -e '.[wam]'` |
| π0.5 | 在 [openpi 环境](https://github.com/Physical-Intelligence/openpi#installation)中执行 `python -m pip install -e .` |

### 2.2 GPU 配置

下表估算了数据准备完成后使用 B200 的耗时。微调和评测也可使用显存足够、软件环境兼容的其他 GPU。预训练示例只需一张 GPU，提取动作和统计试验成功率可以用 CPU。

| 训练与评测 | B200 卡数 | 预计耗时 | 机器人策略 | B200 卡数 | 预计耗时 |
| --- | ---: | ---: | --- | ---: | ---: |
| OpenLAM 预训练（5 万步） | 48 | 约 48 小时 | OpenWAM 适配 LIBERO（10,690 步） | 16 | 3–4 小时 |
| LARYBench（6 项，已缓存特征） | 8 | 约 1 小时 | π0.5 适配 YAM（插试管，3,000 步） | 8 | 约 45 分钟 |
| Wan2.2 微调（3,000 步） | 16 | 约 2 小时 | DexJoCo-X（5,000 步） | 32 | 约 2 小时 40 分钟 |

预训练耗时随模型规模（1B–14B）变化。OpenWAM 按配置使用 4–32 张卡。LIBERO 耗时由前 1,385 步外推。DexJoCo-X 耗时对应[早期 5,000 步配置](POLICIES.md#5-dexjoco-x)，全局批量为 1,024。

## 3. 数据

| 阶段 | 数据组成 | 规模 |
| --- | --- | --- |
| OpenLAM 预训练 | 人类活动、真实机器人示范和仿真视频 | 11 个数据集，21,968.19 小时视频，[5 万步累计采样 7,200 万对帧](PRETRAIN.md#3-source-proportions) |
| LARYBench | 机器人控制量和动作类别标签 | 4 项回归、2 项分类 |
| Wan2.2 微调 | 机器人操作、驾驶、导航、游戏和开放场景 | 7 个来源，153.6 万对视频帧 |
| 机器人策略 | LIBERO、RoboTwin、VLABench、DexJoCo-X 和真机任务 | 7 种仿真手型，论文报告的 10 项真机任务（YAM、Piper 和 Wuji） |

[数据集与下载](DATASETS.md) · [样例帧](https://primotion-ai.github.io/OpenLAM/#datasets)

## 4. 模型

OpenLAM 提供 1B、3B、7B 和 14B 四种规模。只提取动作特征时可用 **OpenLAM-14B-Encoder**。

### 4.1 快速上手

从同一台相机的视频中选取相隔约 0.4 秒的两帧，用 [OpenLAM-14B-Encoder](WEIGHTS.md) 提取动作。

```bash
python -m openlam.inference weights/OpenLAM-14B-encoder \
  before.png after.png outputs/pair --encoder-only --device cpu
```

请使用新的输出目录。`outputs/pair/actions.npy` 包含 7 个 1,024 维的动作向量。

### 4.2 预训练

按[预训练指南](PRETRAIN.md)准备帧对和数据配比，在仓库根目录运行一步训练。

```bash
torchrun --standalone --nproc-per-node=1 -m openlam.pretrain \
  --tier 1B --pool pool.json --mix mix.json --out runs/small \
  --batch 2 --micro 1 --steps 2 --until 1
```

### 4.3 LARYBench 评测

OpenLAM-14B 在两项分类任务上的平均 Top-1 准确率为 **66.60%**，在四项控制任务上的平均 MSE 为 **0.32**。

| 方&#8288;法 | <sub>人&#8288;类</sub> | <sub>机&#8288;器&#8288;人</sub> | 平&#8288;均&nbsp;↑ | <sub>CALVIN</sub> | <sub>VLA<br>Bench</sub> | <sub>Robo<br>COIN</sub> | <sub>AgiBot</sub> | 平&#8288;均&nbsp;↓ |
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

OpenLAM 使用训练 5 万步的权重，在 RoboCOIN 和 AgiBotWorld-Beta 上采用已见域验证集。分类只计入每批 2,048 条的完整批次。Composite Human 的 195,690 条索引中有 194,560 条计分，Composite Robot 的 161,527 条中有 159,744 条计分。单项排名和评测设置见[完整榜单](https://primotion-ai.github.io/OpenLAM/larybench.html)。

按 [LARYBench 指南](../openlam/evaluation/larybench/)准备数据，将权重放入 `weights/OpenLAM-14B/`，再运行以下六项评测。

```bash
for task in calvin vlabench robocoin agibotbeta human_1st robot_1st; do
  python -m openlam.evaluation.larybench \
    --weights weights/OpenLAM-14B --dataset "$task" \
    --upstream upstream/LARYBench --metadata upstream/LARYBench/data \
    --media data --out "outputs/14B/$task"
done
```

各项得分保存在 `outputs/14B/<任务名>/result.json`。

## 5. 模型适配

| 方向 | 模型 | 评测任务 |
| --- | --- | --- |
| 世界模型 | [OpenLAM-Wan-Main](../wm-openlam/) | RT-1, nuScenes, MIND |
| 世界动作模型 | [OpenLAM-OpenWAM](../wam-openlam/) | LIBERO, LIBERO-Plus,<br>LIBERO-Pro, LIBERO-OOD,<br>RoboTwin 2.0, VLABench |
| 视觉语言动作模型 | [OpenLAM-π0.5](../vla-openlam/) | YAM 和 Piper |
| 灵巧手 | [OpenLAM-OpenWAM-DexHand](../dexhand-openlam/) | DexJoCo-X 仿真和 Wuji 真机 |

YAM、Piper 和 Wuji 的环境配置、权重下载、训练与离线推理见[真机指南](REAL_ROBOT.md)。

### 5.1 世界模型 · Wan2.2

给定一张起始图像，OpenLAM-Wan-Main 可以根据参考视频中的动作或机器人的控制指令预测接下来的 16 帧。

**控制指令预测**　Wan + OpenLAM 在 RT-1 和 nuScenes 上各评测了 40 段视频，每段预测 16 帧。四组基线引自 OneLA，评测分辨率不同。PSNR 的单位是 dB，LPIPS 使用 VGG 特征。

<table>
  <thead>
    <tr><th rowspan="2">方法</th><th colspan="3">RT-1</th><th colspan="3">nuScenes</th></tr>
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

**MIND 跨场景动作迁移**　两种方法使用相同的 48 对第一人称和 48 对第三人称样本。Wan + OpenLAM 使用训练 500 步的权重，画质满分为 100 分。

<table>
  <thead>
    <tr><th rowspan="2">方法</th><th colspan="3">画质 ↑</th><th colspan="3">平移 NRMSE ↓</th><th colspan="3">旋转 RPE (°) ↓</th></tr>
    <tr><th>第一<br>人称</th><th>第三<br>人称</th><th>平均</th><th>第一<br>人称</th><th>第三<br>人称</th><th>平均</th><th>第一<br>人称</th><th>第三<br>人称</th><th>平均</th></tr>
  </thead>
  <tbody>
    <tr><td>O²LaF</td><td align="right">49.02</td><td align="right">58.62</td><td align="right">53.82</td><td align="right">0.641</td><td align="right">0.402</td><td align="right">0.521</td><td align="right"><strong>2.353</strong></td><td align="right"><strong>0.807</strong></td><td align="right"><strong>1.580</strong></td></tr>
    <tr><td><strong>Wan&nbsp;+&nbsp;OpenLAM</strong></td><td align="right"><strong>61.34</strong></td><td align="right"><strong>61.18</strong></td><td align="right"><strong>61.26</strong></td><td align="right"><strong>0.475</strong></td><td align="right"><strong>0.232</strong></td><td align="right"><strong>0.353</strong></td><td align="right">3.478</td><td align="right">0.932</td><td align="right">2.205</td></tr>
  </tbody>
</table>

**训练**　准备教师模型和数据索引，设置分布式训练参数后，在每台训练机器上执行以下命令。环境配置与动作迁移示例见 [Wan2.2 指南](WORLD_MODEL.md)。

```bash
torchrun --nnodes=2 --nproc-per-node=8 --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
  -m wan_openlam.train --variant main \
  --wan weights/Wan2.2-TI2V-5B --teacher weights/OpenLAM-14B-encoder \
  --catalog data/train.jsonl --media data --out runs/wan-main
```

**评测**　在 RT-1 上，用记录的控制指令生成视频，与机器人实际拍摄的画面比较。

```bash
python -m wan_openlam.evaluation.rollout \
  --wan weights/Wan2.2-TI2V-5B --weights weights/OpenLAM-Wan-main \
  --target data/target.npy --head rt1 --commands data/controls.npy \
  --out outputs/rt1
```

### 5.2 世界动作模型 · OpenWAM

**仿真成功率（%）**　[分项成绩](RESULTS.md#3-simulation)

| LIBERO | 成功率 ↑ | LIBERO-Plus | 成功率 ↑ |
| --- | ---: | --- | ---: |
| ABot-M0.5 | **99.4** | Qwen-RobotManip | **89.0** |
| OpenWAM-α | 99.3 | ACoT-VLA | 86.6 |
| Being-H0.7 | 99.2 | π0.5 | 84.4 |
| Qwen-RobotManip | 99.1 | ABot-M0.5 | 83.4 |
| π0.5 | 96.9 | OpenWAM-α | 69.2 |
| **OpenWAM&nbsp;+&nbsp;OpenLAM** | **99.4** | **OpenWAM&nbsp;+&nbsp;OpenLAM** | 71.0 |

| LIBERO-Pro | 成功率 ↑ | LIBERO-OOD | 成功率 ↑ |
| --- | ---: | --- | ---: |
| OpenWAM | 22.9 | π0.5 | **26.8** |
| π0.5 | 11.0 | OpenWAM | 15.8 |
| AtomVLA | 6.3 | Cosmos-Policy | 10.5 |
| **OpenWAM&nbsp;+&nbsp;OpenLAM** | **23.6** | **OpenWAM&nbsp;+&nbsp;OpenLAM** | 20.5 |

| RoboTwin 2.0 | 成功率 ↑ | VLABench | 成功率 ↑ |
| --- | ---: | --- | ---: |
| OpenWAM-α | 69.0 | Xiaomi-Robotics-1 | 59.1 |
| Qwen-RobotManip | 67.9 | OpenWAM-α | 58.9 |
| GigaBrain-0.7 | 67.4 | ERVLA | 53.2 |
| π0.5 | 58.4 | π0.5 | 48.1 |
| **OpenWAM&nbsp;+&nbsp;OpenLAM** | **70.1** | **OpenWAM&nbsp;+&nbsp;OpenLAM** | **61.3** |

**训练**　准备基础模型、LIBERO 数据和 [OpenLAM 标签](../wam-openlam/train/labeling/)后，在各台训练机器的仓库根目录执行以下命令。加上 `--dry-run` 可预览配置。

```bash
bash wam-openlam/train/train.sh libero
```

**评测**　按上表中的 OpenWAM 指南下载 LIBERO 权重，设置 `LIBERO_ROOT`。试跑第一个任务时，在同一台机器上打开两个终端，分别从仓库根目录执行以下命令，共用一个新的输出目录。

```bash
# 终端 1（策略环境）
python wam-openlam/eval/tools/run.py libero serve \
  --ckpt artifacts/OpenLAM-OpenWAM/libero/checkpoint_step_10690.safetensors \
  --out outputs/libero_01 --execute

# 终端 2（仿真环境），等待策略服务就绪后运行
python wam-openlam/eval/tools/run.py libero client --job 0 \
  --out outputs/libero_01 --execute
```

去掉 `--execute` 可预览命令。

### 5.3 视觉语言动作模型 · π0.5

**标准场景真机成功率（%）**　每种策略在每项任务上测试 20 次。平均成功率仅按[图 17](site/assets/figures/standard.png) 中的六项任务等权计算，其中 YAM 四项、Piper 两项。[查看结果](RESULTS.md#4-real-robots)

<table>
  <thead>
    <tr><th rowspan="2">方法</th><th colspan="4">YAM</th><th colspan="2">Piper</th><th rowspan="2">平均 ↑</th></tr>
    <tr><th>插试管</th><th>插插头</th><th>折盒子</th><th>盖笔帽</th><th>小鸭分类</th><th>堆积木</th></tr>
  </thead>
  <tbody>
    <tr><td>π0.5</td><td align="right">25</td><td align="right"><strong>85</strong></td><td align="right">80</td><td align="right">20</td><td align="right">60</td><td align="right">55</td><td align="right">54.2</td></tr>
    <tr><td><strong>π0.5&nbsp;+&nbsp;OpenLAM</strong></td><td align="right"><strong>80</strong></td><td align="right"><strong>85</strong></td><td align="right"><strong>100</strong></td><td align="right"><strong>50</strong></td><td align="right"><strong>65</strong></td><td align="right"><strong>90</strong></td><td align="right"><strong>78.3</strong></td></tr>
  </tbody>
</table>

**训练**　在 OpenPI 环境中，为每个任务准备一份[三相机数据清单](REAL_ROBOT.md#22-label-data-and-train)。在仓库根目录执行以下命令。

```bash
# 用 OpenLAM 标注一个 YAM 任务
python -m vla_openlam.prepare --manifest data/yam/manifest.json \
  --weights weights/OpenLAM-14B-encoder --device cuda --batch 8 \
  --output artifacts/yam-prepared

# 微调 π0.5，训练 3,000 步
python -m vla_openlam.sft --platform yam \
  --manifest data/yam/manifest.json --prepared artifacts/yam-prepared \
  --foundation models/pi05_base --tokenizer models/paligemma_tokenizer.model \
  --projection independent --la-weight 0.1 --steps 3000 --save-every 3000 \
  --output runs/yam-p2
```

训练 Piper 时，换用 Piper 数据和新的输出目录，指定 `--platform piper --steps 6000 --save-every 6000`。

**评测**　按平台和权重分别保存 [JSONL 试验记录](POLICIES.md#1-trial-format)，再统计任务成功率。

```bash
python -m openlam.evaluation.trials --benchmark YAM --trials yam.jsonl
python -m openlam.evaluation.trials --benchmark Piper --trials piper.jsonl
```

### 5.4 灵巧手 · Wuji 与 DexJoCo-X

#### 5.4.1 Wuji 真机

**Wuji 成功率（%）**　每项任务各测试 20 次，四项平均成功率从 40% 提升至 60%。

| 方法 | 放回试管 | 插插头 | 挂杯子 | 装奶茶 | 平均 ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| OpenWAM | 15 | 10 | 85 | 50 | 40 |
| **OpenWAM&nbsp;+&nbsp;OpenLAM** | **35** | **45** | **95** | **65** | **60** |

**训练**　先[标注三路相机同步采集的示范](REAL_ROBOT.md#32-label-data-and-train)，再用 4 张 GPU 微调 OpenWAM。

```bash
torchrun --standalone --nproc-per-node=4 -m wuji_openlam.sft \
  --profile wuji_three --foundation models/openwam/model.safetensors \
  --manifest artifacts/wuji/manifest.json --micro-batch 32 \
  --save-every 5000 --output runs/wuji-p2
```

**评测**　用 `wuji_openlam.wuji_offline` 做离线推理。[回放已录制的观测](EXECUTION.md#13-wuji)时使用对应工作站的标定参数。以下命令统计已完成试验的成功率。

```bash
python -m openlam.evaluation.trials --benchmark Wuji --trials wuji.jsonl
```

#### 5.4.2 DexJoCo-X 仿真

**七种手型的平均成功率（%）↑**

| 方法 | 微波炉 | 照片 | 开锁 | 锤击 | 水桶 | 汉诺塔 | 平均 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Being-H0.5 (Native) | 36.00 | 51.43 | 22.57 | 57.14 | 77.43 | 37.14 | 46.95 |
| Being-H0.5 (FAAS) | 33.86 | 56.71 | 32.29 | 52.14 | 80.00 | 31.00 | 47.67 |
| OpenWAM | **75.00** | **75.00** | **55.71** | 61.43 | 87.86 | 70.71 | 70.95 |
| **OpenWAM&nbsp;+&nbsp;OpenLAM** | 67.86 | 69.29 | 54.29 | **65.71** | **96.43** | **76.43** | **71.67** |

**训练**　按照[训练指南](../dexhand-openlam/dexjocox/train/README.md#2-official-training-bundle)配置数据和权重。以下命令在 4 台机器上为七种手型训练同一个策略，每台使用 8 张 GPU。在每台机器上执行一次，加 `--dry-run` 可仅预览。

```bash
bash dexhand-openlam/dexjocox/train/2/launch.sh --all
```

**评测**　按[仿真指南](../dexhand-openlam/dexjocox/eval/)运行任务。已有 JSONL 记录时，可按手型和任务统计成功次数与总尝试次数。

```bash
python -m dexhand_openlam.evaluate --trials dexjocox.jsonl
```

## 6. 交流

欢迎用微信扫码加入 OpenLAM 交流群，一起讨论模型训练、评测和真机部署。

<a href="assets/openlam_wechat.jpg"><img src="assets/openlam_wechat.jpg" width="240" alt="OpenLAM 交流群二维码"></a>

## 7. 引用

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
