# OpenLAM evaluation results

Results for the [evaluation protocols](EVALUATION.md) in this repository. ↑ indicates higher scores are better and ↓ indicates lower scores are better.

## 1. LARYBench

We evaluated frozen encoders at step 50,000 using posterior means. Human and Robot report Top-1 accuracy. The four control tasks report normalized MSE.

| Checkpoint | <sub>Human</sub> | <sub>Robot</sub> | Avg.&nbsp;↑ | <sub>CALVIN</sub> | <sub>VLABench</sub> | <sub>RoboCOIN</sub> | <sub>AgiBot</sub> | Avg.&nbsp;↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| OpenLAM‑1B | 66.12% | 65.41% | 65.77% | 0.28 | 0.09 | 0.46 | 0.52 | 0.34 |
| OpenLAM‑3B | 66.71% | 66.10% | 66.40% | 0.25 | 0.08 | 0.44 | 0.47 | 0.31 |
| OpenLAM‑7B | 66.98% | 66.34% | 66.66% | 0.25 | 0.08 | 0.46 | 0.49 | 0.32 |
| OpenLAM‑14B | 67.34% | 65.86% | 66.60% | 0.24 | 0.08 | 0.46 | 0.50 | 0.32 |

We use the LARYBench validation splits, including the seen splits for RoboCOIN and AgiBot-Beta. Each task has equal weight within its metric. We compute the means before rounding ([Table 23](https://primotion-ai.github.io/OpenLAM/OpenLAM.pdf#page=51)).

Regression uses the epoch with the lowest validation MSE. Classification uses the final epoch and complete batches of 2,048. Top-1 covers 194,560 of 195,690 indexed Composite Human examples and 159,744 of 161,527 indexed Composite Robot examples. The projected 14B readout follows a [separate protocol](../openlam/evaluation/larybench/#3-probes-and-readouts).

[Classification coverage](../openlam/evaluation/larybench/README.md#classification-coverage) · [Official LARYBench splits](https://github.com/meituan-longcat/LARYBench/tree/e7feaf1b72921ee2c34e489adb0f45faf356ecee/data)

## 2. World model

See the [evaluation guide](../wm-openlam/evaluation/README.md) for the rollout and scoring commands.

### Prediction from recorded commands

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

OpenLAM report, Table 6. We use 40 held-out clips per dataset and predict 16 frames at 256 × 256 from the first image and recorded commands. We use seed 42, 50 denoising steps and guidance 3. PSNR is in dB and LPIPS uses VGG features.

The four baseline rows come from [OneLA](https://arxiv.org/abs/2610.20160), Table 2. Those results use the original video resolution. The clips and prediction horizons may also differ.

### Cross-scene transfer on MIND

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

OpenLAM report, Table 10. Both methods use the same 96 pairs, split evenly between first-person and third-person views. The average gives both views equal weight. Wan + OpenLAM uses the 500-step checkpoint. VBench scores imaging quality out of 100. Translation NRMSE measures camera position error after trajectory alignment. Rotation RPE measures angular error between consecutive frames.

## 3. Simulation

Success rates are percentages. Each table includes the three highest-scoring baselines by overall success in the OpenLAM report (Tables 11–16). We also include OpenWAM-α on LIBERO-Plus for comparison with the base policy. Bold marks the best result shown in each column. A dash means the paper does not report that score.

OpenWAM-α denotes a published result. We evaluated OpenWAM locally on LIBERO-Pro, LIBERO-OOD and DexJoCo-X. Published methods can differ in training data and evaluation settings.

### LIBERO

The four LIBERO evaluations use the same OpenWAM + OpenLAM checkpoint. Long refers to LIBERO-10.

| Method | Spatial | Object | Goal | Long | Avg. ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| ABot-M0.5 | **100.0** | 99.8 | 99.4 | **98.4** | **99.4** |
| OpenWAM-α | 99.6 | 99.6 | **99.8** | 98.2 | 99.3 |
| Being-H0.7 | — | — | — | — | 99.2 |
| **OpenWAM&nbsp;+&nbsp;OpenLAM** | 99.8 | **100.0** | 99.2 | **98.4** | **99.4** |

### LIBERO-Plus

We test the standard LIBERO checkpoint under seven perturbations without further training.

| Method | Camera | Robot | Language | Light | Background | Noise | Layout | Avg. ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen-RobotManip | **87.2** | 75.5 | 85.6 | 96.6 | **97.7** | **97.7** | 87.3 | **89.0** |
| ACoT-VLA | 72.6 | **82.6** | 87.5 | **97.7** | 96.5 | 87.8 | **88.1** | 86.6 |
| π0.5 | 78.4 | 73.6 | 80.8 | 96.2 | 94.1 | 89.0 | 84.5 | 84.4 |
| OpenWAM-α | 33.8 | 76.1 | **88.0** | 97.0 | 87.1 | 39.8 | 77.5 | 69.2 |
| **OpenWAM&nbsp;+&nbsp;OpenLAM** | 37.1 | 82.3 | **88.0** | 97.4 | 90.4 | 39.9 | 76.9 | 71.0 |

### LIBERO-Pro

We test position swaps and task redirection across four suites, with 100 episodes per suite and perturbation.

| Method | Position | Task | Overall ↑ |
| --- | ---: | ---: | ---: |
| OpenWAM | 21.8 | **24.0** | 22.9 |
| π0.5 | 20.8 | 1.3 | 11.0 |
| AtomVLA | 7.3 | 5.3 | 6.3 |
| **OpenWAM&nbsp;+&nbsp;OpenLAM** | **24.8** | 22.5 | **23.6** |

### LIBERO-OOD

We use the modified LIBERO-OOD protocol. Both OpenWAM policies run on the same 4,500 episodes.

| Method | Spatial | Object | Goal | Overall ↑ |
| --- | ---: | ---: | ---: | ---: |
| π0.5 | **36.7** | **2.3** | 41.7 | **26.8** |
| OpenWAM | 12.1 | 0.5 | 34.8 | 15.8 |
| Cosmos-Policy | 30.7 | 0.3 | 0.7 | 10.5 |
| **OpenWAM&nbsp;+&nbsp;OpenLAM** | 8.5 | **2.3** | **50.8** | 20.5 |

### RoboTwin 2.0

Clean2Random uses clean demonstrations for training. Clean and randomized environments contribute equally to the average.

| Method | Clean | Randomized | Avg. ↑ |
| --- | ---: | ---: | ---: |
| OpenWAM-α | **89.4** | 48.7 | 69.0 |
| Qwen-RobotManip | 73.2 | 62.6 | 67.9 |
| GigaBrain-0.7 | 66.8 | **67.9** | 67.4 |
| **OpenWAM&nbsp;+&nbsp;OpenLAM** | 89.1 | 51.0 | **70.1** |

### Interactive VLABench

These scores measure closed-loop task success. The VLABench column in LARYBench measures action regression error on recorded transitions.

| Method | ID | New categories | Common sense | Instructions | New textures | Avg. ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Xiaomi-Robotics-1 | 75.6 | **53.0** | 48.4 | 55.8 | **62.6** | 59.1 |
| OpenWAM-α | 83.4 | 38.1 | **58.0** | 53.8 | 61.4 | 58.9 |
| ERVLA | 69.7 | 47.0 | 44.0 | 58.0 | 47.4 | 53.2 |
| **OpenWAM&nbsp;+&nbsp;OpenLAM** | **85.2** | 42.0 | 55.6 | **65.2** | 58.6 | **61.3** |

### DexJoCo-X

Each task score is the average success rate across seven simulated hands. OpenWAM and OpenWAM + OpenLAM each use 20 trials per hand and task. For both Being-H0.5 variants (Native and FAAS), we use the rounded per-hand scores from [Jiang et al., Table I](https://arxiv.org/html/2610.03278v1), based on 3 × 50 trials per hand and task.

| Method | Microwave | Photo | Unlock | Hammer | Bucket | Hanoi | Avg. ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OpenWAM | **75.00** | **75.00** | **55.71** | 61.43 | 87.86 | 70.71 | 70.95 |
| Being-H0.5<br>(FAAS) | 33.86 | 56.71 | 32.29 | 52.14 | 80.00 | 31.00 | 47.67 |
| Being-H0.5<br>(Native) | 36.00 | 51.43 | 22.57 | 57.14 | 77.43 | 37.14 | 46.95 |
| **OpenWAM&nbsp;+&nbsp;OpenLAM** | 67.86 | 69.29 | 54.29 | **65.71** | **96.43** | **76.43** | **71.67** |

## 4. Real robots

### YAM and Piper

**Real-robot success in standard scenes (%).** Each policy ran 20 trials per task. The average covers only the six tasks shown in [Figure 17](site/assets/figures/standard.png) (four on YAM and two on Piper), with equal weight for each task.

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

### Wuji

We report success rates (%) over 20 trials per policy and task at 5,000 updates (Figure 22). The OpenLAM policy also uses modality-causal attention.

| Method | Return tube | Insert plug | Hang mug | Pack milk tea | Avg. ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| OpenWAM | 15 | 10 | 85 | 50 | 40 |
| **OpenWAM&nbsp;+&nbsp;OpenLAM** | **35** | **45** | **95** | **65** | **60** |
