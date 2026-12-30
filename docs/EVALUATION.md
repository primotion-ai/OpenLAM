# Evaluation

See [reference scores](RESULTS.md) for LARYBench and the world model.

| Track | Input | Output | Guide |
|---|---|---|---|
| LARYBench | LARYBench splits | Regression MSE and classification Top-1 | [Evaluation protocol](../openlam/evaluation/larybench/) |
| World model | Target anchor and native controls, reference motion or zero condition | 16-frame PSNR, SSIM and LPIPS-VGG | [World model evaluation](../wm-openlam/evaluation/README.md) |
| Robot policies | Episode outcomes | Successes and attempts per task | [Scoring policy trials](POLICIES.md) |

Compare checkpoints on the same recordings. Report results on new recordings separately.
