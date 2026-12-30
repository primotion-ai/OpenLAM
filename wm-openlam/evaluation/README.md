# World model evaluation

Supply `--target` and `--reference` as separate RGB `.npy` arrays of shape `[17,256,256,3]`. Each clip can use either format in the [published window index](https://huggingface.co/primotion-ai/OpenLAM/tree/main/evaluation/wan/indexes). The two clips can have different dtypes.

| Window source | Stored RGB | Input conversion |
|---|---|---|
| OXE, including Jaco Play and RoboTurk | Little-endian `float32`, finite values in `[0, 1]` | Keep the original values |
| Other sources | `uint8` in `[0, 255]` | Convert to `float32` and divide by 255 |

Use the `rgb_dtype` field in `windows.jsonl` for each window. If you have an NPZ window, save its RGB array as an NPY file with the original dtype. For `--zero`, only the target clip is required. The model sees the first target frame. The remaining 16 frames are held out for scoring. Run the example from the repository root.

## 1. Run RT-1

```bash
python -m wan_openlam.evaluation.rollout \
  --wan weights/Wan2.2-TI2V-5B --weights weights/OpenLAM-Wan-main \
  --target data/target.npy --head rt1 --commands data/controls.npy \
  --out outputs/rt1
```

## 2. Compare conditions

| Condition | Flags | Models |
|---|---|---|
| Native commands | `--head rt1 --commands controls.npy` or `--head nuscenes --commands controls.npy` | Main and ablation A |
| Reference transfer | `--reference reference.npy --teacher weights/OpenLAM-14B-encoder` | Main |
| Zero action | `--zero` | Main and ablation A |

For native commands, use one of the heads recorded in the exported `config.json`. Older exports without this list support RT-1 and nuScenes.

For reference transfer, [verify the teacher](../../docs/WORLD_MODEL.md#11-check-the-teacher) before sampling. Native commands and zero conditioning skip teacher loading. Use a separate output directory per condition and hold the seed, target, steps and guidance fixed. Report PSNR, SSIM and LPIPS-VGG over the 16 future frames.
