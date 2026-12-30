# LAM pretraining and mixtures

![The encoder maps a frame pair to seven latent actions. The decoder reconstructs the second frame from those actions and the first frame.](assets/OpenLAM-Pretraining-2x.png)

Use Python 3.11 or 3.12 with PyTorch 2.7 or later. Run `python -m pip install -e .` from the repository root. Use a new output directory for each training run.

## 1. Prepare a recording

Start with one recording from one camera. Supply ordered `uint8` RGB frames of shape `[T,H,W,3]` and strictly increasing timestamps in seconds. The adapter pairs each frame with the observation nearest 0.4 seconds later, within the specified tolerance, then resizes both to 224 × 224. It rejects invalid timestamps and empty results.

```bash
python -m openlam.data.prepare rgb.npy seconds.npy pairs.npy --interval 0.4 --tolerance 0.05
```

Describe local shards in `pool.json`. Paths are relative to this file. Assign all cameras of a physical recording the same group and split. Each shard has shape `[N,2,224,224,3]` and dtype `uint8`.

```json
[
  {"source":"example","camera":"front","group":"episode-1","seconds":12.4,"split":"train","path":"pairs.npy"}
]
```

For this single-source example create `mix.json` with `{"example": 1}` and use the following short run on a suitable GPU.

```bash
torchrun --standalone --nproc-per-node=1 -m openlam.pretrain \
  --tier 1B --pool pool.json --mix mix.json --out runs/small \
  --batch 2 --micro 1 --steps 2 --until 1
```

To continue, repeat the command with `--until 2 --resume runs/small/step_00000001`. Checkpoints use a committed directory with a DCP model and optimizer, per-rank RNG states, a training contract and file hashes. Keep media immutable. A new mixture starts a new schedule. The resume contract checks the pool description, draw order, model, schedule and process layout. Use a new output directory for independent runs.

## 2. Scale up

The full recipe uses 48 GPUs with 30 examples each, for a global batch of 1,440. Set the rendezvous variables on each host before launching `torchrun`.

```bash
torchrun --nnodes=6 --nproc-per-node=8 --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
  -m openlam.pretrain --tier 3B --pool pool.json --out runs/3B \
  --steps 50000 --batch 1440 --micro 30 --save-every 1000
```

- Use `1B`, `3B`, `7B` or `14B`. Training samples a diagonal Gaussian action. Evaluation uses its mean. The objective is next-frame RGB MSE plus 0.0002 times KL, summed over the latent width and averaged over slots and examples.
- The optimizer is AdamW with weight decay 0.0001 and gradient norm clipping at 1.0. Warm up for 125 updates to 1e-5, then use 5e-6 from update 2,001. BF16 compute uses FP32 reductions.
- The 1B and 3B runs resumed at 10k. The 7B run started from scratch. The 14B run resumed at 2k, 30k and 35k. During the first 2k steps it accumulated six microbatches of five samples per GPU, then used 30 samples per GPU. The current runner keeps the microbatch size fixed when resuming.

## 3. Source proportions

For pretraining, we sampled 72 million RGB frame pairs from 21,968.19 hours of video across 11 datasets ([Table 1](https://primotion-ai.github.io/OpenLAM/OpenLAM.pdf#page=5)). Each camera view contributes separate frame pairs, but we count the duration of each recording only once. We sum the durations of sampled trajectories before rounding to two decimal places.

The cleaned pool contains 72,731,541 candidate pairs. The last two columns give cumulative counts from replaying the training order. The 50k column matches the sampled pairs in Table 1 (50,000 updates × 1,440 pairs per update).

| Source | Video hours (50k) | Cleaned pool (pairs) | [10k draws](../openlam/data/10k.json) | [50k draws](../openlam/data/50k.json) |
| --- | ---: | ---: | ---: | ---: |
| EgoScale | 6,186.29 | 22,273,562 | 4,410,288 | 22,048,977 |
| EgoStandard | 4,065.91 | 11,427,922 | 2,262,911 | 11,313,447 |
| Human1M | 3,822.13 | 10,548,627 | 2,087,896 | 10,442,930 |
| HOT3D | 1.83 | 5,593 | 1,048 | 5,537 |
| ABC-YAM | 3,587.92 | 12,927,441 | 2,559,078 | 12,797,603 |
| DROID | 626.54 | 2,259,246 | 448,520 | 2,236,531 |
| TREX | 50.49 | 182,207 | 35,986 | 180,335 |
| InternData-A1 | 3,097.03 | 11,198,842 | 2,217,805 | 11,085,948 |
| DexJoCo-X | 12.81 | 46,412 | 9,226 | 45,958 |
| ManiSkill | 0.75 | 2,762 | 559 | 2,729 |
| ABot World Explorer | 516.50 | 1,858,927 | 366,683 | 1,840,005 |
| **Total** | **21,968.19** | **72,731,541** | **14,400,000** | **72,000,000** |

We use ABot World Explorer for pretraining. AgiBot-Beta is a separate dataset used for evaluation in [LARYBench](DATASETS.md#2-larybench) and [RGB-72K](DATASETS.md#5-rgb-72k).

For the [training sources](DATASETS.md#1-pretraining), use the exact JSON keys in `pool.json`. The table combines `A1-clean` and `A1-sim` under InternData-A1, so 11 datasets correspond to 12 training labels. DexJoCo-X uses `DexJoCo` and ABot World Explorer uses `ABot-World-Explorer-500h`.

Full-budget runs without `--mix` preserve both milestones. A custom mixture uses positive integer weights. Counts are apportioned by largest remainder. Camera weights within a source follow available pair counts. Missing sources stop the run.

`--fraction 25`, `50`, `75` and `100` control eligible recording duration within each source. A seeded hash ranks recording groups and at least one group is retained per source and camera. Smaller pools reuse donors within that stratum. The exposure budget remains fixed.

The [original sampler](../openlam/data/qpeak.py) shuffled the 72,731,541 candidates and took the first 72 million. It replaced 7,210 positions with pairs from the unused tail, keeping the draw count fixed. Reproducing the exact samples requires the original row order. The portable adapter preserves source quotas and builds a new order for your media. No sample indices are included.
