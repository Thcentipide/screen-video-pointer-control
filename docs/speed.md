# Expected speed and performance

What the tests so far show about how fast the agent runs and how well its parts work. Measured numbers are
marked *measured*, with their date; anything else is an estimate from them. Full details are in
[results.md](results.md) and [results/levjepa_bench_notes.md](../results/levjepa_bench_notes.md).

Laptop: Intel i5-12450H, RTX 3050 Laptop GPU with 4 GB, 15.6 GB RAM. Cloud: NVIDIA H100 80 GB.

## 1. Running the agent

Target: a laptop with a 4 GB GPU, reacting to every frame at 30 fps, a 33 ms budget per frame.

| Part | Speed | Basis |
|---|---|---|
| Eye step: newest frame against 3 cached frames, ViT-B 480×272 overview + 160×160 pointer crop, fp16, CUDA graph | 22.9 ms mean, 24.8 ms p95 | *measured* 2026-12-19 |
| Whole loop, frame to action on the CPU, 10-minute soak with a speech-to-text load stand-in | p50 22.1 ms, p99 27.7 ms, max 42.4 ms; 2 late frames in 18,000; no drift | *measured* 2026-12-18 with frames 133 ms apart; consecutive frames add about 3 ms per tick (*measured* 2026-12-19) |
| Command to goal, Qwen3-0.6B running in each tick's spare time | p50 269 ms | *measured* in the soak with a random-weight model of the same shape; expected to slow by about a quarter with consecutive frames (estimate) |
| Peak GPU memory | 1.67 GB | *measured* |

**Other eyes, encoder step only** (fp16, *measured* 2026-12-19, mean / p95):

| Eye | 4 consecutive frames | 8 consecutive frames |
|---|---|---|
| ViT-S 480×272 | 10.7 / 11.2 ms | 14.8 / 15.0 ms |
| ViT-S 640×368 | 19.7 / 20.5 ms | 31.1 / 33.2 ms |
| ViT-S 720×400 | 24.1 / 24.4 ms | 38.4 / 40.2 ms |
| **ViT-B 480×272** | **22.9 / 24.8 ms** | 30.8 / 31.3 ms |

The soak's loop included screen upload, the eye, a goal-conditioned head and an action MLP with random
weights. Not measured yet: the 13.1M controller inside the live loop, speech-to-text latency, and the loop
with trained models.

## 2. How well the parts work so far

| Part | Test | Result |
|---|---|---|
| Eye (frozen, not fine-tuned yet) | Synthetic 1080p desktops: tell apart two clips that end on the same frame with mirrored motion (chance 25%) | ViT-B 480×272: **95%** of pairs, direction error 16°, target within 40 px 76%. ViT-S: 69–75% (*measured* 2026-12-19) |
| Eye history | Same test, frame spacing and count | 33 ms spacing: 95% with 2, 4 or 8 frames; 133 ms: 75–78%; 267 ms: 44–62%. More frames do not help |
| Eye precision | Token cosine against 32-bit | fp16 worst 0.961, bf16 worst 0.739 (stream, real screens, 2026-12-23) |
| Controller method | Simple 640×360 simulator, 4 tasks, 600 attempts each | Imitation + memory **85.2%** average success; INTACT variants 78.4–79.9%; scripted expert 98.2% (2026-12-16) |
| Controller speed of action | Same simulator | 0.6 s per click, 0.9 s per drag, against 1.0 s and 1.3 s for a script re-reading the screen every 250 ms |
| Data alignment | Event clock vs video, 3,162 real recordings | 97.6% aligned; 0 ms or one frame off for 3,032 |
| Language labels | Self-hosted vision-language model on real recordings | 40,103 of 40,221 actions labelled (99.71%) |
| Full pipeline | All four stages on 2 H100s with real data and models, 30 steps each | all ran; eye loss 6.03 → 2.29; controller button accuracy 70% → 85% after DAgger; bridge look cosine 0.96. These are code checks, not trained models |

Not measured yet: any fully trained model, success on real apps and on apps never seen in training, and
command to first correct action.

## 3. Training throughput

*Measured* 2026-12-23 in a 2-GPU smoke test, per H100, last training step:

| Stage | Throughput per H100 | Note |
|---|---|---|
| A. Eye fine-tune (ViT-B, batch 32) | 57 clips/s | 1 clip in 6 also played backwards |
| B1. Controller (13.1M, batch 16, 24-tick windows) | 12 windows/s | with whole-clip eye features; the streamed eye does about 2.5× less eye work per window, not measured yet |
| B2. DAgger | 12 windows/s, plus about 1 s per simulator rollout | |
| C. Bridge (Qwen3-0.6B + LoRA r16, batch 16) | 70 samples/s | before streaming; each sample now streams 16 frames instead of encoding 4, not measured yet |

During a 100-step controller run the GPUs were 99–100% busy and waited for data 0.05% of the time.

On the laptop (*measured* 2026-12-19): eye fine-tune about 350 ms per clip at batch 8, frozen-eye features
61 ms per sample, Qwen3-0.6B LoRA 121 ms per sample.

**Data preparation** (*measured* 2026-12-20 to 23): video encoding 76 frames/s per core on the laptop and
about 23 on cloud CPU cores; the whole data job (download, encoding on 40 eight-core containers,
verification) took 39 minutes; labelling all 2,735 tasks took 32 minutes on one H100, up to about 5,400
tasks an hour.
