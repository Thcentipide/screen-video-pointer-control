# Results so far

Everything measured up to 2026-12-23, in the order it was done. The full training run has **not** happened
yet: the controller and bridge results below come from small diagnostic runs, and nothing here measures how
well the trained agent does on real apps.

Laptop: Intel i5-12450H, RTX 3050 Laptop GPU with 4 GB, 15.6 GB RAM. Cloud: NVIDIA H100 80 GB.

## 1. Controller study in a simple simulator (2026-12-16)

The first question was which training method gives the best fast controller. A small model (8.6M parameters,
10 decisions a second) watched a simulated 640×360 desktop and clicked, dragged, clicked a moving target, or
stopped when the button was covered or disabled. Percent of attempts that succeed: learned models 600
attempts per task, half with icons, words and colours never seen in training; scripts 300 attempts, familiar
looks only.

| Method | Click | Drag | Moving | Stop | Average |
|---|---|---|---|---|---|
| **Imitation + memory** | 94 | 96 | 55 | 96 | **85.2** |
| Imitation | 92 | 93 | 50 | 94 | 82.3 |
| INTACT + SADL | 89 | 90 | 47 | 94 | 79.9 |
| INTACT + SADL + memory | 89 | 89 | 45 | 96 | 79.5 |
| INTACT | 90 | 85 | 43 | 96 | 78.4 |
| Script, target read once | 99 | 100 | 7 | 0 | 51.5 |
| Script, re-read every 250 ms | 100 | 100 | 94 | 100 | 98.5 |
| Expert that knows everything | 100 | 100 | 93 | 100 | 98.2 |

- INTACT (a JEPA-based action method) did not help here: it learned more slowly and finished 2–4 points
  lower. Plain imitation with memory was best.
- The learned models were quicker than the re-reading scripts: 0.6 s per click and 0.9 s per drag, against
  1.0 s and 1.3 s for the 250 ms script.
- Moving targets were the weak spot: the model aimed where the target was, not where it was heading. This
  led to the motion inputs and consecutive-frame history in the current design.
- Caveats: one training run per method; no real apps.

Code: `vac/model.py`, `vac/train.py`, `vac/policy.py`; scores in `results/learned.json` and
`results/scripted.json`; animation in `results/best_model.gif`.

## 2. Choosing the eye (2026-12-18 and 19)

Full notes: [results/levjepa_bench_notes.md](../results/levjepa_bench_notes.md). The eye is a pretrained
LeJEPA-style ViT, re-implemented in `vac/levjepa.py` and checked against its training objective.

**Live speed on the laptop.** Each tick encodes the newest frame against cached keys of the 3 before it, as
a recorded CUDA graph, fp16.

| Eye, overview | Encoder step, overview + 160 crop, mean / p95 |
|---|---|
| ViT-S 480×272 | 10.7 / 11.2 ms |
| ViT-S 640×368 | 19.7 / 20.5 ms |
| **ViT-B 480×272** | **22.9 / 24.8 ms** |

A 10-minute soak of the whole loop (ViT-B 480, screen upload, encoder, action head, a Qwen-shaped language
model in the spare time, and 4 CPU threads standing in for speech-to-text): frame-to-action p50 22.1 ms,
p99 27.7 ms, 2 late frames of 18,000, no drift. Command to goal: p50 269 ms. Peak GPU memory 1.67 GB.

**What the frozen eye can read.** Probes on synthetic 1080p desktops: find a moving target and its direction.
Each test pair ends on an identical final frame with mirrored history, so only history can tell them apart
(chance 25%).

| Eye, 4 consecutive frames (33 ms apart) | Pairs both right | Direction error | Target within 40 px |
|---|---|---|---|
| ViT-S 480×272 | 75% | 31° | 62% |
| ViT-S 640×368 | 71% | 38° | 66% |
| **ViT-B 480×272** | **95%** | **16°** | **76%** |

**History length and spacing** (ViT-B 480, pairs both right):

| Spacing | 2 frames | 4 frames | 8 frames | 16 frames |
|---|---|---|---|---|
| 33 ms | 95% | 95% | 95% | 93% |
| 133 ms | 75% | 77% | 78% | 74% |
| 267 ms | 44% | 58% | 62% | 57% |

The gap to the newest past frame matters most; more frames do not help. Choice: ViT-B 480×272 with a window
of 4 consecutive frames.

**Precision.** fp16 is much closer to 32-bit than bf16 for this encoder (ViT-B, 8 frames: worst token cosine
0.936 against 0.848) at the same speed. Rare non-finite fp16 encodes (3 in about 17,000) never reproduced;
the live loop and training both guard against them.

## 3. Data (2026-12-20 to 23)

Details in [datasets.md](datasets.md).

| Step | Result |
|---|---|
| Download | 3,167 videos, 16.93 GB, 109.5 h, all decoded at start and end |
| Alignment of event and video clocks | 3,085 of 3,162 tasks (97.6%) |
| Actions | 49,932 |
| Encoding (cloud) | 3,083 tasks ready for training, 42.7 GB; the whole data job took 39 min |
| Language labels (cloud) | 40,103 of 40,221 actions (99.71%) in 2,735 tasks, 32 min on one H100 |

## 4. Every training stage, end to end on 2 H100 (2026-12-23)

`preflight_gpu` passed: NCCL all-reduce at 301 GiB/s across 2 GPUs. Then every stage ran 30 steps with both
GPUs, the bridge with all 28 Qwen layers. These are code checks, not trained models.

| Stage | Speed per H100 | What the short run showed |
|---|---|---|
| A. Eye | 57 clips/s | loss 6.03 → 2.29 in 30 steps |
| B1. Controller | 12 windows/s | validation step error about 14 px; button accuracy 70% |
| B2. DAgger | 12 windows/s; 16 rollouts in 17 s | button accuracy 85%; simulator success 0 (expected after 30 steps) |
| C. Bridge | 70 samples/s | 27.9M trainable (LoRA on 196 layers); look cosine to 0.96; peak memory 15 of 80 GB |

A longer controller measurement (100 steps) found the GPUs 99–100% busy and waiting for data 0.05% of the
time: the time went to the frozen eye re-encoding whole 4-frame clips at every tick.

Three bugs were found and fixed on the way (a shell pipe under `pipefail`, mixed bool and float buttons in
one batch, and a `tokenizers` release without `encode`). Each now has a test.

## 5. Streaming eye and fp16 for stages B and C (2026-12-23)

Real ViT-B, real PSAI windows, on the laptop.

| Comparison | Mean token cosine | Worst |
|---|---|---|
| Stream vs whole clip, first tick | 1.000 | 1.000 |
| Stream vs whole clip, later ticks | 0.811 | 0.513 |
| 16-frame stream vs 27-frame stream | 0.998 | 0.970 |
| fp16 stream vs 32-bit | 1.000 | 0.961 |
| bf16 stream vs 32-bit | 0.999 | 0.739 |

Whole-clip features are not what the live stream sees, so stages B and C now stream the eye with 15 lead-in
frames per sample, in fp16. That is also about 2.5× less eye work per controller window (39 frame-encodings
instead of 96). Checked on the laptop; the new speed on H100 is not measured yet.
Details: [training.md](training.md#the-frozen-eye-in-stages-b-and-c).

## 6. Not measured yet

- Any fully trained model: the eye fine-tune, the controller, DAgger and the bridge at their planned sizes.
- Success on real apps, and on the new-app split.
- Command to first correct action with a trained bridge.
- Speech-to-text latency (no model downloaded yet).
- The streamed stages' training speed on H100.
- 8-GPU training.
