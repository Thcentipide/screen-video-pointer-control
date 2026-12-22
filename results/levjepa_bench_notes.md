# LeVJEPA eye on the laptop: download, checks, replay timing, frozen probes

Date: 2026-12-18. Laptop: i5-12450H, RTX 3050 Laptop 4 GB. All numbers below were measured here unless marked.

## 1. Download and safe loading

| File | Source | Size | SHA-256 |
|---|---|---|---|
| `downloads/lejepa-scaling/vit-s/cooled-final.pt` | huggingface.co/sous-group/lejepa-scaling, `pretrained/vit-s/` | 271,423,183 B | 42f75746…ca92, matches the published digest |
| `downloads/lejepa-scaling/vit-b/cooled-final.pt` | same, `pretrained/vit-b/` | 1,047,828,239 B | 0057f8b1…7332, matches the published digest |

- Nothing from the download folder was executed. Before loading, `tools/pickle_globals.py` listed every object type the pickle refers to without unpickling it. It found only tensors, an OrderedDict and one numpy uint32 array (random-number state).
- `tools/convert_levjepa.py` loads with `torch.load(weights_only=True)` plus an allow-list of exactly those numpy types. It saves plain tensors to `weights/levjepa_vit-{s,b}.pt`: the EMA encoder, the online encoder, the projector and the config.
- Parameter counts match the config: ViT-S 21,590,016, ViT-B 85,647,360.
- Licence reminder: the lejepa-scaling code is MIT except `model.py` (Meta-derived, CC BY-NC 4.0). The weights carry no stated licence. My encoder (`vac/levjepa.py`) is a fresh implementation, but the weights' status is still unclear for commercial use.

## 2. Our encoder (`vac/levjepa.py`)

- Loads both checkpoints with strict key and shape checking.
- Whole-clip encoding is bit-identical across all refactors (max abs diff 0.0 against the saved reference outputs).
- **Finding: this RoPE is not purely relative.** The V-JEPA 2 layout pairs adjacent channels but repeats the half-size angle table, so the two channels of a pair turn by different angles. Attention therefore depends on absolute (time, row, column) positions. Consequences:
  - Time positions must stay inside the trained range (0..15). A long-running stream cannot simply count frames upward.
  - Cached keys are stored before rotation and rotated afresh whenever the window shifts.
  - Screens larger than the trained 14×14 grid use positions the model never saw. 480×272 is 30×17 patches; 640×368 is 40×23. Squeezing positions into 0..13 ("fit") is the alternative; the probes below compare the two.
- **Streaming design.** Every frame is encoded as the last frame of a 4-frame clip. The other 3 frames come from a ring cache of committed history frames: positions 0, 1, 2, with the current frame at 2 + s/4. Every 4th tick the frame is committed and replaces the oldest, giving history at 7.5 fps, close to training's 8 fps.
  - The first step after priming equals whole-clip encoding exactly: cosine 1.000 in 32-bit, 0.9986 in bfloat16.
  - Later steps differ by design: a cached frame keeps the features it got when it was newest.
- **Speed work.** Each step is recorded once as a CUDA graph and replayed. Fixed buffers replace per-step concatenation, ring keys are re-rotated only on commit ticks, and the [CLS] query runs as a plain matmul.
  - Graph and fast paths equal the eager reference: cosine 1.000 in 32-bit; at least 0.9999 in bfloat16.

### Encoder step time, 3 cached frames, graph replay, bfloat16 (ms)

| | 480×272 overview | 640×368 overview | 160×160 crop |
|---|---|---|---|
| ViT-S | 6.9 | 14.6 | 1.9 |
| ViT-B | 15.3 | 33.4 | 3.9 |

The first eager version took 26–28 ms for every case, crop included, because it was launch-bound. Attention is about 44% of GPU time even after the fixes, using the memory-efficient kernel; flash attention isn't in the Windows build.

### Number precision (whole clip, 8 frames at 480×272, against 32-bit)

| | bfloat16 mean / worst token cosine | float16 mean / worst |
|---|---|---|
| ViT-S | 0.963 / 0.679 | 0.9997 / 0.908 |
| ViT-B | 0.998 / 0.848 | 0.9999 / 0.936 |

float16 is the better choice for this encoder, ViT-S especially, and costs the same time. The replay timings used bfloat16; the probes use float16.

## 3. Do the weights behave as trained? (`tools/check_levjepa.py`, `tools/variants_levjepa.py`)

Training task, run on simulator clips: each crop's projected [CLS] should match its own clip's large view. Lower crop-to-whole distance relative to the spread across clips is better.

| Variant | ViT-S distance/spread | ViT-B |
|---|---|---|
| As implemented | **0.117** | **0.119** |
| RoPE rotating halves instead of pairs | 0.205 | 0.424 |
| Time and row axes swapped | 0.221 | 0.379 |
| No position code | 0.278 | 0.357 |
| Full attention, no causal mask | 0.124 | 0.253 |
| No ImageNet normalisation | 0.459 | 0.315 |

Every deliberate break makes the trained objective worse, which is good evidence the implementation matches training. Caveat: a random-weight encoder scored deceptively well on this test, because near-constant features give tiny distances. This check confirms the implementation; it says nothing about feature quality. The probes below test that.

## 4. Replay benchmark (`bench/replay.py`, `bench/desktop.py`)

**Setup.**
- Six synthetic 1080p clips, 6 s at 30 fps each (`data/replay/`): idle, typing, scrolling, window drag, a 640×360 video region, and moving icons.
- Frames are stored without the pointer, the way Desktop Duplication delivers them. Pointer position and buttons are stored per frame, and so is whether the desktop image itself changed.
- Fresh-image share per clip: idle 1%, typing 27%, scrolling 50%, drag 34%, video 100%, moving 100%.

**Each 33 ms tick.**
1. Copy the newest 1080p frame to pinned memory, upload it, area-resize it to the overview and cut a native 160×160 crop at the pointer.
2. Run the streaming encoder: 3 cached frames, committed every 4th tick.
3. Run the goal-conditioned head plus the 3×1024 action MLP (random weights), then copy the action numbers to the CPU.
4. Frame-to-dispatch is measured from when the frame was due to when the action is on the CPU.

**Load.**
- An SLM with Qwen3-0.6B's shape (random weights, 300 tokens) runs layer by layer in each tick's spare time, with a command every 2 s.
- A 4-thread CPU load stands in for speech-to-text on the efficiency cores (mask 0xF00, below-normal priority). Our process runs on the performance cores (0xFF, high priority).
- Newest frame wins: if a tick overruns, frames in between are skipped.
- 12 s per clip per configuration (2,160 ticks per row). Real LeVJEPA weights, bfloat16.

**Modes.**
- *always*: the overview is re-encoded every tick.
- *fresh*: the overview is re-encoded only when Windows reports a new desktop image, or on a history-commit tick. On other ticks the last overview tokens are reused and only the crop is re-encoded.

| Config | Mode | worst p99 over 6 clips (ms) | worst max | late / ticks | skipped | worst age drift (ms/s) | pointer-only tick p99 | command→goal p50 (ms) | peak GPU GB |
|---|---|---|---|---|---|---|---|---|---|
| ViT-S 480×272 | always | 19.0 | 20.6 | 0 / 2160 | 0 | 0.19 | – | 76–92 | 1.35 |
| ViT-S 480×272 | fresh | 23.3 | 24.3 | 0 / 2160 | 0 | 0.20 | 5.4 | 73–141 | 1.35 |
| ViT-S 640×368 | always | 23.2 | 23.3 | 0 / 2160 | 0 | 0.07 | – | 138–142 | 1.49 |
| ViT-S 640×368 | fresh | 30.0 | 32.2 | 0 / 2160 | 0 | 0.49 | 4.0 | 60–140 | 1.49 |
| ViT-B 480×272 | always | 25.5 | 26.5 | 0 / 2160 | 0 | 0.05 | – | 201–238 | 1.67 |
| ViT-B 480×272 | fresh | 26.3 | 28.6 | 0 / 2160 | 0 | 0.46 | 6.0 | 64–203 | 1.67 |
| ViT-B 640×368 | always | 78.8 | 79.8 | 1718 / 1718 | 444 | 0.42 | – | ~1150 | 1.96 |
| ViT-B 640×368 | fresh | 78.6 | 79.4 | 1179 / 1955 | 205 | 1.43 | 31.1 | 65–1178 | 1.96 |

**Reading it.**
- ViT-S 480, ViT-S 640 and ViT-B 480 all meet the 33 ms bar on every clip with the speech stand-in running: no late frames, no skipped frames, and no frame-age growth over 12 s. ViT-B 640 does not.
- "fresh" mode makes pointer-only ticks cheap (4–6 ms), which frees time for the SLM: command→goal drops to 60–100 ms on quiet screens.
- But fresh mode's worst tick is *worse* (S640: 30–32 ms against 23 ms in always mode). The likely cause: with mostly light ticks the GPU drops its clock, so the occasional full encode runs slower. This is a guess, not checked. If fresh mode is used, keep the GPU clock up or encode every tick at low priority.
- Overview encodes fresh mode actually needed for ViT-S 640, out of 360 ticks: idle 92, typing 162, scrolling 226, drag 184, video 360, moving 360. Commit ticks set the floor at 90.
- The upload path here copies from system memory, which costs more than the GPU-to-GPU path Desktop Duplication allows. Real capture should be no slower.

**Not measured here.**
- Push-to-talk release → final transcript: no speech-to-text model was downloaded.
- Command → first correct action and verb/target preservation: these need a trained bridge and head.
- The 10-minute soak.

## 5. Frozen-eye probes (`bench/probes.py`)

**Task.**
- 1,000 pairs of synthetic 1080p desktops: windows with text, 14 moving icons, and one target, a red star (56 px) moving at 150–360 px/s. Other stars in other colours act as distractors.
- The eye encodes 4 frames 133 ms apart (3 history + current) in float16.
- A small probe on the frozen tokens of the current frame finds the target (softmax over patches) and predicts its motion direction (small MLP on the attended token).
- The two samples of each pair end on an **identical final frame with every object's history mirrored**, so only history can separate them. "Pairs both right" means both directions are within 90° of the truth; chance is 25%.
- 798 training pairs and 200 test pairs on unseen desktops. 3 probe seeds; the seed spread on pairs was 3% unless noted.
- 2 pairs were dropped everywhere after an unexplained all-NaN float16 encode (see section 6).

| Eye | Replay p99 (ms) | Target: median error at 1080p | within 40 px | Motion: median error | Mirrored pairs both right |
|---|---|---|---|---|---|
| ViT-S 480×272 | 19.0 | 25 px | 78% | 49.5° | 48% |
| ViT-S 640×368 | 23.2 | 18 px | 84% | 66.2° | 32% |
| **ViT-B 480×272** | 25.5 | 23 px | **87%** | **29.8°** | **79%** |
| ViT-S 640, grid squeezed to 0..13 | – | 17 px | 86% | 61.7° | 33% (spread 12%) |
| ViT-S 640, current frame only | – | 19 px | 82% | 90.0° | 0% |
| Random-weight ViT-S 480 | – | 460 px | 0% | 90.0° | 0% |

**What this says.**
- **Equal latency (ViT-S 640 vs ViT-B 480, 23 vs 25 ms p99):** ViT-B is far better on motion (79% vs 32% of pairs; 30° vs 66°). On finding the target it is about even: 87% vs 84% within 40 px, though the median is 23 vs 18 px.
- **Equal resolution (ViT-S 480 vs ViT-B 480):** ViT-B again wins on motion (79% vs 48%), with similar localisation.
- The switch rule set earlier was "ViT-B at least 5 points better across 3 seeds and still under 33 ms". It is met by a wide margin on motion: about 30 points or more over both ViT-S settings. **ViT-B 480×272 becomes the default eye for the next step.**
- Higher resolution helps localisation a little (S640 beats S480) but hurts motion for ViT-S. Squeezing the grid into the trained 0..13 range doesn't change that, so unseen grid positions are not the cause. The cause is untested; one guess is that 920 tokens dilute ViT-S's attention more than 510 do.
- With history removed, motion drops to exactly chance and pairs to 0%. The test works, and the motion signal comes from the cached history frames.
- Random weights fail everything, so the pretrained weights carry the signal.

**Caveats.**
- One synthetic task with simple shapes and smooth motion. Real screens (small text, video, real cursors) may rank the eyes differently.
- The probes saw whole 4-frame clips. That equals the stream's first step after priming, not a long-running stream.
- "3 seeds" are probe seeds; the encoders are fixed.

## 6. Problems found

1. **RoPE uses absolute positions** (section 2). Handled by the windowed stream.
2. **bfloat16 is noticeably lossy for ViT-S.** float16 is much closer to 32-bit at the same speed. The replay timings used bfloat16; switching to float16 should not change them, but that is not yet measured.
3. **2 of 12,000 float16 encodes came out entirely NaN** during probe extraction (ViT-S 480, two different samples). Neither reproduced in 300 repeats of the same input. Cause unknown; a driver or memory fault is possible. The live loop must check that encoder outputs are finite and re-encode on failure.
4. **"fresh" mode's worst tick is worse than always-encode,** probably because the GPU drops its clock (section 4). Not yet checked.
5. The first eager streaming version was launch-bound (26–28 ms for any input size). CUDA graphs were needed.

## 7. 10-minute soak and the cost of history length

**Soak.** ViT-B 480×272, always-encode, all six clips cycled, 4 speech threads, Qwen-shaped SLM, 18,000 ticks:
- Frame-to-dispatch: p50 22.1 ms, p99 27.7 ms, max 42.4 ms.
- **2 late frames of 18,000**, 0 skipped.
- Frame-age drift 0.000 ms/s.
- Command→goal: p50 269 ms, max 869 ms. The SLM is sometimes starved for slack.

It passes the "p99 under 33 ms, no growing age over 10 minutes" bar.

**History length** (`bench/history_cost.py`). Encoder step only, overview plus crop, float16, graph replay. Add about 4–6 ms for upload, head and dispatch.

| Cached history frames (window = +1) | 1 | 3 | 7 | 15 (the trained maximum) |
|---|---|---|---|---|
| ViT-S 480×272 | 8.2 ms | 9.2 | 12.1 | 18.2 |
| ViT-S 640×368 | 13.7 | 17.8 | 26.2 | 43.3 |
| ViT-B 480×272 | 17.1 | 20.2 | 25.9 | 38.1 |

Inside 33 ms with some room left for the SLM:
- ViT-S 480 can afford the full 16-frame window.
- ViT-S 640 can afford about 4 frames.
- ViT-B 480 can afford 4, or 8 with almost no SLM time left.

Whether more frames actually help is not measured yet.

## 8. Cost of fine-tuning ViT-B 480 on the laptop (2026-12-19)

`bench/train_cost.py` measured this with the real ViT-B weights, fp32 master weights, bf16 autocast and fused AdamW. Saved in `results/train_cost_20261219_024447.json`.

One sample is an overview clip (4 frames, 480×272) plus a crop clip (4 frames, 160×160). Each sample gets a student forward and backward, plus a no-grad teacher forward for the targets.

| Batch | Checkpointing | Time per sample | Peak GPU |
|---|---|---|---|
| 1 | yes | 389 ms | 1.81 GB |
| 4 | yes | 348 ms | 2.16 GB |
| 8 | yes | 347 ms | 2.63 GB |
| 1 | no | 328 ms | 2.68 GB |
| 2 | no | 1,524 ms | 3.53 GB, spills into shared memory |

- Activation checkpointing is required beyond batch 1. Without it the run spills out of the 4 GB GPU into slow shared memory.
- An AdamW step costs about 33 ms, which is negligible at batch 8.
- My FLOP count puts the laptop at roughly 8 TFLOPS achieved. I estimate a rented RTX 4090 at 7–12× faster; that is not measured.

Estimate with the planned extras included: mirrored (reverse-played) history pairs, multi-view LeJEPA loss to limit forgetting, a small future-frame predictor and per-patch heads. That comes to about 1.05 s per mirrored pair on the laptop.
- 50k pairs: about 15 h.
- 300k pairs: about 3.6 days.
- 1M pairs: about 12 days.

The PSAI card states no duration, frame rate or resolution. Check these on a few tasks before planning around 133 ms history spacing.

## 9. Cost of training the controller and fine-tuning the language model (2026-12-19)

`bench/stack_train_cost.py` measured this on the laptop. Results: `results/stack_train_cost_20261219_025834.json`.

**Controller.** The real ViT-B eye is frozen and encodes the 4-frame overview plus crop. The replay benchmark's head (4.6M parameters) trains on top.
- Eye forward: 61 ms per sample.
- Head training step: 1.6–1.9 ms per sample.
- Peak memory: 2.24 GB at batch 32.

The eye dominates the cost. 300k samples would take about 5–8 h on the laptop, including INTACT extras.

**Language model, LoRA fine-tune.** I used a random-weight stand-in shaped like Qwen3-0.6B: 28 layers, 440M parameters excluding the embeddings. The base stays frozen in bf16; LoRA rank 16 goes on every linear layer, plus a trainable eye-to-model projection and a readout, 13M trainable parameters in all. Each sequence is 256 visual plus 64 text tokens, with per-layer checkpointing.
- 121 ms per sample at batch 16.
- 2,650 tokens/s.
- Peak memory: 1.63 GB.

Adding the frozen eye forward brings it to about 182 ms per sample. 300k samples would take about 15 h on the laptop.

Achieved compute is about 7 TFLOPS, in line with the eye fine-tune.

Qwen3-1.7B in bf16 (3.4 GB) does not fit on 4 GB beside the eye. Larger models need renting, or a 4-bit base.

## 10. Higher overview resolutions, larger crops, and the PSAI sample check (2026-12-19)

**Resolution** (`bench/resolution_cost.py`, `results/resolution_cost_20261219_035301.json`). Graph-replayed streaming step, real weights, float16, overview with [CLS] plus a 160 crop. Values are mean / p95 in ms. Add 4–6 ms for the rest of the loop, plus slack for the SLM.

| Eye, overview | Tokens/frame | 2 frames | 4 frames |
|---|---|---|---|
| B 480×272 | 510 | 17.1 / 20.7 | 19.9 / 22.8 |
| B 512×288 | 576 | 19.6 / 21.3 | 23.4 / 29.3 |
| B 544×304 | 646 | 26.1 / 34.8 | 28.0 / 31.8 |
| B 576×320 | 720 | 24.2 / 26.2 | 29.2 / 33.0 |
| B 608×336 | 798 | 27.0 / 29.1 | 33.2 / 37.6 |
| B 640×368 | 920 | 32.2 / 35.0 | 39.9 / 44.3 |
| S 640×368 | 920 | 13.8 / 15.2 | 17.9 / 20.5 |
| S 720×400 | 1125 | 16.4 / 17.9 | 22.1 / 26.4 |
| S 800×448 | 1400 | 22.0 / 23.8 | 30.6 / 34.4 |
| S 880×496 | 1705 | 26.6 / 28.7 | 38.8 / 43.7 |
| S 960×544 | 2040 | 32.1 / 35.0 | 48.0 / 53.2 |

**Crops** (`bench/crop_cost.py`). ViT-B 480 overview with 4 frames, plus:
- one 160 crop: 19.9 ms
- one 224 crop: 23.1 ms
- one 256 crop: 23.8 ms
- one 320 crop: 30.1 ms
- two 160 crops: 23.9 ms
- two 224 crops: 30.0 ms
- two 256 crops: 31.6 ms

**PSAI sample.** Two small shards: 408 tasks, 207 browser and 201 computer. Twenty videos spread over task lengths (`tools/psai_summary.py`, `tools/psai_video_check.py`, `data/psai_sample/`).
- **Task length:** median 38.6 s, mean 48.2 s. That suggests about 42 h for all 3,167 tasks.
- **Events:** move (median gap 7.1 ms), click, press/release (named keys), scroll, window_focus, app_opened.
- **Recording setup:** Windows machines with 1920×1080 screens, recorded by DuckTrack plus OBS. The OBS start and stop times use the same clock as the events.
- **Video:** every sampled video is H.264, **1280×720, constant 30 fps**. Fewer than 0.6% of frame gaps exceed 50 ms; the worst is 133 ms.
- **Length match:** video length matches the event span within 0.1 s, except two videos that are 0.7–0.8 s short.
- **The pointer is drawn into the video.** Pixel change near the logged pointer is 10–100× that of a far box.
- **Clock offset** found by matching pointer motion:
  - median −33 ms (one frame), and most within ±66 ms;
  - outliers of −396 and −528 ms in 2 of 20 videos;
  - 1 undetermined (a typing task with few moves).

  The pipeline must estimate the offset for each video with this method.
- **Still frames:** 70–96% of frames show no change. Sample training clips mostly from active moments.
- **720p limits the crops.** A 160 screen-pixel crop is only 107 video pixels, so PSAI "native" crops are upscaled 1.5× and softer than live 1080p. Sharp crops for training must come from the simulator or new recordings.
- **Personal data:** the metadata includes machine names, and key presses are logged by name.

## 11. Qwen3-0.6B in plain PyTorch, and a faster whole-clip encoder path (2026-12-19)

**Qwen3 port** (`vac/qwen3.py`, checked by `tools/check_qwen3.py`). The port was checked against Hugging Face transformers 5.27.1 `Qwen3ForCausalLM`, offline, float32 on the CPU, over three prompts.
- Logits and the hidden states of layers 1, 14 and 27 are **bit-identical** (max difference 0.0).
- KV-cache prefill plus extension equals the full pass exactly.
- The embeds path equals the token-id path exactly.
- Greedy continuations match: "The capital of France is Paris. The capital of Italy is Rome. …"
- In the checkpoint, `lm_head.weight` is identical to `embed_tokens.weight`, so the head is tied.

**Block-by-block whole-clip attention** (`Encoder.forward(blockwise=True)`, now the default). Each frame's patches attend to frames 0..t through mask-free SDPA calls, and [CLS] attends to everything. This is mathematically the same as the single masked call.
- fp32 max difference: ≤2e-4. Worst token cosine in fp16: 0.99988. Training gradients: 9e-10.
- ViT-B 480 speed, batch 2, fp16:

| Frames | Masked | Blockwise |
|---|---|---|
| 4 | 110 ms | 94 ms |
| 8 | 310 ms | 221 ms |
| 16 | 1,133 ms | 566 ms |

- It also avoids the boolean-mask SDPA path. That path was the suspect for rare non-finite fp16 outputs (section 12: it is not the cause): 6 of 120 two-frame clips in the first sweep test, against 0 of 600 so far with blockwise plus a finite check. That fault never reproduced in isolation, even with NaN-filled freed GPU memory. Every encode and training step should keep a finite check.

## 12. How many frames, and how far apart? (2026-12-19)

**Setup** (`bench/history_sweep.py`, log in `results/history_sweep_log.txt`, numbers in `results/history_sweep_20261219_061846.json`):
- Frozen ViT-B 480×272 in float16, whole-clip blockwise encoding.
- Mirrored pairs: identical final frame, opposite incoming motion.
- 800 training and 200 test pairs. Targets move at 40–400 px/s and bounce off the screen edges.
- The probe reads only the final frame's tokens, with 3 seeds per configuration and 17 configurations.

**Pairs both right** (chance 25%), with the median motion-direction error in brackets:

| Spacing between frames | 2 frames | 4 frames | 8 frames | 16 frames |
|---|---|---|---|---|
| 33 ms (every frame) | 95% (14°) | 95% (15°) | 95% (15°)* | 93% (16°) |
| 67 ms | 93% (18°) | 93% (19°) | 92% (19°) | 86% (22°) |
| 133 ms (the stream today, `every=4`) | 75% (34°) | 77% (35°) | 78% (34°) | 74% (41°) |
| 267 ms | 44% (54°) | 58% (53°) | 62% (49°) | 57% (54°) |

\* In the sweep this cell read 63%, because one of its three probe seeds ended in NaN. A rerun of all three seeds gave 95%, 95.5% and 95%.

- **Sanity checks:**
  - A single frame scores 0% (90°), as it must.
  - Target location is the same in every configuration: median 23–25 px, 74–81% within 40 px. History changes how the target moves, not where it is.
  - The B480 4-frame, 133 ms cell (77%) matches the section 5 probe (79%).
- **By speed** (33 ms spacing, 2 or 4 frames): slow 95%, mid 92–95%, fast 96–97%. At 267 ms, fast targets fall to 29–53%.

**Findings:**
1. **The gap to the newest past frame matters most.** 33 ms is best and 67 ms is close behind. 133 ms loses about 20 points, and 267 ms loses 35–50.
2. **More frames do not help at short spacing.** At long spacing they help a little (2 → 8 frames at 267 ms: 44% → 62%), but they never catch up with short spacing.
3. **16 frames is slightly worse than 4–8** at every spacing.

A likely reason, not tested: the eye reads motion locally, by comparing a patch with the same place in earlier frames. Once the target moves about a patch or more between frames, that local evidence becomes ambiguous. At 133 ms a fast target moves 53 screen pixels, which is 0.8 of a patch at 480×272.

**Recommendation: `Stream(past=3, every=1)`,** a 4-frame window of consecutive frames covering 100 ms.
- **Cost:** the window size sets the cost, not the spacing, so this stays at 19.9 ms for the overview plus a 160 crop. Committing every tick only writes the cache.
- **2 frames vs 4:** 2 frames scores the same here and saves about 3 ms. 4 frames keeps motion visible when the capture repeats a frame. Windows screen capture only delivers a frame when something changes, and 70–96% of PSAI frames are still.
- **Long memory** (what happened seconds ago) belongs in the SLM's context and the controller's recurrent state, not in the eye's window.
- **Why not 30 frames:**
  - Time positions stop at 16.
  - 16 frames costs 38 ms.
  - More frames measured no better.

**Caveats:**
- This is a frozen eye with a small probe on one synthetic task. Fine-tuning may change how well the eye uses a longer history.
- Speed, disappearance and drag-trend readouts are not measured.
- **ViT-S was not measured at 33 ms.** The section 5 comparison (S480 48%, S640 32%, B480 79%) used 133 ms spacing, so the gap between S and B may be smaller at 33 ms.

**Faults:**
- **Encodes:** 3 non-finite out of about 17,000, each fine on the first retry.
  - All 9 non-finite encodes across both sweep runs were 2-frame clips: 6 on the masked path, 3 on the blockwise path. If faults landed at random across the 16 multi-frame configurations, the chance of that would be about 4 in a million.
  - So **blockwise attention lowered the rate but did not remove it**, and the boolean-mask path is not the cause.
- **Probe training:** 1 of 51 probe runs went NaN, and it did not happen again with the same seed.
- **Two guards are needed:**
  - In the live stream, check outputs are finite **before** a frame is committed to the ring. Otherwise one bad frame poisons the next `past` ticks.
  - In training, skip any step whose loss is not finite.

## 13. ViT-S vs ViT-B again, on consecutive frames (2026-12-19)

**Why rerun:** the section 5 comparison used frames 133 ms apart. Section 12 showed that spacing is the weak one, so the comparison was repeated at 33 ms.

**Setup** (`bench/eye_compare.py`; log `results/eye_compare_log.txt`; numbers in `results/eye_compare_20261219_190156.json`):
- Exactly the section 12 pairs. The labels are identical, and B480 8-frame tokens match the sweep's at cosine 1.00000.
- Each pair is rendered once at 1080p and resized per eye.
- 8 frames (as asked) and 4 frames (the recommended window), all 33 ms apart.
- The same probe, 3 seeds per configuration.

| Eye | Frames | Pairs both right | Seeds | Motion error | Target median | Within 40 px | Slow / mid / fast |
|---|---|---|---|---|---|---|---|
| ViT-S 480×272 | 8 | 75% | 75/70/80 | 35° | 32 px | 59% | 80 / 74 / 72% |
| ViT-S 480×272 | 4 | 75% | 75/76/76 | 31° | 31 px | 62% | 81 / 75 / 72% |
| ViT-S 640×368 | 8 | 68% | 73/65/66 | 43° | 24 px | 63% | 75 / 70 / 61% |
| ViT-S 640×368 | 4 | 71% | 72/71/70 | 38° | 22 px | 66% | 75 / 78 / 62% |
| ViT-S 720×400 | 8 | 71% | 72/68/74 | 38° | 21 px | 66% | 82 / 71 / 63% |
| ViT-S 720×400 | 4 | 69% | 74/68/66 | 37° | 18 px | 69% | 77 / 67 / 65% |
| **ViT-B 480×272** | 8 | **95%** | 95/96/95 | **16°** | 25 px | **75%** | 95 / 92 / 97% |
| **ViT-B 480×272** | 4 | **95%** | 96/95/94 | **16°** | 25 px | **76%** | 95 / 92 / 97% |

**Findings:**
1. **Consecutive frames help every eye**, compared with section 5 at 133 ms:
   - S480: 48% → 75%.
   - S640: 32% → 71%.
   - B480: 79% → 95%.
2. **ViT-B 480 still wins by 20–27 points** on motion, with half the direction error (16° against 31–43°).
3. **ViT-S at higher resolution places the target slightly closer** (median 18–24 px against 25 px) but misses more often (63–69% within 40 px against 75–76%). ViT-B is the more reliable locator.
4. **8 frames is no better than 4 for any eye** (within ±3 points, inside the seed spread).
5. **Decision unchanged:** ViT-B 480×272 with a 4-frame window of consecutive frames.

**Faults:**
- No non-finite encodes in about 8,000.
- No skipped probe steps. `train_eval` now skips any update with a non-finite loss or gradient.
- The 50-pair quick test had one probe run go NaN for 482 steps, which happened before that guard existed. 9 reruns on the same data and seeds were clean.

**GPU repeatability check** (scratchpad, 150 s):
- 4096² matrix multiplies in fp16 and fp32 were bit-identical over 799 repeats each.
- ViT-B forwards differed in 5 of 1,600 repeats, by fp16 rounding amounts: max 0.02–0.09, finite. That fits cuBLAS's documented run-to-run variation, not a hardware fault.
- The rare NaNs remain unexplained, so the guards stay.

**Timing** (`bench/eye_cost.py`, `results/eye_cost_20261219_210504.json`).
- A first run at 19:05 was ruined because Blender held the GPU at 95% load, 70 W, so it was discarded.
- The rerun was made at 21:05 on an idle GPU (1–5% load, 4 W, 39 °C, on mains power).
- Method: encoder stream step only (overview with [CLS] plus a 160 crop), float16, graph replay, 120 timed steps. Add about 4–6 ms for upload, head and dispatch.
- The `every=4` rows match earlier runs to within 1 ms (B480 4-frame: 19.7 against 19.9 ms).

Times are mean / p95 in ms.

| Eye | 4 frames, `every=1` (33 ms) | 4 frames, `every=4` (133 ms) | 8 frames, `every=1` | 8 frames, `every=4` |
|---|---|---|---|---|
| ViT-S 480×272 | 10.7 / 11.2 | 9.2 / 10.7 | 14.8 / 15.0 | 12.1 / 15.5 |
| ViT-S 640×368 | 19.7 / 20.5 | 17.6 / 20.0 | 31.1 / 33.2 | 25.2 / 30.3 |
| ViT-S 720×400 | 24.1 / 24.4 | 21.4 / 24.2 | 38.4 / 40.2 | 33.0 / 40.3 |
| **ViT-B 480×272** | **22.9 / 24.8** | 19.7 / 22.5 | 30.8 / 31.3 | 25.1 / 31.1 |

**What this means:**
- **`every=1` costs +3.2 ms per tick on average for B480 4-frame,** and +2.3 ms at p95.
  - Every tick is now a commit tick, so the mean rises to what `every=4` already paid on one tick in four. My earlier "+1–2 ms" estimate was low.
  - Per frame that is about 27–31 ms at p95 including upload and dispatch: inside 33 ms.
  - The SLM loses about 3 of its roughly 11 spare ms per tick. Command→goal (269 ms p50 in the section 7 soak) should slow by roughly a quarter. That is an estimate, not measured.
- **8 frames of ViT-B at `every=1` (30.8 ms before overheads) does not fit in 33 ms.** Combined with section 13's accuracy result, 4 frames is the choice.
- **Commit can be made much cheaper.**
  - Each head's 64 channels are [time 20 | row 20 | col 20 | identity 4]. On a commit only the time positions shift. Row and column rotations of cached frames never change, and cached values never change at all.
  - Yet `Stream._fast` re-rotates the whole key ring and recopies the whole value ring every commit, for every layer.
  - Re-rotating only the 20 time channels of old slots, and writing only the new slot's keys and values, cuts commit traffic to about a sixth. That should win back most of the 3.2 ms. Not yet built.
