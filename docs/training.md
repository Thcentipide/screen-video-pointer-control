# Training: the scripts, the stages, and how to run them

The settled v1 pipeline is LeVJEPA ViT-B eye (480×272, 4 frames at 33 ms) → projection → Qwen3-0.6B → goal
head → INTACT-style controller at 30 Hz. It is trained in three stages, smallest model first. Each later
stage keeps the earlier models frozen:

| Stage | Script | Trains | Frozen | Data | Output |
|---|---|---|---|---|---|
| A. Eye | `tools/train_eye.py` | ViT-B student, motion input, predictor, pointer heads | teacher copy of the eye | PSAI clips | `runs/<run>/eye.pt` |
| B1. Controller | `tools/train_controller.py imitate` | controller (13.1M) | eye | PSAI windows + simulator | `runs/<run>/controller.pt` |
| B2. DAgger | `tools/train_controller.py dagger` | controller | eye | simulator rollouts of the controller itself | `runs/<run>/controller.pt` |
| C. Bridge | `tools/train_bridge.py` | LoRA r16 on Qwen, screen MLP, goal queries, goal head (19.2M) | Qwen weights, eye, controller | PSAI commands | `runs/<run>/bridge.pt` |

`tools/cloud/train_all.sh` runs all four on a rented machine, in order.

## Code map

| File | What it holds |
|---|---|
| `vac/trainutil.py` | Shared options, the `Trainer` (multi-GPU setup, bf16 autocast, warm-up + cosine learning rate, skipping non-finite steps on all GPUs together, logging to `log.jsonl`, atomic checkpoints, resume), `mean_dict` (averages a metrics dict over GPUs even when GPUs report different keys) |
| `vac/eye.py` | `Eye` (encoder + optional motion input; `.blob()` loads with `load_encoder`), masked encoding, `make_keep`, `Predictor`, `EyeHeads`, `features()` (whole-clip tokens), `EyeStream` and `stream_features()` (the frozen eye run as the live stream, for stages B and C), `load_frozen()` and `eye_autocast()` (fp16 frozen eye) |
| `vac/sim.py` | The 1280×720 simulator: click, double click, right click, moving target, drag, draw. Scripted expert, DART noise, `run_episode`, `replay`, `SimWindows`, `LiveView` (what the controller sees live) |
| `vac/controller.py` | `Controller` (13 queries → 2 cross-attention blocks → GRU 512 → step + 2 buttons), `LookPool`, `losses` |
| `vac/bridge.py` | `LoRALinear`, prompt layout, `Bridge`, `losses` |
| `vac/psai/dataset.py` | `EyeClips`, `ControlWindows`, `CommandSamples`, with LRU caches for video readers and tracks; `LEAD` and `lead_frames()` (lead-in frames for the eye stream) |

## Stage A: eye fine-tune

- **Teaches**: the pretrained LeVJEPA ViT-B to see screens: pointer position and motion, what changed, and
  sharp detail near the pointer.
- **JEPA loss**: the student sees the clip with patches dropped: 15% in the first three frames and at least
  60% of the last frame, in blocks. A 4-block, 384-wide predictor guesses the teacher's layer-normed
  features at the dropped places. On the overview, patches that changed count 4×. The 160×160 crop at the
  pointer gets the same loss at half weight.
- **Teacher**: a frozen copy of the starting weights (`--teacher frozen`, the default). `--teacher ema`
  makes it a slow average of the student. The teacher's targets are computed under fp16 autocast (see "The
  frozen eye runs in fp16" below); the student trains under bf16 autocast with float32 weights.
- **Heads**: pointer u, v (L1 ×10), velocity (smooth L1, β 0.1 screen/s), moving and fresh-change flags.
- **Motion input**: change and age per overview patch, through a zero-initialised Linear(2→768), so
  training starts exactly at the pretrained model.
- **Counterfactual pairs**: in 1 clip in 6, the reversed clip ending on the same frame is added. The
  heads must tell the two apart (`val_pairs_both_right`).
- **Learning rates**: the encoder trains at `--enc-lr 2e-5` and the new parts at `--lr 3e-4`.
- **Size**: 500,000 clips, batch 32 per GPU (see "Training sizes").

## Stage B: controller

- **Input**: the frozen eye's tokens for each tick (510 overview + 100 crop), streamed as the live loop runs
  the eye (see "The frozen eye in stages B and C"), the goal (type, u, v, drag end,
  scroll, a 16-point path for drawing), the goal's look (pooled eye tokens of the target), pointer state and
  the last 16 pointer events.
- **Output**: one step per tick in units of 10 px on a 1920×1080 screen, plus left and right button logits.
- **Loss**: Huber on the step, BCE on the buttons (positive weight 4). The first 4 ticks of each window are
  burn-in. The goal look is dropped 30% of the time, so the controller also works from coordinates alone.
- **imitate**: half PSAI windows, half simulator windows (`--sim-frac`). 24-tick windows after 15 lead-in
  frames. Size: 12,500 windows (300,000 ticks), batch 16.
- **dagger**: the controller drives simulator worlds. With probability β the expert's action is executed
  instead (β halves each round from 0.5). The expert labels every visited state.
  - Episodes are saved as numbers (seed, kind, actions, labels) in `dagger_buffer_rank<N>.json` and
    re-rendered for training. A resumed run keeps them and skips finished rounds.
  - Size: 3 rounds, 12,500 windows in all, 256 worlds per round (all GPUs together); the mix is 40% DAgger
    episodes. The script's own `--episodes` is per GPU; `train_all.sh` divides.
- **Evaluation**: PSAI validation losses, plus success per task kind on fixed simulator worlds (seeds from
  900,000,000).
- **Simulator expert success** (60 episodes per kind; with noise is the training setting):

  | Kind | Clean | With noise |
  |---|---|---|
  | click | 100% | 93% |
  | double click | 100% | 88% |
  | right click | 100% | 93% |
  | moving target | 95% | 95% |
  | drag | 100% | 100% |
  | draw | 100% | 78% |

  On the laptop, the scripted expert completed 12 of 12 rollout tests. The controller driving
  alone completed 0 of 12 after just 20 DAgger steps (`runs/ctl_dag_test/log.jsonl`).
  Fixed-batch button accuracy measures memorization and cannot predict autonomous success.

## Stage C: bridge

- **Sequence fed to Qwen3-0.6B**:
  1. system text, task goal, and what was done so far;
  2. 162 screen tokens: the eye's overview pooled 2×2 (9×15), its crop pooled 2×2 (5×5) and the two
     [CLS] tokens, through a trainable MLP;
  3. the command;
  4. 8 learned goal queries;
  5. for typing actions, the text to type.
- **Goal head**: reads the queries' hidden states at layers 7, 14, 21 and 28. It outputs action type (9),
  target u, v, drag end, scroll direction, and 4 look vectors.
- **Losses**: cross-entropy on the type; L1 on the target and the drag end; cross-entropy on the scroll
  direction. The look gets a cosine loss against the frozen controller's pooling of the real target crop,
  so the bridge speaks the controller's language. The typed text gets the language-model loss.
- **Production requires language labels.** At least half the eligible actions in each of train, validation
  and new-app must have usable commands. Only those actions enter training and evaluation. The loader
  excludes login tasks, actions marked unhelpful, rule captions and explicit numeric coordinate pairs.
  Previous actions supply labeled command text only. The coverage check does not measure label quality.
- **Diagnostics.** `--overfit N` and `--smoke --steps 30` may use rules. They skip bridge validation,
  write only `diagnostic_bridge.pt` and cannot resume. Production resume requires a checkpoint
  marked as trained with language labels. Use a new run name for older checkpoints.
- **Screen input**: the frame shown when the command would be given, streamed after 15 lead-in frames, as in
  stage B.
- **Size**: 300,000 samples, batch 16 per GPU.

## Training sizes

`tools/cloud/train_all.sh` sizes each stage in samples, whatever the number of GPUs. The batch is per GPU,
so steps = samples ÷ (batch × GPUs). Override with the environment variables below.
`DRY=1 GPUS=8 GPU_MEM_MB=81559 bash tools/cloud/train_all.sh` prints the commands without running anything.

| Stage | Variable | Default size | 8 GPUs | 2 GPUs |
|---|---|---|---|---|
| Eye | `EYE_SAMPLES` | 500,000 clips | 1,954 steps | 7,813 steps |
| Controller | `CTL_WINDOWS` | 12,500 windows | 98 steps | 391 steps |
| DAgger | `DAGGER_WINDOWS`, `DAGGER_ROUNDS`, `DAGGER_EPISODES` | 12,500 windows, 3 rounds, 256 worlds per round | 3 × 33 steps | 3 × 131 steps |
| Bridge | `BRIDGE_SAMPLES` | 300,000 samples | 2,344 steps | 9,375 steps |

8 GPUs finish about 4× sooner than 2 but give each stage a quarter of the optimizer steps. At the default
sizes the controller gets only 98 steps on 8 GPUs, so `train_small` (2 GPUs) suits them better; larger sizes
suit 8 GPUs. The earlier per-GPU step defaults (10,000 eye steps and so on) asked 8 GPUs for 5–100× these
samples; `tests/test_scripts.py` now checks the sizing. Throughput per GPU is in [speed.md](speed.md).

The scripts' own `--steps` defaults are unchanged; `train_all.sh` always passes the sized steps.

## The frozen eye in stages B and C

**It streams, as the live loop will.** `vac.eye.EyeStream` encodes each frame once, as the newest frame of a
4-frame clip, against cached keys and values of the 3 frames before it (`vac.levjepa.Stream` with `past=3`,
`every=1`, batched, with the motion input and a float32 residual). Before, each tick re-encoded a whole
4-frame clip, about 4 frame-encodings per tick.

Measured on the laptop with the real ViT-B on real PSAI windows (2026-12-23):

| Comparison | Mean token cosine | 1st percentile | Worst |
|---|---|---|---|
| Streamed vs whole clip, first tick | 1.0000 | 1.0000 | 1.0000 |
| Streamed vs whole clip, ticks 4 and later | 0.811 | 0.593 | 0.513 |

So features from whole clips are not what the live stream sees. The stream also needs history to settle,
because cached frames carry their own past through the layers. Against a 27-frame stream, read at its last
frame:

| Frames of stream (including the frame read) | Mean cosine | 1st percentile | Worst |
|---|---|---|---|
| 4 | 0.799 | 0.602 | 0.567 |
| 8 | 0.936 | 0.726 | 0.657 |
| 12 | 0.976 | 0.884 | 0.802 |
| 16 | 0.998 | 0.989 | 0.970 |
| 20 | 1.000 | 1.000 | 1.000 |

Each training sample therefore starts with `LEAD = 15` lead-in frames. A controller window is 39 frames
(15 + 24 ticks), about 39 frame-encodings instead of 96. A bridge sample is 16 frames, about 16 instead of 4.
Before the start of a video, frame 1 repeats with no change, as the live stream is primed.

**It runs in fp16.** With the float32 residual kept, against 32-bit on the same windows:

| Precision | Mean cosine | 1st percentile | Worst |
|---|---|---|---|
| fp16 | 1.0000 | 0.9995 | 0.961 |
| bf16 | 0.9987 | 0.981 | 0.739 |

This matches the LeVJEPA benchmark (fp16 0.91 against bf16 0.68, without the float32 residual).
`load_frozen()` loads the eye in fp16 on a GPU (float32 on the CPU) and `eye_autocast()` runs it. The
controller and the bridge still train under bf16 autocast and take the eye's tokens in bf16.

**Open question.** Stage A trains the eye on whole 4-frame clips, and stages B and C read it as a stream.
Training stage A with streamed clips would close that gap; it is not done.

## Options every script shares
`--run NAME` (output folder `runs/NAME`), `--data`, `--steps`, `--batch` (per GPU), `--lr`, `--warmup 500`,
`--workers` (loader processes per GPU), `--seed`, `--log-every`, `--eval-every`, `--save-every`,
`--resume` (continue from `runs/NAME/last.pt`), `--overfit N` (N steps on one fixed batch: the laptop check),
`--ckpt/--no-ckpt` (activation checkpointing; off on 80 GB cards).

## On Modal

[modal.md](modal.md) covers the Modal wrapper (`tools/cloud/modal_app.py`) and its dashboard: preflight
checks, data, labels, the training check and the real run. A stop requested from the dashboard (or a
`runs/<run>/STOP` file) makes every training script save `last.pt` and its weights within 10 steps, then exit
with code 3. Starting the run again resumes it.

## On a rented machine without Modal

1. Run `python -I tools/cloud/pack.py` locally. The private archive `dist/vac_bundle.tar.gz` contains
   code, documentation, task records with applied labels, pointer tracks, split metadata, slim eye
   weights and Qwen digests. Raw events, label caches, screenshots and videos stay out. Task text
   can still contain personal data. Only copy the archive to a trusted machine.
2. **On the machine**: `tar xzf vac_bundle.tar.gz && bash tools/cloud/setup_vm.sh`. This makes the Python
   environment and runs `check_vm.py`, which checks the GPUs, bf16, the x264 encoder, CPU count and disk
   space.
3. `bash tools/cloud/prepare_data.sh`:
   - downloads the PSAI videos (optional `HF_TOKEN`) and Qwen3-0.6B (weights and tokenizer checked against SHA-256);
   - encodes on all CPU cores (H100 and A100 have no video encoder; measured 76 frames/s per core, so about
     1.5 h on 32 cores);
   - runs `verify_encoded.py`.
4. `SMOKE=1 bash tools/cloud/train_all.sh`: 30 steps of every stage. It checks memory and prints
   samples per second, so the long run's length can be worked out before it starts (see "Training sizes").
5. For the eye and controller alone use `STAGES="eye controller dagger" bash tools/cloud/train_all.sh`.
   Runs that include the bridge check label coverage before starting any stage. Follow the
   [labeling workflow](data_pipeline.md) on the encoded dataset, then run
   `python -I tools/train_bridge.py --run preflight --check-labels`. The pilot alone is insufficient.
6. `bash tools/cloud/train_all.sh` runs all stages and resumes production checkpoints.
   `STAGES="bridge" bash tools/cloud/train_all.sh` uses existing eye and controller files.
7. Copy `runs/` back. The production files are `eye.pt`, `controller.pt` and `bridge.pt`.

## Checks done on the laptop (2026-12-21)

| Check | Result |
|---|---|
| Eye overfit, ViT-S (ViT-B does not fit beside the other programs on the 4 GB GPU), batch 2, 120 steps | loss 5.81 → 0.43; pointer error 997 → 12 px; 4.5 clips/s |
| Controller imitate overfit, batch 2, 8 ticks, 150 steps | loss 2.66 → 0.0007; step error 4.3 → 0.2 px; buttons 100% |
| DAgger: 1 round, resume into a 2nd round | buffer saved and reloaded; round 0 skipped on resume |
| Bridge: real Qwen weights (first 4 layers), CPU, 150 steps, batch of 4 incl. one typing action | type 2.17 → 0.01; look cosine −0.02 → 1.00; typed text 17.0 → 0.00; target error 1060 → 75 px |
| Bridge script end to end on GPU (`--qwen-layers 4`), save and reload | runs, saves only the 19.2M trainable weights, reloads all of them |
| Averaging metrics across 2 processes (gloo) with different keys and NaNs | correct |
| Previous bundle | Superseded. It included event records and dry-run screenshots. Rebuild before copying. |
| `verify_encoded.py` on the laptop | 20 encoded tasks pass; the three loaders give finite samples |

## Smoke test on Modal, 2 H100 (2026-12-23)

Every stage ran 30 steps with NCCL across 2 GPUs, and the bridge ran with all 28 Qwen layers. Speeds are the
last training step's, summed over both GPUs:

| Stage | Speed (2 GPUs) | Per GPU | Notes |
|---|---|---|---|
| Eye | 114 clips/s | 57 | loss 6.03 → 2.29, no skipped steps |
| Controller imitate | 24 windows/s | 12 | its end-of-stage check (PSAI validation + simulator worlds) took about 3 min |
| DAgger | 24 windows/s | 12 | one round of 32 rollouts took 17 s |
| Bridge | 140 samples/s | 70 | 27.9M trainable (LoRA on 196 layers); peak GPU memory 15 of 80 GB |

**Superseded projection.** With the per-GPU step defaults of that day (eye 10,000 × 32, controller 10,000 × 16,
DAgger 6 × 2,000 × 16, bridge 6,000 × 16), 8 GPUs would have run about 10.6 h. Those defaults asked for
5–100× the planned samples; "Training sizes" above replaces them.

**Measured (controller only, 100 steps, 2 H100, samples every 5 s):** the GPUs are the limit, not the data.

| Measure | Result |
|---|---|
| GPU use during training | 99–100% on both, about 650 W each (near the H100's 700 W) |
| Time a step waits for data | 0.05% |
| One window, built in a loader process | 320–460 ms (PSAI and simulator alike); 10 loaders per GPU could supply about 25 windows/s, twice what a GPU uses |
| CPU | about 35% busy |
| GPU memory | 11.5 of 80 GB |

The work was the frozen eye: each tick re-encoded a whole 4-frame clip (overview and crop), about 96
frame-encodings per 24-tick window. Stages B and C now stream the eye in fp16 (see "The frozen eye in stages
B and C"), about 39 frame-encodings per window. The new speed is not measured yet; the windows also read 39
frames from video instead of 27, so the loaders may become the limit.

`train_controller.py` now logs `data_wait` (the share of each step spent waiting for data) and
`load_ms_<source>` (milliseconds to build one window). `train_check --steps N` lengthens the smoke test, and
the GPU sampler records whole-machine CPU use.

**Fixed on the way:**
- `train_all.sh` read GPU memory with `nvidia-smi ... | head -1`. With 2 GPUs, `head` cut the pipe and
  `pipefail` ended the script (exit 141). It now uses `-i 0`; `tests/test_scripts.py` rejects cut pipes in
  cloud scripts.
- PSAI windows had bool buttons, simulator windows float32. DataLoader workers stack a batch into a buffer of
  the first sample's type, so mixed batches failed; in-process loading on the laptop had hidden it.
  `ControlWindows` now returns float32; `tests/test_mix.py` checks that every field matches.
- The newest `tokenizers` has no `Tokenizer.encode`. The image now pins 0.23.3, the laptop's version.
- Copying the training data to the GPU machine lists task folders in parallel: 49.5 GB in 24–32 s.

**Laptop checks of the streaming and fp16 changes (2026-12-23):**
- 66 unit tests pass, including `tests/test_eye_stream.py` (stream = whole clip on the first full step,
  = `vac.levjepa.Stream` on every step, [CLS] leaves patches alone), the lead-in padding, PSAI and simulator
  windows of the same shape (39 frames), and the step sizing for 8 and 2 GPUs.
- Controller imitate, real ViT-B in fp16, 8 ticks, 12 steps on one batch: loss 3.37 → 0.019.
- DAgger: a round of rollouts through the fp16 stream and 3 training steps ran; the closing evaluation then
  ran out of laptop RAM (about 4.5 GB free).
- Bridge: the full script could not load Qwen in the free RAM. The changed part (streamed eye with [CLS],
  goal-crop look targets) was run on its own with the real ViT-B and a real sample: 16 frames in, finite
  510 + 100 tokens and both [CLS] tokens out.
- Eye stage: the full ViT-B script ran out of the shared 4 GB GPU. With a small random eye on the GPU, the
  teacher ran under fp16 autocast and the loss was finite.

**Not tested yet:**
- Any of the streaming and fp16 changes on Modal, and their speed. A short `train_check` run measures both.
- 8 GPUs.
- The controller on the laptop's GPU with loader processes: cuDNN refuses the GRU there
  (CUDNN_STATUS_NOT_SUPPORTED). `--overfit` with `--workers 0` runs, and so does the H100.
