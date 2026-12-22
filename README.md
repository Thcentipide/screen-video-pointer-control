# screen-video-pointer-control

A small, fast computer-use agent for desktop screens. A video encoder watches the screen at 30 frames a
second, a 0.6B language model turns a command ("click the Search button") into a goal, and a 13M-parameter
controller moves the pointer, clicks and drags at 30 Hz as the screen changes. A bigger model, or a person,
plans the task and sends short commands. The whole agent is meant to run locally on a laptop with a 4 GB GPU.

**Status (2026-12-23): research prototype.** The data is built and labelled, every training stage is
implemented, and every stage has run end to end on cloud H100s. The full training run has not happened yet.
Expected speed and what the tests show so far: [docs/speed.md](docs/speed.md).

## How it works

```
 screen (1920x1080, 30 fps)
   │  480x272 overview + 160x160 crop at the pointer, change and age maps per patch
   ▼
 Eye: ViT-B video encoder (86M), JEPA-pretrained          each frame encoded once against cached keys of the
   │  510 + 100 tokens per frame                          3 frames before it: 23 ms per frame on the laptop GPU
   ├──────────────────────────────┐
   ▼                              ▼
 Bridge: Qwen3-0.6B + LoRA      Controller (13.1M): cross-attention over the eye's tokens, GRU memory,
   + goal head                    pointer events, goal → pointer step + buttons, every 33 ms
   │  command → goal type,        ▲
   │  target, drag end, look      │
   └──────────────────────────────┘
 commands from a planner model or a person (text or speech)
```

Training runs in three stages, smallest model first, each later stage keeping earlier models frozen:

| Stage | Trains | Data |
|---|---|---|
| A. Eye | fine-tunes the pretrained ViT-B on screen video: JEPA loss on masked patches, pointer position and motion heads, a motion input, reverse-played clips | PSAI clips |
| B1. Controller | imitation of human pointer movement | PSAI windows + simulator |
| B2. DAgger | the controller drives the simulator, a scripted expert labels every state it reaches | simulator |
| C. Bridge | LoRA on Qwen3-0.6B, a screen-token MLP and a goal head | PSAI actions with language labels |

## Documents

| Document | Contents |
|---|---|
| [docs/datasets.md](docs/datasets.md) | The public dataset used (PSAI: 3,167 real Windows recordings, 109.5 h), the dataset built from it (aligned, 49,932 actions, 40,103 language-labelled), and the simulator |
| [docs/results.md](docs/results.md) | Every result so far: controller method study, eye selection, data build, cloud smoke tests, streaming and precision checks |
| [docs/speed.md](docs/speed.md) | Expected speed and performance: the live loop on the laptop, how well each part works so far, training throughput per H100 |
| [docs/training.md](docs/training.md) | The training scripts, each stage, training sizes, how to run them |
| [docs/data_pipeline.md](docs/data_pipeline.md) | How the dataset is built, file formats, splits, privacy rules |
| [docs/modal.md](docs/modal.md) | Running data, labels and training on Modal, with a dashboard |
| [results/levjepa_bench_notes.md](results/levjepa_bench_notes.md) | The eye benchmarks in full: latency, probes, history length, precision |

## Main results so far

- **Eye choice.** The frozen ViT-B at 480×272 with 4 consecutive frames tells mirrored motion apart in 95% of
  test pairs (chance 25%), against 69–75% for ViT-S at 480–720 px wide, and fits the 33 ms budget on a laptop
  RTX 3050: 23 ms per frame. A 10-minute soak of the whole loop gave p99 27.7 ms from frame to action (with
  frames 133 ms apart; consecutive frames add about 3 ms).
- **Controller method.** In a simple simulator, plain imitation with memory (85.2% average success) beat the
  JEPA-based INTACT method (78.4–79.9%).
- **Data.** 3,085 of 3,162 PSAI tasks aligned between event log and video; 99.71% of actions labelled by a
  self-hosted vision-language model in 32 minutes.
- **Pipeline.** All four training stages ran on 2 H100s with real data and the real models; throughput per
  H100: eye 57 clips/s, controller 12 windows/s, bridge 70 samples/s.
- **Not measured yet:** trained models, success on real apps, command to first correct action.

## Repository layout

| Path | What it holds |
|---|---|
| `vac/eye.py`, `vac/levjepa.py` | the eye: encoder, streaming, masked training |
| `vac/controller.py`, `vac/bridge.py`, `vac/qwen3.py` | the controller, the bridge, a plain-PyTorch Qwen3 (bit-identical to the reference) |
| `vac/psai/` | dataset build library: alignment, actions, video, labelling, loaders |
| `vac/sim.py` | the 1280×720 simulator and scripted expert |
| `tools/train_eye.py`, `tools/train_controller.py`, `tools/train_bridge.py` | the training stages |
| `tools/psai_*.py` | dataset build and labelling drivers |
| `tools/cloud/` | cloud setup, `train_all.sh`, the Modal app and dashboard |
| `bench/` | latency and probe benchmarks |
| `tests/` | unit tests (`python -I -m unittest discover -s tests -p "test_*.py"`) |
| `vac/model.py`, `vac/train.py`, `vac/policy.py`, `vac/screen.py`, `train.py` | the earlier 640×360 simulator study ([results](docs/results.md#1-controller-study-in-a-simple-simulator-2026-12-16)) |

Not in this repository: the recordings, the built dataset, model weights and run outputs.

## Running

Laptop checks (each training script must fit a tiny batch before any rented time):

    python -I -m unittest discover -s tests -p "test_*.py"
    python -I tools/train_controller.py imitate --run ctl_overfit --overfit 150 --batch 2 --ticks 8 --workers 0

Cloud: `tools/cloud/train_all.sh` runs every stage on one machine's GPUs, and
`DRY=1 GPUS=8 GPU_MEM_MB=81559 bash tools/cloud/train_all.sh` prints the commands and step counts. See
[docs/training.md](docs/training.md) and [docs/modal.md](docs/modal.md).

## Third-party models, data and licences

| Item | Licence | Note |
|---|---|---|
| PSAI recordings | MIT | contain personal data; the built dataset is not published |
| Eye weights (lejepa-scaling ViT-B) | none stated | research use; commercial use needs another eye or the authors' permission. The encoder code here is a fresh implementation |
| Qwen3-0.6B | Apache-2.0 | |
| Qwen4-35B-A3B (labelling only) | Apache-2.0 | |
| SADL / INTACT code (earlier study) | MIT | checked out separately at `third_party/SADL`, not included |

No licence has been chosen for this repository's own code yet.
