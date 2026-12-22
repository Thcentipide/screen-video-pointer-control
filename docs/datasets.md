# Datasets: what was used and what was built

Three sources feed training: one public dataset of real desktop recordings (PSAI), the dataset this project
built from it, and a simulator. Build details are in [data_pipeline.md](data_pipeline.md); the loaders are
in `vac/psai/dataset.py` and `vac/sim.py`.

## 1. Source: PSAI computer-use recordings

| | |
|---|---|
| Name | `anaisleila/computer-use-data-psai` on Hugging Face |
| Licence | MIT. The dataset card warns that some personal data is present |
| Size | 3,167 screen recordings, 109.5 hours, 16.93 GB of video; median 94 s per recording |
| Screens | Windows machines at 1920×1080, recorded with DuckTrack (input events) and OBS (video) |
| Video | H.264, 1280×720, constant 30 fps (3 recordings are other sizes and are excluded). The pointer is drawn into the picture |
| Input events | pointer moves about every 8 ms (median gap 7.1 ms), button down and up, key press and release, scroll, window focus |
| Text | the task goal ("Find a hotel in Sydney rated 8+ …") and a step list written by the worker (5.6 steps on average, with no times) |
| Apps | browser and desktop tasks, about half each in the sample, 85 apps and sites in 408 sampled tasks |

**Why this one.** We checked several public computer-use datasets by reading their real logs, because the
dataset cards are not reliable on this point. PSAI was the only large one with a dense pointer path: moves
logged about every 8 ms in every task sampled. The alternatives:

| Dataset | Finding |
|---|---|
| ServiceNow VideoCUA (MIT, 55 h) | The card says every movement is logged, but 50 sampled logs had about one move per click. The path would have to be tracked from video |
| ShowUI-pi data (20,000 episodes) | Per-frame position and buttons, but 10 fps and no licence stated |
| markov-ai computer-use-large (CC BY 4.0, about 12,300 h) | Video only, no actions |

**What we found in the raw data:**
- 3,267 rows in the files, but 100 exact duplicates and 5 empty logs, leaving 3,162 usable tasks.
- 84 recordings are byte-identical copies filed under two task ids with reworded task text. 14 of those
  pairs had landed in different splits, which would leak test recordings into training. The build keeps
  each pair in one split.
- The event clock and the video clock mostly agree. We measured the offset per video by matching logged
  pointer motion to pixel change at the logged pointer: 0 ms for 2,380 videos, ±33 ms (one frame) for 652,
  and 100–833 ms for about 20. 77 videos could not be aligned and are left out of eye and controller training.
- 70–96% of frames show no change, so samples are drawn mostly around actions.
- At 720p a 160-pixel crop covers 240 screen pixels, so crops are softer than a live 1080p capture.
- The last two clicks of nearly every task operate the recorder. They are marked and never used for training.

## 2. Built: the aligned, labelled PSAI dataset

The build turns each recording into files that training reads directly. Per task:

| File | What it holds |
|---|---|
| `task.json` | task text, steps, split, alignment result, and every action with times on the video clock, position, scrubbed window titles, a rule caption, and the language labels |
| `track.npz` | pointer position and button state at every frame, plus every raw pointer and button event with its time |
| `video.mp4` | the recording re-encoded with a keyframe every second, so a random clip decodes at most 30 frames |
| `change.npy` | for every frame and each of the eye's 16×16 patches at 480×272, the largest brightness change since the previous frame |

**Actions.** 49,932 actions were extracted from the event logs: on average per task, 8.2 clicks, 5.2 scrolls,
0.7 drags (2,264 in all), 0.6 typing bursts, 0.3 shortcuts, 0.3 double clicks and 0.2 right clicks. Each
pointer action records where the final movement toward the target started (its onset), so the controller can
learn the whole approach. In aligned tasks, 48,595 of 48,914 actions fall inside their video.

**Language labels.** Each action got a short command ("click the Search button"), a description of the target,
paraphrases, the step from the worker's list that it carries out, and a flag for actions that do nothing
useful. A vision-language model wrote them from the task text, the action list and screenshots at each action.

| | |
|---|---|
| Labelling model | Qwen4-35B-A3B (FP8, Apache-2.0), served with vLLM on one rented H100 |
| Tasks labelled | 2,735 (all tasks with labelable actions; login tasks are excluded) |
| Actions labelled | 40,103 of 40,221 (99.71%); 49 tasks miss some actions, 4 got none |
| Tokens | 37.1M in, 2.57M out |
| Time | 32 minutes of labelling on one H100 (2026-12-23) |

Training only uses labels that pass checks: login tasks, unhelpful actions, copied rule captions and text
containing coordinate pairs are left out. Label quality has not been reviewed by people beyond spot checks.

**Splits.** By task id, so recordings of the same task stay together. 2,704 train, 141 validation, 149 test,
and 168 in a **new-app** split: about 5% of apps and sites held out entirely, to test software never seen in
training. Apps with more than 2% of all tasks are never held out.

**Size.** 3,159 videos encoded; 3,083 tasks pass every check for training (42.7 GB). The whole cloud data
job took 39 minutes: download 6 min, encoding 21 min on 40 eight-core containers, verification 8 min.

**Privacy.** PSAI contains personal data, so the built dataset is not published, and this repository holds
none of it. The build drops machine names, hardware and process lists; replaces email addresses and long
digit runs in window titles and typed text; and replaces all typed text in login tasks. Raw key events stay
on the machine that built the data.

## 3. Simulator

`vac/sim.py` renders a 1280×720 desktop that looks like a PSAI frame (pointer drawn in) and runs a scripted
expert. Task kinds: click, double click, right click, moving target, drag, and draw (follow a 16-point path).
It supplies what PSAI lacks: freehand drawing, moving targets, sharp crops, and closed-loop practice where the
controller drives and the expert labels every state it reaches (DAgger).

Expert success, 60 episodes per kind:

| Kind | Clean | With the noise used in training |
|---|---|---|
| click | 100% | 93% |
| double click | 100% | 88% |
| right click | 100% | 93% |
| moving target | 95% | 95% |
| drag | 100% | 100% |
| draw | 100% | 78% |

Controller training mixes PSAI windows and simulator windows half and half; DAgger rounds add the
controller's own simulator episodes.

## 4. What each stage reads

| Stage | Sample | Frames |
|---|---|---|
| A. Eye | 4 consecutive frames (overview 480×272 and a 160×160 crop at the pointer) with change and age maps; 1 in 6 also played backwards, ending on the same frame with the opposite motion | 4 |
| B. Controller | a 24-tick window (0.8 s) around a pointer action, after 15 lead-in frames for the eye stream; pointer events, goal, the human's next step and buttons | 39 |
| C. Bridge | one action: a command, the task goal, the two previous commands, the frame shown when the command would be given (after 15 lead-in frames), and the goal to predict | 16 |
