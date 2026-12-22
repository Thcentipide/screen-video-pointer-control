# PSAI data pipeline: what the data looks like and how it is built

Written 2026-12-20. Code: `vac/psai/` (library) and `tools/psai_build.py` (driver).
First built and tested on the downloaded sample: 408 tasks with event logs, 20 of them with video.
Numbers marked *measured* come from that run (section 10); everything else is a plan or an estimate.

## 1. What goes in

**PSAI** (`anaisleila/computer-use-data-psai`, MIT licence) contains 3,167 recordings totaling 109.5 hours.
Each task has:

| Field | What it is |
|---|---|
| `task_name` | The goal, e.g. "Find a hotel in Sydney rated 8+ with free Wi-Fi…" |
| `reasoning_steps` | A step list written by the worker, average 5.6 steps, e.g. `Click Search.` They have **no times** |
| `application_website`, `category` | App or site (85 different ones in the sample), browser vs desktop task |
| `events` | DuckTrack log: pointer moves every ~8 ms, button down/up, key press/release, scroll, window focus, plus a list of running processes |
| `metadata` | Screen size (1920×1080), OBS start/stop times, and the worker's machine name and hardware (**private, never kept**) |
| video | 1280×720 H.264 at 30 fps of the 1920×1080 screen. The pointer is drawn into the picture. Keyframes only every 4–8 s |

The dataset files hold 3,267 rows, but 100 are exact duplicates and 5 have empty logs. That leaves **3,162 usable
tasks** (3,167 videos).

Actions found in all of them (stage 3, 2026-12-20): 49,932 in total, per task on average:
- 8.2 clicks
- 5.2 scrolls
- 0.7 drags (2,264 in all; median 1.6 s long, 64% move more than 200 px)
- 0.6 typing bursts
- 0.3 shortcuts
- 0.3 double clicks
- 0.2 right clicks

The two sample shards had far fewer scrolls and drags than the rest, so the first estimate of about 700 drags was
too low. Freehand drawing and moving targets will still come from our own simulator (section 6, stage 7).

## 2. What comes out, per task

```
data/psai_built/
  manifest.jsonl            one line per task: id, split, offset, quality flags, counts
  tasks/<id>/task.json      the task, its steps, and every action (+ labels once labelled)
  tasks/<id>/track.npz      pointer and keyboard data on the video's clock
  tasks/<id>/video.mp4      1280x720, 30 fps, keyframe every 1 s (fast random access)
  tasks/<id>/change.npy     per frame, per eye patch: how much the screen changed
  labels/requests/<id>.json what was (or would be) sent to DeepSeek
  labels/responses/<id>.json DeepSeek's answer, validated
  qa/<id>.jpg               contact sheet for checking by eye
```

### 2.1 Coordinates and time
- **Position** is stored as fractions of the screen, `u = x / 1920`, `v = y / 1080`, both 0–1.
  The same numbers work for the 1920×1080 screen, the 1280×720 video and the 480×272 eye input.
- **Time** is the video's clock: frame `f` is at `f / 30` s.
  Event times are moved onto it with `t_video = t_event − t_obs_start − offset`.
  The offset is found per video by stage 2. On the sample it was 0 or −33 ms for all 19 videos that could be
  aligned, but checking each video is cheap and catches outliers.

### 2.2 `task.json`
```json
{
  "id": "cmbcvas3900v3yl0x93t0oy24", "task_id": "cmbcvar2o006jyl0x1rrt4uhq", "split": "train",
  "task": "Find a hotel in Sydney with a rating of 8 or higher ... (https://www.booking.com/)",
  "app": "Booking", "category": "BROWSER_TASK", "login_task": false,
  "steps": ["Open your browser ...", "Type \"Sydney\" in the \"where\" box.", "Click Search.", "..."],
  "video": {"frames": 2010, "offset_ms": -33.3, "score": 0.93, "best_far": 0.21, "aligned": true, "encoded": true},
  "actions": [
    {"i": 3, "type": "click", "button": "left",
     "t_onset": 12.40, "t_down": 13.10, "t_up": 13.21,          // video seconds
     "f_onset": 372, "f_down": 393, "f_up": 396,                  // video frames
     "u": 0.412, "v": 0.131,                                       // where the click landed
     "start_u": 0.80, "start_v": 0.55, "approach": 0.41,          // where the move started, how far
     "window": "Booking.com | Official site ...",                  // scrubbed window title at button-down
     "window_after": "Booking.com: Hotels in Sydney ...",          // window focused just after
     "recorder": false,                                            // true for clicks on the DuckTrack recorder
     "rule": "left-click at (0.41, 0.13)",                         // caption made without any AI
     "step": 5, "command": "click the Search button",              // from DeepSeek (stage 5)
     "target": "blue Search button right of the dates box",
     "paraphrases": ["hit search", "press the Search button", "search now"],
     "useful": true},
    {"i": 4, "type": "type", "text": "Sydney", "enter": true, "t_onset": 14.0, "t_up": 15.2, "...": "..."}
  ]
}
```
Action types: `click`, `double_click`, `right_click`, `drag` (with a short path), `scroll` (amount and
direction), `type` (the text, and whether Enter ended it), `hotkey` (e.g. `ctrl+v`), `key` (Enter, Esc, Tab, arrows).
`t_onset` is when the final pointer movement toward the target began. The controller learns from onset to release.
Clicks that start, stop or bring up the DuckTrack recorder are kept but marked `recorder: true` and never used
for training. They are almost always the last two actions of a task.

### 2.3 `track.npz` (all on the video clock)
| Array | Shape | Meaning |
|---|---|---|
| `ptr` | frames × 2 | pointer `u, v` at each frame (from the event log, not from the picture) |
| `btn` | frames × 2 | left and right button held at each frame |
| `ev_t` | events | time of every pointer and button event, in video seconds |
| `ev_kind` | events | 0 move, 1 button down, 2 button up, 3 scroll |
| `ev_uv` | events × 2 | position at that event |
| `ev_extra` | events × 2 | button (0 left, 1 right) or scroll dx, dy |

The raw event list is kept, not only per-frame samples, because the controller is meant to read
**timestamped** pointer events. At runtime they come from Windows raw input at about the same rate.

### 2.4 `video.mp4` and `change.npy`
- The video is re-encoded once with a keyframe every second. Reading 4 frames from a random place then
  decodes at most 30 frames, instead of up to 240 from the original file.
- `change.npy` is frames × 17 × 30 bytes: for each of the eye's 16×16 patches at 480×272, the largest
  brightness change since the previous frame. It is computed from the re-encoded video at the same size as the
  eye input. At runtime the same function runs on the live screen, so training and use match exactly.
  The "age" map (frames since a patch last changed) and the "only the pointer moved" flag are derived from it
  when a sample is drawn, so they need no storage.
- Brightness is the video's own luma: BT.601, limited range (16–235). `luma601()` in `vac/psai/video.py`
  computes it from the RGB of the 480×272 picture. The live screen (captured as RGB) and the simulator use
  the same function, so a change of 8 levels means the same thing everywhere.
- The 1280×720 → 480×272 resize (`overview()`) is an exact area average done as two matrix products:
  9.4 ms per frame on one core, against 16 ms for `F.interpolate(mode="area")`. The two differ by at most
  one level.

## 3. The training samples made from it

Nothing below is stored. Each sample is cut from the files above when the trainer asks for it, on the GPU
machine, so we can change sampling without rebuilding the data.

### 3.1 Eye fine-tune (LeVJEPA ViT-B, 480×272, 4 consecutive frames)
| Input | Shape |
|---|---|
| overview frames `f-3 … f` | 4 × 3 × 272 × 480 |
| crop around the pointer, 160×160 video pixels (= 240×240 screen pixels) | 4 × 3 × 160 × 160 |
| change map (0–1) and age map (0–1, capped at 1 s) | 4 × 2 × 17 × 30 |

Targets for the extra heads (besides the JEPA loss itself):
pointer position, pointer velocity over the last 100 ms (direction and speed), moving or still,
and "screen changed somewhere other than under the pointer".

**Counterfactual pair:** the same clip played backwards from `f+3` down to `f`. It ends on the same frame `f`
with the opposite motion, which is exactly the mirrored-pair test the eye passed at 95%, now used as training
data. About 1 sample in 6 gets its pair.

**Where samples are drawn:** 80% near actions (from 1 s before onset to 0.3 s after release),
20% anywhere, so the model also sees idle screens. About 60–90% of raw frames are still, so uniform sampling would waste most of the time.

### 3.2 Controller (INTACT Direct, 30 Hz)
One window per pointer action, from 0.5 s before onset to 0.3 s after release. At each 1/30 s tick:
- eye output for that frame (computed live by the frozen eye),
- the last 16 pointer/button events within 0.5 s: time ago, kind, position, button,
- the goal: action type and target `u, v` (and the end point for drags).

It learns the next pointer step and button state, taken from what the human did.

### 3.3 Qwen bridge (Qwen3-0.6B + projection + LoRA + goal head)
One sample per action:
- Training uses the DeepSeek command, a paraphrase or the matching written step, with the task goal and
  up to two previous labeled commands. Rule captions are reserved for diagnostics.
- **screen:** eye output of the frame shown when the command would be given (0–0.5 s before onset);
- The bridge predicts action type, target `u, v`, drag endpoint, target appearance, typed text and scroll direction.

## 4. Splits
- Split by `taskId`, not by recording, because some tasks were recorded twice (14 of 394 in the sample).
  Then 90% train, 5% validation, 5% test.
- About 5% of apps and websites are held out completely, as a **new app** test set.
  It shows whether the model works on software it never saw.
- Apps with more than 2% of all tasks (generic ones like "search engine") are never held out.
- The index reuses `splits.json`. Deduplication updates it to keep linked recordings together.
  The sample's splits are only for testing; the full set gets its own when it is first indexed.
- **Same recording under two task ids.** 84 videos are byte-identical copies filed under two ids, each with a
  reworded task text ("end a running process" / "end a non-responding application"). 14 of those pairs had landed
  in different splits, which would leak test recordings into training. The `dups` stage puts each pair in one
  split and marks the second copy `dup_of`. The eye and controller loaders skip `dup_of` tasks. Command samples
  keep them for the alternative wording. All recordings connected by task ID or identical video share
  one split. If assignments conflict, the priority is new-app, test, validation, then training.
  The repaired local split has 2,704 train, 141 validation, 149 test and 168 new-app recordings.

## 5. Privacy rules (PSAI contains personal data)
- The original downloads remain private. The built tasks exclude machine metadata and running-process lists.
- Window titles and typed text: email addresses become `[email]`, runs of 6+ digits become `[number]`.
- Login tasks (`requires_login = yes`): all typed text becomes `[typed text]`, because it may be a password.
  The labeler excludes login tasks from the pilot and full run. The bridge also excludes them.
- Other tasks keep their raw key events in `events.json.gz` (needed to rebuild typing). That file stays local.
- Built data stays on this laptop and the rented GPU machine; it is never published.
- The pipeline scrubs text after merging typed fragments and again when it builds a request.
  Run `python -I tools/psai_build.py scrub` to repair older task files without rebuilding tracks.
  The bundle excludes raw events, screenshots, videos, API responses and request caches.
- A paid request contains filtered text and dataset screenshots. The filters cannot remove everything.
  Screenshots can show names or emails. Review the local dry run before authorizing any sends.

## 6. How it is built: the stages

| Stage | Does | Runs on | Cost |
|---|---|---|---|
| 1. Index | Read the parquet shards, scrub, split, write `task.json` skeletons | Laptop CPU, seconds | Free |
| 1b. Check | Probe each video's frame size and rate; exclude videos that are not 1280×720 (3 found: two 1024×768, one 1120×700) | Laptop CPU, 1.5 min | Free |
| 2. Align | Find each video's clock offset by matching logged pointer motion to pixel changes near the logged pointer | Laptop CPU | Free |
| 2b. Dups | Hash the videos; keep each identical recording in one split; mark second copies `dup_of` | Laptop CPU, 1 min | Free |
| 3. Actions | Turn raw events into actions (clicks, drags, typing, scrolls, hotkeys), find movement onsets, write `track.npz` and rule captions | Laptop CPU, seconds | Free |
| 4. Encode | Re-encode video with 1 s keyframes; write `change.npy` | Rented machine's CPUs (H100 and A100 have no video encoder). *Measured* 76 frames/s per single-thread worker, so about 1.5 h for all 109.5 h of video on 32 cores (`--workers $(nproc) --threads 1`). On the laptop it would take about 17 h | Rental time only |
| 5. Label | DeepSeek matches actions to written steps and writes commands | DeepSeek API | Dry run only (section 10); the labels in use came from a self-hosted model (docs/modal.md) |
| 6. Check | Contact sheets with the logged pointer drawn on the frames; statistics; reject bad tasks | Laptop | Free |
| 7. Simulator | Drags, drawing, moving targets, sharp crops from `vac/screen.py` / `bench/desktop.py`, made on the GPU during training | GPU machine | Small share of training time |

Every stage is resumable: it skips tasks it has already done, so the full 3,167 tasks can run overnight.

### Stage 2, alignment, in more detail
For every offset from −1.5 s to +1.5 s in one-frame steps, it looks at frame pairs where the rest of the screen
is nearly still and the log says the pointer moved at least 4 px. It counts how often the small box around the
logged pointer changed clearly more than the screen as a whole (the hit rate). The right offset makes the box
light up almost every time. A video is aligned if the best hit rate is at least 0.5, at least 0.2 above any
offset more than 3 frames away, and not at the edge of the range.

An earlier, cruder check (a ratio of average changes) had put two sample videos at −396 and −528 ms.
Page loads that happened during pointer motion misled it. The hit rate puts both at 0 ms, and the contact
sheets confirm it: the logged pointer sits exactly on the pointer drawn in the video.

### Stage 3, actions, in more detail
- Button down then up within 8 px and 0.6 s is a click; two clicks within 0.5 s and 8 px make a double click.
- Down, then a pointer path longer than 30 px, then up, is a drag if the button was held at least 0.4 s or moved
  more than 100 px; quicker ones are clicks made while the pointer was still moving. A drag's path is kept,
  resampled to 16 points.
- Key presses less than 1.5 s apart form one typing burst. Letters, digits, space and Backspace edit the text,
  and Enter ends the burst with `enter: true`. With Ctrl or Win held down, keys become hotkeys. The control
  characters DuckTrack logs (`\x16` and so on) are decoded, so `\x16` becomes `ctrl+v`.
- Scroll events less than 0.6 s apart form one scroll action.
- Onset: walk back from the button-down through the pointer moves while gaps stay under 0.3 s, capped at 3 s.

## 7. Stage 5: labelling with DeepSeek (or NVIDIA's API, 7.1)
Model: `deepseek-flash`, the only DeepSeek model that takes images
(checked on [their pricing page](https://api-docs.deepseek.com/quick_start/pricing/) and
[vision guide](https://api-docs.deepseek.com/guides/vision/) on 2026-12-20).

**One request per task:**
- **Text:** the goal, the written steps, and a numbered list of actions with their rule captions and window titles.
- **One image per pointer or typing action:** the frame just before the click, or just after the typing, with a
  red ring at the click point and a 3× zoom of the area around it in a corner. DeepSeek counts at most 1,024
  tokens per image.
- **Answer:** JSON, one entry per action, giving the matching step number (or none for a slip), a short command
  as a user would say it ("click the Search button"), what the target looks like, three paraphrases, and whether
  the action was useful.
- **Settings:** thinking off (`"thinking": {"type": "disabled"}`), `response_format: json_object`, low temperature.

**Size estimate:** about 12 images plus 2,000 text tokens per task, roughly 14,000 input tokens. For 3,167
tasks that is about 44M input tokens and about 3M output tokens.

**Steps:**
1. The free dry run writes requests and preview images under `labels/`. Use `labels/preview.json`
   to identify the current selection among previously cached previews. Tasks must be aligned, encoded,
   present on disk, free of exclusion flags and have an action with a screenshot. Filtering happens
   before the limit. A request for more tasks than are eligible stops before sending anything.
2. The local 20-task dry run on 22 December covered 305 actions, 205 images and 23 requests.
   The paid pilot is still pending. Inspect the images and text before sending, then review label quality.
3. Full labeling requires the full set of encoded videos. Use the same machine for sending and applying
   responses. Repack if the training machine needs an updated copy of local labels.

The API key is read from the `DEEPSEEK_API_KEY` environment variable, which you set; it is never written to a file.

**Not checked:** DeepSeek's terms of service, including whether their outputs may be used to train models.
Their platform page refused automated reading. Please check that clause when you create the account.

### 7.1 Other providers: NVIDIA's API Catalog (added 2026-12-22)
`--provider` picks the service; each provider's answers go to their own folder (`labels/responses_<provider>/`),
so two providers can label the same pilot tasks for comparison.

| Provider | Model | Key | Status on 2026-12-22 |
|---|---|---|---|
| `deepseek` (default) | `deepseek-flash` | `DEEPSEEK_API_KEY` | not tried yet; paid |
| `nvidia` | `moonshotai/kimi-k3.1-pro` | `MOONSHOT_API_KEY` (an NVIDIA key; a pasted "Bearer " prefix is removed) | listed for the key, but no answer: HTTP 504 after 5 min. NVIDIA's API page calls it preview and playground only |
| `nemotron` | `nvidia/nemotron-3.5-super-vl-120b-a12b` (vision) | same | works. Image requests got HTTP 503 "content safety screening is temporarily unavailable"; text requests work |

- **Rate:** the NVIDIA trial is free but capped at 40 requests a minute. The labeller spaces requests at 38
  a minute across all threads and retries 429/5xx errors with back-off.
- **Answers:** NVIDIA's schema has no JSON mode, so the JSON is taken from the answer text (fences and
  surrounding text are tolerated).
- **Speed:** a 40-action text-only request to Nemotron took 236 s: 11,046 output tokens, of which 8,162 were
  reasoning (about 47 tokens/s).
- **Full-run estimate:** about 3,670 requests averaging 14 actions. At the cap that is about 1.5 h, if NVIDIA
  allows about 60 requests in flight; with 24 in flight, about 4–5 h.
- **NVIDIA API Trial Terms** (v. 19 September 2025):
  - free use is for "internal testing and evaluation purposes, not in production" unless a subscription is
    bought (sections 1.2 and 1.4);
  - no personal data may be uploaded unless the service allows it (2.6a, 4.3). PSAI screenshots are real
    people's screens: text is scrubbed, images are not;
  - NVIDIA collects user content and generated content "to improve NVIDIA products and services, including AI
    models" (3.3).

  The user decides whether PSAI data goes there. **Decided 2026-12-22:** the data is scrubbed and public,
  so screenshots may be sent.
- **Image check:** `psai_label.py check --provider nemotron [--yes]` asks the model about two synthetic
  screenshots: which half holds the red ring, and the large number. A guess passes less than 1% of the time.
  With `--yes` it also sends one real task's first request and reports how many actions came back valid.
  The Modal `preflight` and `label` jobs run the same checks ([modal.md](modal.md)).
- **Outage:** NVIDIA's image screening answered HTTP 503 to every image request tried up to at least
  21:00 on 2026-12-22. So it is not yet known which models really see images. Candidates that reached the
  screening step: nemotron-3.5-super-vl, nemotron-3-nano-omni, qwen4-35b-a3b, inkling-2-small.
  Sending images as `<img src="data:...">` inside the text is not a workaround: the model reads the base64
  as text (139k tokens) and does not see the picture.
  NVIDIA's developer forums show the same 503 for every hosted vision model since 19 December 2026, even for a
  178-byte image, with no reply from NVIDIA. On this key the older `ai.api.nvidia.com/v1/vlm/...` route and
  the other vision models answer 404. The fallback is to run the same model ourselves on Modal
  (`nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4` with vLLM, on one H200 or two H100s).
  The cheaper option built into the Modal app is `label_selfhost`. It runs `Qwen/Qwen4-35B-A3B-FP8`
  (Apache-2.0, 3B active parameters, image input) on one H100 with thinking off. A 100-task pilot measures
  it first; see docs/modal.md. Its answers are stored as
  provider `local`.

  Workload, scaled from the 20-task dry run:
  - about 3,450 requests;
  - about 31,000 screenshots at 1280×720, about 900 image tokens each;
  - about 36M input tokens;
  - about 4M output tokens without thinking.

```
python -I tools/psai_label.py ping --provider nemotron                     # no task data
python -I tools/psai_label.py check --provider nemotron --yes              # sees images? one real request
python -I tools/psai_label.py send --provider nemotron --workers 24 --limit 20 --yes
python -I tools/psai_label.py apply --provider nemotron
```

## 8. Checks before any of this goes to the GPU machine
- Contact sheets: frames with the logged pointer drawn on them. A ring sitting on the drawn pointer shows the alignment is right.
- Counts per task (actions, typing, drags) are compared against the raw logs.
- The loader is run for a few thousand samples: shapes, no non-finite numbers, and samples per second on the laptop.
- Each of the three training scripts must overfit a tiny batch on the laptop before any rented time: done
  2026-12-21, results in `docs/training.md`.
- On the rented machine, `tools/cloud/verify_encoded.py` checks every encoded task (files present, frame
  counts, decodes at 720×1280) and draws samples from all three loaders.

## 9. How to run it
```
python -I tools/psai_build.py index      # parquet shards -> task skeletons, splits, scrubbed events
python -I tools/psai_build.py check      # frame size and rate; excludes videos that are not 1280x720
python -I tools/psai_build.py dups       # after downloading all videos, group task IDs and identical recordings
python -I tools/psai_build.py align      # per-video clock offset (--workers 4)
python -I tools/psai_build.py actions    # actions + track.npz (rerun after index --redo)
python -I tools/psai_build.py encode     # 1 s keyframe video + change maps (--workers 4 --threads 0)
                                         # rented machine: tools/cloud/prepare_data.sh runs it on every core
python -I tools/psai_build.py qa         # contact sheets in data/psai_built/qa/
python -I tools/psai_build.py stats
python -I tools/psai_label.py dry --limit 20   # preview only, no network
```
The paid pilot uses `python -I tools/psai_label.py send --limit 20 --yes` and requires `DEEPSEEK_API_KEY`.
For the full dataset, preview and review again before omitting the limit on the paid command.
Run `python -I tools/psai_label.py apply` to copy validated answers into task records and refresh the manifest.
Loaders: `vac.psai.dataset.EyeClips`, `ControlWindows`, `CommandSamples` (root = `data/psai_built`).

## 10. Measured on the sample (2026-12-20)
Run on the 408 downloaded tasks (event logs) and the 20 of them with video (0.34 h of video).

| Check | Result |
|---|---|
| Index + scrub + split | 408 tasks in 13 s. **Full set** (event logs only, videos still downloading): 3,162 tasks in 90 s,
split 2,712 train / 137 val / 145 test / 168 new-app (5.3%) |
| Alignment | 19 of 20 aligned; offsets 0 ms (15) or −33 ms (4); hit rate 0.62–1.00, against at most 0.36 at wrong offsets. One video had no usable pointer motion and is left out. About 2–35 s per video |
| Actions | Full set: 49,932 (see section 1). Sample: 5,017 actions: 3,197 clicks, 455 typing, 490 keys, 334 hotkeys, 284 scrolls, 128 double clicks, 86 drags, 43 right clicks. About 428 recorder clicks are flagged |
| Encode | 37,090 frames in 189 s with 4 workers, so 0.15 h per hour of video. **419 MB per hour of video**, about 46 GB for all 109.5 h of PSAI video (quality 20). Quality 23 saves 18% at 38 dB instead of 41 dB, so I kept 20 for sharp text in the crops |
| Contact sheets | Logged pointer sits on the drawn pointer in all frames checked (`data/psai_built/qa/`) |
| Eye clips | 13–22 samples/s per CPU process on the laptop (two runs), all finite. Pair check: 60/60 end on the identical frame, and all 6 that were moving at that frame had opposite velocity |
| Control windows | 3–6 windows/s per process (35 frames each). This may limit controller training: if it does, cache eye outputs for these windows |
| Command samples | 17–29/s per process |
| DeepSeek dry run | 19 tasks, 22 requests, 300 actions, 200 images: about 12,100 input and 1,400 output tokens per task. Nothing was sent |

**Full video download (2026-12-20)** covered 3,167 videos and 16.93 GB. Each video matched the expected size and decoded at the start and near the end. The recordings total 109.5 hours with a median duration of 94 seconds. The manifest excludes two 1024×768 videos and one 1120×700 video. The other 3,164 videos are 1280×720 at 30 fps.

**Full alignment (2026-12-21):** 3,085 of 3,162 tasks aligned (97.6%), no errors, about 1 hour with 4 workers (5.6 CPU-hours). Offsets: 0 ms for 2,380, ±33 ms for 652, and 100–833 ms for about 20. The largest were checked on contact sheets, and the target lands on the right control at the press frame. Not aligned: 69 low score, 5 with no usable pointer motion, 2 ambiguous, 1 at the edge of the search range; their actions keep offset 0 and they are left out of eye and controller training. With the offsets applied, 48,595 of the 48,914 actions in aligned tasks fall inside their video.

**Earlier estimates corrected by this run:**
- The prepared data is about 46 GB (109.5 h of video at 419 MB per hour), not 3–5 GB. My first full-set figure, 18 GB, was too low: it was made before the real durations were known.
- Encoding everything takes about 17 hours on the laptop with 4 workers, so it belongs on the rented machine. Alignment takes about 1.7 hours (0.06 h per hour of video per worker).
- The "0.4–0.5 s off" videos were a measurement error.

**Not done yet:**
- The DeepSeek pilot. It needs your account and the `DEEPSEEK_API_KEY` variable.
- Encoding of the full video set (planned for the rented machine).
- Full training and autonomous evaluation. The simulator and training scripts exist and have had small tests.
- Whether `"thinking": {"type": "disabled"}` works together with images and JSON mode. The DeepSeek docs don't say; the pilot will show it.
