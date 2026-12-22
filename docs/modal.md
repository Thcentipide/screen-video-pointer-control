# Running the pipeline on Modal

`tools/cloud/modal_app.py` runs the whole cloud part on Modal: download, encode, labels and training. A
password-protected dashboard shows progress and lets you stop or cancel jobs. Everything lives in one Modal
volume, `vac-data`. Status on 2026-12-23: the upload has run (6,326 task files and the weights, 776 MB, in
4.5 minutes), the app is deployed, and Modal accepted all 14 jobs. Preflight ran: volume, data layout,
software (torch 2.7.1, libx264, 512 GiB /tmp), Hugging Face (3,167 videos listed with the token) and the
NVIDIA text ping were ok. NVIDIA images failed (their outage). Encode, labelling and loaders were skipped
because no video was in the volume yet. Labelling needs encoded videos, so run `data` before any label job.

`data` ran on 2026-12-23 and finished in 39 minutes:

| Step | Time | Result |
|---|---|---|
| download | 6 min | 3,167 videos and Qwen3-0.6B, at about 17 MB/s at first |
| encode | 21 min on up to 40 machines | 3,121 videos encoded, 0 failed. Modal preempted a few machines and reran their batches |
| verify | 8 min | 3,083 usable tasks ok, 0 bad; 42.7 GB of encoded video |

- **Encoding speed:** about 23 frames/s per core on Modal, a third of the laptop's 76.
- **Speed:** the first 1,008 videos averaged 47 s each and went fast. The rest averaged about 2.7 min, so
  later batches took about 10 min each.

Two status bugs it showed are fixed and deployed:

- `status_json` never reloaded the volume, so a warm container returned a frozen view.
- A long step looked like a dead container ("no update for 15 min"). Every job now rewrites its status
  every 2 minutes.

The plain helpers are tested offline; the label and training jobs are only checked by running them.

The dashboard is at the address `deploy` printed. Your browser asks you to sign in: type any user name and
the dashboard password. Without the password it answers 401 (checked 2026-12-23). Don't edit project files
while `modal run` or `modal deploy` is uploading code: Modal stops with "was modified during build process".

## One-time setup (on the laptop, in the project folder)

PowerShell, one line at a time. The two keys are read from your saved Windows variables, so they never
appear on screen. All three secrets must exist before `upload` or `deploy` will start, because Modal checks
every secret the app names. `--force` replaces a secret that already exists.

```powershell
.venv/Scripts/python -m pip install modal                     # done on this laptop: modal 1.7.1 (2026-12-22)
.venv/Scripts/modal setup                                     # sign in through the browser (done 2026-12-22)
$k = [Environment]::GetEnvironmentVariable('HF_TOKEN','User'); if ($k) { .venv/Scripts/modal secret create --force huggingface "HF_TOKEN=$k" } else { 'HF_TOKEN is not set' }
$k = [Environment]::GetEnvironmentVariable('MOONSHOT_API_KEY','User'); if ($k) { .venv/Scripts/modal secret create --force nvidia "MOONSHOT_API_KEY=$k" } else { 'MOONSHOT_API_KEY is not set' }
.venv/Scripts/modal secret create --force vac-dashboard 'DASH_PASSWORD=pick-a-new-password'
.venv/Scripts/modal run tools/cloud/modal_app.py::upload       # about 700 MB: task files, ViT-B weights, Qwen digests
.venv/Scripts/modal deploy tools/cloud/modal_app.py            # prints the dashboard address
```

- **Typing a value by hand:** put the whole `NAME=value` in single quotes, as in the dashboard line. Don't
  keep the `<` `>` from an example: PowerShell passes them through, and they become part of the value. An
  unquoted `&` in a value stops the command.
- **Keys:** they live only in Modal Secrets. They are never in the code, the image or the volume.
- **Upload:** it sends only what `pack.training_files` allows: the manifest, splits, each task's
  `task.json` and `track.npz`. Event logs, screenshots and label caches stay on the laptop. If the volume
  already has data, upload refuses to overwrite it unless you add `--force`, because labels applied on
  Modal are stored in those `task.json` files.

## Jobs, in order

| Job | What it does | Machine | Status |
|---|---|---|---|
| `preflight` | Runs nine checks, each reported as ok, failed or skipped. See the list below this table | 4 CPU cores | passed 2026-12-23, except NVIDIA images (their outage) |
| `preflight_gpu` | Runs `check_vm.py` (CUDA, bf16 matmul, libx264, disk), an NCCL all-reduce across the GPUs, and reports `/dev/shm` | 2 H100 | passed 2026-12-23 in about 1 min (NCCL 301 GiB/s, /dev/shm 1 TiB) |
| `data` | Download (videos + Qwen) → encode → manifest → `verify_encoded.py`. Encoding is split across up to 40 containers of 8 cores, 24 videos per call. Measured 2026-12-23: 39 min in all, encode 21 min at about 23 frames/s per core | CPU | done 2026-12-23; only rerun after new data |
| `label` | Labels with Nemotron VL on NVIDIA's API (described below the table) | 4 CPU cores, one container | waiting for NVIDIA's image input |
| `label_selfhost` | Labels with Qwen4-35B-A3B served by vLLM on our own GPU, used while NVIDIA's image input is down (described below the table) | 1 H100, 8 cores, 64 GiB | done 2026-12-23: all 2,735 tasks, 99.7% of actions; capped at `--max-usd` |
| `train_check` | `SMOKE=1 train_all.sh` on 2 GPUs: 30 steps of every stage, including the full Qwen on GPU and NCCL. `--stages "bridge"` reruns one stage with the earlier stages' outputs in `runs/smoke_*` | 2 H100 | passed 2026-12-23 after three fixes (see docs/training.md); a full pass about 11 min |
| `train` | `train_all.sh` on 8 GPUs (described below the table) | 8 H100, 48 cores, 256 GiB | not run yet; sizes in docs/training.md, "Training sizes" |
| `train_small` | the same run on 2 GPUs: 4× the optimizer steps per stage, about 4× as long | 2 H100, 16 cores, 64 GiB | not run yet |

`preflight` checks:
- the volume is writable, and the data layout is in place;
- torch, PyAV with libx264, `/dev/shm`;
- the Hugging Face listing and token;
- an NVIDIA ping;
- **whether the model really sees images** (below);
- **one real labelling request**, validated field by field;
- encoding one video;
- the data loaders.

The `label` job:
1. Checks the images again, then sends the first request of one real task. It stops if either check fails.
2. Passes over all tasks. Failed tasks are not cached and are retried on the next pass, 10 minutes later.
   It gives up after 6 passes with no progress.
3. Applies the answers to `task.json`.

The `label_selfhost` job (dashboard: *Labels pilot* and *Labels: all tasks*):
1. The first time, `get_label_model` downloads `Qwen/Qwen4-35B-A3B-FP8` from Hugging Face into the volume
   (`models/Qwen__Qwen4-35B-A3B-FP8`, about 60 GB with its N-gram table). This runs on CPU.
   On 2026-12-23 it took 6 minutes.
2. Still on a CPU container, `label_selfhost` picks the tasks: it reads every task file, about 3 minutes.
   This step must not run on the H100. There, small reads from the volume ran at about 2 files a second, and
   the first pilot spent 18 minutes scanning before it was cancelled.
3. `label_local` starts `vllm serve` on one H100 from the `vllm/vllm-openai:qwen4` image first. It uses a
   random API key, listens only inside the container, and sets `--reasoning-parser qwen4`. While the model
   loads, it copies the chosen tasks' `task.json` and `video.mp4` to local disk, and labelling reads from
   there. `labels/` stays a link to the volume.
4. Thinking is turned off. The two published switches disagree, so it tries `enable_thinking: false`
   first, then `reasoning_effort: "off"`, and keeps the first one that answers without reasoning text. If
   neither works, the log says so: output is then about three times longer. On 2026-12-23
   `enable_thinking: false` worked.
5. It runs the same image test and first-request check as `label`, then the same passes. Up to 64 requests
   run at once, with no rate cap, and answers must be JSON.
6. Every 30 s it records:
   - spend so far (GPU, CPU and memory time at list price);
   - tasks an hour;
   - the projected cost of this run and of all tasks.
7. At `--max-usd` it stops sending, keeps the answers so far, and ends. A later run skips answered tasks.
8. For a full run, once every task is answered, `label_selfhost` copies the answers into `task.json` back
   on the CPU container.

`--limit 100` (the default) is the pilot. It measures speed and quality, and its log gives the projected
cost of all tasks. Check the commands it wrote on the dashboard, then run with `--limit 0` to label
everything. Answers are stored under the provider name `local` (`labels/responses_local/`,
`progress_local.jsonl`).

**Pilot, 2026-12-23** (second try, after the first was cancelled):

| | Result |
|---|---|
| H100 time | 4.6 min: vLLM ready after 187 s, task copy 5 s, labelling 1.3 min |
| Checks | both test images read right (1.4 s); the real-task check had 9 of 9 actions valid |
| Labels | 100 tasks, 103 requests, 0 failed; 1,354 of 1,359 actions labelled (99.6%), none cut off |
| Tokens | 1.28M in, 87k out. vLLM ran 63 requests at once, prompt 18.9k tokens/s, output 1.6k tokens/s |
| Speed | 2,690 tasks an hour while the GPU was not yet full |

**Full run, 2026-12-23** (`--limit 0`), 02:00–02:41:

| | Result |
|---|---|
| Steps | picking 1 min on CPU; task copy 34.7 GiB in 47 s; vLLM ready in 159 s; labelling 32.3 min in one pass; answers copied into task.json on CPU in 2 min |
| Labels | all 2,735 tasks with labelable actions answered, 0 failed. 40,103 of 40,221 actions labelled (99.71%), none cut off |
| Misses | 49 tasks miss some actions (40 of them miss 1); 4 tasks got none |
| Tokens | 2,879 requests; 37.1M in, 2.57M out; up to about 5,400 tasks an hour |
| Manifest | 3,162 tasks, 2,735 labelled, 3,159 encoded |

- **Misses:** the pilot had one task whose entries had no action number (0 of 4 labelled), and one task
  that missed 1 action.
- **Retries:** answered tasks count as done and are not sent again. To retry them, delete their files in
  `responses_local/`.
- **Flags:** `--vllm-args "..."` adds or overrides vLLM flags without a code change.

The `train` job:
- Copies the data to local disk (about 46 GB) and samples `nvidia-smi` every 30 s.
- Each stage resumes from `last.pt`. Modal ends a function after 24 h, so if that happens, start `train`
  again and it continues.
- The bridge stage only starts if label coverage passes `--check-labels`.

Start jobs from the dashboard's *Start a job* box, which asks you to type the job name before anything paid,
or from the command line: `modal run --detach tools/cloud/modal_app.py::<job>` (for example
`::label --provider nemotron`, `::label_selfhost --limit 100 --max-usd 3`, `::label_selfhost --limit 0`,
`::train --run v1 --stages "eye controller dagger"`).

## The dashboard

The address is printed by `modal deploy`. Sign in with any user name and `DASH_PASSWORD`. Modal web
endpoints are public, so the password is what protects it, and every POST also needs a custom header,
which ordinary cross-site forms cannot send. The page refreshes every 20 s and shows:

- **Alerts:**
  - errors: a job failed; the loss is not a number;
  - checks:
    - a job has not updated its status for 15 min (its container may have died);
    - label tasks failing, coverage under 90% of actions, answers cut off at max_tokens;
    - non-finite gradients skipped, loss rising over 1.5× its best, a gradient spike;
    - GPUs under 40% busy for 10 min (data loading is the bottleneck), a GPU over 95% memory.
- **Spend so far:** an estimate from each job's run time and list prices. Modal's own billing page is the
  real number.
- **Jobs**, each with:
  - **Log:** the job's output;
  - **Stop:** asks the job to save and end at its next check. Training checks every 10 steps and saves
    `last.pt` and its weights; labels finish the requests in flight;
  - **Cancel:** kills the container at once. Training keeps its last checkpoint.
- **Checks:** the preflight results, plus the label job's image test and first real request.
- **Data, labels and training:**
  - download and encode progress with ETA;
  - labels done, coverage, requests a minute, ETA, recent errors, the latest commands written (to check
    they read like a user);
  - per-GPU use, memory and power;
  - loss, gradient, throughput and eval curves with a table view.

`modal run tools/cloud/modal_app.py::status` prints the same alerts and progress in the terminal.
`python -I tools/cloud/dash_local.py` serves the same page on the laptop for local runs. There, Stop writes
`runs/<run>/STOP` or `labels/STOP`.

## How the pieces talk

- **The volume** `vac-data` (v2, mounted at `/vol`) holds `data/`, `downloads/`, `weights/`, `runs/` and
  `status/`. In every container the project's own `data`, `downloads`, `weights` and `runs` folders are
  links into it, so the scripts run unchanged. For training, `data/` links to the local copy instead.
- **Status:** each job writes `status/<job>.json` (state, times, resources, counters) and `status/<job>.log`.
  Labels add `labels/progress_<provider>.jsonl`; training adds `runs/<run>/log.jsonl` and
  `status/gpu.jsonl`. `tools/cloud/runstatus.py` turns these into what the dashboard shows. It has no
  Modal dependency, which is how it is tested offline.
- **Control:** `modal.Dict` `vac-control` holds `stop:<job>` flags and each job's call id, which Cancel uses.
  The training scripts check `stop:train` through `Trainer.stop_requested`. On a stop they save, then exit
  with code 3.

## If something goes wrong

- **NVIDIA HTTP 503 "content safety screening is temporarily unavailable":** NVIDIA's image screening service
  is down. It was down all afternoon and evening on 2026-12-22. Requests wait 1, 2, 4, 8 and 15 minutes
  before failing; failed tasks are retried on the next pass. HTTP 422 means one input was refused: that
  chunk is skipped and recorded as a problem.
- **NVIDIA's 503 has no end date:** NVIDIA's forum shows it on every hosted vision model since 2026-12-19.
  NVIDIA has not replied. Use `label_selfhost` meanwhile.
- **vLLM does not start (label_selfhost):** the job log has vLLM's own output, with lines prefixed `[vllm]`.
  - An unknown flag: remove it from `_serve` in `modal_app.py`.
  - Out of memory: pass `--vllm-args "--max-model-len 32768 --gpu-memory-utilization 0.88"`.
  - It fails early: the job gives up if vLLM is not healthy within 40 minutes, and the spending cap counts
    start-up time.
- **Deploy rejects a resource:** the numbers are constants at the top of `modal_app.py` (GPU type and count,
  cores, memory, encode containers). Edit them and deploy again.
- **Disk:** every container gets Modal's default 512 GiB of local disk, so no job asks for disk. Modal
  rejects any `ephemeral_disk` below 512 GiB (seen 2026-12-23), and bills a larger one as extra memory
  (1 GiB of memory per 20 GiB of disk).
- **H100 requests may run on H200s:** Modal may do this. Use `"H100!"` to forbid it.
- **Results:** `modal run tools/cloud/modal_app.py::fetch --run v1` copies `eye.pt`, `controller.pt`,
  `bridge.pt` and the logs to `runs/modal/`. `modal volume get vac-data <path> <local>` fetches any other file.
