"""Run the VAC data pipeline and training on Modal, with a password-protected dashboard. See docs/modal.md.

One-time setup, on the laptop in the project folder:
  .venv/Scripts/python -m pip install modal
  .venv/Scripts/modal setup                                   # signs in through the browser
  .venv/Scripts/modal secret create huggingface HF_TOKEN=...   # read-only token (PowerShell: see docs/modal.md)
  .venv/Scripts/modal secret create nvidia MOONSHOT_API_KEY=...  # NVIDIA API Catalog key, with or without "Bearer "
  .venv/Scripts/modal secret create vac-dashboard DASH_PASSWORD=...  # no <> around values; quote values with &
  .venv/Scripts/modal run tools/cloud/modal_app.py::upload     # task files + ViT-B weights -> volume vac-data
  .venv/Scripts/modal deploy tools/cloud/modal_app.py          # prints the dashboard address
Jobs (start them from the dashboard, or with `modal run --detach tools/cloud/modal_app.py::<job>`):
  preflight      CPU checks, including a live NVIDIA image test and one real labelling request
  preflight_gpu  2 H100s: CUDA, bf16, video codecs, NCCL between GPUs
  data           download videos and Qwen, encode on many CPU containers, verify
  label          labels from NVIDIA's API (40 requests a minute; image input down since 2026-12-19)
  label_selfhost labels from Qwen4-35B-A3B served on one H100 (limit=100 is the pilot; stops at max_usd);
                 get_label_model fetches its files into the volume first (CPU)
  train_check    30 steps of every stage on 2 H100s, real Qwen included
  train_small    the real run on 2 H100s
  train          the real run on 8 H100s
  status         print progress and alerts here (what the dashboard shows)
  fetch          copy a run's weights and logs back to runs/modal/ on the laptop
"""
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import modal

APP = "vac"
VOL = "/vol"                      # the volume, mounted in every container
CODE = "/root/vac"                # the project code inside the image; data folders are links into the volume
CONTROL = "vac-control"           # modal.Dict with stop flags and the running call of each job
VIDEOS_REPO = "anaisleila/computer-use-data-psai"

# Resources. Edit and redeploy to change them.
# Disk: every container gets Modal's default 512 GiB of local disk. Modal refuses an ephemeral_disk request
# below that (2026-12-23: "must be between 524288 and 3145728 MiB"), so only set it to ask for more.
TRAIN_GPU, TRAIN_GPUS, TRAIN_CPU, TRAIN_MEM_GIB = "H100", 8, 48, 256
CHECK_GPUS, CHECK_CPU, CHECK_MEM_GIB = 2, 16, 64
ENC_CPU, ENC_CONTAINERS, ENC_CHUNK = 8, 40, 24          # 40 containers x 8 cores; 24 videos per call
# Self-hosted labelling model (label_local). The vLLM image tag is the one vLLM published for Qwen4's release.
LOCAL_MODEL, LOCAL_GPU, LOCAL_CPU, LOCAL_MEM_GIB = "Qwen/Qwen4-35B-A3B-FP8", "H100", 8, 64
VLLM_IMAGE = "vllm/vllm-openai:qwen4"
RATES_H100 = 4.29                                         # USD an hour, Modal list price 2026-12-22

_HERE = Path(__file__).resolve()
LOCAL_ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else Path(CODE)

app = modal.App(APP)
vol = modal.Volume.from_name("vac-data", create_if_missing=True, version=2)
ctrl = modal.Dict.from_name(CONTROL, create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface")
nv_secret = modal.Secret.from_name("nvidia")
dash_secret = modal.Secret.from_name("vac-dashboard")


def _pip(img, *pkgs):
    f = getattr(img, "uv_pip_install", None) or img.pip_install
    return f(*pkgs)


def _code(img, files):
    ign = ["**/__pycache__", "**/*.pyc"]
    for rel in files:
        src = LOCAL_ROOT / rel
        if rel.endswith((".py", ".html", ".sh", ".txt", ".md")):
            img = img.add_local_file(src, f"{CODE}/{rel}", copy=True)
        else:
            img = img.add_local_dir(src, f"{CODE}/{rel}", copy=True, ignore=ign)
    return img


# tokenizers is pinned to the laptop's tested version: the newest release (2026-12-23) has no Tokenizer.encode,
# which the bridge calls.
image = _code(_pip(_pip(modal.Image.debian_slim(python_version="3.12"), "torch==2.7.1"),
                   "av>=14", "numpy>=1.26", "pillow>=10.1", "safetensors>=0.4", "tokenizers==0.23.3",
                   "huggingface_hub>=1.0", "hf_xet", "pyarrow>=15")
              .env({"PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1"}),
              ["vac", "tools", "bench", "docs", "train.py"])
web_image = _code(_pip(modal.Image.debian_slim(python_version="3.12"), "fastapi[standard]"),
                  ["tools/cloud/runstatus.py", "tools/cloud/dashboard.html"])
PIP_EXTRA = "'av>=14' 'pillow>=10.1'"
vllm_image = _code(modal.Image.from_registry(VLLM_IMAGE).entrypoint([])
                   .run_commands('command -v python >/dev/null || ln -s "$(command -v python3)" /usr/local/bin/python',
                                 f"uv pip install --system --no-cache {PIP_EXTRA} || "
                                 f"python3 -m pip install --no-cache-dir --break-system-packages {PIP_EXTRA} || "
                                 f"python3 -m pip install --no-cache-dir {PIP_EXTRA}")
                   .env({"PYTHONUNBUFFERED": "1", "VLLM_CACHE_ROOT": f"{VOL}/vllm_cache", "HF_HUB_OFFLINE": "1"}),
                   ["vac", "tools"])
DATA = dict(volumes={VOL: vol})


# ======================================================================== helpers (plain functions: tested offline)
def setup(local_data=None, code=CODE, vol_root=VOL):
    """Link the project's data folders into the volume (or data/ to a local copy) so the scripts run unchanged."""
    root = Path(code)
    for name in ("data", "downloads", "weights", "runs", "status"):
        Path(vol_root, name).mkdir(parents=True, exist_ok=True)
    for name in ("data", "downloads", "weights", "runs"):
        link = root / name
        target = Path(local_data) if (name == "data" and local_data) else Path(vol_root, name)
        if link.is_symlink():
            if Path(os.readlink(link)) == target:
                continue
            link.unlink()
        elif link.exists():
            continue                                  # a real folder (laptop tests): leave it
        link.symlink_to(target, target_is_directory=True)
    for p in (str(root), str(root / "tools" / "cloud")):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.chdir(root)
    os.environ["VAC_CONTROL_DICT"] = CONTROL


def chunks(items, size):
    return [items[i:i + size] for i in range(0, len(items), size)]


def encode_todo(built, videos):
    """Task ids whose video still needs encoding (same rules as psai_build encode)."""
    built, videos = Path(built), Path(videos)
    todo, missing = [], []
    for d in sorted((built / "tasks").iterdir()):
        p = d / "task.json"
        if not p.exists():
            continue
        v = json.loads(p.read_text(encoding="utf-8")).get("video") or {}
        if not v.get("source") or v.get("excluded"):
            continue
        if v.get("encoded") and (d / "video.mp4").exists() and (d / "change.npy").exists():
            continue
        (todo if (videos / f"{d.name}.mp4").exists() else missing).append(d.name)
    return todo, missing


TRAIN_FILES = ("task.json", "track.npz", "video.mp4", "change.npy")


def copy_training_data(src, dst, workers=32, progress=None):
    """Copy what training reads (manifest, splits, per-task files) from the volume to local disk."""
    src, dst = Path(src), Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for name in ("manifest.jsonl", "splits.json"):
        shutil.copyfile(src / name, dst / name)
    from concurrent.futures import ThreadPoolExecutor

    def listed(d):
        # One listing per task folder, many at once: one-by-one checks against the volume were slow on the GPU
        # containers (2026-12-23), and there are about 3,000 folders with 4 files each.
        (dst / "tasks" / d.name).mkdir(parents=True, exist_ok=True)
        names = {e.name for e in os.scandir(d)}
        return [(d / f, dst / "tasks" / d.name / f) for f in TRAIN_FILES if f in names]

    with os.scandir(src / "tasks") as it:
        dirs = [Path(e.path) for e in it if e.is_dir()]
    with ThreadPoolExecutor(workers) as ex:
        pairs = [p for ps in ex.map(listed, dirs) for p in ps]
    total = 0
    with ThreadPoolExecutor(workers) as ex:
        for i, n in enumerate(ex.map(lambda ab: (shutil.copyfile(*ab), ab[1].stat().st_size)[1], pairs), 1):
            total += n
            if progress and i % 2000 == 0:
                progress(i, len(pairs), total)
    return len(pairs), total


def stage_label_tasks(src, dst, ids, workers=32):
    """Copy the manifest and each chosen task's task.json and video.mp4 to local disk; labels/ stays a link to the
    volume, so answers and progress are saved there. On the H100 container, small reads from the volume ran at
    about 2 files a second (2026-12-23), and building a request reads many frames from the video."""
    from concurrent.futures import ThreadPoolExecutor
    src, dst = Path(src), Path(dst)
    t0 = time.time()
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src / "manifest.jsonl", dst / "manifest.jsonl")
    (src / "labels").mkdir(parents=True, exist_ok=True)
    if not (dst / "labels").exists():
        (dst / "labels").symlink_to(src / "labels", target_is_directory=True)
    pairs = []
    for tid in ids:
        (dst / "tasks" / tid).mkdir(parents=True, exist_ok=True)
        pairs += [(src / "tasks" / tid / f, dst / "tasks" / tid / f) for f in ("task.json", "video.mp4")]
    with ThreadPoolExecutor(workers) as ex:
        total = sum(ex.map(lambda ab: (shutil.copyfile(*ab), ab[1].stat().st_size)[1], pairs))
    return len(pairs), total, time.time() - t0


STAGES = ("eye", "controller", "dagger", "bridge")
JOB_NAMES =("preflight", "preflight_gpu", "download", "data", "encode", "verify", "label", "label_model", "train")


def start_args(job, body):
    """Check what the dashboard sent before starting a job. Returns (function name, kwargs, status job name)."""
    body = body or {}
    if job == "label":
        prov = body.get("provider", "nemotron")
        if prov not in ("nemotron", "nvidia"):
            raise ValueError("provider must be nemotron or nvidia")
        return "label", {"provider": prov}, "label"
    if job in ("label_local_pilot", "label_local"):
        try:
            budget = float(body.get("max_usd") or (3 if job == "label_local_pilot" else 10))
        except (TypeError, ValueError):
            raise ValueError("budget must be a number of dollars") from None
        if not 0 < budget <= 50:
            raise ValueError("budget must be between 0 and 50 dollars")
        thinking = body.get("thinking", "off")
        if thinking not in ("off", "low"):
            raise ValueError("thinking must be off or low")
        return "label_selfhost", {"limit": 100 if job == "label_local_pilot" else 0, "max_usd": budget,
                                  "thinking": thinking}, "label"
    if job in ("train", "train_smoke"):
        run = str(body.get("run") or "v1")
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", run):
            raise ValueError("run name: letters, digits, _ and - only")
        stages = str(body.get("stages") or " ".join(STAGES)).split()
        if not stages or any(s not in STAGES for s in stages):
            raise ValueError(f"stages must be from: {' '.join(STAGES)}")
        if job == "train_smoke":
            return "train_check", {"stages": " ".join(stages)}, "train"
        return "train", {"run": run, "stages": " ".join(stages)}, "train"
    if job in ("preflight", "preflight_gpu", "data"):
        return job, {}, job
    raise ValueError(f"unknown job {job}")


def clean(x):
    """Make data JSON-safe: non-finite floats become None."""
    if isinstance(x, float):
        return x if x == x and abs(x) != float("inf") else None
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    return x


def tail(path, n_bytes=65536):
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - n_bytes))
            return f.read().decode("utf-8", "replace")
    except OSError:
        return ""


# ======================================================================== job bookkeeping (in containers)
class Job:
    """Status file, log file, stop flag and call id of one running job."""

    def __init__(self, name, resources, register=True, **fields):
        import runstatus as R
        self.R, self.name, self.done = R, name, False
        self.lock = threading.RLock()            # the GPU sampler and log watcher threads share this object
        self.log_path = Path(VOL, "status", f"{name}.log")
        self.buf, self.t_flush, self.t_commit = [], time.time(), 0.0
        try:
            ctrl[f"stop:{name}"] = False
        except Exception:
            pass
        call = None
        if register:                             # a step run inside another job's container has no call of its own
            try:
                call = modal.current_function_call_id()
                ctrl[f"call:{name}"] = call
            except Exception:
                pass
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_path.write_text(f"== {name} started {time.ctime()}\n", encoding="utf-8")
        Path(VOL, "status", f"{name}.json").unlink(missing_ok=True)        # no fields left from the last run
        now = time.time()
        R.write_status(VOL, name, state="running", started=now, ended=None, error=None, detail="starting",
                       resources=resources, call_id=call, **fields)
        self.commit(force=True)
        threading.Thread(target=self._beat, daemon=True).start()

    def _beat(self, every=120):
        """Rewrite the status every 2 min so a long step (one encode wave, a model download) does not look like a
        dead container on the dashboard (seen 2026-12-23). A container that really dies stops beating."""
        while True:
            time.sleep(every)
            with self.lock:
                if self.done:
                    return
                try:
                    self.update()
                except Exception:
                    pass

    def __enter__(self):
        return self

    def __exit__(self, kind, err, tb):
        if err is not None and not self.done:
            self.log(f"FAILED: {kind.__name__}: {err}")
            self.finish("failed", error=f"{kind.__name__}: {str(err)[:500]}")
        elif not self.done:
            self.finish("done")
        return False

    def log(self, line):
        print(line, flush=True)
        with self.lock:
            self.buf.append(line)
            if len(self.buf) > 200 or time.time() - self.t_flush > 5:
                self.flush()

    def flush(self):
        with self.lock:
            if self.buf:
                with self.log_path.open("a", encoding="utf-8") as f:
                    f.write("\n".join(self.buf) + "\n")
                self.buf = []
            self.t_flush = time.time()

    def commit(self, force=False):
        if force or time.time() - self.t_commit > 30:
            try:
                vol.commit()
            except Exception as e:  # a busy volume just commits on the next try
                print(f"(volume commit later: {e})")
            self.t_commit = time.time()

    def update(self, **fields):
        with self.lock:
            self.flush()
            self.R.write_status(VOL, self.name, **fields)
            self.commit()

    def stop_requested(self):
        try:
            return bool(ctrl.get(f"stop:{self.name}", False))
        except Exception:
            return False

    def finish(self, state, **fields):
        with self.lock:
            self.done = True
            self.flush()
            self.R.write_status(VOL, self.name, state=state, ended=time.time(), **fields)
            self.commit(force=True)


def run_logged(job, cmd, env=None, kill_on_stop=True, every=20):
    """Run a command, streaming its output to the job log; the status detail shows the latest line."""
    p = subprocess.Popen(cmd, cwd=CODE, env=env or os.environ.copy(), stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, bufsize=1)
    halt = threading.Event()

    def watch():
        while not halt.wait(15):
            if kill_on_stop and job.stop_requested() and p.poll() is None:
                job.log("== stop requested: ending the process")
                p.terminate()
            job.commit()

    threading.Thread(target=watch, daemon=True).start()
    t_upd = 0.0
    for line in p.stdout:
        line = line.rstrip()
        job.log(line)
        if line.strip() and time.time() - t_upd > every:
            job.update(detail=line.strip()[:240])
            t_upd = time.time()
    rc = p.wait()
    halt.set()
    job.flush()
    return rc


# ======================================================================== data jobs
@app.function(image=image, secrets=[hf_secret], cpu=8, memory=8192, timeout=6 * 3600, **DATA)
def download(workers: int = 16):
    """PSAI videos (about 17 GB) and Qwen3-0.6B into the volume. Resumable: files already there are skipped."""
    setup()
    with Job("download", {"cpu": 8, "mem_gib": 8}) as job:
        have, total = _download_videos(job, workers)
        if job.stop_requested():
            return job.finish("stopped", detail=f"{have} of {total} videos")
        job.update(detail="Qwen3-0.6B")
        _get_qwen(job)
        state = "done" if have == total else "failed"
        job.finish(state, have=have, total=total, detail=f"{have} of {total} videos; Qwen3-0.6B ready",
                   error=None if state == "done" else f"{total - have} videos still missing; run again")
        return {"have": have, "total": total}


def _download_videos(job, workers):
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from huggingface_hub import HfApi, hf_hub_download
    dest = Path(VOL, "downloads", "psai", "videos")
    dest.mkdir(parents=True, exist_ok=True)
    files = [f for f in HfApi().list_repo_tree(VIDEOS_REPO, repo_type="dataset", path_in_repo="videos")
             if f.path.endswith(".mp4") and getattr(f, "size", None)]

    def have(f):
        p = dest / Path(f.path).name
        return p.exists() and p.stat().st_size == f.size

    tmp = Path("/tmp/psai_dl")
    for attempt in range(3):
        todo = [f for f in files if not have(f)]
        n_have = len(files) - len(todo)
        job.update(have=n_have, total=len(files), detail=f"pass {attempt + 1}: {len(todo)} videos to fetch")
        if not todo or job.stop_requested():
            break
        t0, got_b, got_n = time.time(), 0, 0

        def one(f):
            local = Path(hf_hub_download(VIDEOS_REPO, f.path, repo_type="dataset", local_dir=tmp))
            shutil.move(str(local), str(dest / local.name))        # local first: no file locks on the volume
            return f.size

        with ThreadPoolExecutor(workers) as ex:
            futs = [ex.submit(one, f) for f in todo]
            for fu in as_completed(futs):
                try:
                    got_b += fu.result()
                    got_n += 1
                except Exception as e:
                    job.log(f"  failed: {type(e).__name__}: {str(e)[:160]}")
                if got_n % 50 == 0:
                    rate = got_b / max(time.time() - t0, 1) / 1e6
                    job.update(have=n_have + got_n, detail=f"{n_have + got_n} of {len(files)} videos, {rate:.0f} MB/s")
                    if job.stop_requested():
                        for x in futs:
                            x.cancel()
    return sum(have(f) for f in files), len(files)


def _get_qwen(job):
    import get_qwen as GQ
    qdir = Path(VOL, "downloads", "qwen3-0.6b")
    digests = dict(line.split() for line in (qdir / "_lfs_digests.txt").read_text().splitlines() if line.strip())
    if all((qdir / n).exists() for n in GQ.FILES) and all(GQ.sha256(qdir / n) == d for n, d in digests.items()):
        job.log("Qwen3-0.6B already in the volume, digests match")
        return
    tmp = Path("/tmp/qwen")
    tmp.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(qdir / "_lfs_digests.txt", tmp / "_lfs_digests.txt")
    GQ.DEST = tmp
    try:
        GQ.main()
    except SystemExit as e:
        if e.code:
            raise RuntimeError("Qwen3-0.6B digest mismatch") from None
    for n in GQ.FILES:
        shutil.copyfile(tmp / n, qdir / n)
    job.log("Qwen3-0.6B copied to the volume")


def _encode_safe(args):
    from tools.psai_build import _encode_one
    try:
        tid, nf, secs, size = _encode_one(args)
        return {"tid": tid, "ok": True, "frames": nf, "seconds": secs, "bytes": size}
    except Exception as e:
        return {"tid": args[1], "ok": False, "error": f"{type(e).__name__}: {str(e)[:200]}"}


@app.function(image=image, cpu=ENC_CPU, memory=ENC_CPU * 2048, timeout=3 * 3600, max_containers=ENC_CONTAINERS,
              retries=1, **DATA)
def encode_chunk(ids: list) -> list:
    """Re-encode a batch of videos, one single-thread worker per core."""
    from concurrent.futures import ProcessPoolExecutor
    setup()
    out, src = Path(CODE, "data", "psai_built"), Path(CODE, "downloads", "psai", "videos")
    todo = []
    for tid in ids:
        if ctrl.get("stop:encode", False) or ctrl.get("stop:data", False):
            break
        d = out / "tasks" / tid
        if (d / "video.mp4").exists() and (d / "change.npy").exists() and \
                (json.loads((d / "task.json").read_text()).get("video") or {}).get("encoded"):
            continue                                   # done by an earlier try of this chunk
        todo.append((out, tid, src / f"{tid}.mp4", 1))
    with ProcessPoolExecutor(ENC_CPU) as ex:
        res = list(ex.map(_encode_safe, todo))
    vol.commit()
    return res


def _encode_all(parent=None):
    from tools.psai_build import write_manifest
    out, src = Path(CODE, "data", "psai_built"), Path(CODE, "downloads", "psai", "videos")
    todo, missing = encode_todo(out, src)
    parts = chunks(todo, ENC_CHUNK)
    job = Job("encode", {"cpu": ENC_CPU, "mem_gib": ENC_CPU * 2, "containers": min(ENC_CONTAINERS, len(parts) or 1)},
              register=False, total=len(todo), done=0, failed=0, missing_source=len(missing))
    with job:
        if missing:
            job.log(f"{len(missing)} tasks have no source video in the volume (first: {missing[:3]})")
        t0, done, failed, frames = time.time(), 0, 0, 0
        for res in encode_chunk.map(parts, order_outputs=False):
            for r in res:
                if r["ok"]:
                    done += 1
                    frames += r["frames"]
                else:
                    failed += 1
                    job.log(f"  {r['tid']}: {r['error']}")
            rate = done / max((time.time() - t0) / 60, 1e-6)
            job.update(done=done, failed=failed, videos_per_min=round(rate, 1),
                       eta_min=round((len(todo) - done - failed) / rate) if rate else None,
                       detail=f"{done} of {len(todo)} encoded, {failed} failed, {frames / 30 / 3600:.1f} video-h")
        try:
            vol.reload()
        except Exception as e:
            job.log(f"(reload: {e})")
        write_manifest(out)
        job.finish("done" if not failed else "failed", done=done, failed=failed,
                   detail=f"{done} encoded, {failed} failed, {len(missing)} without source",
                   error=f"{failed} videos failed to encode (see the log)" if failed else None)
        return done, failed


@app.function(image=image, cpu=16, memory=32768, timeout=2 * 3600, **DATA)
def verify():
    """tools/cloud/verify_encoded.py: every encoded video decodes, change maps match, loaders draw samples."""
    setup()
    with Job("verify", {"cpu": 16, "mem_gib": 32}) as job:
        rc = run_logged(job, [sys.executable, "-I", "tools/cloud/verify_encoded.py", "--workers", "30"])
        summary = next((ln for ln in tail(job.log_path, 20000).splitlines()[::-1] if " ok, " in ln), "")
        job.finish("done" if rc == 0 else "failed", detail=summary or f"exit code {rc}",
                   error=None if rc == 0 else f"verify_encoded exit code {rc}: {summary}")
        return rc


@app.function(image=image, secrets=[hf_secret], cpu=2, memory=4096, timeout=12 * 3600, **DATA)
def data(workers: int = 16, labels: bool = False, provider: str = "nemotron"):
    """Download -> encode (fanned out) -> manifest -> verify [-> labels]. Each step has its own status."""
    setup()
    with Job("data", {"cpu": 2, "mem_gib": 4}, labels=labels) as job:
        steps = [("download", lambda: download.remote(workers)), ("encode", lambda: _encode_all(job)),
                 ("verify", lambda: verify.remote())]
        if labels:
            steps.append(("label", lambda: label.remote(provider)))
        for name, fn in steps:
            if job.stop_requested():
                return job.finish("stopped", detail=f"stopped before {name}")
            job.update(detail=f"step: {name}")
            try:
                vol.reload()
            except Exception:
                pass
            fn()
            try:
                vol.reload()                               # see what the child container committed
            except Exception:
                pass
            st = json.loads(Path(VOL, "status", f"{name}.json").read_text())
            if st.get("state") != "done":
                return job.finish("failed", detail=f"{name} ended {st.get('state')}",
                                  error=f"{name}: {st.get('error') or st.get('state')}")
        job.finish("done", detail="all steps done")


# ======================================================================== labels
def _label_checks(job, out, provider, wait_min, tries, tid=None):
    """The model must read the two test screenshots (side + number) and answer one real task's first request
    well-formed. A screening outage or a model still starting is retried; two wrong readings fail. True if ok."""
    from vac.psai import label as L
    wrong, v = 0, {}
    for k in range(tries + 2):
        v = L.vision_check(provider, seed=k)
        job.log(f"vision check: {json.dumps(v)}")
        job.update(vision=v)
        if v.get("ok"):
            break
        if "error" not in v:                        # answered but wrong: one more try with new images
            wrong += 1
            if wrong >= 2:
                break
            continue
        job.update(detail=f"vision check could not run ({v['error'][:120]}); retry in {wait_min} min")
        if _sleep(job, wait_min * 60):
            job.finish("stopped")
            return False
    if not v.get("ok"):
        job.finish("failed", error=f"{provider} did not read the test images correctly: {v}")
        return False
    r = L.label_check(out, provider, tid=tid)
    job.log(f"label check: {json.dumps(r, ensure_ascii=False)}")
    job.update(label_check=r)
    if not r.get("ok"):
        job.finish("failed", error=f"first real request came back incomplete: {r}")
        return False
    return True


def _label_passes(job, out, provider, workers, limit, wait_min, idle_passes, ids=None):
    """Pass over the tasks until every one is answered; failed tasks are not cached, so the next pass retries
    them. ids: the task list picked beforehand (no rescan of every task file). Returns the number of passes, or
    None if the job ended (stopped or no progress)."""
    from types import SimpleNamespace
    import tools.psai_label as PL
    idle, n_pass = 0, 0
    while True:
        n_pass += 1
        job.update(detail=f"pass {n_pass}", passes=n_pass)
        counts = PL.cmd_send(SimpleNamespace(out=out, provider=provider, limit=limit, workers=workers, yes=True,
                                             ids=ids))
        job.log(f"pass {n_pass}: {counts}")
        left = counts.get("failed", 0) + counts.get("stopped", 0)
        if job.stop_requested():
            job.finish("stopped", detail=f"stopped in pass {n_pass}; {left} tasks unanswered (answers so far are "
                                         "kept and not sent again)")
            return None
        if not left:
            return n_pass
        idle = idle + 1 if not counts.get("sent") else 0
        if idle >= idle_passes:
            job.finish("failed", error=f"no progress in {idle} passes; {left} tasks unanswered")
            return None
        job.update(detail=f"pass {n_pass} left {left} tasks; next pass in {wait_min} min")
        if _sleep(job, wait_min * 60):
            job.finish("stopped")
            return None


@app.function(image=image, secrets=[nv_secret], cpu=4, memory=8192, timeout=24 * 3600, max_containers=1, **DATA)
def label(provider: str = "nemotron", workers: int = 24, limit: int = 0, wait_min: int = 10, idle_passes: int = 6,
          check: bool = True):
    """Label every eligible task through NVIDIA's API. First checks that the model sees images and that one real
    request comes back well-formed; then passes over the tasks until all are answered (failed ones are retried
    10 min later); then copies the answers into task.json. One container only: the 40 a minute cap is per key."""
    from types import SimpleNamespace
    setup()
    import tools.psai_label as PL
    out = Path(CODE, "data", "psai_built")
    with Job("label", {"cpu": 4, "mem_gib": 8}, provider=provider) as job:
        ids = PL.ids_to_label(out, limit)
        job.update(tasks_total=len(ids), detail=f"{len(ids)} tasks to label; checking the model first")
        if check and not _label_checks(job, out, provider, wait_min, idle_passes):
            return
        n_pass = _label_passes(job, out, provider, workers, limit, wait_min, idle_passes)
        if n_pass is None:
            return
        job.update(detail="copying answers into task.json")
        PL.cmd_apply(SimpleNamespace(out=out, provider=provider))
        job.finish("done", detail=f"all {len(ids)} tasks answered in {n_pass} passes; labels applied")


# ------------------------------------------------------------------------ self-hosted labels (Qwen4 on one H100)
def model_dir(model):
    return Path(VOL, "models", model.replace("/", "__"))


def project_cost(elapsed_s, labelling_s, done, total, hourly):
    """Spend so far and the projected total for the whole run, from the labelling rate measured so far."""
    spent = elapsed_s / 3600 * hourly
    if done <= 0 or labelling_s <= 0:
        return {"spent_usd": round(spent, 2), "projected_usd": None, "tasks_per_h": None}
    rate = done / (labelling_s / 3600)
    left_h = max(total - done, 0) / rate
    return {"spent_usd": round(spent, 2), "projected_usd": round(spent + left_h * hourly, 2),
            "tasks_per_h": round(rate), "hours_left": round(left_h, 2)}


@app.function(image=image, secrets=[hf_secret], cpu=4, memory=16384, timeout=3 * 3600, **DATA)
def get_label_model(model: str = LOCAL_MODEL):
    """Download the labelling model's files once into the volume (models/<org>__<name>). CPU only."""
    setup()
    dst = model_dir(model)
    with Job("label_model", {"cpu": 4, "mem_gib": 16}, model=model) as job:
        if (dst / ".complete").exists():
            return job.finish("done", detail=f"{model} already in the volume")
        from huggingface_hub import snapshot_download
        tmp = Path("/tmp/model")
        job.update(detail=f"downloading {model} from Hugging Face")
        t0 = time.time()
        snapshot_download(model, local_dir=tmp, max_workers=16)
        size = sum(f.stat().st_size for f in tmp.rglob("*") if f.is_file() and ".cache" not in f.parts)
        job.update(detail=f"downloaded {size / 1e9:.1f} GB in {time.time() - t0:.0f} s; copying to the volume")
        for f in tmp.rglob("*"):
            if f.is_file() and ".cache" not in f.relative_to(tmp).parts:
                target = dst / f.relative_to(tmp)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(f, target)
        (dst / ".complete").write_text(json.dumps({"model": model, "bytes": size, "time": time.time()}))
        job.finish("done", detail=f"{model}: {size / 1e9:.1f} GB in the volume")


def _serve(job, model, key, vllm_args):
    """Start vLLM on this container's GPU; stream its log into the job log. Returns (process, stats dict)."""
    import shlex
    cmd = ["vllm", "serve", str(model_dir(model)), "--served-model-name", model, "--trust-remote-code",
           "--host", "127.0.0.1", "--port", "8000", "--api-key", key, "--max-model-len", "65536",
           "--enable-prefix-caching", "--reasoning-parser", "qwen4", "--max-num-seqs", "128",
           "--gpu-memory-utilization", "0.92", "--limit-mm-per-prompt", json.dumps({"image": 64})]
    cmd += shlex.split(vllm_args)
    job.log("== " + " ".join(c if c != key else "<key>" for c in cmd))
    p = subprocess.Popen(cmd, cwd="/tmp", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    stats = {}

    def pump():
        for line in p.stdout:
            line = line.rstrip()
            if "throughput" in line.lower():
                stats["vllm"] = line[-220:]
            if any(t in line for t in QUIET):             # one line per request would bury the useful ones
                continue
            job.log("[vllm] " + line)

    threading.Thread(target=pump, daemon=True).start()
    return p, stats


QUIET = ('"POST /v1/chat/completions', "Received request", "Added request", "Finished request", '"GET /health')


def _local_post(key, model, body, timeout=120):
    import urllib.request
    req = urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions",
                                 data=json.dumps({"model": model, **body}).encode(),
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def pick_thinking_off(post, candidates):
    """First chat_template_kwargs that answers without reasoning text. post(kwargs) -> response dict or raises.
    Returns (kwargs or None, notes). None: none worked, so thinking stays on (more output, more cost)."""
    notes = []
    for kw in candidates:
        try:
            r = post(kw)
            m = r["choices"][0]["message"]
            reasoning = m.get("reasoning") or m.get("reasoning_content") or ""
            if "<think>" in (m.get("content") or ""):
                reasoning = reasoning or "<think> in content"
            notes.append(f"{json.dumps(kw)}: {len(reasoning)} chars of reasoning, "
                         f"{(r.get('usage') or {}).get('completion_tokens')} tokens out")
            if not reasoning:
                return kw, notes
        except Exception as e:
            notes.append(f"{json.dumps(kw)}: {type(e).__name__}: {str(e)[:160]}")
    return None, notes


def _wait_healthy(p, key, minutes=40, should_stop=lambda: False):
    import urllib.request
    end = time.time() + minutes * 60
    while time.time() < end:
        if p.poll() is not None or should_stop():
            return False
        try:
            req = urllib.request.Request("http://127.0.0.1:8000/health", headers={"Authorization": f"Bearer {key}"})
            with urllib.request.urlopen(req, timeout=5) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(5)
    return False


LOCAL_HOURLY = RATES_H100 + LOCAL_CPU * 0.0472 + LOCAL_MEM_GIB * 0.008


@app.function(image=vllm_image, gpu=LOCAL_GPU, cpu=LOCAL_CPU, memory=LOCAL_MEM_GIB * 1024, timeout=6 * 3600,
              max_containers=1, **DATA)
def label_local(limit: int = 100, workers: int = 64, thinking: str = "off", max_usd: float = 10.0,
                model: str = LOCAL_MODEL, vllm_args: str = "", ids: list = None, all_ids: list = None):
    """Label with a model served on this container's GPU (default Qwen4-35B-A3B FP8 on one H100). limit=100 is the
    pilot: it measures speed and quality and projects the full run's cost; limit=0 labels everything. Spending
    stops at max_usd (GPU, CPU and memory time at list price): answers so far are kept and a later run continues
    from them. ids / all_ids: the tasks to label and all eligible tasks, picked by label_selfhost on a CPU
    container. Scanning ~3,000 task files from the volume took over 15 min here (2026-12-23), billed at H100 rates.
    vLLM starts first, so the model loads while the rest is prepared. Returns "apply" when a full run has answered
    every task: label_selfhost then copies the answers into task.json on a CPU container."""
    import secrets as pysecrets
    setup()
    out = Path(CODE, "data", "psai_built")
    t0 = time.time()
    res = {"gpu": LOCAL_GPU + ":1" if ":" not in LOCAL_GPU else LOCAL_GPU, "cpu": LOCAL_CPU, "mem_gib": LOCAL_MEM_GIB}
    with Job("label", res, provider="local", model=model, max_usd=max_usd, pilot=bool(limit)) as job:
        if not (model_dir(model) / ".complete").exists():
            return job.finish("failed", error=f"{model} is not in the volume: run get_label_model first")
        key = pysecrets.token_urlsafe(24)
        os.environ.update(VAC_LOCAL_KEY=key, VAC_LOCAL_MODEL=model, VAC_LOCAL_THINKING=thinking,
                          VAC_LOCAL_URL="http://127.0.0.1:8000/v1/chat/completions")
        job.update(detail=f"starting vLLM with {model}")
        p, stats = _serve(job, model, key, vllm_args)
        halt = threading.Event()
        t_lab = [None]
        prog = out / "labels" / "progress_local.jsonl"
        n = {"todo": 0, "todo_all": 0}                    # filled in below, while vLLM loads

        def count_done():
            return sum(1 for r in R_read_jsonl(prog) if r.get("status") == "sent" and r.get("time", 0) >= t_lab[0])

        def guard():          # budget cap (start-up time counts too) and cost projection, every 30 s
            while not halt.wait(30):
                lab_s = time.time() - t_lab[0] if t_lab[0] else 0
                done = count_done() if t_lab[0] else 0
                pr = project_cost(time.time() - t0, lab_s, done, n["todo"], LOCAL_HOURLY)
                full = project_cost(time.time() - t0, lab_s, done, n["todo_all"], LOCAL_HOURLY)
                job.update(spend=pr, full_run_projection=full.get("projected_usd"), vllm_stats=stats.get("vllm"))
                if pr["spent_usd"] >= max_usd and not job.stop_requested():
                    job.log(f"== budget reached: ${pr['spent_usd']} of ${max_usd}; stopping new requests")
                    ctrl["stop:label"] = True
                    job.update(budget_hit=True)

        threading.Thread(target=guard, daemon=True).start()
        try:
            if ids is None:                               # started on its own: scan here (slow on this machine)
                all_ids, ids = pick_label_ids(out, limit)
            all_ids = all_ids or ids
            answered = {r["tid"] for r in R_read_jsonl(prog) if r.get("status") == "sent"}   # kept, not sent again
            n_tasks = len(ids)
            n.update(todo=len(set(ids) - answered), todo_all=len(set(all_ids) - answered))
            job.update(tasks_total=n_tasks, detail=f"vLLM loading {model}; {n['todo']} of {n_tasks} tasks still to "
                                                    "label")
            if not n["todo"]:
                return job.finish("done", detail=f"all {n_tasks} tasks already answered; nothing to send")
            todo_ids = [t for t in ids if t not in answered]
            nf, nb, secs = stage_label_tasks(out, "/tmp/label_tasks", todo_ids)
            job.log(f"copied {nf} files ({nb / 2 ** 30:.1f} GiB) of {len(todo_ids)} tasks to local disk in {secs:.0f} s")
            lout = Path("/tmp/label_tasks")               # labelling reads here; labels/ links to the volume
            if not _wait_healthy(p, key, should_stop=job.stop_requested):
                if job.stop_requested():
                    return job.finish("stopped", detail="stopped while vLLM was starting")
                return job.finish("failed", error="vLLM did not start; see the log")
            job.log(f"vLLM ready after {time.time() - t0:.0f} s")
            if thinking == "off":
                from vac.psai import label as L
                ask = {"messages": [{"role": "user", "content": "What is 17 + 25? Reply with the number only."}],
                       "max_tokens": 400}
                kw, notes = pick_thinking_off(lambda k: _local_post(key, model, dict(ask, chat_template_kwargs=k)),
                                              L.THINKING_OFF)
                for note in notes:
                    job.log("thinking switch " + note)
                if kw is None:
                    job.log("== thinking could not be switched off: answers will cost about 3x more output time")
                os.environ["VAC_LOCAL_KWARGS"] = json.dumps(kw or L.THINKING_OFF[0])
                job.update(thinking_off=kw is not None)
            if not _label_checks(job, lout, "local", wait_min=1, tries=2, tid=todo_ids[0]):
                return
            if job.stop_requested():
                return job.finish("stopped", detail="stopped before labelling began")
            t_lab[0] = time.time()
            n_pass = _label_passes(job, lout, "local", workers, limit, wait_min=1, idle_passes=3, ids=todo_ids)
            halt.set()
            done = count_done()
            full = project_cost(time.time() - t0, time.time() - t_lab[0], done, n["todo_all"], LOCAL_HOURLY)
            job.log(f"measured: {done} tasks in {(time.time() - t_lab[0]) / 60:.1f} min of labelling; "
                    f"whole run projected at ${full.get('projected_usd')} (this pilot fills the GPU less than a full "
                    "run, so the real figure should be lower)")
            if n_pass is None:
                return
            if limit:
                return job.finish("done", full_run_projection=full.get("projected_usd"),
                                  detail=f"pilot: {done} tasks answered; full run projected at about "
                                         f"${full.get('projected_usd')} (answers kept; check them, then run limit=0)")
            job.finish("done", detail=f"all {n_tasks} tasks answered in {n_pass} passes; copying the answers into "
                                      "task.json on a CPU container")
            return "apply"
        finally:
            halt.set()
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(60)
                except subprocess.TimeoutExpired:
                    p.kill()


def R_read_jsonl(p):
    """Rows of a JSON-lines file; a half-written last line is skipped."""
    rows = []
    try:
        with open(p, encoding="utf-8") as f:
            for line in f:
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    pass
    except OSError:
        pass
    return rows


def pick_label_ids(out, limit):
    """(all eligible task ids, the ids to label now). The first `limit` eligible tasks, in manifest order, are the
    pilot's (the same tasks ids_to_label(out, limit) picks). Raises SystemExit if too few tasks have video."""
    import tools.psai_label as PL
    all_ids = PL.ids_to_label(out, 0)
    if limit and len(all_ids) < limit:
        raise SystemExit(f"Only {len(all_ids)} eligible non-login tasks with video. Encode more before labeling.")
    return all_ids, (all_ids[:limit] if limit else all_ids)


@app.function(image=image, cpu=2, memory=4096, timeout=8 * 3600, **DATA)
def label_selfhost(limit: int = 100, workers: int = 64, thinking: str = "off", max_usd: float = 10.0,
                   model: str = LOCAL_MODEL, vllm_args: str = ""):
    """One button, with every slow file step on this cheap CPU container: fetch the model into the volume if
    needed, pick the tasks (reads every task file), label on the GPU, then (full run) copy the answers into
    task.json."""
    from types import SimpleNamespace
    setup()
    import runstatus as R
    import tools.psai_label as PL
    out = Path(CODE, "data", "psai_built")
    if not model_dir(model).joinpath(".complete").exists():
        get_label_model.remote(model)
        try:
            vol.reload()
        except Exception:
            pass
        if not model_dir(model).joinpath(".complete").exists():
            raise RuntimeError(f"{model} download did not finish; see the label_model log")
    Path(VOL, "status", "label.json").unlink(missing_ok=True)          # no fields left from the last run
    R.write_status(VOL, "label", state="running", started=time.time(), ended=None, error=None, provider="local",
                   model=model, max_usd=max_usd, pilot=bool(limit), detail="picking tasks on a CPU container")
    vol.commit()
    t = time.time()
    try:
        all_ids, ids = pick_label_ids(out, limit)
    except SystemExit as e:
        R.write_status(VOL, "label", state="failed", ended=time.time(), error=str(e), detail="no tasks to label")
        vol.commit()
        return
    print(f"picked {len(ids)} of {len(all_ids)} eligible tasks in {time.time() - t:.0f} s", flush=True)
    if ctrl.get("stop:label", False):                # label_local's Job would reset the flag, so check it here
        R.write_status(VOL, "label", state="stopped", ended=time.time(), detail="stopped while picking tasks")
        vol.commit()
        return
    result = label_local.remote(limit, workers, thinking, max_usd, model, vllm_args, ids=ids, all_ids=all_ids)
    if result != "apply":
        return result
    try:
        vol.reload()                     # the answers label_local wrote
    except Exception:
        pass
    R.write_status(VOL, "label", detail="copying the answers into task.json on a CPU container")
    vol.commit()
    PL.cmd_apply(SimpleNamespace(out=out, provider="local"))
    R.write_status(VOL, "label", detail=f"all {len(ids)} tasks answered; labels applied", applied=True)
    vol.commit()


def _sleep(job, secs):
    """Sleep, but wake for a stop request. True if stopped."""
    end = time.time() + secs
    while time.time() < end:
        if job.stop_requested():
            return True
        time.sleep(min(30, max(0.0, end - time.time())))
    return False


# ======================================================================== training
def _cpu_times():
    """(busy, total) jiffies from /proc/stat, or None where it is not readable."""
    try:
        with open("/proc/stat") as f:
            v = [int(x) for x in f.readline().split()[1:]]
        idle = v[3] + (v[4] if len(v) > 4 else 0)
        return sum(v) - idle, sum(v)
    except Exception:
        return None


def _gpu_sampler(job, halt, every=30):
    path = Path(VOL, "status", "gpu.jsonl")
    q = "index,utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu"
    prev = _cpu_times()
    while not halt.wait(every):
        try:
            txt = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=20).stdout
            t = round(time.time(), 1)
            now = _cpu_times()
            cpu = (round(100 * (now[0] - prev[0]) / max(now[1] - prev[1], 1), 1)
                   if now and prev else None)                 # whole-machine CPU busy %, since the last sample
            prev = now
            rows = []
            for line in txt.strip().splitlines():
                i, u, mu, mt, pw, tc = [x.strip() for x in line.split(",")]
                rows.append(json.dumps({"time": t, "index": int(i), "util": float(u), "mem_used": float(mu),
                                        "mem_total": float(mt), "power": float(pw), "temp": float(tc),
                                        "cpu": cpu}))
            with path.open("a", encoding="utf-8") as f:
                f.write("\n".join(rows) + "\n")
        except Exception as e:
            print(f"(gpu sample: {e})")
        job.update()


def _train(run, stages, smoke, gpus, cpu, mem, smoke_steps=30):
    setup(local_data="/tmp/vacdata")
    with Job("train", {"gpu": f"{TRAIN_GPU}:{gpus}", "cpu": cpu, "mem_gib": mem}, run="smoke" if smoke else run,
             stages=stages, smoke=smoke) as job:
        try:
            ctrl["stop:train"] = False
        except Exception:
            pass
        job.update(detail="copying the training data to local disk")
        t0 = time.time()
        n, size = copy_training_data(Path(VOL, "data", "psai_built"), Path("/tmp/vacdata", "psai_built"),
                                     progress=lambda i, m, b: job.update(detail=f"copying data: {i} of {m} files"))
        job.log(f"copied {n} files, {size / 1e9:.1f} GB in {time.time() - t0:.0f} s")
        Path(VOL, "status", "gpu.jsonl").write_text("")
        halt = threading.Event()
        threading.Thread(target=_gpu_sampler, args=(job, halt, 5 if smoke else 30), daemon=True).start()
        env = dict(os.environ, RUN=run, STAGES=stages, SMOKE="1" if smoke else "0", GPUS=str(gpus),
                   WORKERS=str(max(2, min(10, 2 * cpu // gpus - 2))), VAC_CONTROL_DICT=CONTROL,
                   SMOKE_STEPS=str(smoke_steps))
        rc = run_logged(job, ["bash", "tools/cloud/train_all.sh"], env, kill_on_stop=False)
        halt.set()
        stopped = bool(ctrl.get("stop:train", False))
        state = "done" if rc == 0 else ("stopped" if stopped else "failed")
        job.finish(state, detail=f"train_all.sh exit code {rc}" + (" (stopped on request)" if stopped else ""),
                   error=None if state != "failed" else f"train_all.sh exit code {rc}; see the log")
        return rc


@app.function(image=image, gpu=f"{TRAIN_GPU}:{TRAIN_GPUS}", cpu=TRAIN_CPU, memory=TRAIN_MEM_GIB * 1024,
              timeout=24 * 3600, **DATA)
def train(run: str = "v1", stages: str = "eye controller dagger bridge"):
    """The real run. Each stage resumes from runs/<run>_<stage>/last.pt, so starting it again continues."""
    return _train(run, stages, False, TRAIN_GPUS, TRAIN_CPU, TRAIN_MEM_GIB)


@app.function(image=image, gpu=f"{TRAIN_GPU}:{CHECK_GPUS}", cpu=CHECK_CPU, memory=CHECK_MEM_GIB * 1024,
              timeout=24 * 3600, **DATA)
def train_small(run: str = "v1", stages: str = "eye controller dagger bridge"):
    """The real run on 2 H100s. train_all.sh sizes each stage in samples, so the cost is about the same as on 8
    GPUs, but each stage gets 4 times the optimizer steps (the planned sizes give the controller 98 steps on 8 GPUs,
    391 on 2) and takes about 4 times as long (about 2.5 h for the planned sizes)."""
    return _train(run, stages, False, CHECK_GPUS, CHECK_CPU, CHECK_MEM_GIB)


@app.function(image=image, gpu=f"{TRAIN_GPU}:{CHECK_GPUS}", cpu=CHECK_CPU, memory=CHECK_MEM_GIB * 1024,
              timeout=3 * 3600, **DATA)
def train_check(stages: str = "eye controller dagger bridge", steps: int = 30):
    """SMOKE=1: 30 steps of every stage on 2 GPUs (NCCL, memory, throughput, the full Qwen on GPU). More steps
    give the GPU/CPU sampler (every 5 s here) time to measure a stage."""
    return _train("smoke", stages, True, CHECK_GPUS, CHECK_CPU, CHECK_MEM_GIB, smoke_steps=steps)


# ======================================================================== checks
@app.function(image=image, secrets=[hf_secret, nv_secret], cpu=4, memory=8192, timeout=3600, **DATA)
def preflight(provider: str = "nemotron", real_request: bool = True):
    """Checks before spending money. Each check is ok, failed, or skipped (with the reason)."""
    setup()
    out = Path(CODE, "data", "psai_built")
    checks = []

    def add(name, ok, detail):
        checks.append({"check": name, "ok": ok, "detail": str(detail)[:600]})
        print(f"[{'ok' if ok else ('skipped' if ok is None else 'FAILED')}] {name}: {detail}", flush=True)

    with Job("preflight", {"cpu": 4, "mem_gib": 8}) as job:
        def attempt(name, fn):
            try:
                ok, detail = fn()
            except Exception as e:
                ok, detail = False, f"{type(e).__name__}: {e}"
            add(name, ok, detail)
            job.update(checks=checks, detail=f"{name} checked")

        def volume():
            p = Path(VOL, "status", "probe.txt")
            p.write_text("ok")
            return p.read_text() == "ok", "the volume is mounted and writable"

        def layout():
            m = out / "manifest.jsonl"
            if not m.exists():
                return False, "no data/psai_built/manifest.jsonl: run the upload step"
            rows = [json.loads(x) for x in m.read_text(encoding="utf-8").splitlines()]
            w = Path(CODE, "weights", "levjepa_vit-b.pt")
            q = Path(CODE, "downloads", "qwen3-0.6b", "_lfs_digests.txt")
            vids = len(list(Path(CODE, "downloads", "psai", "videos").glob("*.mp4")))
            ok = w.exists() and q.exists() and (out / "splits.json").exists()
            return ok, (f"{len(rows)} tasks, {sum(r['encoded'] for r in rows)} encoded, "
                        f"{sum(r['labelled'] for r in rows)} labelled; ViT-B weights {'yes' if w.exists() else 'MISSING'}; "
                        f"Qwen digests {'yes' if q.exists() else 'MISSING'}; {vids} source videos in the volume")

        def software():
            import av
            import torch
            av.codec.Codec("libx264", "w")
            shm = shutil.disk_usage("/dev/shm").total / 2 ** 30
            tmp = shutil.disk_usage("/tmp").free / 2 ** 30
            return True, f"torch {torch.__version__}, av {av.__version__} with libx264, /dev/shm {shm:.0f} GiB, /tmp {tmp:.0f} GiB free"

        def hugging_face():
            from huggingface_hub import HfApi
            n = sum(1 for f in HfApi().list_repo_tree(VIDEOS_REPO, repo_type="dataset", path_in_repo="videos")
                    if f.path.endswith(".mp4"))
            tok = "token set" if os.environ.get("HF_TOKEN") else "NO HF_TOKEN (anonymous, slower)"
            return n > 3000, f"{n} videos listed; {tok}"

        def nvidia_ping():
            from vac.psai import label as L
            ans, usage = L.ping(provider)
            return ans == {"ok": True}, f"{L.provider_conf(provider)['model']} answered {ans} in {usage.get('seconds')} s"

        def nvidia_vision():
            from vac.psai import label as L
            v = L.vision_check(provider)
            return v.get("ok"), json.dumps(v)

        def nvidia_label():
            from vac.psai import label as L
            if not real_request:
                return None, "skipped (real_request=False)"
            r = L.label_check(out, provider)
            if r.get("error", "").startswith("no encoded task"):
                return None, "no encoded task in the volume yet; run it again after the data job"
            return r.get("ok"), json.dumps(r, ensure_ascii=False)

        def encode_one():
            vids = sorted(Path(CODE, "downloads", "psai", "videos").glob("*.mp4"), key=lambda p: p.stat().st_size)
            if not vids:
                return None, "no source videos in the volume yet"
            from vac.psai.video import FrameReader, reencode
            t0 = time.time()
            ch = reencode(vids[0], Path("/tmp/probe.mp4"), threads=1)
            r = FrameReader(Path("/tmp/probe.mp4"))
            x = r.read(0, 1)
            r.close()
            ok = len(ch) > 0 and tuple(x.shape[1:]) == (720, 1280, 3)
            return ok, f"{vids[0].name}: {len(ch)} frames in {time.time() - t0:.1f} s, frame {tuple(x.shape[1:])}"

        def loaders():
            rows = [json.loads(x) for x in (out / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
            if sum(r["encoded"] and (out / "tasks" / r["id"] / "video.mp4").exists() for r in rows) < 4:
                return None, "fewer than 4 encoded tasks in the volume yet"
            import torch
            from vac.psai.dataset import ControlWindows, EyeClips
            msg = []
            for cls in (EyeClips, ControlWindows):
                ds = cls(out)
                s = ds[0]
                assert all(torch.isfinite(v.float()).all() for v in s.values() if isinstance(v, torch.Tensor))
                msg.append(f"{cls.__name__} {len(ds.tasks)} tasks")
            return True, ", ".join(msg) + ": samples finite"

        for name, fn in [("volume", volume), ("data layout", layout), ("software", software),
                         ("Hugging Face", hugging_face), (f"{provider} ping", nvidia_ping),
                         (f"{provider} sees images", nvidia_vision), (f"{provider} real labelling request", nvidia_label),
                         ("encode one video", encode_one), ("data loaders", loaders)]:
            attempt(name, fn)
        bad = [c["check"] for c in checks if c["ok"] is False]
        job.finish("failed" if bad else "done", checks=checks,
                   detail=f"{sum(c['ok'] is True for c in checks)} ok, {len(bad)} failed, "
                          f"{sum(c['ok'] is None for c in checks)} skipped",
                   error=f"failed: {', '.join(bad)}" if bad else None)
        return checks


NCCL_TEST = r'''
import os, time, torch, torch.distributed as dist
dist.init_process_group("nccl"); r = dist.get_rank(); torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
n = dist.get_world_size()
x = torch.full((256 * 2**20,), float(r + 1), device="cuda")            # 1 GiB of float32, rank r holds r+1
dist.all_reduce(x); torch.cuda.synchronize()
ok = abs(x[0].item() - n * (n + 1) / 2) < 1e-3 and abs(x[-1].item() - n * (n + 1) / 2) < 1e-3
y = torch.ones(256 * 2**20, device="cuda")
t0 = time.time()
for _ in range(5): dist.all_reduce(y)
torch.cuda.synchronize(); dt = (time.time() - t0) / 5
if r == 0: print(f"NCCL all_reduce over {n} GPUs: {'ok' if ok else 'WRONG SUM'}; 1 GiB in {dt*1000:.0f} ms "
                 f"({2*(n-1)/n/dt:.0f} GiB/s bus bandwidth)")
dist.destroy_process_group()
raise SystemExit(0 if ok else 1)
'''


@app.function(image=image, gpu=f"{TRAIN_GPU}:{CHECK_GPUS}", cpu=CHECK_CPU, memory=CHECK_MEM_GIB * 1024,
              timeout=1800, **DATA)
def preflight_gpu():
    """check_vm.py (CUDA, bf16 matmul, codecs, disk) and an NCCL all-reduce across the GPUs."""
    setup()
    with Job("preflight_gpu", {"gpu": f"{TRAIN_GPU}:{CHECK_GPUS}", "cpu": CHECK_CPU, "mem_gib": CHECK_MEM_GIB}) as job:
        rc1 = run_logged(job, [sys.executable, "-I", "tools/cloud/check_vm.py"])
        Path("/tmp/nccl_test.py").write_text(NCCL_TEST)
        rc2 = run_logged(job, ["torchrun", "--standalone", f"--nproc_per_node={CHECK_GPUS}", "/tmp/nccl_test.py"])
        shm = shutil.disk_usage("/dev/shm").total / 2 ** 30
        job.log(f"/dev/shm {shm:.0f} GiB")
        ok = rc1 == 0 and rc2 == 0
        job.finish("done" if ok else "failed", detail=f"check_vm exit {rc1}, NCCL exit {rc2}, /dev/shm {shm:.0f} GiB",
                   error=None if ok else "a GPU check failed; see the log")
        return ok


# ======================================================================== dashboard and status
def _concurrent(f):
    c = getattr(modal, "concurrent", None)
    return c(max_inputs=20)(f) if c else f


@app.function(image=web_image, secrets=[dash_secret], cpu=1, memory=1024, **DATA)
@_concurrent
@modal.asgi_app()
def dashboard():
    from fastapi import FastAPI, Request
    from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, Response
    sys.path.insert(0, f"{CODE}/tools/cloud")
    import runstatus as R

    web = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    password = os.environ.get("DASH_PASSWORD", "")
    lock, last = threading.Lock(), [0.0]

    @web.middleware("http")
    async def guard(request: Request, call_next):
        if not R.check_basic_auth(request.headers.get("authorization"), password):
            return Response("Sign in with any user name and the dashboard password.", status_code=401,
                            headers={"WWW-Authenticate": 'Basic realm="vac", charset="UTF-8"'})
        if request.method == "POST" and request.headers.get("x-requested-by") != "vac-dashboard":
            return JSONResponse({"message": "missing X-Requested-By header"}, status_code=403)
        resp = await call_next(request)
        resp.headers["Cache-Control"] = "no-store"
        resp.headers["X-Frame-Options"] = "DENY"
        return resp

    def fresh():
        with lock:
            if time.time() - last[0] > 8:
                try:
                    vol.reload()
                except Exception:
                    pass
                last[0] = time.time()

    @web.get("/", response_class=HTMLResponse)
    def page():
        return Path(f"{CODE}/tools/cloud/dashboard.html").read_text(encoding="utf-8")

    @web.get("/api/status")
    def status():
        fresh()
        d = R.collect(VOL)
        for j in d["jobs"]:
            try:
                j["stop_requested"] = bool(ctrl.get(f"stop:{j['job']}", False))
            except Exception:
                j["stop_requested"] = None
        return JSONResponse(clean(d))

    @web.get("/api/log/{job}", response_class=PlainTextResponse)
    def log(job: str):
        if job not in JOB_NAMES:
            return PlainTextResponse("unknown job", status_code=404)
        fresh()
        return tail(Path(VOL, "status", f"{job}.log"))

    @web.post("/api/stop/{job}")
    def stop(job: str):
        if job not in JOB_NAMES:
            return JSONResponse({"message": "unknown job"}, status_code=404)
        ctrl[f"stop:{job}"] = True
        if job == "data":
            for k in ("download", "encode", "verify", "label"):
                ctrl[f"stop:{k}"] = True
        return {"message": f"stop requested for {job}: it saves and ends at its next check (training: within "
                           f"10 steps; labels: after the requests in flight)"}

    @web.post("/api/cancel/{job}")
    def cancel(job: str):
        if job not in JOB_NAMES:
            return JSONResponse({"message": "unknown job"}, status_code=404)
        names = [job] + (["download", "encode", "verify", "label"] if job == "data" else [])
        done = []
        for name in names:
            ctrl[f"stop:{name}"] = True
            call = ctrl.get(f"call:{name}")
            st = R.read_json(Path(VOL, "status", f"{name}.json"), {}) or {}
            if call and st.get("state") == "running":
                try:
                    modal.FunctionCall.from_id(call).cancel()
                except Exception as e:
                    return JSONResponse({"message": f"cancel {name} failed: {e}"}, status_code=500)
                R.write_status(VOL, name, state="cancelled", ended=time.time(), detail="cancelled from the dashboard")
                done.append(name)
        try:
            vol.commit()
        except Exception:
            pass
        return {"message": f"cancelled: {', '.join(done) or 'nothing was running'}"}

    @web.post("/api/start/{job}")
    async def start(job: str, request: Request):
        try:
            fname, kwargs, sname = start_args(job, await request.json())
        except ValueError as e:
            return JSONResponse({"message": str(e)}, status_code=400)
        fresh()
        st = R.read_json(Path(VOL, "status", f"{sname}.json"), {}) or {}
        if st.get("state") == "running" and time.time() - st.get("updated", 0) < R.STALE_MIN * 60:
            return JSONResponse({"message": f"{sname} is already running"}, status_code=409)
        ctrl[f"stop:{sname}"] = False                # a stop left from the last run must not stop this one
        fc = modal.Function.from_name(APP, fname).spawn(**kwargs)
        ctrl[f"call:{sname}"] = fc.object_id
        return {"message": f"started {fname} {kwargs or ''}".strip()}

    return web


@app.function(image=web_image, cpu=1, memory=1024, **DATA)
def status_json():
    sys.path.insert(0, f"{CODE}/tools/cloud")
    import runstatus as R
    try:
        vol.reload()          # a warm container otherwise keeps its old view of the volume (seen 2026-12-23)
    except Exception:
        pass
    return clean(R.collect(VOL))


# ======================================================================== laptop side
@app.local_entrypoint()
def upload(force: bool = False, weights: bool = True):
    """Copy the built task files (allowlist from pack.training_files: no events, screenshots or caches), the
    ViT-B weights and the Qwen digests into the volume. Refuses to overwrite task files already there unless
    --force (labels applied on Modal live in those files)."""
    sys.path.insert(0, str(LOCAL_ROOT))
    from tools.cloud.pack import training_files
    try:
        there = any(e.path.endswith("manifest.jsonl") for e in vol.listdir("/data/psai_built"))
    except Exception:
        there = False
    if there and not force:
        print("The volume already has data/psai_built. Add --force to overwrite its task files "
              "(this loses labels applied on Modal).")
        return
    files = list(training_files(LOCAL_ROOT))
    extra = [LOCAL_ROOT / "downloads" / "qwen3-0.6b" / "_lfs_digests.txt"]
    if weights:
        extra.append(LOCAL_ROOT / "weights" / "levjepa_vit-b.pt")
    size = sum(p.stat().st_size for p in files + extra)
    print(f"uploading {len(files)} task files and {len(extra)} others, {size / 1e6:.0f} MB")
    t0 = time.time()
    with vol.batch_upload(force=True) as b:
        for p in files + extra:
            b.put_file(str(p), "/" + p.relative_to(LOCAL_ROOT).as_posix())
    print(f"done in {time.time() - t0:.0f} s")


@app.local_entrypoint()
def status():
    """Print what the dashboard shows: jobs, alerts, progress."""
    d = status_json.remote()
    print(f"spend so far about ${d['cost_usd']}")
    for j in d["jobs"]:
        print(f"  {j['job']:<14} {j.get('state', '?'):<9} {j.get('detail', '')[:100]}")
    for a in d["alerts"]:
        print(f"  [{a['level']}] {a['message']}")
    for p, s in d["labels"].items():
        print(f"  labels {p}: {s['tasks_done']} tasks, coverage {s['coverage']}, {s['tasks_failed']} failed, "
              f"ETA {s['eta_min']} min")
    for r in d["runs"][:4]:
        print(f"  run {r['run']}: step {r['step']}/{r['total_steps']}, loss {r['latest'].get('loss')}, "
              f"ETA {r['eta_h']} h")


@app.local_entrypoint()
def fetch(run: str = "v1"):
    """Copy runs/<run>_*/ weights and logs (not last.pt) to runs/modal/ on the laptop."""
    keep = ("eye.pt", "controller.pt", "bridge.pt", "diagnostic_bridge.pt", "log.jsonl", "args.json")
    for e in vol.listdir("/runs"):
        name = Path(e.path).name
        if not name.startswith(f"{run}_"):
            continue
        for f in vol.listdir(f"/runs/{name}"):
            fname = Path(f.path).name
            if fname not in keep:
                continue
            dst = LOCAL_ROOT / "runs" / "modal" / name / fname
            dst.parent.mkdir(parents=True, exist_ok=True)
            with dst.open("wb") as out:
                for chunk in vol.read_file(f"/runs/{name}/{fname}"):
                    out.write(chunk)
            print(f"  {dst.relative_to(LOCAL_ROOT)} {dst.stat().st_size / 1e6:.1f} MB")
