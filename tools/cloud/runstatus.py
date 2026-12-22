"""Run status for the Modal dashboard.

Every Modal job writes small files on the shared volume:
  status/<job>.json                         state, start/update times, resources, job-specific counters
  status/gpu.jsonl                          one line per GPU sample during training
  data/psai_built/labels/progress_<p>.jsonl one line per labelled task (tools/psai_label.py)
  runs/<run>/args.json, log.jsonl           written by vac/trainutil.py
This module turns them into progress, ETAs, curves, cost estimates and alerts. It has no Modal dependency, so it is
tested offline (tests/test_runstatus.py).
"""
from __future__ import annotations

import base64
import hmac
import json
import math
import os
import time
from pathlib import Path

# USD, from modal.com/pricing on 2026-12-22 (per-second rates x 3600). CPU is per physical core.
RATES = {"cpu_core_h": 0.0472, "gib_h": 0.0080, "H100": 4.29, "H100!": 4.29, "H200": 4.99, "B200": 7.49,
         "A100-80GB": 2.69, "A100": 2.19}
STALE_MIN = 15          # a running job that has not updated its status for this long is flagged


# ------------------------------------------------------------------ files
def read_json(p, default=None):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def read_jsonl(p, tail=None):
    try:
        lines = Path(p).read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    if tail:
        lines = lines[-tail:]
    out = []
    for line in lines:
        try:
            out.append(json.loads(line))
        except ValueError:      # a line being written right now
            pass
    return out


def write_status(root, job, **fields):
    """Merge fields into status/<job>.json (atomic replace). Keeps 'started' and other earlier fields."""
    p = Path(root) / "status" / f"{job}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    s = read_json(p, {}) or {}
    s.update(fields, job=job, updated=time.time())
    s.setdefault("started", s["updated"])
    tmp = p.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(s), encoding="utf-8")
    tmp.replace(p)
    return s


def append_jsonl(p, rec):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def downsample(points, n=300):
    if len(points) <= n:
        return points
    step = len(points) / n
    return [points[int(i * step)] for i in range(n)] + [points[-1]]


def chunks(items, size):
    return [items[i:i + size] for i in range(0, len(items), size)]


def finite(x):
    return isinstance(x, (int, float)) and math.isfinite(x)


# ------------------------------------------------------------------ jobs and cost
def job_cost(s, now=None):
    """Rough USD so far for one job from its resources and running time."""
    now = now or time.time()
    r = s.get("resources") or {}
    end = s.get("ended") or (now if s.get("state") == "running" else s.get("updated", now))
    hours = max(0.0, end - s.get("started", end)) / 3600
    gpu = 0.0
    if r.get("gpu"):
        kind, _, n = str(r["gpu"]).partition(":")
        gpu = RATES.get(kind, RATES["H100"]) * int(n or 1)
    per_h = gpu + RATES["cpu_core_h"] * float(r.get("cpu", 0)) + RATES["gib_h"] * float(r.get("mem_gib", 0))
    return round(per_h * hours * max(1, int(r.get("containers", 1))), 2)


def jobs(root, now=None):
    now = now or time.time()
    out = []
    for p in sorted((Path(root) / "status").glob("*.json")):
        s = read_json(p)
        if not s:
            continue
        s["age_min"] = round((now - s.get("updated", now)) / 60, 1)
        s["cost_usd"] = job_cost(s, now)
        if s.get("state") == "running" and s["age_min"] > STALE_MIN:
            s["state_note"] = f"no update for {s['age_min']:.0f} min: the container may have died"
        out.append(s)
    return out


# ------------------------------------------------------------------ labels
def label_summary(root, provider, total_tasks=None, now=None):
    now = now or time.time()
    recs = read_jsonl(Path(root) / "data" / "psai_built" / "labels" / f"progress_{provider}.jsonl")
    if not recs:
        return None
    latest = {}
    for r in recs:
        latest[r["tid"]] = r
    sent = [r for r in latest.values() if r.get("status") == "sent"]
    failed = [r for r in latest.values() if r.get("status") == "failed"]
    labels = sum(r.get("labels", 0) for r in sent)
    expected = sum(r.get("expected", 0) for r in sent)
    recent = [r for r in recs if r.get("status") == "sent" and now - r.get("time", 0) < 600]
    per_min = len(recent) / 10
    req_min = sum(r.get("requests", 0) for r in recent) / 10
    left = (total_tasks - len(sent)) if total_tasks else None
    s = {"provider": provider, "tasks_done": len(sent), "tasks_failed": len(failed), "tasks_total": total_tasks,
         "labels": labels, "expected": expected, "coverage": round(labels / expected, 3) if expected else None,
         "problems": sum(r.get("problems", 0) for r in sent),
         "truncated": sum(r.get("truncated", 0) for r in sent),
         "tokens_in": sum(r.get("tokens_in", 0) for r in sent),
         "tokens_out": sum(r.get("tokens_out", 0) for r in sent),
         "tasks_per_min": round(per_min, 2), "requests_per_min": round(req_min, 1),
         "eta_min": round(left / per_min) if left and per_min else None,
         "median_task_s": sorted(r.get("seconds", 0) for r in sent)[len(sent) // 2] if sent else None,
         "recent_errors": [f"{r['tid'][:10]}: {r.get('error', '')[:140]}" for r in failed[-5:]],
         "last_update_min": round((now - max(r.get("time", 0) for r in recs)) / 60, 1)}
    return s


def label_samples(root, provider, n=6):
    """The commands written for the most recently labelled tasks (to eyeball quality)."""
    d = Path(root) / "data" / "psai_built" / "labels" / (
        "responses" if provider == "deepseek" else f"responses_{provider}")
    recs = [r for r in read_jsonl(Path(root) / "data" / "psai_built" / "labels" / f"progress_{provider}.jsonl",
                                  tail=50) if r.get("status") == "sent"]
    out = []
    for r in reversed(recs):
        res = read_json(d / f"{r['tid']}.json") or {}
        for i, a in list((res.get("answers") or {}).items())[:2]:
            out.append({"task": r["tid"][:10], "action": i, "command": a.get("command"), "target": a.get("target"),
                        "useful": a.get("useful")})
        if len(out) >= n:
            break
    return out[:n]


# ------------------------------------------------------------------ training
def _total_steps(args):
    def num(k, d=0):
        try:
            return int(float(args.get(k, d)))
        except (TypeError, ValueError):
            return d
    if args.get("stage") == "dagger":
        return num("rounds") * num("round_steps")
    return num("overfit") or num("steps")


def train_summary(run_dir, now=None, running=False):
    now = now or time.time()
    run_dir = Path(run_dir)
    args = read_json(run_dir / "args.json", {}) or {}
    log = read_jsonl(run_dir / "log.jsonl")
    if not log:
        return None
    train = [r for r in log if "loss" in r]
    evals = [r for r in log if any(k.startswith(("val_", "sim_")) for k in r)]
    total = _total_steps(args)
    last = train[-1] if train else log[-1]
    step = last.get("step", 0)
    rate_key = next((k for k in last if k.endswith("_per_s")), None)
    th = [r for r in train if finite(r.get("time_h"))]
    steps_per_h = None
    if len(th) >= 2 and th[-1]["time_h"] > th[0]["time_h"]:
        steps_per_h = (th[-1]["step"] - th[0]["step"]) / (th[-1]["time_h"] - th[0]["time_h"])
    try:
        mtime = (run_dir / "log.jsonl").stat().st_mtime
    except OSError:
        mtime = now
    eval_keys = sorted({k for r in evals for k in r if k.startswith(("val_", "sim_")) and finite(r[k])})
    s = {"run": run_dir.name, "stage": args.get("stage") or run_dir.name.rsplit("_", 1)[-1], "step": step,
         "total_steps": total, "progress": round(step / total, 3) if total else None,
         "steps_per_h": round(steps_per_h) if steps_per_h else None,
         "eta_h": round((total - step) / steps_per_h, 2) if steps_per_h and total else None,
         "latest": {k: v for k, v in last.items() if finite(v)},
         "skipped": last.get("skipped", 0), "rate_key": rate_key,
         "minutes_since_log": round((now - mtime) / 60, 1),
         "stopped_on_request": any(r.get("stopped_on_request") for r in log[-5:]),
         "curves": {"loss": downsample([[r["step"], r["loss"]] for r in train if finite(r.get("loss"))]),
                    "grad": downsample([[r["step"], r["grad"]] for r in train if finite(r.get("grad"))]),
                    "lr": downsample([[r["step"], r["lr"]] for r in train if finite(r.get("lr"))])},
         "evals": {k: downsample([[r["step"], r[k]] for r in evals if finite(r.get(k))]) for k in eval_keys[:6]},
         "throughput": downsample([[r["step"], r[rate_key]] for r in train if rate_key and finite(r.get(rate_key))])}
    s["alerts"] = train_alerts(train, s, running)
    return s


def train_alerts(train, s, running):
    out = []
    tail = train[-5:]
    if any(not finite(r.get("loss")) for r in tail):
        out.append(("error", f"{s['run']}: the loss is not a number in recent steps"))
    if len(train) >= 2:
        first = train[max(0, len(train) - 20)]
        new_skips = s["skipped"] - first.get("skipped", 0)
        if new_skips >= 5:
            out.append(("warn", f"{s['run']}: {new_skips} steps skipped for non-finite gradients recently"))
    losses = [r["loss"] for r in train if finite(r.get("loss"))]
    if len(losses) >= 30:
        recent = sum(losses[-5:]) / 5
        best = min(sum(losses[i:i + 5]) / 5 for i in range(0, len(losses) - 10))
        if best > 0 and recent > 1.5 * best:
            out.append(("warn", f"{s['run']}: loss is rising ({recent:.3g} now, best {best:.3g})"))
    grads = sorted(r["grad"] for r in train if finite(r.get("grad")))
    if len(grads) >= 20 and finite(train[-1].get("grad")) and train[-1]["grad"] > 10 * grads[len(grads) // 2]:
        out.append(("warn", f"{s['run']}: gradient norm spiked to {train[-1]['grad']:.3g}"))
    if running and s["minutes_since_log"] > STALE_MIN:
        out.append(("warn", f"{s['run']}: no log line for {s['minutes_since_log']:.0f} min"))
    if s["stopped_on_request"]:
        out.append(("info", f"{s['run']}: stopped on request at step {s['step']} (checkpoint saved)"))
    return out


# ------------------------------------------------------------------ GPUs
def gpu_summary(samples, now=None, running=False):
    now = now or time.time()
    if not samples:
        return None
    t_last = samples[-1]["time"]
    latest = [r for r in samples if r["time"] == t_last]
    window = [r for r in samples if now - r["time"] < 600]
    util = [r["util"] for r in window if finite(r.get("util"))]
    mean_util = sum(util) / len(util) if util else None
    by_t = {}
    for r in samples:
        by_t.setdefault(r["time"], []).append(r.get("util", 0))
    series = downsample([[round((t - now) / 60, 1), sum(v) / len(v)] for t, v in sorted(by_t.items())], 200)
    alerts = []
    if running and mean_util is not None and mean_util < 40 and now - samples[0]["time"] > 600:
        alerts.append(("warn", f"GPUs only {mean_util:.0f}% busy over 10 min: data loading or the simulator may be "
                               "the bottleneck (more loader workers or a larger batch)"))
    if any(r.get("mem_used", 0) > 0.95 * r.get("mem_total", 1e9) for r in latest):
        alerts.append(("warn", "a GPU is over 95% memory: risk of running out"))
    if running and now - t_last > 300:
        alerts.append(("warn", f"no GPU sample for {(now - t_last) / 60:.0f} min"))
    return {"latest": latest, "mean_util_10min": round(mean_util, 1) if mean_util is not None else None,
            "series": series, "alerts": alerts}


# ------------------------------------------------------------------ everything
def collect(root, now=None):
    """All dashboard data in one dict (served as /api/status)."""
    now = now or time.time()
    root = Path(root)
    js = jobs(root, now)
    state = {j["job"]: j for j in js}
    running = {j["job"] for j in js if j.get("state") == "running"}
    alerts = []
    for j in js:
        if j.get("state_note"):
            alerts.append(("warn", f"{j['job']}: {j['state_note']}"))
        if j.get("state") == "failed":
            alerts.append(("error", f"{j['job']} failed: {str(j.get('error', ''))[:200]}"))
    manifest = read_jsonl(root / "data" / "psai_built" / "manifest.jsonl")
    labels = {}
    lab = state.get("label") or {}
    if lab.get("budget_hit"):
        alerts.append(("warn", f"labels stopped at the ${lab.get('max_usd')} budget; answers so far are kept and a "
                               "new run continues from them"))
    proj = (lab.get("spend") or {}).get("projected_usd")
    if lab.get("state") == "running" and proj and lab.get("max_usd") and proj > lab["max_usd"]:
        alerts.append(("warn", f"labels: projected ${proj} is over the ${lab['max_usd']} budget, so the run will "
                               "stop before it finishes"))
    for p in sorted((root / "data" / "psai_built" / "labels").glob("progress_*.jsonl")):
        prov = p.stem.split("_", 1)[1]
        mine = lab.get("provider", "nemotron") == prov
        s = label_summary(root, prov, lab.get("tasks_total") if mine else None, now)
        if s:
            s["samples"] = label_samples(root, prov)
            if mine:              # spend, budget and server numbers of the self-hosted label job
                for k in ("spend", "max_usd", "full_run_projection", "thinking_off", "vllm_stats", "pilot", "model"):
                    if lab.get(k) is not None:
                        s[k] = lab[k]
            labels[prov] = s
            if s["tasks_failed"]:
                alerts.append(("warn", f"labels ({prov}): {s['tasks_failed']} tasks failed so far; a later pass "
                                       "retries them"))
            if s["coverage"] is not None and s["tasks_done"] >= 10 and s["coverage"] < 0.9:
                alerts.append(("warn", f"labels ({prov}): only {s['coverage']:.0%} of actions got a valid label"))
            if s["truncated"]:
                alerts.append(("warn", f"labels ({prov}): {s['truncated']} answers were cut off at max_tokens"))
    runs = []
    train_running = "train" in running
    for d in sorted((root / "runs").glob("*")) if (root / "runs").is_dir() else []:
        if d.is_dir():
            s = train_summary(d, now, running=train_running)
            if s:
                runs.append(s)
    runs.sort(key=lambda s: -(Path(root, "runs", s["run"], "log.jsonl").stat().st_mtime
                               if Path(root, "runs", s["run"], "log.jsonl").exists() else 0))
    for s in runs[:4]:
        alerts += s["alerts"]
    gpu = gpu_summary(read_jsonl(root / "status" / "gpu.jsonl", tail=8 * 600), now, running=train_running)
    if gpu:
        alerts += gpu["alerts"]
    data = {"tasks": len(manifest),
            "with_video": sum(1 for r in manifest if r.get("has_video") and not r.get("excluded")),
            "aligned": sum(1 for r in manifest if r.get("aligned")),
            "encoded": sum(1 for r in manifest if r.get("encoded")),
            "labelled": sum(1 for r in manifest if r.get("labelled")),
            "download": state.get("download"), "encode": state.get("encode"), "verify": state.get("verify")}
    return {"time": now, "jobs": js, "data": data, "labels": labels, "runs": runs, "gpu": gpu,
            "alerts": [{"level": lv, "message": m} for lv, m in alerts],
            "cost_usd": round(sum(j["cost_usd"] for j in js), 2)}


# ------------------------------------------------------------------ dashboard auth
def check_basic_auth(header, password):
    """HTTP Basic auth: any user name, the dashboard password. Constant-time comparison."""
    if not password or not header or not header.startswith("Basic "):
        return False
    try:
        user_pw = base64.b64decode(header[6:]).decode("utf-8")
    except (ValueError, UnicodeDecodeError):
        return False
    return hmac.compare_digest(user_pw.partition(":")[2].encode(), password.encode())
