"""Stage 5 driver: LLM labels for PSAI actions. See docs/data_pipeline.md section 7.

  python -I tools/psai_label.py dry  [--limit N]            # write requests + cost estimate; sends nothing
  python -I tools/psai_label.py ping --provider nvidia      # tiny request, no task data: checks key and model
  python -I tools/psai_label.py check --provider nemotron   # does it see images? + one real task's first request
  python -I tools/psai_label.py send --limit 20 --yes       # pilot: really sends task data (DeepSeek: costs money)
  python -I tools/psai_label.py send --provider nemotron --workers 24 --limit 20 --yes # NVIDIA API (or nvidia = Kimi)
  python -I tools/psai_label.py apply [--provider nvidia]   # copy validated answers into task.json
Answers are cached in labels/responses/<id>.json (other providers: labels/responses_<provider>/), so reruns only
send what is missing, and two providers' answers can be compared.
"""
import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vac.psai import label as L  # noqa: E402
from tools.psai_build import load_task, save_task, write_manifest  # noqa: E402


def ids_to_label(out, limit=0):
    ids = []
    with (out / "manifest.jsonl").open(encoding="utf-8") as f:
        for row in map(json.loads, f):
            if row.get("excluded") or not (row["actions"] and row["aligned"] and row["encoded"]):
                continue
            tid = row["id"]
            if not (out / "tasks" / tid / "video.mp4").is_file():
                continue
            if L.eligible_actions(load_task(out, tid)):
                ids.append(tid)
                if limit and len(ids) == limit:
                    break
    if not ids or len(ids) < limit:
        raise SystemExit(f"Only {len(ids)} eligible non-login tasks with video. Encode more before labeling.")
    return ids


def cmd_dry(a):
    ids = ids_to_label(a.out, a.limit)
    tot = {"in": 0, "out": 0, "images": 0, "requests": 0, "actions": 0}
    for tid in ids:
        reqs = L.build_requests(a.out, tid, image_dir=a.out / "labels" / "images" / tid)
        dump = []
        for acts, msgs, files in reqs:
            e = L.estimate(msgs, len(acts))
            for k in ("in", "out", "images"):
                tot[k] += e[k]
            tot["requests"] += 1
            tot["actions"] += len(acts)
            dump.append({"actions": acts, "estimate": e, "messages": msgs})
        p = a.out / "labels" / "requests" / f"{tid}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(dump, ensure_ascii=False, indent=1), encoding="utf-8")
    # Older previews may remain in this local cache. List only the tasks selected for this run.
    preview = a.out / "labels" / "preview.json"
    preview.write_text(json.dumps({"ids": ids, "totals": tot}, indent=2), encoding="utf-8")
    print(f"{len(ids)} tasks, {tot['requests']} requests, {tot['actions']} actions, {tot['images']} images")
    print(f"estimated tokens: {tot['in']:,} in, {tot['out']:,} out -> cost {L.cost(tot['in'], tot['out'])} USD")
    if ids:
        per = {k: tot[k] / len(ids) for k in ("in", "out")}
        print(f"per task {per['in']:.0f} in / {per['out']:.0f} out tokens")


def responses_dir(out, provider="deepseek"):
    return out / "labels" / ("responses" if provider == "deepseek" else f"responses_{provider}")


_LOG_LOCK = threading.Lock()


def stop_requested(out, provider):
    """A stop request: the file labels/STOP, or (on Modal) the control Dict named in VAC_CONTROL_DICT."""
    if (out / "labels" / "STOP").exists():
        return True
    name = os.environ.get("VAC_CONTROL_DICT")
    if name:
        try:
            import modal
            return bool(modal.Dict.from_name(name).get("stop:label", False))
        except Exception:  # control store unreachable: keep going
            return False
    return False


def log_progress(out, provider, rec):
    """One JSON line per task in labels/progress_<provider>.jsonl (read by the dashboard)."""
    rec = dict(rec, time=round(time.time(), 1))
    with _LOG_LOCK, (out / "labels" / f"progress_{provider}.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def _send_one(out, tid, provider="deepseek"):
    p = responses_dir(out, provider) / f"{tid}.json"
    if p.exists():
        return tid, "cached", None
    if stop_requested(out, provider):
        return tid, "stopped", None
    t = json.loads((out / "tasks" / tid / "task.json").read_text(encoding="utf-8"))
    result = {"provider": provider, "model": L.provider_conf(provider)["model"], "answers": {}, "problems": [],
              "usage": [], "expected": 0}
    t0 = time.time()
    try:
        for acts, msgs, files in L.build_requests(out, tid):
            result["expected"] += len(acts)
            try:
                ans, usage = L.send(msgs, files, provider)
            except L.Rejected as e:  # this chunk was refused by the provider's screening; keep the rest
                result["problems"].append(f"rejected: {str(e)[:120]}")
                continue
            good, probs = L.validate(ans, acts, len(t["steps"]))
            result["answers"].update({str(k): v for k, v in good.items()})
            result["problems"] += probs
            result["usage"].append(usage)
    except Exception as e:  # network or provider failure: not cached, so a later pass retries this task
        log_progress(out, provider, {"tid": tid, "status": "failed", "error": f"{type(e).__name__}: {str(e)[:200]}",
                                     "seconds": round(time.time() - t0, 1)})
        return tid, "failed", {"error": f"{type(e).__name__}: {str(e)[:200]}"}
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(p)
    log_progress(out, provider, {
        "tid": tid, "status": "sent", "labels": len(result["answers"]), "expected": result["expected"],
        "problems": len(result["problems"]), "requests": len(result["usage"]),
        "seconds": round(time.time() - t0, 1),
        "tokens_in": sum(u.get("prompt_tokens", 0) for u in result["usage"]),
        "tokens_out": sum(u.get("completion_tokens", 0) for u in result["usage"]),
        "truncated": sum(u.get("finish_reason") == "length" for u in result["usage"])})
    return tid, "sent", result


def cmd_ping(a):
    provider = getattr(a, "provider", "deepseek")
    ans, usage = L.ping(provider)
    print(f"{provider} {L.provider_conf(provider)['model']}: answer {ans}, {usage.get('seconds')} s, "
          f"{usage.get('prompt_tokens')} in / {usage.get('completion_tokens')} out tokens, "
          f"finish {usage.get('finish_reason')}")


def cmd_check(a):
    """Two live checks that print what came back: synthetic images (sides and numbers) and one real task."""
    provider = getattr(a, "provider", "deepseek")
    v = L.vision_check(provider)
    print("vision:", json.dumps(v))
    r = L.label_check(a.out, provider) if a.yes else {"skipped": "add --yes to send one real task's request"}
    print("labels:", json.dumps(r, ensure_ascii=False))
    ok = v.get("ok") and r.get("ok", False)
    print("CHECK PASSED" if ok else "CHECK FAILED")
    return {"vision": v, "labels": r, "ok": bool(ok)}


def cmd_send(a):
    provider = getattr(a, "provider", "deepseek")
    if not a.yes:
        sys.exit(f"refusing to send without --yes (this sends task data to {provider}"
                 + ("; DeepSeek charges per token)" if provider == "deepseek" else ")"))
    ids = getattr(a, "ids", None) or ids_to_label(a.out, a.limit)    # a list picked earlier skips the rescan
    rpm = L.PROVIDERS[provider]["rpm"]
    print(f"sending {len(ids)} tasks to {provider} with {a.workers} in flight"
          + (f", at most {rpm} requests a minute" if rpm else ""))
    tin = tout = nreq = 0
    secs = []
    counts = {}
    t0 = time.time()
    (a.out / "labels").mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(a.workers) as ex:
        for tid, status, r in ex.map(lambda x: _send_one(a.out, x, provider), ids):
            counts[status] = counts.get(status, 0) + 1
            if status == "failed":
                print(f"  {tid} FAILED {r['error']}", flush=True)
            elif r:
                ui = sum(u.get("prompt_tokens", 0) for u in r["usage"])
                uo = sum(u.get("completion_tokens", 0) for u in r["usage"])
                tin, tout, nreq = tin + ui, tout + uo, nreq + len(r["usage"])
                secs += [u["seconds"] for u in r["usage"] if "seconds" in u]
                print(f"  {tid} {status} {len(r['answers'])} labels, {ui} in / {uo} out tokens, "
                      f"{sum(u.get('seconds', 0) for u in r['usage']):.0f} s"
                      + (f", problems: {r['problems']}" if r["problems"] else ""), flush=True)
            else:
                print(f"  {tid} {status}")
    dt = time.time() - t0
    print(f"done in {dt:.0f}s; {nreq} requests ({60 * nreq / max(dt, 1):.1f} a minute); usage {tin:,} in / "
          f"{tout:,} out tokens -> {L.cost(tin, tout, provider)} USD")
    if secs:
        secs.sort()
        print(f"seconds per request: median {secs[len(secs) // 2]:.0f}, slowest {secs[-1]:.0f}")
    print("tasks:", ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    return counts


def cmd_apply(a):
    n = 0
    for p in sorted(responses_dir(a.out, getattr(a, "provider", "deepseek")).glob("*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        t = load_task(a.out, p.stem)
        if t.get("login_task"):
            continue
        for act in t["actions"]:
            lab = r["answers"].get(str(act["i"]))
            if lab:
                act.update(lab)
        t["labels"] = {"model": r.get("model", L.MODEL), "problems": r["problems"]}
        save_task(a.out, t)
        n += 1
    write_manifest(a.out)
    print(f"applied labels to {n} tasks")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["dry", "ping", "check", "send", "apply"])
    p.add_argument("--provider", choices=sorted(L.PROVIDERS), default="deepseek")
    p.add_argument("--out", type=Path, default=ROOT / "data/psai_built")
    p.add_argument("--limit", type=int, default=0, help="number of eligible video tasks (default all)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--only-video", action="store_true", help=argparse.SUPPRESS)  # now always enabled
    p.add_argument("--yes", action="store_true")
    a = p.parse_args()
    if a.limit < 0:
        p.error("--limit must be nonnegative")
    {"dry": cmd_dry, "ping": cmd_ping, "check": cmd_check, "send": cmd_send, "apply": cmd_apply}[a.cmd](a)


if __name__ == "__main__":
    main()
