"""Build the PSAI training data. See docs/data_pipeline.md.

Usage (run from the project folder; -I keeps downloads off the import path):
  python -I tools/psai_build.py index   --shards "downloads/psai/data/*.parquet"
  python -I tools/psai_build.py align   --videos downloads/psai/videos [--workers 4]
  python -I tools/psai_build.py dups    --videos downloads/psai/videos   (same recording under two ids -> one split)
  python -I tools/psai_build.py check   --videos downloads/psai/videos   (mark videos that are not 1280x720 as excluded)
  python -I tools/psai_build.py actions
  python -I tools/psai_build.py scrub    # repair derived text without re-indexing
  python -I tools/psai_build.py encode  --videos downloads/psai/videos [--workers 4] [--threads 1]
  python -I tools/psai_build.py qa      [--limit 20]
  python -I tools/psai_build.py stats
Stages skip tasks already done unless --redo is given. Output goes to --out (default data/psai_built).
"""
import argparse
import glob
import gzip
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from vac.psai import events as E  # noqa: E402

COLS = ["unique_data_id", "taskId", "task_name", "category", "application_website", "benchmark", "difficulty",
        "requires_login", "reasoning_steps", "video_file", "metadata", "events"]


def task_dir(out, tid):
    return out / "tasks" / tid


def load_task(out, tid):
    return json.loads((task_dir(out, tid) / "task.json").read_text(encoding="utf-8"))


def save_task(out, t):
    E.scrub_task(t)
    p = task_dir(out, t["id"]) / "task.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(t, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(p)


def all_ids(out):
    return sorted(p.name for p in (out / "tasks").iterdir() if (p / "task.json").exists())


def load_events(out, tid):
    with gzip.open(task_dir(out, tid) / "events.json.gz", "rt", encoding="utf-8") as f:
        return json.load(f)


def write_manifest(out):
    rows = []
    for tid in all_ids(out):
        t = load_task(out, tid)
        v = t.get("video") or {}
        acts = t.get("actions") or []
        rows.append({"id": tid, "split": t["split"], "app": t["app"], "has_video": bool(v.get("source")),
                     "aligned": v.get("aligned"), "offset_ms": v.get("offset_ms"), "align_score": v.get("score"),
                     "encoded": bool(v.get("encoded")), "frames": v.get("frames"), "actions": len(acts),
                     "pointer_actions": sum(a["type"] in ("click", "double_click", "right_click", "drag") for a in acts),
                     "labelled": bool(t.get("labels")), "dup_of": t.get("dup_of"), "excluded": v.get("excluded")})
    tmp = out / "manifest.jsonl.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    tmp.replace(out / "manifest.jsonl")
    return rows


# ---------------------------------------------------------------- stage 1: index
def stage_index(a):
    import pyarrow.parquet as pq
    out = a.out
    rows = []
    for s in sorted(glob.glob(a.shards)):
        rows += pq.read_table(s, columns=COLS).to_pylist()
    print(f"{len(rows)} tasks from {a.shards}")
    split_file = out / "splits.json"
    splits = json.loads(split_file.read_text()) if split_file.exists() else {}
    new = [r for r in rows if r["unique_data_id"] not in splits]
    if new:
        if splits:
            print(f"warning: {len(new)} tasks not in the saved splits; giving them splits by hash only")
        splits.update(E.make_splits(new))
        out.mkdir(parents=True, exist_ok=True)
        split_file.write_text(json.dumps(splits, indent=0))
    done = 0
    for r in rows:
        tid = r["unique_data_id"]
        d = task_dir(out, tid)
        if (d / "task.json").exists() and not a.redo:
            continue
        d.mkdir(parents=True, exist_ok=True)
        meta, raw = E.load_row(r)
        if not raw:
            continue
        t = E.skeleton(r, splits[tid])
        if (d / "task.json").exists():  # a redo keeps what later stages found about the video
            old = load_task(out, tid)
            if old.get("video"):
                t["video"] = old["video"]
        t0, clock = E.clock_start(meta, raw)
        t["clock"] = {"t_start": t0, "t_stop": E.clock_stop(meta, raw), "source": clock,
                      "screen_w": meta.get("screen_width") or 1920, "screen_h": meta.get("screen_height") or 1080}
        ev = E.clean_events(raw, meta, t["login_task"])
        with gzip.open(d / "events.json.gz", "wt", encoding="utf-8") as f:
            json.dump(ev, f)
        save_task(out, t)
        done += 1
    rows_m = write_manifest(out)
    by = {}
    for r in rows_m:
        by[r["split"]] = by.get(r["split"], 0) + 1
    print(f"indexed {done} new; splits {by}")


# ---------------------------------------------------------------- stage 2: align
def _align_one(args):
    out, tid, src = args
    from vac.psai.align import find_offset
    t = load_task(out, tid)
    ev = load_events(out, tid)
    moves = [(e["t"], e["x"], e["y"]) for e in ev if e["a"] in ("move", "click", "scroll")]
    c = t["clock"]
    t1 = time.perf_counter()
    try:
        r = find_offset(src, moves, c["t_start"], c["screen_w"], c["screen_h"])
    except Exception as e:  # one bad video must not stop a long run; no "secs" means a rerun retries it
        return tid, {"error": f"{type(e).__name__}: {str(e)[:150]}"}
    r["secs"] = round(time.perf_counter() - t1, 1)
    r["aligned"] = bool(r["score"] is not None and r["score"] >= 0.5 and not r.get("edge")
                        and r["score"] - (r.get("best_far") or 0) >= 0.2)
    r["source"] = str(src)
    t["video"] = {**(t.get("video") or {}), **r}
    save_task(out, t)
    return tid, r


def stage_align(a):
    jobs = []
    for tid in all_ids(a.out):
        src = Path(a.videos) / f"{tid}.mp4"
        if not src.exists():
            continue
        t = load_task(a.out, tid)
        if "secs" in (t.get("video") or {}) and not a.redo:  # tried before (even if no usable motion)
            continue
        jobs.append((a.out, tid, src))
    if a.limit:
        jobs = jobs[:a.limit]
    print(f"aligning {len(jobs)} videos with {a.workers} workers", flush=True)
    n_ok = n_err = 0
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (tid, r) in enumerate(ex.map(_align_one, jobs), 1):
            if "error" in r:
                n_err += 1
                print(f"  {tid} ERROR {r['error']}", flush=True)
                continue
            n_ok += r["aligned"]
            off = f"{r['offset_ms']:+.0f} ms" if r.get("offset_ms") is not None else "none"
            print(f"  [{i}/{len(jobs)}] {tid} offset {off} score {r['score']} (at 0: {r['score_at_0']}) "
                  f"aligned={r['aligned']} {r['secs']}s", flush=True)
    print(f"align done: {n_ok} aligned, {len(jobs) - n_ok - n_err} not aligned, {n_err} errors", flush=True)
    write_manifest(a.out)


# ---------------------------------------------------------------- stage 3: actions
def stage_actions(a):
    n = 0
    for tid in all_ids(a.out):
        t = load_task(a.out, tid)
        if t.get("actions") is not None and not a.redo:
            continue
        ev = load_events(a.out, tid)
        c = t["clock"]
        v = t.get("video") or {}
        aligned = bool(v.get("aligned"))
        off = (v.get("offset_ms") or 0) / 1000 if aligned else 0.0
        frames = v.get("frames") or int(round((c["t_stop"] - c["t_start"]) * E.FPS))
        acts = E.find_actions(ev, c["screen_w"], c["screen_h"], t["login_task"])
        t["actions"] = E.to_video(acts, c["t_start"], off, c["screen_w"], c["screen_h"], frames)
        t["frames"] = frames
        tr = E.track(ev, c["t_start"], off, c["screen_w"], c["screen_h"], frames)
        np.savez_compressed(task_dir(a.out, tid) / "track.npz", **tr)
        save_task(a.out, t)
        n += 1
    rows = write_manifest(a.out)
    print(f"actions for {n} tasks; total actions {sum(r['actions'] for r in rows)}, "
          f"pointer actions {sum(r['pointer_actions'] for r in rows)}")


# ---------------------------------------------------------------- stage 4: encode
def _encode_one(args):
    out, tid, src, threads = args
    import torch
    torch.set_num_threads(max(threads, 1) if threads else torch.get_num_threads())
    from vac.psai.video import reencode
    d = task_dir(out, tid)
    t1 = time.perf_counter()
    ch = reencode(src, d / "video.tmp.mp4", threads=threads)
    (d / "video.tmp.mp4").replace(d / "video.mp4")
    np.save(d / "change.npy", ch)
    t = load_task(out, tid)
    t["video"]["encoded"] = True
    t["video"]["encoded_frames"] = int(len(ch))
    t["video"]["encoded_bytes"] = (d / "video.mp4").stat().st_size
    save_task(out, t)
    return tid, len(ch), time.perf_counter() - t1, (d / "video.mp4").stat().st_size


def stage_encode(a):
    jobs = []
    for tid in all_ids(a.out):
        t = load_task(a.out, tid)
        v = t.get("video") or {}
        d = task_dir(a.out, tid)
        src = Path(a.videos) / f"{tid}.mp4"  # found by folder, not by the stored path, so a copy works on Linux
        have = (d / "video.mp4").exists() and (d / "change.npy").exists()
        if not v.get("source") or v.get("excluded") or (v.get("encoded") and have and not a.redo):
            continue
        if not src.exists():
            print(f"  {tid}: no source video at {src}; skipped")
            continue
        if not a.redo and have:
            n = len(np.load(d / "change.npy", mmap_mode="r"))
            t["video"].update(encoded=True, encoded_frames=n, encoded_bytes=(d / "video.mp4").stat().st_size)
            save_task(a.out, t)  # already encoded earlier; just record it
            continue
        jobs.append((a.out, tid, src, a.threads))
    if a.limit:
        jobs = jobs[:a.limit]
    print(f"encoding {len(jobs)} videos with {a.workers} workers, {a.threads or 'default'} threads each", flush=True)
    tot_f = tot_s = tot_b = 0
    t1 = time.perf_counter()
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (tid, nf, secs, size) in enumerate(ex.map(_encode_one, jobs), 1):
            tot_f, tot_s, tot_b = tot_f + nf, tot_s + secs, tot_b + size
            print(f"  [{i}/{len(jobs)}] {tid} {nf} frames in {secs:.1f}s ({nf / secs:.0f} fps) {size / 1e6:.1f} MB",
                  flush=True)
    wall = time.perf_counter() - t1
    if tot_f:
        hours = tot_f / E.FPS / 3600
        print(f"total {tot_f} frames = {hours:.3f} video-h; wall {wall:.0f}s -> {wall / 3600 / hours:.2f} h per video-h "
              f"with {a.workers} workers; {tot_b / 1e6 / hours:.0f} MB per video-h")
    write_manifest(a.out)


# ---------------------------------------------------------------- check: frame size
def stage_check(a):
    """Open every source video and mark any that is not 1280x720 as excluded (PSAI has three: two 1024x768 and one
    1120x700). The eye's 480x272 view assumes 16:9, so they would be squashed. Excluded tasks are skipped by
    encode and by the loaders; their task text and actions stay."""
    import av
    n = bad = 0
    for tid in all_ids(a.out):
        src = Path(a.videos) / f"{tid}.mp4"
        if not src.exists():
            continue
        with av.open(str(src)) as c:
            s = c.streams.video[0]
            w, h, fps = s.codec_context.width, s.codec_context.height, float(s.average_rate or 0)
        t = load_task(a.out, tid)
        v = t.setdefault("video", {})
        v["size"] = [w, h]
        v["fps"] = round(fps, 2)
        if (w, h) != (1280, 720):
            v["excluded"] = f"frame size {w}x{h}, not 1280x720"
            bad += 1
            print(f"  {tid}: {v['excluded']}")
        else:
            v.pop("excluded", None)
        save_task(a.out, t)
        n += 1
    write_manifest(a.out)
    print(f"checked {n} videos; {bad} excluded")


# ---------------------------------------------------------------- stage 6: contact sheets
def stage_qa(a):
    from vac.psai.qa import contact_sheet
    (a.out / "qa").mkdir(exist_ok=True)
    ids = [tid for tid in all_ids(a.out) if (load_task(a.out, tid).get("video") or {}).get("encoded")]
    for tid in ids[:a.limit or None]:
        p = contact_sheet(a.out, tid, a.out / "qa" / f"{tid}.jpg")
        print(" ", p)


def stage_scrub(a):
    changed = 0
    for tid in all_ids(a.out):
        t = load_task(a.out, tid)
        before = json.dumps(t)
        if json.dumps(E.scrub_task(t)) != before:
            save_task(a.out, t)
            changed += 1
    print(f"repaired text in {changed} tasks")


def connected_splits(task_ids, groups, splits):
    """Join all recordings of a task and all copies of a video, including transitive links."""
    parent = {tid: tid for tid in task_ids}

    def root(tid):
        while parent[tid] != tid:
            parent[tid] = parent[parent[tid]]
            tid = parent[tid]
        return tid

    first = {}
    for tid, task_id in task_ids.items():
        if task_id:
            parent[root(tid)] = root(first.setdefault(task_id, tid))
    for group in groups:
        for tid in group[1:]:
            parent[root(tid)] = root(group[0])

    # Keep held-out recordings out of training when assignments conflict.
    priority = ("train", "val", "test", "new_app")
    chosen = {}
    for tid in task_ids:
        key = root(tid)
        chosen[key] = max(chosen.get(key, "train"), splits[tid], key=priority.index)
    return {tid: chosen[root(tid)] for tid in task_ids}


# ---------------------------------------------------------------- dups
def stage_dups(a):
    """Find byte-identical videos filed under different task ids (PSAI has 84 such pairs: one recording, two
    reworded task texts). Put each group in one split, so no recording is in both train and test, and mark every
    copy after the first with dup_of. Eye and controller loaders skip dup_of tasks; command samples keep them,
    since the second text is a free paraphrase. Rerun after index --redo, which rebuilds task.json."""
    import hashlib
    by_size = {}
    tids = all_ids(a.out)
    task_ids = {tid: load_task(a.out, tid)["task_id"] for tid in tids}
    for tid in tids:
        src = Path(a.videos) / f"{tid}.mp4"
        if not src.is_file():
            raise SystemExit("deduplication needs all source videos. Missing " + src.name)
        by_size.setdefault(src.stat().st_size, []).append((tid, src))
    groups = []
    for items in by_size.values():
        if len(items) < 2:
            continue
        by_hash = {}
        for tid, src in items:
            by_hash.setdefault(hashlib.sha256(src.read_bytes()).hexdigest(), []).append(tid)
        groups += [sorted(g) for g in by_hash.values() if len(g) > 1]
    split_file = a.out / "splits.json"
    splits = json.loads(split_file.read_text())
    splits.update(connected_splits(task_ids, groups, splits))
    by_recording = {tid: g for g in groups for tid in g}
    moved = 0
    for tid in tids:
        t = load_task(a.out, tid)
        g = by_recording.get(tid)
        dup_of = g[0] if g and tid != g[0] else None
        if (t["split"], t.get("same_recording"), t.get("dup_of")) == (splits[tid], g, dup_of):
            continue
        moved += t["split"] != splits[tid]
        t["split"] = splits[tid]
        if g:
            t["same_recording"] = g
            t["dup_of"] = dup_of
        else:
            t.pop("same_recording", None)
            t.pop("dup_of", None)
        save_task(a.out, t)
    tmp = split_file.with_suffix(".tmp")
    tmp.write_text(json.dumps(splits, indent=0))
    tmp.replace(split_file)
    (a.out / "duplicate_videos.json").write_text(json.dumps(groups, indent=0))
    rows = write_manifest(a.out)
    by = {}
    for r in rows:
        by[r["split"]] = by.get(r["split"], 0) + 1
    print(f"{len(groups)} groups of identical videos ({sum(len(g) for g in groups)} tasks); "
          f"{moved} tasks moved to their group's split; {sum(len(g) - 1 for g in groups)} marked dup_of; splits {by}")


# ---------------------------------------------------------------- stats
def stage_stats(a):
    rows = write_manifest(a.out)
    acts = {}
    for tid in all_ids(a.out):
        for x in load_task(a.out, tid).get("actions") or []:
            acts[x["type"]] = acts.get(x["type"], 0) + 1
    vid = [r for r in rows if r["has_video"]]
    print(f"tasks {len(rows)}; with video {len(vid)}; aligned {sum(bool(r['aligned']) for r in vid)}; "
          f"encoded {sum(r['encoded'] for r in vid)}")
    print("actions by type", dict(sorted(acts.items(), key=lambda kv: -kv[1])))
    offs = sorted(r["offset_ms"] for r in vid if r["offset_ms"] is not None)
    if offs:
        print("offsets ms", offs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["index", "align", "dups", "check", "actions", "scrub", "encode", "qa", "stats"])
    p.add_argument("--shards", default=str(ROOT / "downloads/psai/data/*.parquet"))
    p.add_argument("--videos", default=str(ROOT / "downloads/psai/videos"))
    p.add_argument("--out", type=Path, default=ROOT / "data/psai_built")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--threads", type=int, default=0, help="encode: threads per video (0 = all cores each)")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--redo", action="store_true")
    a = p.parse_args()
    {"index": stage_index, "align": stage_align, "dups": stage_dups, "check": stage_check, "actions": stage_actions,
     "scrub": stage_scrub, "encode": stage_encode,
     "qa": stage_qa, "stats": stage_stats}[a.stage](a)


if __name__ == "__main__":
    main()
