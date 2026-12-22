"""Summarise PSAI shards: per-task duration from the event log, action types, mouse-move gaps,
screen metadata, video file names. Writes a JSON list of tasks to the given output path.
Usage: python -I tools/psai_summary.py <out.json> <shard.parquet> [...]
"""
import collections
import json
import statistics
import sys

import pyarrow.parquet as pq

out, shards = sys.argv[1], sys.argv[2:]
tasks, kinds_all, seen = [], collections.Counter(), set()
for path in shards:
    cols = [c for c in pq.ParquetFile(path).schema_arrow.names if c != "screenshots"]
    for r in pq.read_table(path, columns=cols).to_pylist():
        if r["unique_data_id"] in seen:
            continue
        seen.add(r["unique_data_id"])
        ev = json.loads(r["events"]) if r.get("events") else []
        ts = [e["time_stamp"] for e in ev if isinstance(e.get("time_stamp"), (int, float))]
        kinds = collections.Counter(e.get("action") for e in ev)
        kinds_all.update(kinds)
        moves = [e["time_stamp"] for e in ev if e.get("action") == "move"]
        gaps = [b - a for a, b in zip(moves, moves[1:])]
        tasks.append(dict(
            id=r["unique_data_id"], task=r["taskId"], name=r["task_name"][:120], category=r["category"],
            app=r["application_website"], os=r["os"], video=r["video_file"], dom=r["dom_snaps_file"],
            videoSize=r["videoSize"], metadata=(r["metadata"] or "")[:400],
            n_events=len(ev), kinds=dict(kinds), secs=round(max(ts) - min(ts), 2) if ts else None,
            move_gap_ms_median=round(1000 * statistics.median(gaps), 1) if gaps else None,
            t0=min(ts) if ts else None,
            clicks=[e["time_stamp"] for e in ev if e.get("action") == "click" and e.get("pressed")],
            steps=len(r["reasoning_steps"] or []),
        ))
json.dump(tasks, open(out, "w"), indent=1)
secs = [t["secs"] for t in tasks if t["secs"]]
print("tasks", len(tasks), "| categories", collections.Counter(t["category"] for t in tasks))
print("os", collections.Counter(t["os"] for t in tasks))
print("seconds: median", statistics.median(secs), "mean", round(statistics.mean(secs), 1), "max", max(secs),
      "| total h", round(sum(secs) / 3600, 2))
print("move gap median of medians (ms)", statistics.median([t["move_gap_ms_median"] for t in tasks if t["move_gap_ms_median"]]))
print("all actions", dict(kinds_all.most_common()))
print("videoSize examples", [t["videoSize"] for t in tasks[:5]])
print("metadata example", tasks[0]["metadata"])
print("video examples", [t["video"] for t in tasks[:3]])
