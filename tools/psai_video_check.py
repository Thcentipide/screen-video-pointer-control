"""Check PSAI videos against their event logs.

For each video: codec, size, frame count, real frame-time spacing (constant or variable frame rate),
duration vs the OBS start/stop times in the metadata, whether the pointer is drawn into the video, and
the clock offset between events and video found by matching logged cursor motion to pixel changes
around the logged pointer position.
Usage: python -I tools/psai_video_check.py <tasks.json> <videos dir> <shard.parquet> [...] > report
"""
import json
import statistics
import sys
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq

tasks_path, vdir, shards = sys.argv[1], Path(sys.argv[2]), sys.argv[3:]
W, H, SC = 480, 270, 480 / 1920
rows = {}
for s in shards:
    for r in pq.read_table(s, columns=["unique_data_id", "metadata", "events"]).to_pylist():
        rows[r["unique_data_id"]] = r


def box_energy(diff, x, y, half=10):
    x, y = int(x * SC), int(y * SC)
    return float(diff[max(0, y - half):y + half, max(0, x - half):x + half].mean()) if 0 <= x < W and 0 <= y < H else np.nan


report = []
for mp4 in sorted(vdir.glob("*.mp4")):
    uid = mp4.stem
    r = rows.get(uid)
    if r is None:
        continue
    meta = json.loads(r["metadata"])
    ev = json.loads(r["events"])
    obs = meta.get("obs_record_state_timings", {})
    t_start = (obs.get("OBS_WEBSOCKET_OUTPUT_STARTED") or [None])[0]
    t_stop = (obs.get("OBS_WEBSOCKET_OUTPUT_STOPPING") or [None])[0]
    clock = "obs"
    if t_start is None:  # no OBS timing: fall back to the first logged event
        t_start, clock = ev[0]["time_stamp"], "first_event"
    SC = W / meta.get("screen_width", 1920)
    with av.open(str(mp4)) as c:
        st = c.streams.video[0]
        info = dict(codec=st.codec_context.name, w=st.codec_context.width, h=st.codec_context.height,
                    avg_rate=float(st.average_rate) if st.average_rate else None,
                    dur=float(st.duration * st.time_base) if st.duration else None)
        times, frames = [], []
        for f in c.decode(st):
            times.append(float(f.pts * st.time_base))
            frames.append(f.to_ndarray(width=W, height=H, format="gray").astype(np.int16))
    times = np.array(times)
    gaps = np.diff(times) * 1000
    diffs = [np.abs(b - a) for a, b in zip(frames, frames[1:])]  # diff i = change from frame i to i+1

    # pointer positions from moves; for each offset, energy near the logged pointer vs a far-away box
    moves = [(e["time_stamp"], e["x"], e["y"]) for e in ev if e.get("action") == "move"]
    mt = np.array([m[0] for m in moves])
    best = None
    scores = {}
    for off_ms in range(-990, 991, 33):
        near, far = [], []
        for i in range(0, len(diffs), 3):
            t_vid = times[i + 1]
            t_ev = t_vid + t_start + off_ms / 1000
            j = np.searchsorted(mt, t_ev)
            if j == 0 or j >= len(mt) or mt[j] - mt[j - 1] > 0.05:
                continue  # pointer not moving at this moment
            _, x, y = moves[j]
            e_near = box_energy(diffs[i], x, y)
            e_far = box_energy(diffs[i], (x + 960) % 1920, (y + 540) % 1080)
            if not np.isnan(e_near) and not np.isnan(e_far):
                near.append(e_near), far.append(e_far)
        if len(near) > 20:
            scores[off_ms] = (float(np.mean(near)) + 0.1) / (float(np.mean(far)) + 0.1)
    if scores:
        best = max(scores, key=scores.get)
    row = dict(uid=uid, clock=clock, screen=f"{meta.get('screen_width')}x{meta.get('screen_height')}", **info, frames=len(times), video_secs=round(times[-1] - times[0], 2),
               obs_secs=round(t_stop - t_start, 2) if t_start and t_stop else None,
               events_secs=round(ev[-1]["time_stamp"] - ev[0]["time_stamp"], 2),
               gap_ms_median=round(float(np.median(gaps)), 1), gap_ms_p95=round(float(np.percentile(gaps, 95)), 1),
               gap_ms_max=round(float(gaps.max()), 1), share_gaps_over_50ms=round(float((gaps > 50).mean()), 3),
               still_frames=round(float(np.mean([d.mean() < 0.05 for d in diffs])), 3),
               best_offset_ms=best, pointer_ratio_at_best=round(scores[best], 2) if best is not None else None,
               pointer_ratio_at_0=round(scores.get(0, float("nan")), 2))
    print(json.dumps(row), flush=True)
    report.append(row)

print("SUMMARY")
for k in ("avg_rate", "gap_ms_median", "gap_ms_p95", "share_gaps_over_50ms", "best_offset_ms", "pointer_ratio_at_best"):
    vals = [r[k] for r in report if r.get(k) is not None]
    if vals:
        print(k, "median", statistics.median(vals), "min", min(vals), "max", max(vals))
