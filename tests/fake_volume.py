"""A made-up volume tree like the one Modal jobs write (status files, label progress, run logs, GPU samples), for
the dashboard tests and for looking at the dashboard without Modal:
  python -I tests/fake_volume.py <folder>   then   python -I tools/cloud/dash_local.py --root <folder>
All numbers are invented."""
import json
import math
import sys
import time
from pathlib import Path


def build(root, now=None, nan_run=False, stale_train=False):
    now = now or time.time()
    root = Path(root)
    st = root / "status"
    st.mkdir(parents=True, exist_ok=True)
    built = root / "data" / "psai_built"
    (built / "labels").mkdir(parents=True, exist_ok=True)

    def status(job, **f):
        (st / f"{job}.json").write_text(json.dumps(dict(job=job, **f)))

    status("download", state="done", started=now - 9000, ended=now - 8000, updated=now - 8000, have=3167, total=3167,
           detail="3167 of 3167 videos; Qwen3-0.6B ready", resources={"cpu": 8, "mem_gib": 8})
    status("encode", state="done", started=now - 8000, ended=now - 7400, updated=now - 7400, total=3085, done=3080,
           failed=5, detail="3080 encoded, 5 failed", resources={"cpu": 8, "mem_gib": 16, "containers": 40})
    status("preflight", state="done", started=now - 9500, ended=now - 9400, updated=now - 9400,
           resources={"cpu": 4, "mem_gib": 8}, detail="7 ok, 0 failed, 2 skipped",
           checks=[{"check": "volume", "ok": True, "detail": "the volume is mounted and writable"},
                   {"check": "nemotron sees images", "ok": True,
                    "detail": '{"ok": true, "expected": {"A": {"side": "right", "number": 32}}}'},
                   {"check": "encode one video", "ok": None, "detail": "no source videos in the volume yet"}])
    status("label", state="running", started=now - 3600, updated=now - 30, tasks_total=3000, provider="nemotron",
           detail="pass 1", resources={"cpu": 4, "mem_gib": 8},
           vision={"ok": True, "seconds": 9.5}, label_check={"ok": True, "coverage": 1.0, "actions": 14})
    status("train", state="running", started=now - 7200, updated=now - (3600 if stale_train else 20),
           detail="step 1200", run="v1", resources={"gpu": "H100:8", "cpu": 48, "mem_gib": 256})
    (st / "train.log").write_text("== train started\n== stage eye\nstep=1200 loss=0.41\n")

    rows = []
    for i in range(3167):
        rows.append({"id": f"t{i:05d}", "split": "train", "app": "x", "has_video": True, "aligned": i % 40 != 0,
                     "encoded": i < 3080, "actions": 15, "labelled": False, "excluded": i in (5, 6, 7)})
    (built / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    with (built / "labels" / "progress_nemotron.jsonl").open("w") as f:
        for k in range(400):
            t = now - 3600 + k * 9
            if k % 50 == 7:
                f.write(json.dumps({"tid": f"t{k:05d}", "status": "failed", "time": t, "seconds": 900,
                                    "error": "HTTPError: HTTP Error 503: content safety screening is temporarily unavailable"}) + "\n")
            else:
                f.write(json.dumps({"tid": f"t{k:05d}", "status": "sent", "time": t, "labels": 14, "expected": 14 if k % 9 else 15,
                                    "problems": 0 if k % 9 else 1, "requests": 1, "seconds": 120 + k % 60,
                                    "tokens_in": 9000, "tokens_out": 3000, "truncated": 0}) + "\n")
    resp = built / "labels" / "responses_nemotron"
    resp.mkdir(exist_ok=True)
    (resp / "t00399.json").write_text(json.dumps({"answers": {"3": {"command": "open the Settings menu", "target":
                                                                     "Settings button", "useful": True}}}))

    run = root / "runs" / "v1_eye"
    run.mkdir(parents=True, exist_ok=True)
    (run / "args.json").write_text(json.dumps({"steps": "20000", "run": "v1_eye", "batch": "32"}))
    with (run / "log.jsonl").open("w") as f:
        for s in range(0, 1201, 20):
            loss = 1.6 * math.exp(-s / 500) + 0.35 + 0.02 * math.sin(s / 37)
            if nan_run and s >= 1160:
                loss = float("nan")
            f.write(json.dumps({"step": s, "time_h": round(s / 600, 4), "skipped": 0, "loss": loss,
                                "grad": 1.0 + 0.3 * math.cos(s / 50), "lr": 3e-4 * min(1, s / 200),
                                "clips_per_s": 410 + 10 * math.sin(s / 90)}) + "\n")
            if s and s % 400 == 0:
                f.write(json.dumps({"step": s, "time_h": round(s / 600, 4), "skipped": 0,
                                    "val_loss": 1.4 * math.exp(-s / 600) + 0.4}) + "\n")
    with (st / "gpu.jsonl").open("w") as f:
        for k in range(60):
            t = now - 1800 + k * 30
            for g in range(8):
                f.write(json.dumps({"time": t, "index": g, "util": 85 + (g * 3 + k) % 12, "mem_used": 61000 + g * 300,
                                    "mem_total": 81559, "power": 610, "temp": 66}) + "\n")
    return root


if __name__ == "__main__":
    print(build(Path(sys.argv[1])))
