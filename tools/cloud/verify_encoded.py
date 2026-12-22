"""Check the encoded training videos: every task that should have one does, the change maps match the frame count,
a random frame decodes, and each loader can draw samples.

python -I tools/cloud/verify_encoded.py [--workers N]
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
BUILT = ROOT / "data" / "psai_built"


def check(tid):
    from vac.psai.video import FrameReader
    d = BUILT / "tasks" / tid
    t = json.loads((d / "task.json").read_text(encoding="utf-8"))
    v = t.get("video") or {}
    if not ((d / "video.mp4").exists() and (d / "change.npy").exists()):
        return tid, "missing video.mp4 or change.npy", 0
    n = len(np.load(d / "change.npy", mmap_mode="r"))
    if n != v.get("encoded_frames"):
        return tid, f"change.npy has {n} frames, task.json says {v.get('encoded_frames')}", 0
    try:
        r = FrameReader(d / "video.mp4")
        f = int(np.random.default_rng(len(tid)).integers(0, max(n - 4, 1)))
        x = r.read(f, min(f + 3, n - 1))
        r.close()
        if x.shape[1:] != (720, 1280, 3):
            return tid, f"frame shape {x.shape[1:]}", 0
    except Exception as e:  # noqa: BLE001
        return tid, f"decode failed: {type(e).__name__}: {str(e)[:100]}", 0
    return tid, None, (d / "video.mp4").stat().st_size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    rows = [json.loads(line) for line in open(BUILT / "manifest.jsonl", encoding="utf-8")]
    want = [r["id"] for r in rows if r["has_video"] and r["aligned"] and not r.get("excluded")]
    print(f"{len(want)} aligned tasks with usable video should be encoded")
    bad, total = [], 0
    with ProcessPoolExecutor(a.workers) as ex:
        for tid, err, size in ex.map(check, want, chunksize=8):
            total += size
            if err:
                bad.append((tid, err))
                print(f"  {tid}: {err}")
    print(f"{len(want) - len(bad)} ok, {len(bad)} bad; encoded videos {total / 1e9:.1f} GB")

    import torch  # noqa: F401
    from vac.psai.dataset import CommandSamples, ControlWindows, EyeClips
    for cls in (EyeClips, ControlWindows, CommandSamples):
        ds = cls(BUILT, diagnostic=True) if cls is CommandSamples else cls(BUILT)
        for i in range(3):
            s = ds[i]
            assert all(torch.isfinite(v.float()).all() for v in s.values() if isinstance(v, torch.Tensor)), cls
        print(f"  {cls.__name__}: {len(ds.tasks)} tasks, 3 samples drawn, all finite")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
