"""Stream step cost for the eyes in bench/eye_compare.py, with history committed every tick (every=1,
frames 33 ms apart) or every 4th tick (every=4, 133 ms). A commit re-rotates the whole cached ring for
every layer (absolute RoPE), so every=1 pays that on each tick while every=4 pays it on one tick in four.
Graph-replayed overview with [CLS] plus a 160 crop, float16, real weights.

Usage: python -I bench/eye_cost.py
"""
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vac import levjepa  # noqa: E402

EYES = {"S480": ("S", 480, 272), "S640": ("S", 640, 368), "S720": ("S", 720, 400), "B480": ("B", 480, 272)}
rows = []
encs = {s: levjepa.load_encoder(ROOT / f"weights/levjepa_vit-{s.lower()}.pt", s, dtype=torch.float16) for s in "SB"}
for eye, (size, W, H) in EYES.items():
    for past in (3, 7):
        for every in (1, 4):
            torch.cuda.empty_cache()
            ov = levjepa.Stream(encs[size], H // 16, W // 16, past=past, every=every, cls=True)
            cr = levjepa.Stream(encs[size], 10, 10, past=past, every=every)
            a = torch.randn(1, 3, H, W, device="cuda", dtype=torch.float16)
            c = torch.randn(1, 3, 160, 160, device="cuda", dtype=torch.float16)
            ov.prime(a)
            cr.prime(c)
            for _ in range(8):
                ov.step(a), cr.step(c)
            torch.cuda.synchronize()
            ts = []
            for _ in range(120):
                t = time.perf_counter()
                ov.step(a), cr.step(c)
                torch.cuda.synchronize()
                ts.append(1000 * (time.perf_counter() - t))
            ts.sort()
            row = dict(eye=eye, frames=past + 1, every=every, spacing_ms=round(every * 1000 / 30),
                       mean_ms=round(sum(ts) / len(ts), 1), p95_ms=round(ts[int(0.95 * len(ts))], 1),
                       max_ms=round(ts[-1], 1))
            print(row, flush=True)
            rows.append(row)
            del ov, cr
out = ROOT / "results" / f"eye_cost_{time.strftime('%Y%m%d_%H%M%S')}.json"
out.write_text(json.dumps(rows, indent=1))
print("saved", out)
