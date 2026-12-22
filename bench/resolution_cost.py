"""How far can the overview resolution go? Graph-replayed streaming step (overview with [CLS] + 160 crop),
real weights, float16, for ViT-B and ViT-S at several 16:9-ish sizes and two history lengths.
Usage: python -I bench/resolution_cost.py
"""
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vac import levjepa  # noqa: E402

SIZES = {
    "B": [(480, 272), (512, 288), (544, 304), (576, 320), (608, 336), (640, 368)],
    "S": [(640, 368), (720, 400), (800, 448), (880, 496), (960, 544)],
}
rows = []
for size, res in SIZES.items():
    enc = levjepa.load_encoder(ROOT / "weights" / f"levjepa_vit-{size.lower()}.pt", size, dtype=torch.float16)
    for W, H in res:
        for past in (1, 3):
            torch.cuda.empty_cache()
            ov = levjepa.Stream(enc, H // 16, W // 16, past=past, every=4, cls=True)
            cr = levjepa.Stream(enc, 10, 10, past=past, every=4)
            a = torch.randn(1, 3, H, W, device="cuda", dtype=torch.float16)
            c = torch.randn(1, 3, 160, 160, device="cuda", dtype=torch.float16)
            ov.prime(a)
            cr.prime(c)
            for _ in range(8):
                ov.step(a), cr.step(c)
            torch.cuda.synchronize()
            ts = []
            for _ in range(60):
                t = time.perf_counter()
                ov.step(a), cr.step(c)
                torch.cuda.synchronize()
                ts.append(1000 * (time.perf_counter() - t))
            ts.sort()
            row = dict(eye=size, W=W, H=H, tokens=(W // 16) * (H // 16), frames=past + 1,
                       mean_ms=round(sum(ts) / len(ts), 1), p95_ms=round(ts[int(0.95 * len(ts))], 1))
            print(row, flush=True)
            rows.append(row)
            del ov, cr
    del enc
out = ROOT / "results" / f"resolution_cost_{time.strftime('%Y%m%d_%H%M%S')}.json"
out.write_text(json.dumps(rows, indent=1))
print("saved", out)
