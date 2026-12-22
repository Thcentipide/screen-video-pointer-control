"""How much does each extra cached history frame cost? Graph-replayed streaming step, real weights, float16.
15 cached frames is the most the trained time positions (0..15) allow: a 16-frame window.
Usage: python -I bench/history_cost.py
"""
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vac import levjepa  # noqa: E402

print("cached frames: 1 / 3 / 7 / 15   (ms per step, average of commit and non-commit steps; overview + 160 crop)")
for size, (W, H) in (("S", (480, 272)), ("S", (640, 368)), ("B", (480, 272))):
    enc = levjepa.load_encoder(ROOT / "weights" / f"levjepa_vit-{size.lower()}.pt", size, dtype=torch.float16)
    row = []
    for past in (1, 3, 7, 15):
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
        t = time.perf_counter()
        for _ in range(40):
            ov.step(a), cr.step(c)
        torch.cuda.synchronize()
        row.append(1000 * (time.perf_counter() - t) / 40)
        del ov, cr
    print(f"ViT-{size} {W}x{H}: " + " / ".join(f"{x:.1f}" for x in row), flush=True)
    del enc
