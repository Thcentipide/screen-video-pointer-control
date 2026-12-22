"""Where to spend extra pixels instead: ViT-B 480x272 overview (4 frames) plus larger native-resolution
crops, or two crops (cursor + target). Graph-replayed streaming steps, real weights, float16.
Usage: python -I bench/crop_cost.py
"""
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vac import levjepa  # noqa: E402

enc = levjepa.load_encoder(ROOT / "weights" / "levjepa_vit-b.pt", "B", dtype=torch.float16)
rows = []
for crops in ([160], [224], [256], [320], [160, 160], [224, 224], [256, 256]):
    torch.cuda.empty_cache()
    ov = levjepa.Stream(enc, 17, 30, past=3, every=4, cls=True)
    a = torch.randn(1, 3, 272, 480, device="cuda", dtype=torch.float16)
    ov.prime(a)
    cs, imgs = [], []
    for s in crops:
        c = levjepa.Stream(enc, s // 16, s // 16, past=3, every=4)
        img = torch.randn(1, 3, s, s, device="cuda", dtype=torch.float16)
        c.prime(img)
        cs.append(c), imgs.append(img)

    def step():
        ov.step(a)
        for c, img in zip(cs, imgs):
            c.step(img)

    for _ in range(8):
        step()
    torch.cuda.synchronize()
    ts = []
    for _ in range(60):
        t = time.perf_counter()
        step()
        torch.cuda.synchronize()
        ts.append(1000 * (time.perf_counter() - t))
    ts.sort()
    row = dict(crops=crops, mean_ms=round(sum(ts) / len(ts), 1), p95_ms=round(ts[int(0.95 * len(ts))], 1))
    print(row, flush=True)
    rows.append(row)
    del ov, cs, imgs
out = ROOT / "results" / f"crop_cost_{time.strftime('%Y%m%d_%H%M%S')}.json"
out.write_text(json.dumps(rows, indent=1))
print("saved", out)
