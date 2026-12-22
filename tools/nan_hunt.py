"""Find out why some whole-clip float16 encodes come out non-finite.
Re-creates chosen sweep pairs exactly (same seeds; frames of skipped pairs are not drawn), then encodes
their 2-frame clips repeatedly under several settings and reports which give non-finite tokens, and in
which block the first non-finite value appears.
Usage: python -I tools/nan_hunt.py <pair> [<pair> ...]
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))
import history_sweep as hs  # noqa: E402
from vac import levjepa  # noqa: E402

want = sorted(int(a) for a in sys.argv[1:])
rng = np.random.default_rng(1)
enc16 = levjepa.load_encoder(ROOT / "weights/levjepa_vit-b.pt", "B", dtype=torch.float16)
enc32 = levjepa.load_encoder(ROOT / "weights/levjepa_vit-b.pt", "B", dtype=torch.float32)
real_frame = None
for p in range(max(want) + 1):
    if p % 10 == 0:
        d = hs.make_desktop(20_000 + p // 10)
        real_frame = d.frame
    d.frame = real_frame if p in want else (lambda: np.zeros((1080, 1920, 3), np.uint8))
    frames, *_ = hs.render_pair(d, rng)
    if p not in want:
        continue
    for s in (1, 2, 4):
        for sign in (1, -1):
            clip = torch.stack([frames[sign * s], frames[0]], 1)[None]
            with torch.inference_mode():
                bad16 = sum(not torch.isfinite(enc16(clip, grid="raw")).all().item() for _ in range(20))
                x = clip.float()
                ok32 = torch.isfinite(enc32(x, grid="raw")).all().item()
                # trace the first non-finite block in one float16 pass
                v = (clip - enc16.mean) / enc16.std
                B, _, T, H, W = v.shape
                h, w = H // 16, W // 16
                t = enc16.patch_embed(v)
                t = torch.cat([enc16.cls_token.expand(B, -1, -1).to(t.dtype), t], 1)
                frame = torch.arange(T, device=t.device).repeat_interleave(h * w)
                n = frame.numel()
                mask = torch.zeros(n + 1, n + 1, dtype=torch.bool, device=t.device)
                mask[0] = True
                mask[1:, 1:] = frame[:, None] >= frame[None, :]
                tab = enc16.tables(*enc16.grid(torch.arange(T, device=t.device), h, w), t.dtype, 1)
                first, peak = None, 0.0
                for i, blk in enumerate(enc16.blocks):
                    t, _ = blk(t, tab, 1, None, mask)
                    peak = max(peak, t.float().abs().max().item())
                    if first is None and not torch.isfinite(t).all():
                        first = i
            print(f"pair {p} spacing {s} {'fwd' if sign > 0 else 'rev'}: non-finite in {bad16}/20 fp16 runs, "
                  f"fp32 finite {ok32}, traced first bad block {first}, peak |activation| {peak:.0f}", flush=True)
