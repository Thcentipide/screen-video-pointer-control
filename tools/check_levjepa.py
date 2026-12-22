"""Checks that our LeVJEPA encoder really runs the downloaded weights correctly.

1. Strict load: every tensor name and shape matches, nothing missing or left over.
2. Streaming: encoding frame by frame with the cache gives the same patch features as the whole clip.
3. Behaviour: the training task. Each clip gives one large view and six small crops; the projected
   [CLS] of every crop should point to its own clip's large view. Trained weights should do this far
   better than random weights, and a deliberately wrong position code should hurt.
Clips come from our own simulated desktop (vac.screen), sampled at 7.5 fps like training's 8 fps.

Usage: python -I tools/check_levjepa.py weights/levjepa_vit-s.pt S
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vac import levjepa  # noqa: E402
from vac.control import Expert  # noqa: E402
from vac.screen import BLOCK, World  # noqa: E402

path, size = sys.argv[1], sys.argv[2]
dev = "cuda"
blob = torch.load(path, map_location="cpu", weights_only=True)

# ---- 1. strict load
enc = levjepa.Encoder(size)
missing = enc.load_state_dict(blob["online"], strict=True)
print("1. strict load of online and EMA encoders: OK", missing)
enc_ema = levjepa.Encoder(size)
enc_ema.load_state_dict(blob["ema"], strict=True)
enc = enc.to(dev).float().eval().requires_grad_(False)
enc_ema = enc_ema.to(dev).float().eval().requires_grad_(False)


def projector(d_in):
    p = nn.Sequential(nn.Linear(d_in, 2048), nn.BatchNorm1d(2048), nn.GELU(), nn.Linear(2048, 256))
    sd = {k.replace("proj.", "", 1): v for k, v in blob["projector"].items()}
    sd["1.num_batches_tracked"] = sd["1.num_batches_tracked"].long()
    p.load_state_dict(sd, strict=True)
    return p.to(dev).eval()


proj = projector(enc.dim)


# ---- clips from the simulated desktop
def clip(seed, task, frames=16, every=4):
    w, e, out = World(seed, task), Expert(), []
    while len(out) < frames:
        block, _ = e.act(w)
        if w.completed or w.blocked:
            block = np.zeros_like(block)
            block[:, 0] = np.random.default_rng(seed + len(out)).normal(0, 6, BLOCK)  # keep the cursor moving
        q = w.pending + [(float(a), float(b), int(c > 0.5)) for a, b, c in block]
        for dx, dy, b in q[:BLOCK]:
            w._one_tick(dx, dy, b)
            if w.tick % every == 0 and len(out) < frames:
                out.append(w.render())
        w.pending = q[BLOCK:]
    return np.stack(out)  # (T, 360, 640, 3) uint8


rng = np.random.default_rng(0)
tasks = ("moving", "drag", "click")
clips = [clip(1000 + i, tasks[i % 3]) for i in range(48)]
print(f"made {len(clips)} clips of 16 frames from the simulator")


def views(c, rng):
    """One large view (scale 0.8-1) at 224 and six small crops (scale 0.02-0.4) at 96, same window every frame."""
    v = torch.from_numpy(c).to(dev).permute(3, 0, 1, 2).float() / 255  # (3, T, H, W)
    _, T, H, W = v.shape

    def crop(lo, hi, out):
        area = H * W * rng.uniform(lo, hi)
        ar = np.exp(rng.uniform(np.log(0.75), np.log(4 / 3)))
        h = int(min(H, np.sqrt(area / ar)))
        w = int(min(W, np.sqrt(area * ar)))
        y, x = rng.integers(0, H - h + 1), rng.integers(0, W - w + 1)
        return F.interpolate(v[:, :, y:y + h, x:x + w], size=(out, out), mode="bilinear", antialias=True, align_corners=False)

    return crop(0.8, 1.0, 224)[None], torch.stack([crop(0.02, 0.4, 96) for _ in range(6)])


@torch.inference_mode()
def score(model, proj):
    g, l = zip(*(views(c, np.random.default_rng(7 + i)) for i, c in enumerate(clips)))
    zg = torch.cat([proj(model(x)[:, 0]) for x in g])                      # (N, 256)
    zl = torch.stack([proj(model(x)[:, 0]) for x in l])                    # (N, 6, 256)
    sim = F.normalize(zl, dim=-1) @ F.normalize(zg, dim=-1).T              # (N, 6, N)
    hit = (sim.argmax(-1) == torch.arange(len(clips), device=dev)[:, None]).float().mean().item()
    mse = (zl - zg[:, None]).square().mean().item()
    spread = zg.var(0).mean().item()
    return hit, mse, spread


# ---- 2. streaming: first step after priming equals whole-clip encoding; CUDA graph equals eager maths
with torch.inference_mode():
    x = torch.from_numpy(clips[0][:8]).to(dev).permute(3, 0, 1, 2).float()[None] / 255
    x = F.interpolate(x[0].permute(1, 0, 2, 3), size=(224, 224), mode="area").permute(1, 0, 2, 3)[None]
    clip4 = torch.cat([x[:, :, :1].expand(-1, -1, 3, -1, -1), x[:, :, 1:2]], 2)  # still screen x3, then a new frame
    whole = enc_ema(clip4)[:, 1 + 3 * 196:]
    xs = (x - enc_ema.mean) / enc_ema.std
    a = levjepa.Stream(enc_ema, 14, 14, past=3, every=4, graphs=True)
    r = levjepa.Stream(enc_ema, 14, 14, past=3, every=4, graphs=False)
    a.prime(xs[:, :, 0]); r.prime(xs[:, :, 0])
    y = a.step(xs[:, :, 1]).clone(); y_ref = r.step(xs[:, :, 1], path="ref")
    print(f"2. first streamed step vs whole clip: largest difference {(y - whole).abs().max().item() / whole.abs().max().item():.2e} of range")
    worst = 1.0
    for t in range(2, 8):
        worst = min(worst, F.cosine_similarity(a.step(xs[:, :, t]).clone(), r.step(xs[:, :, t], path="ref"), dim=-1).min().item())
    print(f"   CUDA-graph stream vs eager reference over 6 more steps: worst token cosine {worst:.5f}")

# ---- 3. behaviour on the training task
chance = 1 / len(clips)
hit, mse, spread = score(enc, proj)
print(f"3. crop -> own clip, trained weights (online encoder + projector): {hit:.0%} (chance {chance:.0%}), "
      f"projected distance {mse:.3f}, spread {spread:.3f}")

rnd = levjepa.Encoder(size).to(dev).eval()
for m in rnd.modules():
    if isinstance(m, nn.Linear):
        nn.init.trunc_normal_(m.weight, std=0.02)
        nn.init.zeros_(m.bias)
hit_r, mse_r, spread_r = score(rnd, proj)
print(f"   random encoder, same projector: {hit_r:.0%}, distance {mse_r:.3f}, spread {spread_r:.3f}")

orig = levjepa._rotate


def wrong_rotate(x, sin, cos):  # the other common RoPE layout: rotate halves instead of adjacent pairs
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat([-b, a], -1) * sin


levjepa._rotate = wrong_rotate
hit_w, mse_w, spread_w = score(enc, proj)
levjepa._rotate = orig
print(f"   trained weights with the wrong RoPE layout: {hit_w:.0%}, distance {mse_w:.3f}")


def no_time(t, h, w, dtype, _orig=levjepa.Encoder.tables):
    return None


# frames shuffled in time: the encoder is causal, so order should matter for the summary
with torch.inference_mode():
    keep = clips
    clips = [c[np.random.default_rng(i).permutation(16)] for i, c in enumerate(keep)]
    g_shuf, _ = views(clips[0], np.random.default_rng(7))
    clips = keep
    g0, _ = views(clips[0], np.random.default_rng(7))
    c0, c1 = proj(enc(g0)[:, 0]), proj(enc(g_shuf)[:, 0])
    print(f"   same clip, frames shuffled: projected [CLS] cosine {F.cosine_similarity(c0, c1).item():.3f} "
          f"(1.0 would mean time order is ignored)")
