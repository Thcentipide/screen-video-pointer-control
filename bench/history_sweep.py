"""How many history frames, and how far apart? Mirrored-pair probe on the frozen ViT-B 480x272 eye.

Same task as bench/probes.py: find a red star on a busy synthetic 1080p desktop and tell which way it was
moving. Pairs share an identical final frame with opposite incoming motion, so only history separates them.
Changes for the sweep:
  - history of N = 1, 2, 4, 8, 16 frames (16 is the most the trained time positions allow),
    spaced 1, 2, 4 or 8 screen frames apart (33, 67, 133, 267 ms at 30 fps);
  - target speed 40-400 px/s (results also split slow / medium / fast), icons 60-200 px/s;
  - objects bounce off the screen edges so long histories stay on screen (direction at the final frame
    is unchanged; older motion may point elsewhere, as in real use).
Every config sees exactly the same pairs. Features (final-frame tokens) go to data/history_feats/.

Usage: python -I bench/history_sweep.py [pairs_train] [pairs_test]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))
from vac import levjepa  # noqa: E402
import desktop as dk  # noqa: E402
from probes import Probe, make_desktop, patch_centres, TARGET, TARGET_SIZE  # noqa: E402

D, T = "cuda", torch.float16
W, H = 480, 272
OUT = ROOT / "data" / "history_feats"
CONFIGS = {"N1": (1, 1)}
for s in (1, 2, 4, 8):
    for n in (2, 4, 8, 16):
        CONFIGS[f"N{n}-s{s}"] = (n, s)
TIMES = sorted({k * s for n, s in CONFIGS.values() for k in range(n)})  # history offsets in screen frames
BANDS = {"slow <120": (0, 120), "mid 120-250": (120, 250), "fast >250": (250, 1e9)}


def bounce(p, lo, hi):
    span = hi - lo
    m = np.mod(p - lo, 2 * span)
    return lo + np.where(m < span, m, 2 * span - m)


def render_pair(d, rng):
    """Every needed frame for one pair, resized to the overview, keyed by signed offset (+k = k frames before
    the final frame on the forward history, -k = the mirrored history)."""
    n = len(d.icons)
    final = np.stack([rng.uniform(20, dk.W - 90, n), rng.uniform(20, dk.H - 140, n)], 1)
    ang = rng.uniform(0, 2 * np.pi, n)
    vel = np.stack([np.cos(ang), np.sin(ang)], 1) * rng.uniform(60, 200, (n, 1))
    tp = np.array([rng.uniform(140, dk.W - 200), rng.uniform(140, dk.H - 250)])
    theta = rng.uniform(0, 2 * np.pi)
    speed = rng.uniform(40, 400)
    tv = np.array([np.cos(theta), np.sin(theta)]) * speed
    lo_i, hi_i = np.array([20, 20]), np.array([dk.W - 90, dk.H - 140])
    lo_t, hi_t = np.array([40, 40]), np.array([dk.W - 100, dk.H - 150])
    frames = {}
    for k in sorted({t for t in TIMES} | {-t for t in TIMES}):
        dt = k / 30
        pos = bounce(final - dt * vel, lo_i, hi_i)
        tpos = bounce(tp - dt * tv, lo_t, hi_t)
        for ic, (x, y) in zip(d.icons, pos):
            ic["x"], ic["y"] = x, y
        d.extra = [lambda f, tpos=tpos: dk.paste(f, TARGET, int(round(tpos[0])), int(round(tpos[1])))]
        img = torch.from_numpy(d.frame()).to(D).permute(2, 0, 1)[None].to(T) / 255
        frames[k] = F.interpolate(img, size=(H, W), mode="area")[0]
    loc = (tp + TARGET_SIZE / 2) / [dk.W, dk.H]
    return frames, loc, theta, speed


@torch.inference_mode()
def extract(pairs_train, pairs_test):
    OUT.mkdir(parents=True, exist_ok=True)
    enc = levjepa.load_encoder(ROOT / "weights/levjepa_vit-b.pt", "B", dtype=T)
    total = 2 * (pairs_train + pairs_test)
    ntok = (H // 16) * (W // 16)
    mm = {name: np.lib.format.open_memmap(OUT / f"{name}.npy", mode="w+", dtype=np.float16,
                                          shape=(total, ntok, enc.dim)) for name in CONFIGS}
    labels, rng, t0, faults = [], np.random.default_rng(1), time.time(), []
    for p in range(pairs_train + pairs_test):
        if p % 10 == 0:  # test pairs use desktops never seen in training
            d = make_desktop(20_000 + p // 10 if p < pairs_train else 80_000 + p // 10)
        frames, loc, theta, speed = render_pair(d, rng)
        for v in (0, 1):
            labels.append(dict(i=2 * p + v, pair=p, test=p >= pairs_train, x=float(loc[0]), y=float(loc[1]),
                               speed=float(speed), theta=float(theta if v == 0 else (theta + np.pi) % (2 * np.pi))))
        for name, (n, s) in CONFIGS.items():
            clips = []
            for sign in (1, -1):  # forward history, mirrored history; oldest first, final frame last
                clips.append(torch.stack([frames[sign * k * s] if k else frames[0] for k in range(n - 1, -1, -1)], 1))
            x = torch.stack(clips)
            for attempt in range(4):  # a rare non-finite encode has been seen; retry and log it
                tok = enc(x, grid="raw")[:, 1:].unflatten(1, (n, ntok))[:, -1]
                if torch.isfinite(tok).all():
                    break
                print(f"  NON-FINITE encode: pair {p} config {name} attempt {attempt}", flush=True)
                faults.append(dict(pair=p, config=name, attempt=attempt))
            mm[name][2 * p:2 * p + 2] = tok.float().cpu().numpy().astype(np.float16)
        if p % 50 == 49:
            print(f"  {p + 1} pairs encoded, {time.time() - t0:.0f} s", flush=True)
    for a in mm.values():
        a.flush()
    (OUT / "labels.json").write_text(json.dumps(labels))
    (OUT / "faults.json").write_text(json.dumps(faults))
    print(f"extraction done: {len(faults)} non-finite encodes (all retried)", flush=True)


def train_eval(name, labels, steps=800, seed=0, feats=None):
    pos = patch_centres(W, H).to(D)
    tr = np.array([l["i"] for l in labels if not l["test"]])
    te = np.sort(np.array([l["i"] for l in labels if l["test"]]))
    lab = torch.zeros(len(feats), 4)
    speed = np.zeros(len(feats))
    for l in labels:
        lab[l["i"]] = torch.tensor([l["x"], l["y"], np.cos(l["theta"]), np.sin(l["theta"])])
        speed[l["i"]] = l["speed"]
    torch.manual_seed(seed)
    probe = Probe(feats.shape[-1]).to(D)
    opt = torch.optim.AdamW(probe.parameters(), lr=1e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps)
    rng = np.random.default_rng(seed)
    test_x = feats[te].float()
    test_y = lab[te].to(D)
    for _ in range(steps):
        b = np.sort(rng.choice(tr, 64, replace=False))
        x = feats[b].float()
        y = lab[b].to(D)
        loc, dv, _ = probe(x, pos)
        loss = (loc - y[:, :2]).abs().sum(-1).mean() * 10 + (1 - F.cosine_similarity(dv, y[:, 2:], dim=-1)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    with torch.no_grad():
        loc, dv, _ = probe(test_x, pos)
    px = ((loc - test_y[:, :2]) * torch.tensor([dk.W, dk.H], device=D)).norm(dim=-1).cpu().numpy()
    ang = np.degrees(np.arccos(F.cosine_similarity(dv, test_y[:, 2:], dim=-1).clamp(-1, 1).cpu().numpy()))
    pair_ok = (ang < 90).reshape(-1, 2).all(1)
    pair_speed = speed[te].reshape(-1, 2)[:, 0]
    r = dict(config=name, frames=CONFIGS[name][0], spacing_ms=round(CONFIGS[name][1] * 1000 / 30),
             loc_median_px=float(np.median(px)), loc_within_40px=float((px < 40).mean()),
             dir_median_deg=float(np.median(ang)), pairs_both_right=float(pair_ok.mean()))
    for band, (lo, hi) in BANDS.items():
        sel = (pair_speed >= lo) & (pair_speed < hi)
        r[f"pairs_{band}"] = float(pair_ok[sel].mean())
    return r


if __name__ == "__main__":
    n_tr = int(sys.argv[1]) if len(sys.argv) > 1 else 800
    n_te = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    if not (OUT / "labels.json").exists():
        extract(n_tr, n_te)
    labels = json.loads((OUT / "labels.json").read_text())
    bad = set()
    for name in CONFIGS:
        a = np.load(OUT / f"{name}.npy", mmap_mode="r")
        for i in range(0, len(a), 100):
            fin = np.isfinite(np.asarray(a[i:i + 100])).all((1, 2))
            bad |= {(i + j) // 2 for j in np.where(~fin)[0]}
    labels = [l for l in labels if l["pair"] not in bad]
    print(f"dropped non-finite pairs: {sorted(bad)}", flush=True)
    results = []
    for name in CONFIGS:
        feats = torch.from_numpy(np.load(OUT / f"{name}.npy")).to(D)  # ~1.6 GB float16 on the GPU
        runs = [train_eval(name, labels, seed=s, feats=feats) for s in range(3)]
        del feats
        torch.cuda.empty_cache()
        r = {k: (float(np.mean([x[k] for x in runs])) if isinstance(runs[0][k], float) else runs[0][k]) for k in runs[0]}
        r["spread_pairs"] = float(np.ptp([x["pairs_both_right"] for x in runs]))
        results.append(r)
        bands = " ".join(f"{b.split()[0]} {r['pairs_' + b]:.0%}" for b in BANDS)
        print(f"{name:8s} {r['frames']:2d} frames x {r['spacing_ms']:3d} ms | target {r['loc_median_px']:4.0f} px "
              f"(within 40: {r['loc_within_40px']:.0%}) | motion {r['dir_median_deg']:5.1f} deg | pairs both right "
              f"{r['pairs_both_right']:.0%} (spread {r['spread_pairs']:.0%}) | {bands}", flush=True)
    out = ROOT / "results" / f"history_sweep_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.write_text(json.dumps(results, indent=1))
    print("saved", out)
