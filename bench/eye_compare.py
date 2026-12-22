"""Which eye reads motion best on consecutive frames? ViT-S vs ViT-B at several overview sizes.

The history sweep (bench/history_sweep.py) found that frames 33 ms apart beat the 133 ms spacing the
original eye comparison (bench/probes.py) used. This reruns the comparison at 33 ms, with 8 frames (as
asked) and 4 frames (the recommended stream window), on exactly the sweep's pairs: same desktops, same
random draws, same mirrored-pair task and probe. Frames are rendered once at 1080p and resized per eye.
Features (final-frame tokens) go to data/eye_compare_feats/.

Usage: python -I bench/eye_compare.py [pairs_train] [pairs_test]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I leaves the script's folder off sys.path

import numpy as np
import torch
import torch.nn.functional as F

import history_sweep as hs  # noqa: E402  (also puts the project root on sys.path)
from history_sweep import ROOT, D, T, BANDS, bounce, dk  # noqa: F401
from probes import Probe, make_desktop, patch_centres, TARGET, TARGET_SIZE
from vac import levjepa

EYES = {"S480": ("S", 480, 272), "S640": ("S", 640, 368), "S720": ("S", 720, 400), "B480": ("B", 480, 272)}
FRAMES = (8, 4)  # history lengths, all 1 screen frame (33 ms) apart
OUT = ROOT / "data" / "eye_compare_feats"


def render_pair(d, rng):
    """Same random draws, in the same order, as history_sweep.render_pair, so pair p is the sweep's pair p.
    Returns full-resolution float16 frames on the GPU keyed by signed offset (+k forward, -k mirrored)."""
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
    for k in range(-(max(FRAMES) - 1), max(FRAMES)):
        dt = k / 30
        pos = bounce(final - dt * vel, lo_i, hi_i)
        tpos = bounce(tp - dt * tv, lo_t, hi_t)
        for ic, (x, y) in zip(d.icons, pos):
            ic["x"], ic["y"] = x, y
        d.extra = [lambda f, tpos=tpos: dk.paste(f, TARGET, int(round(tpos[0])), int(round(tpos[1])))]
        frames[k] = torch.from_numpy(d.frame()).to(D).permute(2, 0, 1)[None].to(T) / 255
    loc = (tp + TARGET_SIZE / 2) / [dk.W, dk.H]
    return frames, loc, theta, speed


def names():
    return [f"{e}-N{n}" for e in EYES for n in FRAMES]


@torch.inference_mode()
def extract(pairs_train, pairs_test):
    OUT.mkdir(parents=True, exist_ok=True)
    encs = {s: levjepa.load_encoder(ROOT / f"weights/levjepa_vit-{s.lower()}.pt", s, dtype=T) for s in ("S", "B")}
    total = 2 * (pairs_train + pairs_test)
    mm = {}
    for e, (s, w, h) in EYES.items():
        for n in FRAMES:
            mm[f"{e}-N{n}"] = np.lib.format.open_memmap(OUT / f"{e}-N{n}.npy", mode="w+", dtype=np.float16,
                                                        shape=(total, (h // 16) * (w // 16), encs[s].dim))
    labels, rng, t0, faults = [], np.random.default_rng(1), time.time(), []
    for p in range(pairs_train + pairs_test):
        if p % 10 == 0:  # test pairs use desktops never seen in training (same seeds as the sweep)
            d = make_desktop(20_000 + p // 10 if p < pairs_train else 80_000 + p // 10)
        frames, loc, theta, speed = render_pair(d, rng)
        for v in (0, 1):
            labels.append(dict(i=2 * p + v, pair=p, test=p >= pairs_train, x=float(loc[0]), y=float(loc[1]),
                               speed=float(speed), theta=float(theta if v == 0 else (theta + np.pi) % (2 * np.pi))))
        for e, (s, w, h) in EYES.items():
            small = {k: F.interpolate(f, size=(h, w), mode="area")[0] for k, f in frames.items()}
            ntok = (h // 16) * (w // 16)
            for n in FRAMES:
                x = torch.stack([torch.stack([small[sign * k] if k else small[0] for k in range(n - 1, -1, -1)], 1)
                                 for sign in (1, -1)])  # forward, mirrored; oldest first, final frame last
                for attempt in range(4):  # rare non-finite encodes have been seen; retry and log them
                    tok = encs[s](x, grid="raw")[:, 1:].unflatten(1, (n, ntok))[:, -1]
                    if torch.isfinite(tok).all():
                        break
                    print(f"  NON-FINITE encode: pair {p} {e}-N{n} attempt {attempt}", flush=True)
                    faults.append(dict(pair=p, config=f"{e}-N{n}", attempt=attempt))
                mm[f"{e}-N{n}"][2 * p:2 * p + 2] = tok.float().cpu().numpy().astype(np.float16)
        if p % 50 == 49:
            print(f"  {p + 1} pairs encoded, {time.time() - t0:.0f} s", flush=True)
    for a in mm.values():
        a.flush()
    (OUT / "labels.json").write_text(json.dumps(labels))
    (OUT / "faults.json").write_text(json.dumps(faults))
    print(f"extraction done: {len(faults)} non-finite encodes", flush=True)


def same_as_sweep(labels):
    """Check pair identity against the sweep: labels, and B480 8-frame tokens of the first pairs."""
    old = hs.OUT / "labels.json"
    if not old.exists():
        return "sweep features not found; skipped"
    ref = {l["i"]: l for l in json.loads(old.read_text())}
    lab_ok = all(abs(ref[l["i"]][k] - l[k]) < 1e-9 for l in labels for k in ("x", "y", "theta", "speed"))
    a = np.load(OUT / "B480-N8.npy", mmap_mode="r")[:20].astype(np.float32)
    b = np.load(hs.OUT / "N8-s1.npy", mmap_mode="r")[:20].astype(np.float32)
    cos = (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-9)
    return f"labels identical: {lab_ok}; B480-N8 vs sweep N8-s1 token cosine, worst over 20 samples: {cos.min():.5f}"


def train_eval(name, labels, feats, steps=800, seed=0):
    _, w, h = EYES[name.split("-")[0]]
    pos = patch_centres(w, h).to(D)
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
    test_x, test_y = feats[te].float(), lab[te].to(D)
    skipped = 0
    for _ in range(steps):
        b = np.sort(rng.choice(tr, 64, replace=False))
        y = lab[b].to(D)
        loc, dv, _ = probe(feats[b].float(), pos)
        loss = (loc - y[:, :2]).abs().sum(-1).mean() * 10 + (1 - F.cosine_similarity(dv, y[:, 2:], dim=-1)).mean()
        opt.zero_grad()
        loss.backward()
        # Rare one-off NaNs have hit probe runs (never reproducible), so skip and count any bad update
        # rather than let it poison the weights.
        if not (torch.isfinite(loss) and all(torch.isfinite(q.grad).all() for q in probe.parameters())):
            skipped += 1
            opt.zero_grad()
            sched.step()
            continue
        opt.step()
        sched.step()
    with torch.no_grad():
        loc, dv, _ = probe(test_x, pos)
    px = ((loc - test_y[:, :2]) * torch.tensor([dk.W, dk.H], device=D)).norm(dim=-1).cpu().numpy()
    ang = np.degrees(np.arccos(F.cosine_similarity(dv, test_y[:, 2:], dim=-1).clamp(-1, 1).cpu().numpy()))
    pair_ok = (ang < 90).reshape(-1, 2).all(1)
    pair_speed = speed[te].reshape(-1, 2)[:, 0]
    r = dict(config=name, loc_median_px=float(np.median(px)), loc_within_40px=float((px < 40).mean()),
             dir_median_deg=float(np.median(ang)), pairs_both_right=float(pair_ok.mean()), skipped_steps=skipped)
    for band, (lo, hi) in BANDS.items():
        sel = (pair_speed >= lo) & (pair_speed < hi)
        r[f"pairs_{band}"] = float(pair_ok[sel].mean())
    return r


if __name__ == "__main__":
    n_tr = int(sys.argv[1]) if len(sys.argv) > 1 else 800
    n_te = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    extract(n_tr, n_te)
    labels = json.loads((OUT / "labels.json").read_text())
    print(same_as_sweep(labels), flush=True)
    bad = set()
    for name in names():
        a = np.load(OUT / f"{name}.npy", mmap_mode="r")
        for i in range(0, len(a), 100):
            fin = np.isfinite(np.asarray(a[i:i + 100])).all((1, 2))
            bad |= {(i + j) // 2 for j in np.where(~fin)[0]}
    labels = [l for l in labels if l["pair"] not in bad]
    print(f"dropped non-finite pairs: {sorted(bad)}", flush=True)
    results = []
    for name in names():
        feats = torch.from_numpy(np.load(OUT / f"{name}.npy")).to(D)
        runs = [train_eval(name, labels, feats, seed=s) for s in range(3)]
        del feats
        torch.cuda.empty_cache()
        r = {k: (float(np.mean([x[k] for x in runs])) if isinstance(runs[0][k], float) else runs[0][k]) for k in runs[0]}
        r["seeds_pairs_both_right"] = [x["pairs_both_right"] for x in runs]
        r["skipped_steps"] = sum(x["skipped_steps"] for x in runs)
        results.append(r)
        bands = " ".join(f"{b.split()[0]} {r['pairs_' + b]:.0%}" for b in BANDS)
        seeds = "/".join(f"{x:.0%}" for x in r["seeds_pairs_both_right"])
        print(f"{name:8s} | target {r['loc_median_px']:4.0f} px (within 40: {r['loc_within_40px']:.0%}) | motion "
              f"{r['dir_median_deg']:5.1f} deg | pairs both right {r['pairs_both_right']:.0%} (seeds {seeds}) | "
              f"{bands} | skipped steps {r['skipped_steps']}", flush=True)
    out = ROOT / "results" / f"eye_compare_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.write_text(json.dumps(results, indent=1))
    print("saved", out)
