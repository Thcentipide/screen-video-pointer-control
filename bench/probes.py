"""Frozen-eye probes: can a small probe on the frozen LeVJEPA tokens of the CURRENT frame
  (a) find a target on a busy desktop, and (b) tell which way it was moving over the last 0.4 s?

Each sample: a synthetic 1080p desktop (windows with text, 14 moving icons, taskbar) plus one target, a
red star drawn on top. The eye sees 4 frames 133 ms apart (3 history + current, as in the streaming
setup) encoded as one clip. Samples come in PAIRS with the identical final frame but opposite incoming
motion (every object's history mirrored), so only history can separate them.

Probe: per-token linear score -> softmax over the current frame's patches -> location = weighted patch
centre; direction = small MLP on the weighted token. Trained on 800 pairs, tested on 200 unseen pairs
from unseen desktops.

Configs: ViT-S 480x272, ViT-S 640x368, ViT-B 480x272 (raw grid positions); ViT-S 640 with grid squeezed
into the trained 0..13 range ("fit"); ViT-S 640 shown only the current frame ("no history");
a random-weight ViT-S 480 as a floor.

Usage: python -I bench/probes.py [pairs_train] [pairs_test]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))
from vac import levjepa  # noqa: E402
import desktop as dk  # noqa: E402

D, T = "cuda", torch.float16  # float16 tracks 32-bit far better than bfloat16 for ViT-S (checked)
STEP = 4 / 30  # seconds between history frames
TARGET_SIZE = 56
TARGET = dk.icon("star", dk.HUES[0], TARGET_SIZE)
OUT = ROOT / "data" / "probe_feats"

CONFIGS = {  # name: (size, (W, H), grid, frames used)
    "S480": ("S", (480, 272), "raw", 4),
    "S640": ("S", (640, 368), "raw", 4),
    "B480": ("B", (480, 272), "raw", 4),
    "S640-fit": ("S", (640, 368), "fit", 4),
    "S640-nohist": ("S", (640, 368), "raw", 1),
    "S480-random": ("Srand", (480, 272), "raw", 4),
}


def make_desktop(seed):
    d = dk.Desktop(seed)
    for ic in d.icons:  # no other red star on screen
        if ic["shape"] == "star" and ic["colour"] == 0:
            ic["colour"] = 3
            ic["img"] = dk.icon("star", dk.HUES[3], ic["size"])
    return d


def pair(d, rng):
    """Frames for one pair: shared final frame, forward history (3), mirrored history (3); and labels."""
    n = len(d.icons)
    final = np.stack([rng.uniform(20, dk.W - 90, n), rng.uniform(20, dk.H - 140, n)], 1)
    ang = rng.uniform(0, 2 * np.pi, n)
    vel = np.stack([np.cos(ang), np.sin(ang)], 1) * rng.uniform(60, 200, (n, 1))
    tp = np.array([rng.uniform(120, dk.W - 180), rng.uniform(120, dk.H - 230)])
    theta = rng.uniform(0, 2 * np.pi)
    tv = np.array([np.cos(theta), np.sin(theta)]) * rng.uniform(150, 360)

    def frame(k):  # k steps before the final frame; negative k = mirrored history
        pos = final - k * STEP * vel
        tpos = tp - k * STEP * tv
        for ic, (x, y) in zip(d.icons, pos):
            ic["x"], ic["y"] = x, y
        d.extra = [lambda f: dk.paste(f, TARGET, int(round(tpos[0])), int(round(tpos[1])))]
        return d.frame()

    last = frame(0)
    fwd = [frame(k) for k in (3, 2, 1)] + [last]
    rev = [frame(-k) for k in (3, 2, 1)] + [last]
    loc = (tp + TARGET_SIZE / 2) / [dk.W, dk.H]
    return (fwd, rev), loc, theta


def patch_centres(W, H):
    h, w = H // 16, W // 16
    r, c = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    return torch.tensor(np.stack([(c.ravel() + 0.5) * 16 / W, (r.ravel() + 0.5) * 16 / H], 1), dtype=torch.float32)


@torch.inference_mode()
def extract(pairs_train, pairs_test):
    OUT.mkdir(parents=True, exist_ok=True)
    encs = {"S": levjepa.load_encoder(ROOT / "weights/levjepa_vit-s.pt", "S", dtype=T),
            "B": levjepa.load_encoder(ROOT / "weights/levjepa_vit-b.pt", "B", dtype=T)}
    rnd = levjepa.Encoder("S")
    for m in rnd.modules():
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            nn.init.zeros_(m.bias)
    encs["Srand"] = rnd.to(D, T).eval()
    total = 2 * (pairs_train + pairs_test)
    mm = {}
    for name, (size, (W, H), grid, nf) in CONFIGS.items():
        dim = encs[size].dim
        mm[name] = np.lib.format.open_memmap(OUT / f"{name}.npy", mode="w+", dtype=np.float16,
                                             shape=(total, (H // 16) * (W // 16), dim))
    labels = []
    rng = np.random.default_rng(0)
    t0 = time.time()
    per_desktop = 10
    for p in range(pairs_train + pairs_test):
        if p % per_desktop == 0:  # test pairs use desktops never seen in training
            d = make_desktop(10_000 + p // per_desktop if p < pairs_train else 90_000 + p // per_desktop)
        (fwd, rev), loc, theta = pair(d, rng)
        for v, frames in enumerate((fwd, rev)):
            i = 2 * p + v
            labels.append(dict(i=i, pair=p, test=p >= pairs_train, x=float(loc[0]), y=float(loc[1]),
                               theta=float(theta if v == 0 else (theta + np.pi) % (2 * np.pi))))
            raw = torch.from_numpy(np.stack(frames)).to(D).permute(3, 0, 1, 2)[None].to(T) / 255  # (1,3,4,1080,1920)
            for name, (size, (W, H), grid, nf) in CONFIGS.items():
                clip = F.interpolate(raw[0].transpose(0, 1), size=(H, W), mode="area").transpose(0, 1)[None]
                clip = clip[:, :, -nf:]
                tok = encs[size](clip, grid=grid)[:, 1:].reshape(nf, -1, encs[size].dim)[-1]
                mm[name][i] = tok.float().cpu().numpy().astype(np.float16)
        if p % 100 == 99:
            print(f"  {p + 1} pairs encoded, {time.time() - t0:.0f} s", flush=True)
    for a in mm.values():
        a.flush()
    (OUT / "labels.json").write_text(json.dumps(labels))
    dk.Image.fromarray(fwd[-1]).resize((960, 540)).save(OUT / "example_final.png")


class Probe(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.score = nn.Linear(d, 1)
        self.dir = nn.Sequential(nn.Linear(d, 256), nn.GELU(), nn.Linear(256, 2))

    def forward(self, tok, pos):
        tok = self.norm(tok)
        a = self.score(tok).squeeze(-1).softmax(-1)
        return a @ pos, self.dir((a.unsqueeze(-1) * tok).sum(1)), a


def train_eval(name, labels, steps=800, seed=0):
    size, (W, H), grid, nf = CONFIGS[name]
    feats = np.load(OUT / f"{name}.npy", mmap_mode="r")
    pos = patch_centres(W, H).to(D)
    tr = np.array([l["i"] for l in labels if not l["test"]])
    te = np.array([l["i"] for l in labels if l["test"]])
    lab = torch.zeros(len(feats), 4)  # indexed by sample number
    for l in labels:
        lab[l["i"]] = torch.tensor([l["x"], l["y"], np.cos(l["theta"]), np.sin(l["theta"])])
    torch.manual_seed(seed)
    probe = Probe(feats.shape[-1]).to(D)
    opt = torch.optim.AdamW(probe.parameters(), lr=1e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps)
    rng = np.random.default_rng(seed)
    test_x = torch.from_numpy(np.ascontiguousarray(feats[np.sort(te)])).to(D).float()
    test_y = lab[np.sort(te)].to(D)
    for s in range(steps):
        b = np.sort(rng.choice(tr, 64, replace=False))
        x = torch.from_numpy(np.ascontiguousarray(feats[b])).to(D).float()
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
    cosang = F.cosine_similarity(dv, test_y[:, 2:], dim=-1).clamp(-1, 1).cpu().numpy()
    ang = np.degrees(np.arccos(cosang))
    ok = ang < 90
    pair_ok = ok.reshape(-1, 2).all(1)  # samples are stored pair by pair: forward, mirrored
    return dict(config=name, loc_median_px=float(np.median(px)), loc_within_40px=float((px < 40).mean()),
                dir_median_deg=float(np.median(ang)), dir_within_45=float((ang < 45).mean()),
                pairs_both_right=float(pair_ok.mean()), n_test=int(len(te)))


if __name__ == "__main__":
    n_tr = int(sys.argv[1]) if len(sys.argv) > 1 else 800
    n_te = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    if not (OUT / "labels.json").exists():
        extract(n_tr, n_te)
    labels = json.loads((OUT / "labels.json").read_text())
    # A rare, unexplained fault left 2 of 12,000 float16 encodes all-NaN (not reproducible in 300 repeats).
    # Drop any pair that is non-finite in any config, from every config, so all test sets stay identical.
    bad_pairs = set()
    for name in CONFIGS:
        a = np.load(OUT / f"{name}.npy", mmap_mode="r")
        for i in range(0, len(a), 100):
            fin = np.isfinite(np.asarray(a[i:i + 100])).all((1, 2))
            bad_pairs |= {(i + j) // 2 for j in np.where(~fin)[0]}
    labels = [l for l in labels if l["pair"] not in bad_pairs]
    print(f"dropped pairs with non-finite features: {sorted(bad_pairs)}; "
          f"{sum(not l['test'] for l in labels) // 2} train pairs, {sum(l['test'] for l in labels) // 2} test pairs", flush=True)
    results = []
    for name in CONFIGS:
        runs = [train_eval(name, labels, seed=s) for s in range(3)]
        r = {k: (float(np.mean([x[k] for x in runs])) if isinstance(runs[0][k], float) else runs[0][k]) for k in runs[0]}
        r["spread_pairs_both_right"] = float(np.ptp([x["pairs_both_right"] for x in runs]))
        results.append(r)
        print(f"{name:12s} target found: median {r['loc_median_px']:5.0f} px, within 40 px {r['loc_within_40px']:.0%} | "
              f"motion: median error {r['dir_median_deg']:5.1f} deg, within 45 deg {r['dir_within_45']:.0%} | "
              f"mirrored pairs both right {r['pairs_both_right']:.0%} (seed spread {r['spread_pairs_both_right']:.0%}, chance 25%)", flush=True)
    out = ROOT / "results" / f"probes_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.write_text(json.dumps(results, indent=1))
    print("saved", out)
