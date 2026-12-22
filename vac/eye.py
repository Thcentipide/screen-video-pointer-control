"""The eye: LeVJEPA ViT-B, 4 consecutive frames, two views (480x272 overview, 160x160 pointer crop).

Eye         the encoder plus an optional motion input: each overview patch gets its change and age values
            (docs/data_pipeline.md 2.4) through a linear layer added to the patch embedding. The layer starts
            at zero, so an untrained Eye gives exactly the pretrained encoder's output.
encode      one batch of clips, with patches optionally dropped (masked training) and optional activation
            checkpointing. The residual stream stays in float32 under bf16 autocast (pure bf16 lost too much
            precision in this encoder, see results/levjepa_bench_notes.md).
make_keep   the step's masking pattern: a few random patches in the earlier frames, large blocks in the last.
Predictor   a small transformer that predicts the teacher's features for dropped patches (the JEPA loss).
EyeHeads    pointer position, velocity, moving, and "screen changed away from the pointer", from the tokens.
features    what the controller and the bridge read from a frozen eye: the last frame's tokens of both views.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from vac.levjepa import Block, Encoder

FRAMES, OV_H, OV_W, CR_HW = 4, 17, 30, 10     # patches: overview 17 x 30, crop 10 x 10
OV_LAST = OV_H * OV_W
CR_LAST = CR_HW * CR_HW


class Eye(nn.Module):
    def __init__(self, size="B", motion=True):
        super().__init__()
        self.size = size
        self.enc = Encoder(size)
        self.dim = self.enc.dim
        self.motion = nn.Linear(2, self.dim) if motion else None
        if motion:
            nn.init.zeros_(self.motion.weight)
            nn.init.zeros_(self.motion.bias)

    @classmethod
    def load(cls, path, motion=None):
        """Load a converted LeVJEPA checkpoint or a fine-tuned eye.pt ({"ema": encoder, "motion": layer})."""
        blob = torch.load(path, map_location="cpu", weights_only=True, mmap=True)   # mapped, not copied into RAM
        size = blob.get("size", "B")
        size = size if isinstance(size, str) else "B"
        has = blob.get("motion") is not None
        eye = cls(size, motion=has if motion is None else motion)
        eye.enc.load_state_dict(blob["ema"], strict=True)
        if has and eye.motion is not None:
            eye.motion.load_state_dict(blob["motion"])
        return eye

    def blob(self):
        """Saved form; vac.levjepa.load_encoder can read it too (it ignores the motion layer)."""
        return {"ema": {k: v.float().cpu() for k, v in self.enc.state_dict().items()}, "size": self.size,
                "motion": None if self.motion is None else {k: v.float().cpu() for k, v in self.motion.state_dict().items()}}


def encode(eye: Eye, video, maps=None, keep=None, ckpt=False):
    """video (B, T, 3, H, W) uint8 (or float in [0, 1]); maps (B, T, 2, h, w) change and age in [0, 1], or None.
    keep: sorted 1-D index of the patches to keep (one pattern for the whole batch), or None for all.
    Returns tokens (B, 1 + kept, C), [CLS] first."""
    enc = eye.enc
    x = video.permute(0, 2, 1, 3, 4)
    x = x.float() / 255 if video.dtype == torch.uint8 else x.float()
    x = (x - enc.mean) / enc.std
    B, _, T, H, W = x.shape
    h, w = H // 16, W // 16
    tok = enc.patch_embed(x.to(enc.patch_embed.proj.weight.dtype)).float()
    if maps is not None and eye.motion is not None:
        tok = tok + eye.motion(maps.permute(0, 1, 3, 4, 2).reshape(B, T * h * w, 2).to(eye.motion.weight.dtype)).float()
    dev = tok.device
    t, r, c = enc.grid(torch.arange(T, device=dev), h, w)
    frame = torch.arange(T, device=dev).repeat_interleave(h * w)
    if keep is not None:
        tok, t, r, c, frame = tok[:, keep], t[keep], r[keep], c[keep], frame[keep]
    ends = torch.bincount(frame, minlength=T).cumsum(0).tolist()
    x = torch.cat([enc.cls_token.float().expand(B, -1, -1), tok], 1)
    tab = enc.tables(t, r, c, torch.float32, 1)
    for blk in enc.blocks:
        def run(y, b=blk):
            return b(y, tab, 1, None, None, ends)[0]
        x = checkpoint(run, x, use_reentrant=False) if ckpt and torch.is_grad_enabled() else run(x)
    return enc.norm(x)


def make_keep(T, h, w, early=0.15, last=0.6, gen=None, device="cpu"):
    """Masking pattern: drop `early` of the patches at random in frames 0..T-2 and blocks covering at least
    `last` of the final frame. Returns (keep, drop) sorted index tensors over T*h*w patches."""
    drop = torch.rand(T, h, w, generator=gen) < early
    drop[T - 1] = False
    while drop[T - 1].float().mean() < last:
        bh = int(torch.randint(max(1, h // 6), max(2, h // 2) + 1, (1,), generator=gen))
        bw = int(torch.randint(max(1, w // 6), max(2, w // 2) + 1, (1,), generator=gen))
        y = int(torch.randint(0, h - bh + 1, (1,), generator=gen))
        x = int(torch.randint(0, w - bw + 1, (1,), generator=gen))
        drop[T - 1, y:y + bh, x:x + bw] = True
    for t in range(T):  # every frame keeps at least one patch
        if drop[t].all():
            drop[t, 0, 0] = False
    drop = drop.flatten()
    return (~drop).nonzero().squeeze(1).to(device), drop.nonzero().squeeze(1).to(device)


class Predictor(nn.Module):
    """Fills in dropped patches: kept tokens plus a learned mask token at each dropped position, full attention,
    then a projection back to the eye's width. Same RoPE positions as the encoder (head size 64 in both)."""

    def __init__(self, d_in=768, d=384, depth=4, heads=6):
        super().__init__()
        self.inp = nn.Linear(d_in, d)
        self.mask_token = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(d, eps=1e-6)
        self.out = nn.Linear(d, d_in)

    def forward(self, enc: Encoder, tokens, keep, drop, T, h, w):
        B = tokens.shape[0]
        x = torch.cat([self.inp(tokens).float(), self.mask_token.float().expand(B, len(drop), -1)], 1)
        t, r, c = enc.grid(torch.arange(T, device=x.device), h, w)
        idx = torch.cat([keep, drop])
        tab = enc.tables(t[idx], r[idx], c[idx], torch.float32, 1)
        for blk in self.blocks:
            x = blk(x, tab, 1)[0]
        return self.out(self.norm(x[:, 1 + len(keep):]))


class EyeHeads(nn.Module):
    """Four learned queries read both views' tokens; an MLP gives u, v, vx, vy, moving logit, fresh logit."""

    def __init__(self, d=768, q=4):
        super().__init__()
        self.view = nn.Parameter(torch.zeros(2, d))
        self.queries = nn.Parameter(torch.randn(q, d) * 0.02)
        self.attn = nn.MultiheadAttention(d, 8, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(q * d, 512), nn.GELU(), nn.Linear(512, 6))

    def forward(self, ov, cr):
        kv = torch.cat([ov + self.view[0], cr + self.view[1]], 1)
        y, _ = self.attn(self.queries.expand(ov.shape[0], -1, -1).to(kv.dtype), kv, kv, need_weights=False)
        return self.mlp(y.flatten(1)).float()


def maps_of(change, age):
    """(B, T, h, w) change and age (any float type) -> (B, T, 2, h, w) float32."""
    return torch.stack([change.float(), age.float()], 2)


@torch.no_grad()
def features(eye: Eye, frames, crop, change=None, age=None, chunk=64):
    """Frozen-eye readout for N clips. frames (N, 4, 3, 272, 480) and crop (N, 4, 3, 160, 160) uint8; change and
    age (N, 4, 17, 30). Returns ov (N, 510, C) and cr (N, 100, C): the last frame's patch tokens, plus their
    [CLS] tokens ov_cls, cr_cls (N, C). Run under autocast."""
    outs = {"ov": [], "cr": [], "ov_cls": [], "cr_cls": []}
    for i in range(0, frames.shape[0], chunk):
        sl = slice(i, i + chunk)
        maps = maps_of(change[sl], age[sl]) if change is not None else None
        ov = encode(eye, frames[sl], maps)
        cr = encode(eye, crop[sl])
        outs["ov"].append(ov[:, 1 + (FRAMES - 1) * OV_LAST:])
        outs["cr"].append(cr[:, 1 + (FRAMES - 1) * CR_LAST:])
        outs["ov_cls"].append(ov[:, 0])
        outs["cr_cls"].append(cr[:, 0])
    return {k: torch.cat(v) for k, v in outs.items()}


class EyeStream:
    """A frozen eye run as a windowed stream over a batch of videos, the way the live loop runs it: each frame is
    encoded once, as the newest frame of a (past+1)-frame clip, against cached keys and values of the `past`
    frames before it. Same maths as vac.levjepa.Stream with past=3, every=1 (cached frames at time positions
    0..past-1, oldest first, the newest at `past`; while filling, frame j sits at j), plus the eye's motion input
    and a float32 residual stream as in encode().

    Each frame costs one frame's worth of encoder work. Re-encoding a whole clip every tick costs about four:
    measured 2026-12-23, that made stage B GPU-bound. The first frame after `past` real frames is exactly the
    whole clip's last frame (block-causal attention); later frames differ by design, as in the live stream."""

    def __init__(self, eye: Eye, past: int = FRAMES - 1, cls: bool = False):
        self.eye, self.past, self.cls = eye, past, cls
        self.K, self.V, self.m = None, None, 0

    @torch.no_grad()
    def step(self, img, maps=None):
        """img (B, 3, H, W) uint8 (or float in [0, 1]); maps (B, 2, h, w) change and age, or None. Encodes img as
        the newest frame and caches it. Returns tokens (B, n, C) after the final norm, [CLS] first if cls."""
        eye, enc = self.eye, self.eye.enc
        x = img.float() / 255 if img.dtype == torch.uint8 else img.float()
        x = (x - enc.mean[:, :, 0]) / enc.std[:, :, 0]
        B, _, H, W = x.shape
        h, w = H // 16, W // 16
        n = h * w
        tok = enc.patch_embed(x.unsqueeze(2).to(enc.patch_embed.proj.weight.dtype)).float()
        if maps is not None and eye.motion is not None:
            tok = tok + eye.motion(maps.permute(0, 2, 3, 1).reshape(B, n, 2).to(eye.motion.weight.dtype)).float()
        dev, m, c0 = tok.device, self.m, int(self.cls)
        _, r, c = enc.grid(torch.zeros(1, device=dev), h, w)
        tab = enc.tables(torch.full((n,), float(m), device=dev), r, c, torch.float32, c0)
        ptab = None
        if m:
            pt = enc.tables(torch.arange(m, device=dev).float().repeat_interleave(n), r.repeat(m), c.repeat(m),
                            torch.float32)
            ptab = (pt[0][None, None], pt[1][None, None])
        x = torch.cat([enc.cls_token.float().expand(B, -1, -1), tok], 1) if c0 else tok
        keys, vals = [], []
        for i, blk in enumerate(enc.blocks):
            x, (k, v) = blk(x, tab, c0, (self.K[i], self.V[i], ptab) if m else None)
            keys.append(k)
            vals.append(v)
        keep = self.past * n                       # raw (unrotated) keys: positions are applied each step
        if m:
            keys = [torch.cat([K, k], 2)[:, :, -keep:] for K, k in zip(self.K, keys)]
            vals = [torch.cat([V, v], 2)[:, :, -keep:] for V, v in zip(self.V, vals)]
        self.K, self.V, self.m = keys, vals, min(m + 1, self.past)
        return enc.norm(x)

    def prime(self, img, maps=None):
        """Fill the cache as if the screen had been still for `past` frames (as vac.levjepa.Stream.prime)."""
        for _ in range(self.past):
            self.step(img, maps)


@torch.no_grad()
def stream_features(eye: Eye, frames, crop, change=None, age=None, skip=FRAMES - 1, dtype=None, cls=False):
    """Streamed frozen-eye tokens for a batch of windows. frames (B, F, 3, 272, 480) and crop (B, F, 3, 160, 160)
    uint8, change and age (B, F, 17, 30). The first `skip` frames only fill the cache (vac.psai.dataset.LEAD
    frames lead each training window, so the stream has settled by the first tick). Returns ov (B, F - skip, 510, C)
    and cr (B, F - skip, 100, C), plus ov_cls and cr_cls (B, F - skip, C) if cls, in `dtype` if given. Patches
    never attend to [CLS], so cls does not change them. Run under eye_autocast()."""
    so, sc = EyeStream(eye, cls=cls), EyeStream(eye, cls=cls)
    out = {"ov": [], "cr": [], "ov_cls": [], "cr_cls": []}
    c0 = int(cls)
    for j in range(frames.shape[1]):
        maps = torch.stack([change[:, j].float(), age[:, j].float()], 1) if change is not None else None
        o, c = so.step(frames[:, j], maps), sc.step(crop[:, j])
        if j < skip:
            continue
        if dtype is not None:
            o, c = o.to(dtype), c.to(dtype)
        out["ov"].append(o[:, c0:])
        out["cr"].append(c[:, c0:])
        if cls:
            out["ov_cls"].append(o[:, 0])
            out["cr_cls"].append(c[:, 0])
    return {k: torch.stack(v, 1) for k, v in out.items() if v}


# The frozen eye (stages B and C, DAgger rollouts, the live loop) runs in fp16. With the float32 residual kept,
# fp16 stays far closer to 32-bit than bf16: on real PSAI windows the worst token's cosine was 0.96 against 0.74
# (2026-12-23; the LeVJEPA bench found the same, 0.91 against 0.68, without the float32 residual).
EYE_DTYPE = torch.float16


def load_frozen(path, device) -> Eye:
    """The frozen eye: fp16 weights on a GPU, float32 on the CPU (laptop checks), no gradients."""
    dt = EYE_DTYPE if device.type == "cuda" else torch.float32
    return Eye.load(path).to(device, dt).eval().requires_grad_(False)


def eye_autocast(device):
    """Autocast for running the frozen eye: fp16 on a GPU, off on the CPU."""
    return torch.autocast(device.type, dtype=EYE_DTYPE, enabled=device.type == "cuda")


@torch.no_grad()
def crop_tokens(eye: Eye, crop, chunk=64):
    """Last-frame crop tokens (N, 100, C) for crop clips (N, 4, 3, 160, 160)."""
    return torch.cat([encode(eye, crop[i:i + chunk])[:, 1 + (FRAMES - 1) * CR_LAST:]
                      for i in range(0, crop.shape[0], chunk)])


def finite_rows(x):
    """True for each sample whose tensor is all finite (the fp16 encoder rarely gives an all-NaN clip)."""
    return torch.isfinite(x.flatten(1)).all(1)
