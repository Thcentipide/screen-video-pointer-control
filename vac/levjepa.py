"""LeVJEPA video encoder (ViT with 3-axis RoPE and block-causal attention), written for this project.

It follows the architecture of the released checkpoints (arXiv 2612.06223, sous-group/lejepa-scaling)
so their tensors load with strict key checking, and adds frame-by-frame streaming with a cache of
past frames.

Facts the checkpoints depend on:
- 16x16 patches, one frame per temporal slot (tubelet 1), [CLS] token first, LayerNorm eps 1e-6.
- Attention: a patch sees every patch in its own frame and earlier frames, never [CLS];
  [CLS] sees everything. So a patch's features never depend on later frames.
- RoPE on (time, row, column), 2*((head_dim//3)//2) channels per axis, then a few unrotated channels,
  in V-JEPA 2's layout: channel pairs are adjacent (x0,x1) but the angle table is the half-size table
  repeated twice, so the two channels of a pair turn by DIFFERENT angles. That makes attention depend
  on absolute positions, not only on distances. Consequences:
    * time positions must stay in the trained range (0..15);
    * cached keys are stored before rotation and rotated afresh each step to their place in the window;
    * grids larger than the trained 14x14 use positions the model never saw ("raw"), unless they are
      squeezed into 0..13 ("fit"). Which works better is an empirical question.
- Trained on 224x224 clips of 16 frames at 8 fps, inputs scaled to [0,1] then ImageNet-normalised.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
SIZES = {"S": (384, 12, 6), "B": (768, 12, 12)}  # width, blocks, heads
TRAINED_GRID = 14  # 224 px / 16


def _angles(pos: torch.Tensor, dim: int, dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """sin/cos tables for one axis: (N,) positions -> (N, dim), half table repeated twice."""
    omega = 1.0 / 10000 ** (torch.arange(dim // 2, device=pos.device, dtype=torch.float32) / (dim / 2.0))
    f = pos.float()[:, None] * omega[None]
    return f.sin().repeat(1, 2).to(dtype), f.cos().repeat(1, 2).to(dtype)


def _rotate(x: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor) -> torch.Tensor:
    y = x.unflatten(-1, (-1, 2))
    y = torch.stack((-y[..., 1], y[..., 0]), -1).flatten(-2)
    return torch.addcmul(x * cos, y, sin)


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads, self.hd = heads, dim // heads
        self.axis = 2 * ((self.hd // 3) // 2)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, tables, n_cls: int, past=None, mask=None, hw: int | None = None):
        """x: (B, N, C), n_cls [CLS] rows first. tables: full-width (sin, cos), (N, head_dim), identity on
        [CLS] rows. past: (raw keys, values, (sin, cos) for them) of cached frames' patches, or None.
        hw: patches per frame for a whole clip done block by block (exactly block-causal, no mask).
        Returns output and this call's patch (raw keys, values) for caching."""
        qkv = self.qkv(x).unflatten(-1, (3, self.heads, self.hd))  # (B, N, 3, H, hd)
        sin, cos = tables
        qk = _rotate(qkv[:, :, :2], sin[:, None, None], cos[:, None, None])  # queries and keys in one go
        q, k = qk.permute(2, 0, 3, 1, 4)
        v = qkv[:, :, 2].transpose(1, 2)
        new = (qkv[:, n_cls:, 1].transpose(1, 2), v[:, :, n_cls:])
        if past is not None:
            pk = _rotate(past[0], past[2][0], past[2][1])
            pv = past[1]
        if hw is not None and past is None and mask is None:
            # Whole clip, block-causal without a mask: frame t's patches attend to frames 0..t (mask-free
            # calls on the fast kernels, about half the work of the masked full grid); [CLS] sees all.
            # hw is patches per frame, or a list of where each frame's patches end (frames with some patches
            # dropped, as in masked training; patches must be in frame order).
            n = q.shape[2] - n_cls
            ends = list(range(hw, n + 1, hw)) if isinstance(hw, int) else list(hw)
            outs = [F.scaled_dot_product_attention(q[:, :, n_cls + s:n_cls + e], k[:, :, n_cls:n_cls + e],
                                                   v[:, :, n_cls:n_cls + e]) for s, e in zip([0] + ends[:-1], ends)]
            if n_cls:
                outs.insert(0, F.scaled_dot_product_attention(q[:, :, :n_cls], k, v))
            return self.proj(torch.cat(outs, 2).transpose(1, 2).flatten(2)), new
        if mask is None and n_cls:
            # Streaming: patches never see [CLS], [CLS] sees everything. Two mask-free calls keep
            # attention on the fast kernels (a boolean mask pushes it onto a much slower path).
            kp, vp = k[:, :, n_cls:], v[:, :, n_cls:]
            if past is not None:
                kp, vp = torch.cat([pk, kp], 2), torch.cat([pv, vp], 2)
            op = F.scaled_dot_product_attention(q[:, :, n_cls:], kp, vp)
            oc = F.scaled_dot_product_attention(q[:, :, :n_cls], torch.cat([k[:, :, :n_cls], kp], 2),
                                                torch.cat([v[:, :, :n_cls], vp], 2))
            return self.proj(torch.cat([oc, op], 2).transpose(1, 2).flatten(2)), new
        if past is not None:
            k = torch.cat([k[:, :, :n_cls], pk, k[:, :, n_cls:]], 2)
            v = torch.cat([v[:, :, :n_cls], pv, v[:, :, n_cls:]], 2)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.proj(out.transpose(1, 2).flatten(2)), new


class Block(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim, eps=1e-6), nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, heads)
        self.mlp = nn.Sequential()
        self.mlp.fc1, self.mlp.act, self.mlp.fc2 = nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim)

    def forward(self, x, tables, n_cls, past=None, mask=None, hw=None):
        a, new = self.attn(self.norm1(x), tables, n_cls, past, mask, hw)
        x = x + a
        return x + self.mlp(self.norm2(x)), new


class PatchEmbed(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.proj = nn.Conv3d(3, dim, (1, 16, 16), (1, 16, 16))

    def forward(self, x):  # (B, 3, T, H, W) -> (B, T*h*w, C)
        return self.proj(x).flatten(2).transpose(1, 2)


def grid_scale(h: int, w: int, mode: str = "raw") -> tuple[float, float]:
    """Row and column position step. raw: 1 (positions 0..h-1); fit: squeeze each axis into 0..13."""
    if mode == "raw":
        return 1.0, 1.0
    f = lambda n: min(1.0, (TRAINED_GRID - 1) / max(n - 1, 1))  # noqa: E731
    return f(h), f(w)


class Encoder(nn.Module):
    def __init__(self, size: str = "S"):
        super().__init__()
        dim, depth, heads = SIZES[size]
        self.dim, self.heads = dim, heads
        self.patch_embed = PatchEmbed(dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.blocks = nn.ModuleList(Block(dim, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1, 1), persistent=False)

    def tables(self, t, r, c, dtype, n_cls: int = 0):
        """Full-width RoPE tables: three axis segments, then identity channels; identity rows for [CLS]."""
        axis, hd = self.blocks[0].attn.axis, self.blocks[0].attn.hd
        parts = [_angles(p, axis, torch.float32) for p in (t, r, c)]
        n, rest = t.shape[0], hd - 3 * axis
        sin = torch.cat([s for s, _ in parts] + [t.new_zeros(n, rest)], -1)
        cos = torch.cat([c_ for _, c_ in parts] + [t.new_ones(n, rest)], -1)
        if n_cls:
            sin = torch.cat([sin.new_zeros(n_cls, hd), sin])
            cos = torch.cat([cos.new_ones(n_cls, hd), cos])
        return sin.to(dtype), cos.to(dtype)

    @staticmethod
    def grid(frames: torch.Tensor, h: int, w: int, mode: str = "raw"):
        """Positions of every patch of the given frame times, raster order per frame."""
        dev = frames.device
        sr, sc = grid_scale(h, w, mode)
        t = frames.float().repeat_interleave(h * w)
        r = torch.arange(h, device=dev).repeat_interleave(w).repeat(len(frames)).float() * sr
        c = torch.arange(w, device=dev).repeat(h * len(frames)).float() * sc
        return t, r, c

    def forward(self, video: torch.Tensor, normalised: bool = False, grid: str = "raw",
                blockwise: bool = True) -> torch.Tensor:
        """Whole clip at once, as in training. video (B, 3, T, H, W) in [0,1]. Returns (B, 1+T*h*w, C).
        blockwise: frame-by-frame attention calls (same result, faster); False = one masked call."""
        if not normalised:
            video = (video - self.mean.to(video.dtype)) / self.std.to(video.dtype)
        B, _, T, H, W = video.shape
        h, w = H // 16, W // 16
        x = self.patch_embed(video)
        x = torch.cat([self.cls_token.expand(B, -1, -1).to(x.dtype), x], 1)
        frame = torch.arange(T, device=x.device).repeat_interleave(h * w)
        allow = frame[:, None] >= frame[None, :]
        n = allow.shape[0]
        mask = torch.zeros(n + 1, n + 1, dtype=torch.bool, device=x.device)
        mask[0] = True
        mask[1:, 1:] = allow
        tab = self.tables(*self.grid(torch.arange(T, device=x.device), h, w, grid), x.dtype, 1)
        for blk in self.blocks:
            x, _ = blk(x, tab, 1, None, None, h * w) if blockwise else blk(x, tab, 1, None, mask)
        return self.norm(x)


def load_encoder(path, size: str, which: str = "ema", device="cuda", dtype=torch.bfloat16) -> Encoder:
    """Load a converted checkpoint (plain tensors, safe to load) into our encoder with strict key checks."""
    blob = torch.load(path, map_location="cpu", weights_only=True)
    enc = Encoder(size)
    enc.load_state_dict(blob[which], strict=True)
    return enc.to(device=device, dtype=dtype).eval().requires_grad_(False)


class Stream:
    """Encode a live video one frame at a time against a ring of `past` cached history frames.

    Every frame is encoded as the last frame of a (past+1)-frame clip: cached frames sit at time positions
    0..past-1 (oldest first) and the current frame at past-1 + s/every, where s = ticks since the newest
    commit (1..every). Every `every`-th tick the frame is committed to the ring, replacing the oldest, so
    history frames are every/30 s apart at 30 Hz (every=4: 7.5 fps, close to the 8 fps of training).
    Positions therefore stay in 0..past, inside the trained range, however long the session runs.

    Exact against whole-clip encoding for the first step after prime(); later steps differ by design
    (a cached frame keeps the features it got when it was newest; in a whole clip, older frames see less).

    Fixed shapes, so with graphs=True each step is recorded once as a CUDA graph and replayed, which
    removes most of the Python and kernel-launch overhead.
    """

    def __init__(self, enc: Encoder, h: int, w: int, past: int = 3, every: int = 4, cls: bool = False,
                 graphs: bool = True, grid: str = "raw"):
        p = next(enc.parameters())
        dev = p.device
        self.enc, self.h, self.w, self.n, self.past, self.every, self.cls = enc, h, w, h * w, past, every, cls
        heads, hd = enc.heads, enc.dim // enc.heads
        z = lambda *s: torch.zeros(*s, device=dev, dtype=p.dtype)  # noqa: E731
        self.K = [z(1, heads, past * self.n, hd) for _ in enc.blocks]  # raw (unrotated) keys
        self.V = [z(1, heads, past * self.n, hd) for _ in enc.blocks]
        self.img = z(1, 3, 16 * h, 16 * w)
        self.t = torch.zeros(1, device=dev)
        self.slot_t = torch.zeros(past, device=dev)
        self.cols = torch.zeros(self.n, dtype=torch.long, device=dev)
        _, self.r, self.c = enc.grid(torch.zeros(1, device=dev), h, w, grid)
        self.rp, self.cp = self.r.repeat(past), self.c.repeat(past)
        # Fast path buffers, per layer: keys [CLS | ring rotated to this step's positions | current], values alike.
        # Ring positions only change when a frame is committed, so ring keys are re-rotated only then.
        c0, R = (1 if cls else 0), past * self.n
        self.Kb = [z(1, heads, c0 + R + self.n, hd) for _ in enc.blocks]
        self.Vb = [z(1, heads, c0 + R + self.n, hd) for _ in enc.blocks]
        self.next_t = torch.zeros(past, device=dev)
        self.step_no, self.commits, self.graphs, self.g = 0, 0, graphs, {}

    def _run(self, commit: bool, upto: int | None = None):
        """upto: attend only to the first `upto` cached columns (used while the ring is still filling)."""
        enc, n = self.enc, self.n
        x = enc.patch_embed(self.img.unsqueeze(2))
        n_cls = 1 if self.cls else 0
        if n_cls:
            x = torch.cat([enc.cls_token.to(x.dtype), x], 1)
        tab = enc.tables(self.t.expand(n), self.r, self.c, x.dtype, n_cls)
        m = self.past * n if upto is None else upto
        ptab = enc.tables(self.slot_t.repeat_interleave(n)[:m], self.rp[:m], self.cp[:m], x.dtype)
        ptab = (ptab[0][None, None], ptab[1][None, None])
        for i, blk in enumerate(enc.blocks):
            x, (k, v) = blk(x, tab, n_cls, (self.K[i][:, :, :m], self.V[i][:, :, :m], ptab))
            if commit:
                self.K[i].index_copy_(2, self.cols, k)
                self.V[i].index_copy_(2, self.cols, v)
        return enc.norm(x)

    def _set(self, img, t: float, slot: int, slot_t, next_t=None):
        if img is not None:
            self.img.copy_(img)
        self.t.fill_(t)
        self.slot_t.copy_(torch.tensor(slot_t, dtype=torch.float32), non_blocking=True)
        if next_t is not None:
            self.next_t.copy_(torch.tensor(next_t, dtype=torch.float32), non_blocking=True)
        self.cols.copy_(torch.arange(slot * self.n, (slot + 1) * self.n), non_blocking=True)

    def _ring_tables(self, slot_t, dtype):
        tab = self.enc.tables(slot_t.repeat_interleave(self.n), self.rp, self.cp, dtype)
        return tab[0][None, None], tab[1][None, None]

    def _fast(self, commit: bool):
        """One step with preallocated buffers: same maths as _run, fewer copies and kernels."""
        enc, n = self.enc, self.n
        c0 = 1 if self.cls else 0
        R = self.past * n
        x = enc.patch_embed(self.img.unsqueeze(2))
        if c0:
            x = torch.cat([enc.cls_token.to(x.dtype), x], 1)
        sin, cos = enc.tables(self.t.expand(n), self.r, self.c, x.dtype, c0)
        sin, cos = sin[:, None, None], cos[:, None, None]
        if commit:
            nsin, ncos = self._ring_tables(self.next_t, x.dtype)
        for i, blk in enumerate(enc.blocks):
            a, Kb, Vb = blk.attn, self.Kb[i], self.Vb[i]
            qkv = a.qkv(blk.norm1(x)).unflatten(-1, (3, a.heads, a.hd))
            q, k = _rotate(qkv[:, :, :2], sin, cos).permute(2, 0, 3, 1, 4)
            v = qkv[:, :, 2].transpose(1, 2)
            Kb[:, :, c0 + R:].copy_(k[:, :, c0:])
            Vb[:, :, c0 + R:].copy_(v[:, :, c0:])
            out = F.scaled_dot_product_attention(q[:, :, c0:], Kb[:, :, c0:], Vb[:, :, c0:])
            if c0:
                Kb[:, :, :c0].copy_(k[:, :, :c0])
                Vb[:, :, :c0].copy_(v[:, :, :c0])
                w = (q[:, :, :c0] @ Kb.transpose(-1, -2)).float().mul_(a.hd ** -0.5).softmax(-1).to(x.dtype)
                out = torch.cat([w @ Vb, out], 2)
            x = x + a.proj(out.transpose(1, 2).flatten(2))
            x = x + blk.mlp(blk.norm2(x))
            if commit:
                self.K[i].index_copy_(2, self.cols, qkv[:, c0:, 1].transpose(1, 2))
                self.V[i].index_copy_(2, self.cols, v[:, :, c0:])
                Kb[:, :, c0:c0 + R].copy_(_rotate(self.K[i], nsin, ncos))
                Vb[:, :, c0:c0 + R].copy_(self.V[i])
        return enc.norm(x)

    def _load_ring(self):
        """After priming: rotate the ring into the fast buffers at the first step's positions."""
        c0, R = (1 if self.cls else 0), self.past * self.n
        sin, cos = self._ring_tables(self.slot_t, self.K[0].dtype)
        for K, V, Kb, Vb in zip(self.K, self.V, self.Kb, self.Vb):
            Kb[:, :, c0:c0 + R].copy_(_rotate(K, sin, cos))
            Vb[:, :, c0:c0 + R].copy_(V)

    def _slot_times(self):
        """Time position of each ring slot: newest commit at past-1, oldest at 0."""
        c, P = self.commits, self.past
        out = [0.0] * P
        for m in range(c - P, c):
            out[m % P] = float(P - 1 - (c - 1 - m))
        return out

    @torch.inference_mode()
    def prime(self, img):
        """Fill the ring as if the screen had been still for `past` history frames, then record the graphs."""
        for j in range(self.past):
            self._set(img, float(j), j, [float(i) for i in range(self.past)])
            self._run(True, upto=j * self.n)
        self.commits = self.past
        self._set(None, 0.0, 0, self._slot_times())
        self._load_ring()
        if self.graphs:
            bufs = self.K + self.V + self.Kb + self.Vb
            for commit in (False, True):
                keep = [b.clone() for b in bufs]
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for _ in range(2):
                        self._fast(commit)
                torch.cuda.current_stream().wait_stream(s)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    out = self._fast(commit)
                for k, b in zip(keep, bufs):
                    b.copy_(k)
                self.g[commit] = (g, out)

    @torch.inference_mode()
    def step(self, img=None, commit: bool | None = None, path: str = "auto"):
        """img: (1, 3, 16h, 16w) normalised, or None to reuse the image already loaded.
        path: auto (graph if recorded), fast (eager fast path), ref (eager reference path)."""
        if commit is None:
            commit = self.step_no % self.every == 0
        s = self.every if self.step_no % self.every == 0 else self.step_no % self.every
        slot, now = self.commits % self.past, self._slot_times()
        self.commits += commit
        self._set(img, self.past - 1 + s / self.every, slot, now, self._slot_times())
        if path == "auto" and self.graphs:
            g, out = self.g[commit]
            g.replay()
        elif path == "ref":
            out = self._run(commit)
        else:
            out = self._fast(commit)
        self.step_no += 1
        return out

    __call__ = step
