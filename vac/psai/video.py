"""Video side of the PSAI pipeline.

- `reencode`: one pass over a source video that writes a 1280x720 copy with a keyframe every second
  and the per-frame change map (frames x 17 x 30 uint8).
- `change_map`: the change measure itself. The same function is meant to run on the live screen at runtime,
  so training and use see identical inputs.
- `FrameReader`: random access to a few frames of a re-encoded video.
- `overview`, `crop`: the eye's two views, done in torch so they can run on the GPU.
"""
import functools
import math
from fractions import Fraction

import av
import numpy as np
import torch
import torch.nn.functional as F

FPS = 30
EYE_W, EYE_H, PATCH = 480, 272, 16
GRID_H, GRID_W = EYE_H // PATCH, EYE_W // PATCH  # 17 x 30
CROP = 160


def small_gray(y):
    """Luma plane (H x W uint8, any size) -> float tensor at eye size (272 x 480), area-averaged."""
    t = torch.as_tensor(y, dtype=torch.float32)[None, None]
    return F.interpolate(t, size=(EYE_H, EYE_W), mode="area")[0, 0]


def luma601(ov):
    """Video luma (BT.601, limited range 16-235) from RGB uint8 frames (n, 3, h, w) -> float (n, h, w).
    PSAI's change maps come from the decoded video's Y plane, which is this. Anything that starts from RGB (the
    simulator, the live screen) must use it too, or its change values come out about 16% larger."""
    x = ov.float()
    return 16 + 0.25679 * x[:, 0] + 0.50413 * x[:, 1] + 0.09791 * x[:, 2]


def change_map(prev_small, cur_small):
    """Largest brightness change per eye patch between two small gray frames. Returns 17 x 30 uint8."""
    d = (cur_small - prev_small).abs().reshape(GRID_H, PATCH, GRID_W, PATCH).amax(dim=(1, 3))
    return d.clamp(0, 255).round().to(torch.uint8)


def reencode(src, dst, crf=20, gop=FPS, preset="veryfast", threads=0):
    """Write a keyframe-every-second copy of `src` and return its change maps (frames x 17 x 30 uint8).
    threads: decoder and x264 threads per video; 0 = library default (all cores). When many videos are
    encoded at once (one worker per core), 1 avoids oversubscribing the CPU."""
    changes = []
    prev = None
    with av.open(str(src)) as cin, av.open(str(dst), "w") as cout:
        sin = cin.streams.video[0]
        sin.codec_context.thread_type = "AUTO"
        if threads:
            sin.codec_context.thread_count = threads
        sout = cout.add_stream("libx264", rate=FPS)
        cc = sout.codec_context
        cc.width, cc.height, cc.pix_fmt = sin.codec_context.width, sin.codec_context.height, "yuv420p"
        cc.time_base = Fraction(1, FPS)
        cc.options = {"crf": str(crf), "preset": preset, "g": str(gop), "keyint_min": str(gop), "sc_threshold": "0"}
        if threads:
            cc.options = {**cc.options, "threads": str(threads)}
        for i, f in enumerate(cin.decode(sin)):
            g = small_gray(f.to_ndarray(format="gray"))
            changes.append(change_map(prev if prev is not None else g, g).numpy())
            prev = g
            nf = f.reformat(format="yuv420p")
            nf.pts, nf.time_base = i, Fraction(1, FPS)
            for p in sout.encode(nf):
                cout.mux(p)
        for p in sout.encode():
            cout.mux(p)
    return np.stack(changes) if changes else np.zeros((0, GRID_H, GRID_W), np.uint8)


class FrameReader:
    """Random access to frames of a video whose keyframes are frequent (the re-encoded copies)."""

    def __init__(self, path, threads=0):
        self.c = av.open(str(path))
        self.s = self.c.streams.video[0]
        self.s.codec_context.thread_type = "AUTO"
        if threads:
            self.s.codec_context.thread_count = threads
        self.tb = self.s.time_base
        self.n = self.s.frames

    def _index(self, pts):
        return int(round(float(pts * self.tb) * FPS))

    def read(self, first, last):
        """Frames first..last inclusive as uint8 array (n, H, W, 3)."""
        self.c.seek(int(first / FPS / self.tb), stream=self.s, backward=True, any_frame=False)
        out = {}
        for f in self.c.decode(self.s):
            i = self._index(f.pts)
            if i > last:
                break
            if i >= first:
                out[i] = f.to_ndarray(format="rgb24")
        missing = [i for i in range(first, last + 1) if i not in out]
        if missing:
            raise IndexError(f"frames {missing[:5]} not decoded (video has {self.n})")
        return np.stack([out[i] for i in range(first, last + 1)])

    def close(self):
        self.c.close()


@functools.lru_cache(maxsize=None)
def _pool_matrix(n_in, n_out):
    """Weights of PyTorch's area resize (adaptive average pooling) along one axis, for one repeating block.
    Output i averages inputs floor(i*n_in/n_out) .. ceil((i+1)*n_in/n_out); with g = gcd(n_in, n_out) the pattern
    repeats every n_in/g inputs and never crosses a block edge."""
    g = math.gcd(n_in, n_out)
    bi, bo = n_in // g, n_out // g
    m = torch.zeros(bi, bo)
    for j in range(bo):
        s, e = (j * bi) // bo, -((-(j + 1) * bi) // bo)
        m[s:e, j] = 1.0 / (e - s)
    return m


def overview(frames):
    """uint8 (n, H, W, 3) tensor -> uint8 (n, 3, 272, 480), area-resized: the same numbers as
    F.interpolate(mode="area") to within rounding, done as two contiguous matrix products on interleaved RGB
    (several times faster on one CPU thread, which is what a loader worker has)."""
    n, H, W, _ = frames.shape
    mw, mh = _pool_matrix(W, EYE_W), _pool_matrix(H, EYE_H)
    bw, bh = mw.shape[0], mh.shape[0]
    kw = torch.kron(mw, torch.eye(3)).to(frames.device)                          # (3*bw, 3*ow) on RGB triples
    x = frames.reshape(n * H * (W // bw), 3 * bw).float() @ kw                    # columns
    x = x.reshape(n, H // bh, bh, EYE_W * 3)
    x = mh.t().to(frames.device) @ x                                              # rows: (oh, bh) @ (bh, 3*EYE_W)
    x = x.reshape(n, EYE_H, EYE_W, 3)
    return x.round_().clamp_(0, 255).to(torch.uint8).permute(0, 3, 1, 2).contiguous()


def crop(frames, uv, size=CROP):
    """Crop size x size video pixels centred on each frame's pointer. frames (n, H, W, 3), uv (n, 2) fractions."""
    n, h, w, _ = frames.shape
    out = []
    for k in range(n):
        cx = int(round(float(uv[k, 0]) * w)) - size // 2
        cy = int(round(float(uv[k, 1]) * h)) - size // 2
        cx, cy = min(max(cx, 0), w - size), min(max(cy, 0), h - size)
        out.append(frames[k, cy:cy + size, cx:cx + size])
    return torch.stack(out).permute(0, 3, 1, 2).contiguous()
