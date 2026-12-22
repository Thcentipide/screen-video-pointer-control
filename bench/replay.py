"""Replay benchmark: synthetic 1080p desktop clips through the real LeVJEPA encoder at 30 Hz on the laptop.

Each 33 ms tick: take the newest frame -> (if the desktop image changed) copy to pinned memory, upload,
area-resize to the overview, cut a native 160x160 crop around the pointer -> encode overview and crop
with the streaming encoder (3 cached past frames, one committed every 4th tick = 7.5 fps history) ->
goal-conditioned head -> action numbers back on the CPU. That is "frame-to-dispatch".
In the spare part of each tick an SLM-shaped network (random weights, Qwen3-0.6B or LFM2-350M shape)
runs a few layers when a command arrives every 2 s; its result becomes the head's goal.

Two modes:
    always   re-encode the overview every tick
    fresh    re-encode the overview only when the desktop image changed (Windows reports this for free,
             LastPresentTime vs LastMouseUpdateTime) or on a history-commit tick (every 4th); on other
             pointer-only ticks reuse the last overview tokens and only re-cut and re-encode the crop.

Usage: python -I bench/replay.py <secs per clip> <speech threads> <slm list> <configs> <modes> [soak secs]
    e.g. python -I bench/replay.py 12 4 qwen3-0.6b S480,S640,B480 always,fresh
Run with core pinning (performance cores for us, efficiency cores for the speech stand-in).
"""
from __future__ import annotations

import ctypes as C
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vac import levjepa  # noqa: E402

D, T = "cuda", torch.bfloat16
CLIPS = ROOT / "data" / "replay"
KINDS = ("idle", "typing", "scrolling", "drag", "video", "moving")
RES = {"480": (480, 272), "640": (640, 368)}
CROP = 160


class LB(nn.Module):
    """Language-model layer: grouped-query attention or short convolution, gated MLP (shape stand-in)."""

    def __init__(s, d, h, kv, hd, f, conv=False):
        super().__init__()
        s.h, s.kv, s.conv = h, kv, conv
        s.a, s.b = nn.RMSNorm(d), nn.RMSNorm(d)
        L = lambda a, b: nn.Linear(a, b, bias=False)  # noqa: E731
        if conv:
            s.i, s.c, s.o = L(d, 3 * d), nn.Conv1d(d, d, 3, groups=d, padding=2, bias=False), L(d, d)
        else:
            s.q, s.k, s.v, s.o = L(d, h * hd), L(d, kv * hd), L(d, kv * hd), L(h * hd, d)
        s.u, s.g, s.w = L(d, f), L(d, f), L(f, d)

    def forward(s, x):
        y = s.a(x)
        if s.conv:
            a, b, c = s.i(y).chunk(3, -1)
            y = s.o(c * s.c((a * b).transpose(1, 2))[..., :x.shape[1]].transpose(1, 2))
        else:
            r = s.h // s.kv
            q = s.q(y).unflatten(-1, (s.h, -1)).transpose(1, 2)
            k, v = (t.unflatten(-1, (s.kv, -1)).transpose(1, 2).repeat_interleave(r, 1) for t in (s.k(y), s.v(y)))
            y = s.o(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).flatten(2))
        x = x + y
        y = s.b(x)
        return x + s.w(F.silu(s.g(y)) * s.u(y))


def slm(kind):
    if kind == "qwen3-0.6b":
        return nn.ModuleList([LB(1024, 16, 8, 128, 3072) for _ in range(28)])
    return nn.ModuleList([LB(1024, 16, 8, 64, 4608, conv=i % 8 not in (2, 5, 7)) for i in range(16)])


class Head(nn.Module):
    """Goal tokens read the visual tokens; INTACT-size 3x1024 MLP turns that plus pointer state into actions."""

    def __init__(s, d):
        super().__init__()
        s.p, s.g = nn.Linear(d, 384), nn.Linear(1024, 384)
        s.x = nn.MultiheadAttention(384, 6, batch_first=True)
        s.z = nn.Linear(384, 256)
        s.cur = nn.Linear(8, 256)
        blk = lambda a: [nn.Linear(a, 1024), nn.LayerNorm(1024), nn.GELU()]  # noqa: E731
        s.m = nn.Sequential(*blk(256 * 4), *blk(1024), *blk(1024), nn.Linear(1024, 30))

    def forward(s, vis, goal, cur):
        y, _ = s.x(s.g(goal), s.p(vis), s.p(vis), need_weights=False)
        z = s.z(y.mean(1))
        c = s.cur(cur)
        return s.m(torch.cat([z, c, z * c, z], -1))


def build(f):
    torch.set_default_dtype(T)
    with torch.device(D):
        m = f().eval()
    torch.set_default_dtype(torch.float32)
    return m


def load_clips(kinds, frames):
    out = []
    for k in kinds:
        mm = np.load(CLIPS / f"{k}.npy", mmap_mode="r")
        meta = json.loads((CLIPS / f"{k}.json").read_text())
        n = min(frames, len(mm))
        out.append(dict(kind=k, frames=np.ascontiguousarray(mm[:n]), fresh=meta["fresh"][:n],
                        pointer=np.array(meta["pointer"][:n], np.float32), buttons=meta["buttons"][:n]))
        del mm
    return out


def run(size, res, lm, mode, playlist, secs, tok=300, label=""):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    enc = levjepa.load_encoder(ROOT / "weights" / f"levjepa_vit-{size.lower()}.pt", size, dtype=T)
    head = build(lambda: Head(enc.dim))
    layers = build(lambda: slm(lm)) if lm else []
    W_, H_ = res
    ov = levjepa.Stream(enc, H_ // 16, W_ // 16, past=3, every=4, cls=True)
    cr = levjepa.Stream(enc, CROP // 16, CROP // 16, past=3, every=4)
    mean, std = enc.mean[:, :, 0].to(T), enc.std[:, :, 0].to(T)
    pinned = torch.empty((1080, 1920, 3), dtype=torch.uint8).pin_memory()
    pin_np = pinned.numpy()
    st = {"g": None, "o": None}
    n_ov = 1 + ov.n
    vis = torch.zeros(1, n_ov + cr.n, enc.dim, device=D, dtype=T)
    goal = torch.randn(1, 8, 1024, device=D, dtype=T)
    cur = torch.zeros(1, 8, device=D, dtype=T)
    cur_cpu = torch.zeros(1, 8, dtype=T).pin_memory()
    act_cpu = torch.zeros(1, 30).pin_memory()

    def upload(clip, j):
        np.copyto(pin_np, clip["frames"][j])
        g = pinned.to(D, non_blocking=True).permute(2, 0, 1)[None].to(T) / 255
        st["g"] = g
        st["o"] = (F.interpolate(g, size=(H_, W_), mode="area") - mean) / std

    def crop(clip, j):
        x, y = clip["pointer"][j]
        x0 = int(min(max(x - CROP / 2, 0), 1920 - CROP))
        y0 = int(min(max(y - CROP / 2, 0), 1080 - CROP))
        return (st["g"][:, :, y0:y0 + CROP, x0:x0 + CROP] - mean) / std, x, y

    with torch.inference_mode():  # prime the streams and record the head as a CUDA graph
        upload(playlist[0], 0)
        ov.prime(st["o"])
        cr.prime(crop(playlist[0], 0)[0])
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                head(vis, goal, cur)
        torch.cuda.current_stream().wait_stream(side)
        head_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(head_graph):
            act = head(vis, goal, cur)

    def tick(clip, j):
        """One frame -> action numbers on the CPU."""
        new_img = clip["fresh"][j] or mode == "always"
        if new_img:
            upload(clip, j)
        # History frames must stay evenly spaced (training saw consecutive 8 fps frames), so a commit tick
        # always encodes, even if only the pointer moved. Pointer-only ticks in between reuse the last tokens.
        fresh = new_img or ov.step_no % ov.every == 0
        if fresh:
            vis[:, :n_ov].copy_(ov.step(st["o"] if new_img else None))
        else:
            ov.step_no += 1  # keep the clock; the graph's output still holds the last tokens
        c, x, y = crop(clip, j)
        vis[:, n_ov:].copy_(cr.step(c))
        cur_cpu[0, 0], cur_cpu[0, 1], cur_cpu[0, 2] = float(x) / 1920, float(y) / 1080, float(clip["buttons"][j])
        cur.copy_(cur_cpu, non_blocking=True)
        head_graph.replay()
        act_cpu.copy_(act.float())
        return act_cpu, fresh

    lat, kinds_fresh, ages, late, drop, goals = [], [], [], 0, 0, []
    with torch.inference_mode():
        t_warm = time.perf_counter()
        j = 0
        while time.perf_counter() - t_warm < 1.5:  # let the GPU clock ramp up after the clip load
            tick(playlist[0], j % len(playlist[0]["fresh"]))
            j += 1
        for l in layers:
            l(torch.randn(1, tok, 1024, device=D, dtype=T))
        torch.cuda.synchronize()
        gap, N = 1 / 30, int(secs * 30)
        t0 = time.perf_counter() + 0.05
        i, layer, s, t_cmd = 0, -1, None, 0.0
        per_clip = max(1, N // len(playlist))
        while i < N:
            due = t0 + i * gap
            while time.perf_counter() < due:
                pass
            clip = playlist[min(len(playlist) - 1, i // per_clip)]
            j = i % len(clip["fresh"])
            _, fresh = tick(clip, j)
            now = time.perf_counter()
            ms = 1000 * (now - due)
            lat.append(ms)
            kinds_fresh.append(fresh)
            ages.append((now - t0, ms))
            late += now > due + gap
            if layers and i % 60 == 0 and layer < 0:
                layer, t_cmd = 0, now
                s = torch.randn(1, tok, 1024, device=D, dtype=T)
            first = True
            while layer >= 0 and (first or time.perf_counter() < due + gap - 0.006):
                first = False
                s = layers[layer](s)
                torch.cuda.synchronize()
                layer += 1
                if layer == len(layers):
                    goal.copy_(s[:, -8:])
                    layer = -1
                    goals.append(1000 * (time.perf_counter() - t_cmd))
            nxt = max(i + 1, int((time.perf_counter() - t0) / gap))  # newest frame wins
            drop += nxt - i - 1
            i = nxt
    a = np.array(lat)
    fr = np.array(kinds_fresh)
    q = lambda v, p: float(np.percentile(v, p)) if len(v) else float("nan")  # noqa: E731
    t_, age = np.array(ages).T
    slope = float(np.polyfit(t_, age, 1)[0]) if len(t_) > 10 else float("nan")  # ms of extra age per second
    r = dict(config=f"{size}{res[0]}", res=f"{W_}x{H_}", slm=lm or "none", mode=mode, clips=label,
             p50=q(a, 50), p95=q(a, 95), p99=q(a, 99), max=float(a.max()), late=int(late), skipped=int(drop), ticks=len(a),
             encoded_ticks=int(fr.sum()), image_changed=int(sum(c for p in playlist for c in p['fresh'])) if len(playlist) == 1 else -1, fresh_p99=q(a[fr], 99), pointer_only_p99=q(a[~fr], 99),
             age_slope_ms_per_s=slope, cmd_to_goal_p50=q(goals, 50), cmd_to_goal_max=float(max(goals)) if goals else float("nan"),
             peak_gb=torch.cuda.max_memory_allocated() / 2**30)
    print(f"{r['config']:5s} {r['mode']:6s} {label:9s} p50 {r['p50']:5.1f} p99 {r['p99']:5.1f} max {r['max']:5.1f} ms | "
          f"late {late:3d} skipped {drop:3d} of {len(a)} | overview encoded {r['encoded_ticks']:3d} (p99 {r['fresh_p99']:.1f}) "
          f"reused p99 {r['pointer_only_p99']:.1f} | age drift {slope:+.3f} ms/s | "
          f"cmd->goal {r['cmd_to_goal_p50']:.0f}/{r['cmd_to_goal_max']:.0f} ms | {r['peak_gb']:.2f} GB", flush=True)
    del enc, head, layers, ov, cr, head_graph
    return r


def pin_self():
    k = C.windll.kernel32
    k.GetCurrentProcess.restype = C.c_void_p
    h = C.c_void_p(k.GetCurrentProcess())
    k.SetProcessAffinityMask(h, C.c_size_t(0xFF))  # performance cores
    k.SetPriorityClass(h, 0x80)  # high


def speech_load(threads):
    code = ("import ctypes as C;k=C.windll.kernel32;k.GetCurrentProcess.restype=C.c_void_p;"
            "h=C.c_void_p(k.GetCurrentProcess());k.SetProcessAffinityMask(h,C.c_size_t(0xF00));k.SetPriorityClass(h,0x4000)\n"
            f"import torch,time\ntorch.set_num_threads({threads})\na=torch.randn(512,512)\nt=time.time()\n"
            "while time.time()-t<3600: a=torch.tanh(a@a*.01)")
    return subprocess.Popen([sys.executable, "-I", "-c", code])


if __name__ == "__main__":
    secs, threads = float(sys.argv[1]), int(sys.argv[2])
    lms, configs, modes = sys.argv[3].split(","), sys.argv[4].split(","), sys.argv[5].split(",")
    soak = float(sys.argv[6]) if len(sys.argv) > 6 else 0
    pin_self()
    p = speech_load(threads) if threads else None
    print(f"--- speech stand-in: {threads} threads on the efficiency cores; us: performance cores, high priority", flush=True)
    results = []
    out = ROOT / "results" / f"replay_{time.strftime('%Y%m%d_%H%M%S')}.json"
    try:
        if not soak:
            for kind in KINDS:
                playlist = load_clips([kind], 180)
                for cfg in configs:
                    for lm in lms:
                        for mode in modes:
                            try:
                                results.append(run(cfg[0], RES[cfg[1:]], None if lm == "none" else lm, mode, playlist, secs, label=kind))
                            except torch.OutOfMemoryError as e:
                                print(cfg, mode, kind, "out of GPU memory:", str(e)[:80], flush=True)
                del playlist
        else:
            playlist = load_clips(KINDS, 60)  # 2 s of each kind, cycled
            for cfg in configs:
                for lm in lms:
                    for mode in modes:
                        results.append(run(cfg[0], RES[cfg[1:]], None if lm == "none" else lm, mode, playlist * int(1 + soak / 12), soak, label="soak-all"))
    finally:
        if p:
            p.terminate()
        out.write_text(json.dumps(results, indent=1))
        print("saved", out, flush=True)
