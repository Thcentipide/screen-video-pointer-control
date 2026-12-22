"""Synthetic 1080p desktop clips for the replay benchmark and the frozen-eye probes.

Frames are stored WITHOUT the mouse pointer, the way Windows Desktop Duplication delivers the desktop
image; the pointer position is stored per frame and drawn at replay time. Each frame also records
whether the desktop image itself changed ("fresh") or only the pointer moved.

Six clip kinds, 6 s at 30 fps each:
    idle      nothing changes but the pointer
    typing    characters appear in a text box, about 8 a second
    scrolling a window's text scrolls in bursts
    drag      a window is dragged around by its title bar
    video     a 640x360 region plays animated content every frame
    moving    icons drift (40-150 px/s), one jumps; the pointer heads for the target

Usage: python -I bench/desktop.py out_dir
"""
from __future__ import annotations

import functools
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, FPS, SECONDS = 1920, 1080, 30, 6
WORDS = ("report invoice march budget meeting notes draft project review update sales team design "
         "archive folder settings profile account search export import upload download share print "
         "window table chart total amount status pending approved closed open new edit view help").split()
SHAPES = ("circle", "square", "triangle", "diamond", "ring", "plus", "star", "bars")
HUES = np.array([[220, 60, 50], [40, 140, 220], [60, 170, 80], [240, 170, 30], [150, 80, 200],
                 [30, 170, 170], [230, 90, 160], [120, 120, 120]], np.uint8)


@functools.lru_cache(maxsize=None)
def font(size: int, bold: bool = False):
    for name in (("segoeuib.ttf", "arialbd.ttf") if bold else ("segoeui.ttf", "arial.ttf")):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def icon(shape: str, colour, size: int) -> np.ndarray:
    im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    a, b, m = size * 0.1, size * 0.9, size / 2
    c = tuple(int(v) for v in colour) + (255,)
    if shape == "circle":
        d.ellipse((a, a, b, b), fill=c)
    elif shape == "square":
        d.rectangle((a, a, b, b), fill=c)
    elif shape == "triangle":
        d.polygon([(m, a), (b, b), (a, b)], fill=c)
    elif shape == "diamond":
        d.polygon([(m, a), (b, m), (m, b), (a, m)], fill=c)
    elif shape == "ring":
        d.ellipse((a, a, b, b), fill=c)
        d.ellipse((size * .32, size * .32, size * .68, size * .68), fill=(0, 0, 0, 0))
    elif shape == "plus":
        d.rectangle((m - size * .12, a, m + size * .12, b), fill=c)
        d.rectangle((a, m - size * .12, b, m + size * .12), fill=c)
    elif shape == "star":
        pts = [(m + size * (0.42 if i % 2 == 0 else 0.18) * np.cos(np.pi * i / 5 - np.pi / 2),
                m + size * (0.42 if i % 2 == 0 else 0.18) * np.sin(np.pi * i / 5 - np.pi / 2)) for i in range(10)]
        d.polygon(pts, fill=c)
    else:  # bars
        for y in (0.2, 0.44, 0.68):
            d.rectangle((a, size * y, b, size * (y + .13)), fill=c)
    return np.asarray(im)


def paste(canvas: np.ndarray, rgba: np.ndarray, x: int, y: int):
    h, w = rgba.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(canvas.shape[1], x + w), min(canvas.shape[0], y + h)
    if x1 <= x0 or y1 <= y0:
        return
    part = rgba[y0 - y:y1 - y, x0 - x:x1 - x]
    if part.shape[2] == 4:
        a = part[..., 3:4].astype(np.float32) / 255
        region = canvas[y0:y1, x0:x1]
        region[:] = (region * (1 - a) + part[..., :3] * a).astype(np.uint8)
    else:
        canvas[y0:y1, x0:x1] = part


def text_lines(rng, w: int, h: int, size: int, ink, paper, offset: int = 0, n: int = 80) -> np.ndarray:
    """A tall page of text lines; returned image is (n*line, w)."""
    line = int(size * 1.6)
    im = Image.new("RGB", (w, n * line), tuple(int(v) for v in paper))
    d = ImageDraw.Draw(im)
    for i in range(n):
        words = " ".join(WORDS[k] for k in rng.integers(len(WORDS), size=rng.integers(3, 10)))
        d.text((12, i * line + 2), words.capitalize(), fill=tuple(int(v) for v in ink), font=font(size))
    return np.asarray(im)


class Window:
    def __init__(self, rng, x, y, w, h, title: str):
        self.x, self.y, self.w, self.h = x, y, w, h
        dark = rng.random() < 0.3
        self.paper = np.array([38, 40, 44] if dark else [250, 250, 250], np.uint8)
        self.ink = np.array([220, 220, 220] if dark else [30, 30, 30], np.uint8)
        self.bar = HUES[rng.integers(len(HUES))] // 2 + 90
        self.page = text_lines(rng, w, h, int(rng.integers(13, 17)), self.ink, self.paper)
        self.scroll = 0
        bar = Image.new("RGB", (w, 30), tuple(int(v) for v in self.bar))
        ImageDraw.Draw(bar).text((10, 5), title, fill=(255, 255, 255), font=font(14, True))
        self.titlebar = np.asarray(bar)

    def draw(self, canvas):
        body = self.page[self.scroll:self.scroll + self.h - 30]
        paste(canvas, self.titlebar, self.x, self.y)
        paste(canvas, body, self.x, self.y + 30)
        canvas[max(0, self.y):self.y + self.h, max(0, self.x):max(0, self.x) + 1] = 90  # thin border


class Desktop:
    """Wallpaper, a taskbar, icons on the desktop and a few windows."""

    def __init__(self, seed: int, n_windows: int = 3, n_icons: int = 14):
        rng = self.rng = np.random.default_rng(seed)
        top, bot = rng.integers(20, 120, 3), rng.integers(60, 200, 3)
        grad = np.linspace(0, 1, H)[:, None, None]
        self.wall = (top * (1 - grad) + bot * grad).astype(np.uint8).repeat(W, 1)
        self.wall[H - 48:] = (30, 32, 38)
        for i in range(8):  # taskbar buttons
            self.wall[H - 40:H - 8, 12 + i * 56:12 + i * 56 + 44] = HUES[i] // 2 + 60
        self.icons = []
        for i in range(n_icons):
            k, col = rng.integers(len(SHAPES)), rng.integers(len(HUES))
            size = int(rng.integers(40, 64))
            self.icons.append(dict(shape=SHAPES[k], colour=int(col), size=size, img=icon(SHAPES[k], HUES[col], size),
                                   x=float(rng.integers(20, W - 80)), y=float(rng.integers(20, H - 140)), vx=0.0, vy=0.0))
        self.windows = [Window(rng, int(rng.integers(200, W - 900)), int(rng.integers(60, H - 600)),
                               int(rng.integers(620, 860)), int(rng.integers(380, 560)),
                               " ".join(WORDS[j] for j in rng.integers(len(WORDS), size=2)).title())
                        for _ in range(n_windows)]
        self.extra = []  # callables drawing per-frame content

    def frame(self) -> np.ndarray:
        f = self.wall.copy()
        for ic in self.icons:
            paste(f, ic["img"], int(round(ic["x"])), int(round(ic["y"])))
        for win in self.windows:
            win.draw(f)
        for draw in self.extra:
            draw(f)
        return f


def pointer_path(rng, n, start=None, goal_fn=None, speed=(300, 900)):
    """Smooth pointer motion: wander, or head for goal_fn(i) when given."""
    p = np.array(start if start is not None else [rng.uniform(200, W - 200), rng.uniform(200, H - 200)], float)
    v, out = np.zeros(2), []
    target = p + rng.normal(0, 300, 2)
    for i in range(n):
        if goal_fn is not None:
            target = np.asarray(goal_fn(i), float)
        elif np.linalg.norm(target - p) < 30 or rng.random() < 0.01:
            target = np.clip(p + rng.normal(0, 400, 2), [20, 20], [W - 20, H - 60])
        d = target - p
        dist = np.linalg.norm(d)
        want = d / (dist + 1e-6) * min(dist * 6, rng.uniform(*speed)) / FPS
        v = 0.6 * v + 0.4 * want
        p = np.clip(p + v, 0, [W - 1, H - 1])
        out.append(p.copy())
    return np.array(out)


class Frames:
    """Appends frames to a .npy on disk and notes whether each one differs from the last."""

    def __init__(self, path, n):
        self.mm = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint8, shape=(n, H, W, 3))
        self.fresh, self.last, self.i = [], None, 0

    def append(self, f):
        self.fresh.append(self.last is None or f is not self.last and bool((f != self.last).any()))
        self.mm[self.i] = f
        self.last, self.i = f, self.i + 1

    def __getitem__(self, i):
        return self.mm[i]


def make_clip(kind: str, seed: int, path):
    n = FPS * SECONDS
    rng = np.random.default_rng(seed)
    d = Desktop(seed)
    target = [None] * n
    buttons = np.zeros(n, np.uint8)
    frames = Frames(path, n)
    if kind == "idle":
        ptr = pointer_path(rng, n)
        still = d.frame()
        for i in range(n):
            frames.append(still)
    elif kind == "typing":
        win = d.windows[-1]
        box = Image.new("RGB", (win.w - 40, 34), (255, 255, 255))
        sentence = " ".join(WORDS[k] for k in rng.integers(len(WORDS), size=12)).capitalize()
        ptr = np.repeat([[win.x + 60.0, win.y + 70.0]], n, 0)
        for i in range(n):
            chars = sentence[:min(len(sentence), int(i * 8 / FPS))]
            b = box.copy()
            ImageDraw.Draw(b).text((8, 6), chars + "|", fill=(20, 20, 20), font=font(16))
            arr = np.asarray(b)
            d.extra = [lambda f, a=arr: paste(f, a, win.x + 20, win.y + 50)]
            frames.append(d.frame())
    elif kind == "scrolling":
        win = d.windows[-1]
        ptr = np.repeat([[win.x + win.w / 2, win.y + win.h / 2]], n, 0) + rng.normal(0, 0.5, (n, 2))
        for i in range(n):
            burst = (i // 45) % 2 == 0
            if burst:
                win.scroll = min(win.page.shape[0] - win.h, win.scroll + int(rng.integers(4, 12)))
            frames.append(d.frame())
    elif kind == "drag":
        win = d.windows[-1]
        start = np.array([win.x + 120.0, win.y + 14.0])
        path = pointer_path(rng, n - 30, start=start, speed=(200, 600))
        ptr = np.concatenate([np.repeat(start[None], 15, 0), path, np.repeat(path[-1:], 15, 0)])
        grab = start - [win.x, win.y]
        for i in range(n):
            held = 15 <= i < n - 15
            buttons[i] = held
            if held:
                win.x, win.y = int(ptr[i][0] - grab[0]), int(ptr[i][1] - grab[1])
            frames.append(d.frame())
    elif kind == "video":
        vx, vy = int(rng.integers(300, W - 1000)), int(rng.integers(100, H - 500))
        balls = rng.uniform(0, 1, (6, 4))
        ptr = pointer_path(rng, n, speed=(100, 300))
        for i in range(n):
            v = np.zeros((360, 640, 3), np.uint8)
            v[:] = (np.sin(i / 9.0) * 40 + 60, 50, np.cos(i / 13.0) * 40 + 80)
            for j, (a, b, c, e) in enumerate(balls):
                cx = int((a * 640 + i * (c - .5) * 14) % 640)
                cy = int((b * 360 + i * (e - .5) * 10) % 360)
                yy, xx = np.ogrid[:360, :640]
                v[(yy - cy) ** 2 + (xx - cx) ** 2 < 900] = HUES[j]
            d.extra = [lambda f, a=v: paste(f, a, vx, vy)]
            frames.append(d.frame())
    elif kind == "moving":
        for ic in d.icons:
            ang, sp = rng.uniform(0, 2 * np.pi), rng.uniform(40, 150) / FPS
            ic["vx"], ic["vy"] = sp * np.cos(ang), sp * np.sin(ang)
        tgt = d.icons[0]
        jump_at = int(rng.integers(60, 120))

        def goal(i):
            return (tgt["x"] + tgt["size"] / 2, tgt["y"] + tgt["size"] / 2)

        ptr = np.zeros((n, 2))
        p = np.array([rng.uniform(200, W - 200), rng.uniform(200, H - 200)])
        v = np.zeros(2)
        for i in range(n):
            for ic in d.icons:
                ic["x"] += ic["vx"]
                ic["y"] += ic["vy"]
                if not 0 < ic["x"] < W - ic["size"]:
                    ic["vx"] *= -1
                if not 0 < ic["y"] < H - 48 - ic["size"]:
                    ic["vy"] *= -1
            if i == jump_at:
                tgt["x"], tgt["y"] = float(rng.integers(100, W - 200)), float(rng.integers(100, H - 250))
            g = np.array(goal(i))
            dd = g - p
            v = 0.7 * v + 0.3 * dd / (np.linalg.norm(dd) + 1e-6) * min(np.linalg.norm(dd) * 5, 700) / FPS
            p = p + v
            ptr[i] = p
            target[i] = [tgt["x"], tgt["y"], tgt["size"], tgt["size"]]
            frames.append(d.frame())
    else:
        raise ValueError(kind)
    frames.mm.flush()
    last = np.array(frames[n - 1])
    del frames.mm
    return last, dict(kind=kind, seed=seed, fps=FPS, pointer=np.asarray(ptr).round(1).tolist(),
                      buttons=buttons.tolist(), fresh=frames.fresh, target=target)


KINDS = ("idle", "typing", "scrolling", "drag", "video", "moving")

if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for j, kind in enumerate(KINDS):
        last, meta = make_clip(kind, 500 + j, out / f"{kind}.npy")
        (out / f"{kind}.json").write_text(json.dumps(meta))
        f = np.array(meta["fresh"])
        print(f"{kind:9s} {len(f)} frames, desktop image changed in {f.sum()} "
              f"({f.mean():.0%}), pointer-only or nothing in the rest", flush=True)
        Image.fromarray(last).resize((960, 540)).save(out / f"{kind}_last.png")
