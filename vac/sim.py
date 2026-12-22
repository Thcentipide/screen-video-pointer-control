"""Simulated desktop for training the controller (stage 7 in docs/data_pipeline.md; docs/training.md).

Each episode is one pointer action on a 1280x720 desktop that looks like a PSAI video frame (pointer drawn in):
    click, double_click, right_click   a static target: icon, button or small control, 10-60 px
    moving                             click a drifting target (25-220 px/s; about 1 in 3 jumps once)
    drag                               carry an icon onto a drop zone
    draw                               trace a curve on a canvas with the button held (goal = 16 points)
A scripted expert that knows the world exactly acts like a person: a smooth reach with a speed limit, leads
moving targets, slows down, presses inside the target. Its action at each state is the label.
DART noise: the executed action is the expert's plus noise while the label stays clean, so the data shows how
to recover from small errors. DAgger: the controller drives and the expert labels the states it visits.
A world is fully determined by (seed, kind, executed actions), so episodes are stored as numbers and re-rendered.

The windows SimWindows returns have the same keys and shapes as vac.psai.dataset.ControlWindows, so the two mix
in one batch.
"""
from __future__ import annotations

import functools
from collections import deque

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from vac.psai.dataset import AGE_CAP, ALL_TYPES, CHANGE_T, HIST, LEAD
from vac.psai.video import CROP, change_map, crop, luma601, overview

W, H, FPS = 1280, 720, 30
KINDS = ("click", "double_click", "right_click", "moving", "drag", "draw")
KIND_P = (0.22, 0.10, 0.08, 0.25, 0.20, 0.15)
TYPES = ALL_TYPES + ("draw",)            # controller goal types: the 8 PSAI types plus drawing
MAX_TICKS = 150                          # 5 s per episode at most
TASKBAR = 32
BG_POOL = 64                             # distinct backgrounds (all cached per process, about 180 MB)
WORDS = ("report invoice march budget meeting notes draft project review update sales team design archive folder "
         "settings profile account search export import upload download share print window table chart total "
         "amount status pending approved closed open new edit view help").split()
LABELS = ("OK", "Save", "Cancel", "Open", "Next", "Apply", "Send", "Search", "Delete", "Close", "Yes", "No", "Edit")
SHAPES = ("circle", "square", "triangle", "diamond", "ring", "plus", "star", "bars")
HUES = np.array([[220, 60, 50], [40, 140, 220], [60, 170, 80], [240, 170, 30], [150, 80, 200], [30, 170, 170],
                 [230, 90, 160], [120, 120, 120]], np.uint8)


# ---------------------------------------------------------------- drawing helpers
@functools.lru_cache(maxsize=None)
def font(size: int, bold: bool = False):
    names = ("segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf") if bold else ("segoeui.ttf", "arial.ttf",
                                                                                  "DejaVuSans.ttf")
    for n in names:
        try:
            return ImageFont.truetype(n, size)
        except OSError:
            pass
    try:
        return ImageFont.load_default(size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def paste(canvas, rgba, x, y):
    h, w = rgba.shape[:2]
    x, y = int(round(x)), int(round(y))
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


def icon(shape, colour, size):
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
    else:
        for yy in (0.2, 0.44, 0.68):
            d.rectangle((a, size * yy, b, size * (yy + .13)), fill=c)
    return np.asarray(im)


def make_target(rng, kind):
    """RGBA sprite of something to click: an icon, a labelled button, or a small control."""
    r = rng.random()
    if kind in ("drag", "moving") or r < 0.45:
        size = int(rng.integers(18, 58)) if kind != "drag" else int(rng.integers(28, 56))
        return icon(SHAPES[rng.integers(len(SHAPES))], HUES[rng.integers(len(HUES))], size)
    if r < 0.8:
        label = LABELS[rng.integers(len(LABELS))]
        f = font(int(rng.integers(11, 16)))
        tw = int(f.getlength(label))
        w, h = tw + int(rng.integers(16, 40)), int(rng.integers(20, 32))
        im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        fill = tuple(int(v) for v in HUES[rng.integers(len(HUES))]) if rng.random() < 0.5 else (235, 235, 235)
        d.rounded_rectangle((0, 0, w - 1, h - 1), radius=4, fill=fill + (255,), outline=(90, 90, 90, 255))
        ink = (255, 255, 255) if sum(fill) < 450 else (20, 20, 20)
        d.text(((w - tw) / 2, h / 2), label, fill=ink + (255,), font=f, anchor="lm")
        return np.asarray(im)
    s = int(rng.integers(10, 18))   # checkbox, radio button or close cross
    im = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    k = rng.integers(3)
    if k == 0:
        d.rectangle((0, 0, s - 1, s - 1), fill=(255, 255, 255, 255), outline=(60, 60, 60, 255), width=2)
    elif k == 1:
        d.ellipse((0, 0, s - 1, s - 1), fill=(255, 255, 255, 255), outline=(60, 60, 60, 255), width=2)
    else:
        d.rectangle((0, 0, s - 1, s - 1), fill=(200, 50, 50, 255))
        d.line((3, 3, s - 4, s - 4), fill=(255, 255, 255, 255), width=2)
        d.line((3, s - 4, s - 4, 3), fill=(255, 255, 255, 255), width=2)
    return np.asarray(im)


@functools.lru_cache(maxsize=64)
def background(bg_seed: int) -> np.ndarray:
    """Wallpaper, taskbar, desktop icons and 1-3 windows of text. Cached; never modify the returned array."""
    rng = np.random.default_rng(10_000_000 + bg_seed)
    top, bot = rng.integers(20, 140, 3), rng.integers(50, 210, 3)
    g = np.linspace(0, 1, H)[:, None, None]
    img = (top * (1 - g) + bot * g).astype(np.uint8).repeat(W, 1)
    img[H - TASKBAR:] = (30, 32, 38)
    for i in range(int(rng.integers(5, 10))):
        img[H - TASKBAR + 5:H - 5, 8 + i * 38:8 + i * 38 + 30] = HUES[i % len(HUES)] // 2 + 60
    for _ in range(int(rng.integers(4, 14))):
        paste(img, icon(SHAPES[rng.integers(len(SHAPES))], HUES[rng.integers(len(HUES))], int(rng.integers(26, 44))),
              int(rng.integers(8, W - 60)), int(rng.integers(8, H - TASKBAR - 60)))
    for _ in range(int(rng.integers(1, 4))):
        ww, wh = int(rng.integers(380, 760)), int(rng.integers(240, 480))
        x, y = int(rng.integers(0, W - ww)), int(rng.integers(0, H - TASKBAR - wh))
        dark = rng.random() < 0.3
        paper, ink = ((38, 40, 44), (220, 220, 220)) if dark else ((250, 250, 250), (30, 30, 30))
        page = Image.new("RGB", (ww, wh), paper)
        d = ImageDraw.Draw(page)
        bar = tuple(int(v) for v in HUES[rng.integers(len(HUES))] // 2 + 90)
        d.rectangle((0, 0, ww, 22), fill=bar)
        d.text((8, 4), " ".join(WORDS[j] for j in rng.integers(len(WORDS), size=2)).title(), fill=(255, 255, 255),
               font=font(12, True))
        size = int(rng.integers(10, 14))
        for i, yy in enumerate(range(30, wh - size, int(size * 1.6))):
            words = " ".join(WORDS[j] for j in rng.integers(len(WORDS), size=rng.integers(3, 10)))
            d.text((10, yy), words.capitalize(), fill=ink, font=font(size))
        img[y:y + wh, x:x + ww] = np.asarray(page)
    img.setflags(write=False)
    return img


def _cursor(scale):
    s = 6
    pts = [(0, 0), (0, 16), (4, 12.5), (6.5, 18.5), (9, 17.5), (6.5, 11.5), (11.5, 11.5)]
    body, edge = Image.new("L", (12 * s, 19 * s)), Image.new("L", (12 * s, 19 * s))
    poly = [(x * s, y * s) for x, y in pts]
    ImageDraw.Draw(edge).polygon(poly, fill=255)
    ImageDraw.Draw(body).polygon(poly, fill=255)
    ImageDraw.Draw(body).line(poly + poly[:1], fill=0, width=int(1.6 * s))
    size = (max(6, round(12 * scale)), max(9, round(19 * scale)))
    a = np.asarray(edge.resize(size, Image.BOX), np.float32)[..., None] / 255
    white = np.asarray(body.resize(size, Image.BOX), np.float32)[..., None] / 255
    rgb = (white * 255).repeat(3, 2)
    return np.concatenate([rgb, a * 255], 2).astype(np.uint8)


CURSORS = {k: _cursor(k / 10) for k in range(6, 11)}   # 0.6x .. 1.0x of a 12 x 19 arrow (720p: PSAI's look)


def _curve(rng, x0, y0, x1, y1):
    """16 points along a smooth random curve inside the box."""
    k = int(rng.integers(3, 6))
    pts = np.stack([rng.uniform(x0, x1, k), rng.uniform(y0, y1, k)], 1)
    pts = pts[np.argsort(pts[:, 0])] if rng.random() < 0.6 else pts
    p = np.concatenate([pts[:1], pts, pts[-1:]])
    dense = []
    for i in range(1, len(p) - 2):   # Catmull-Rom
        for t in np.linspace(0, 1, 20, endpoint=False):
            a, b, c, d = p[i - 1], p[i], p[i + 1], p[i + 2]
            dense.append(0.5 * ((2 * b) + (-a + c) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (-a + 3 * b - 3 * c + d) * t ** 3))
    dense.append(p[-2])
    dense = np.array(dense)
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(dense, axis=0), axis=1))]
    s = np.linspace(0, seg[-1], 16)
    return np.stack([np.interp(s, seg, dense[:, 0]), np.interp(s, seg, dense[:, 1])], 1)


def _seg_dist(p, path):
    """Distance from point p to the polyline."""
    a, b = path[:-1], path[1:]
    ab = b - a
    t = np.clip(((p - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-9), 0, 1)
    return float(np.min(np.linalg.norm(a + ab * t[:, None] - p, axis=1)))


# ---------------------------------------------------------------- the world
class SimWorld:
    def __init__(self, seed: int, kind: str | None = None):
        rng = np.random.default_rng(seed)
        self.seed = seed
        self.kind = kind or KINDS[rng.choice(len(KINDS), p=KIND_P)]
        self.bg = background(int(rng.integers(BG_POOL)))
        self.cursor = CURSORS[int(rng.integers(6, 11))]
        self.sprite = make_target(rng, self.kind)
        th, tw = self.sprite.shape[:2]
        self.size = np.array([tw, th], float)
        self.vel = np.zeros(2)
        self.jump_at, self.jump_to = -1, None
        self.drop = None
        self.path = None
        free_h = H - TASKBAR
        if self.kind == "draw":
            cw, ch = int(rng.integers(380, 700)), int(rng.integers(220, 420))
            cx, cy = int(rng.integers(0, W - cw)), int(rng.integers(0, free_h - ch))
            self.canvas_box = (cx, cy, cw, ch)
            self.path = _curve(rng, cx + 20, cy + 20, cx + cw - 20, cy + ch - 20)
            self.pos = self.path[0] - self.size / 2      # unused for drawing; keeps the code uniform
        else:
            self.pos = np.array([rng.uniform(10, W - tw - 10), rng.uniform(10, free_h - th - 10)])
        if self.kind == "moving":
            sp, ang = rng.uniform(25, 220) / FPS, rng.uniform(0, 2 * np.pi)
            self.vel = np.array([np.cos(ang), np.sin(ang)]) * sp
            if rng.random() < 0.33:
                self.jump_at = int(rng.integers(15, 60))
                self.jump_to = np.array([rng.uniform(10, W - tw - 10), rng.uniform(10, free_h - th - 10)])
        if self.kind == "drag":
            dw, dh = int(rng.integers(70, 180)), int(rng.integers(60, 150))
            for _ in range(100):
                dx, dy = rng.uniform(5, W - dw - 5), rng.uniform(5, free_h - dh - 5)
                if np.linalg.norm(np.array([dx + dw / 2, dy + dh / 2]) - self.center()) > 180:
                    break
            self.drop = np.array([dx, dy, dw, dh])
        start_from = self.path[0] if self.path is not None else self.center()
        for _ in range(100):
            p = np.array([rng.uniform(5, W - 5), rng.uniform(5, free_h - 5)])
            if np.linalg.norm(p - start_from) > 120:
                break
        self.p = p
        self.p_prev = p.copy()
        self.btn = [0, 0]
        self.t = 0
        self.held = 0
        self.since_release = 99
        self.press_ok = False
        self.clicks = 0
        self.carry = False
        self.grab = np.zeros(2)
        self.stroke = []
        self.progress = -1
        self.done = False
        self.success = False
        self.done_at = None
        self.events = []      # (t seconds, kind 0 move / 1 down / 2 up, x, y, extra0, extra1)
        self.hist = []        # renderable state per tick
        self._base = self._make_base()
        self._record()

    # geometry
    def center(self):
        return self.pos + self.size / 2

    def inside(self, pt, tol=0.0):
        return bool(np.all(np.abs(pt - self.center()) <= self.size / 2 + tol))

    def goal(self):
        """Goal as the controller sees it: type index, (u, v, end_u, end_v, scroll), 16-point path + mask.
        For a moving target, (u, v) is where it was when the goal was given; the eye must track it."""
        t = TYPES.index({"moving": "click"}.get(self.kind, self.kind))
        c = self.hist[0]["pos"] + self.size / 2 if self.hist else self.center()
        path = np.zeros((16, 2), np.float32)
        pmask = np.zeros(16, bool)
        if self.kind == "draw":
            c = self.path[0]
            path = (self.path / [W, H]).astype(np.float32)
            pmask[:] = True
        end = c
        if self.kind == "drag":
            end = self.drop[:2] + self.drop[2:] / 2
        elif self.kind == "draw":
            end = self.path[-1]
        vec = np.array([c[0] / W, c[1] / H, end[0] / W, end[1] / H, 0.0], np.float32)
        return t, vec, path, pmask

    def goal_point(self):
        return self.path[0] if self.kind == "draw" else self.hist[0]["pos"] + self.size / 2

    # dynamics
    def step(self, dx, dy, left, right):
        t0 = self.t / FPS
        new = np.clip(self.p + [dx, dy], 0, [W - 1, H - 1])
        for k in range(1, 5):   # raw pointer input arrives at about 120 Hz
            q = self.p + (new - self.p) * k / 4
            self.events.append((t0 + k / (4 * FPS), 0, q[0], q[1], 0, 0))
        self.p_prev, self.p = self.p, new
        if self.kind == "moving":   # the target moves in the same tick, before the press is judged
            if self.t == self.jump_at:
                self.pos = self.jump_to.copy()
            self.pos = self.pos + self.vel
            lim = np.array([W, H - TASKBAR]) - self.size
            for i in range(2):
                if not 0 <= self.pos[i] <= lim[i]:
                    self.vel[i] *= -1
                    self.pos[i] = np.clip(self.pos[i], 0, lim[i])
        t1 = (self.t + 1) / FPS
        released = False
        for b, val in ((0, left), (1, right)):
            val = int(val > 0.5)
            if val and not self.btn[b]:
                self.events.append((t1, 1, new[0], new[1], b, 0))
                self.btn[b] = 1
                self._press(b)
            elif not val and self.btn[b]:
                self.events.append((t1, 2, new[0], new[1], b, 0))
                self.btn[b] = 0
                released = True
                self._release(b)
        self.held = self.held + 1 if any(self.btn) else 0
        self.since_release = 0 if released else self.since_release + 1
        if self.carry:
            self.pos = self.p - self.grab
        if self.kind == "draw" and self.btn[0]:
            self.stroke.append(self.p.copy())
            d = np.linalg.norm(self.path - self.p, axis=1)
            near = np.nonzero(d < 10)[0]
            ahead = near[near <= self.progress + 3] if self.progress >= 0 else near[near <= 1]
            if len(ahead):
                self.progress = max(self.progress, int(ahead.max()))
        self.t += 1
        if not self.done and self.t >= MAX_TICKS:
            self._finish(False)
        self._record()

    def _finish(self, ok):
        if not self.done:
            self.done, self.success, self.done_at = True, bool(ok), self.t

    def _press(self, b):
        if self.done:
            return
        want = 1 if self.kind == "right_click" else 0
        if self.kind in ("click", "double_click", "right_click", "moving"):
            self.press_ok = b == want and self.inside(self.p, 1.0)
            if not self.press_ok:
                self._finish(False)
        elif self.kind == "drag":
            if b == 0 and self.inside(self.p, 1.0):
                self.carry, self.grab = True, self.p - self.pos
            else:
                self._finish(False)
        elif self.kind == "draw":
            if b != 0:
                self._finish(False)
            else:
                self.stroke = [self.p.copy()]

    def _release(self, b):
        if self.done:
            return
        if self.kind in ("click", "double_click", "right_click", "moving"):
            if not (self.press_ok and self.inside(self.p, 1.0)):
                return self._finish(False)
            if self.kind == "double_click" and self.clicks == 1 and self.since_release > 15:
                return self._finish(False)   # too slow for a double click
            self.clicks += 1
            if self.clicks >= (2 if self.kind == "double_click" else 1):
                self._finish(True)
        elif self.kind == "drag":
            c = self.center()
            x, y, w, h = self.drop
            self.carry = False
            self._finish(bool(x <= c[0] <= x + w and y <= c[1] <= y + h))
        elif self.kind == "draw":
            if len(self.stroke) < 3:
                return self._finish(False)
            err = np.mean([_seg_dist(q, self.path) for q in self.stroke])
            end_ok = np.linalg.norm(self.stroke[-1] - self.path[-1]) < 15
            self._finish(bool(self.progress >= 14 and end_ok and err < 6))

    def _record(self):
        self.hist.append({"p": self.p.copy(), "pos": self.pos.copy(), "btn": tuple(self.btn), "n_stroke": len(self.stroke)})

    # rendering
    def _make_base(self):
        img = self.bg.copy()
        if self.kind == "draw":
            x, y, w, h = self.canvas_box
            cv = Image.new("RGB", (w, h), (252, 252, 250))
            d = ImageDraw.Draw(cv)
            d.rectangle((0, 0, w - 1, h - 1), outline=(120, 120, 120))
            d.line([tuple(q - [x, y]) for q in self.path], fill=(170, 190, 230), width=5)
            d.ellipse((self.path[0][0] - x - 5, self.path[0][1] - y - 5, self.path[0][0] - x + 5,
                       self.path[0][1] - y + 5), outline=(60, 140, 60), width=2)
            img[y:y + h, x:x + w] = np.asarray(cv)
        if self.kind == "drag":
            x, y, w, h = self.drop.astype(int)
            zone = img[y:y + h, x:x + w].astype(np.float32)
            img[y:y + h, x:x + w] = (zone * 0.6 + np.array([120, 200, 120]) * 0.4).astype(np.uint8)
            img[y:y + 2, x:x + w] = img[y + h - 2:y + h, x:x + w] = (40, 120, 40)
            img[y:y + h, x:x + 2] = img[y:y + h, x + w - 2:x + w] = (40, 120, 40)
        if self.kind in ("click", "double_click", "right_click"):
            paste(img, self.sprite, *self.pos)   # static: drawn once
        return img

    def render(self, k=None):
        st = self.hist[-1 if k is None else k]
        f = self._base.copy()
        if self.kind in ("moving", "drag"):
            paste(f, self.sprite, *st["pos"])
        if self.kind == "draw" and st["n_stroke"] > 1:
            x, y, w, h = self.canvas_box
            region = Image.fromarray(f[y:y + h, x:x + w])
            ImageDraw.Draw(region).line([tuple(q - [x, y]) for q in self.stroke[:st["n_stroke"]]], fill=(20, 20, 20),
                                        width=3)
            f[y:y + h, x:x + w] = np.asarray(region)
        paste(f, self.cursor, *st["p"])
        return f

    def goal_frame(self):
        """The first frame with the pointer on the goal point: what the target looks like under the pointer."""
        f = self._base.copy()
        if self.kind in ("moving", "drag"):
            paste(f, self.sprite, *self.hist[0]["pos"])
        paste(f, self.cursor, *self.goal_point())
        return f


# ---------------------------------------------------------------- the scripted expert
class Expert:
    """Acts from the world's true state only (so it can label any state, including ones a learner visits)."""

    def __init__(self, rng):
        self.peak = rng.uniform(500, 1600) / FPS     # px per tick at most
        self.gain = rng.uniform(0.25, 0.45)          # fraction of the remaining distance per tick
        self.smooth = rng.uniform(0.4, 0.62)
        self.hold = int(rng.integers(2, 5))
        self.gap = int(rng.integers(3, 7))
        self.lead = rng.uniform(0.6, 1.0)
        self.react = int(rng.integers(3, 10))
        self.draw_speed = rng.uniform(200, 550) / FPS
        self.tol = rng.uniform(0.25, 0.45)

    def _move(self, w, aim, cap=None):
        d = aim - w.p
        dist = float(np.linalg.norm(d))
        if dist < 0.3:
            return np.zeros(2)
        want = d / dist * min(cap or self.peak, self.gain * dist + 0.5)
        v = self.smooth * (w.p - w.p_prev) + (1 - self.smooth) * want
        n = np.linalg.norm(v)
        return v if n <= dist else v / n * dist

    def _slow(self, w):
        return np.linalg.norm(w.p - w.p_prev) < 4.0

    def act(self, w: SimWorld) -> np.ndarray:
        if w.done or w.t < self.react:
            return np.zeros(4, np.float32)
        k, c = w.kind, w.center()
        if k in ("click", "double_click", "right_click", "moving"):
            b = 1 if k == "right_click" else 0
            nxt = c + w.vel                      # where the target will be after this tick
            dist = float(np.linalg.norm(nxt - w.p))
            if k == "moving" and dist < 80:      # close: follow the target's motion, close the gap
                d = nxt - w.p
                mv = d / max(dist, 1e-6) * min(self.peak, self.gain * dist + 0.5) + w.vel * self.lead
                n = np.linalg.norm(mv)
                mv = mv if n <= self.peak else mv / n * self.peak
            elif k == "moving":
                mv = self._move(w, c + w.vel * self.lead * min(dist / max(self.peak, 1), 15))
            else:
                mv = self._move(w, c)
            if w.btn[b]:
                press = w.held < self.hold
            elif k == "double_click" and w.clicks == 1 and w.since_release < self.gap:
                press, mv = False, mv * 0
            else:
                close = np.all(np.abs(w.p + mv - nxt) <= np.maximum(self.size_tol(w), 1.5))
                press = bool(close and (self._slow(w) or k == "moving"))
            out = np.zeros(4, np.float32)
            out[:2], out[2 + b] = mv, float(press)
            return out
        if k == "drag":
            if not w.carry:
                mv = self._move(w, c)
                press = bool(np.all(np.abs(w.p + mv - c) <= np.maximum(self.size_tol(w), 1.5)) and self._slow(w))
                return np.array([*mv, float(press), 0], np.float32)
            x, y, dw, dh = w.drop
            aim = np.array([x + dw / 2, y + dh / 2]) + w.grab - w.size / 2
            mv = self._move(w, aim)
            cn = w.p + mv - w.grab + w.size / 2
            inside = (x + 0.25 * dw <= cn[0] <= x + 0.75 * dw) and (y + 0.25 * dh <= cn[1] <= y + 0.75 * dh)
            return np.array([*mv, float(not (inside and self._slow(w))), 0], np.float32)
        # draw
        if not w.btn[0]:
            if w.progress >= 0:
                return np.zeros(4, np.float32)
            mv = self._move(w, w.path[0])
            press = bool(np.linalg.norm(w.p + mv - w.path[0]) < 3 and self._slow(w))
            return np.array([*mv, float(press), 0], np.float32)
        nxt = min(w.progress + 1, 15)
        mv = self._move(w, w.path[nxt], self.draw_speed)
        end = w.progress >= 15 or (w.progress >= 14 and np.linalg.norm(w.p - w.path[-1]) < 4)
        return np.array([*mv, float(not end), 0], np.float32)

    def size_tol(self, w):
        return w.size / 2 * self.tol


# ---------------------------------------------------------------- observations
def event_features(events, t_now, n=16):
    """Last n pointer events within 0.5 s of t_now: [age s, move, down, up, scroll, u, v, extra0, extra1] + mask.
    Same layout as ControlWindows._events."""
    x = np.zeros((n, 9), np.float32)
    m = np.zeros(n, bool)
    j = len(events)
    while j > 0 and events[j - 1][0] > t_now + 1e-9:
        j -= 1
    for r, e in enumerate(events[max(j - n, 0):j]):
        age = t_now - e[0]
        if age > 0.5:
            continue
        x[r, 0] = age
        x[r, 1 + e[1]] = 1
        x[r, 5:7] = e[2] / W, e[3] / H
        x[r, 7:9] = e[4], e[5]
        m[r] = True
    return x, m


def frame_maps_of(ov):
    """Change and age maps for consecutive overview frames (n, 3, 272, 480) uint8; the first is only a reference.
    Luma is taken from the overview (area averaging and the BT.601 weights are both linear, so this equals the
    full-size luma averaged down, as for PSAI, to within rounding). Returns (n-1, 17, 30) each."""
    small = luma601(ov)
    age = np.full((17, 30), AGE_CAP, np.float32)
    chs, ages = [], []
    for a, b in zip(small, small[1:]):
        c = change_map(a, b).numpy()
        age = np.where(c > CHANGE_T, 0.0, np.minimum(age + 1, AGE_CAP)).astype(np.float32)
        chs.append(c.astype(np.float32) / 255)
        ages.append(age / AGE_CAP)
    return np.stack(chs), np.stack(ages)


def run_episode(seed, kind=None, noise=True, rng=None, extra=12):
    """Expert episode with DART noise. Returns the world (with history) and per-tick clean labels (L, 4)."""
    w = SimWorld(seed, kind)
    rng = rng or np.random.default_rng(seed + 1)
    ex = Expert(rng)
    labels, acts = [], []
    while w.t < MAX_TICKS and (w.done_at is None or w.t < w.done_at + extra):
        a = ex.act(w)
        e = a.copy()
        if noise:
            sp = float(np.linalg.norm(a[:2]))
            e[:2] += rng.normal(0, 0.12 * sp + 0.3, 2)
            if rng.random() < 0.03:
                e[:2] += rng.normal(0, 15, 2)
        labels.append(a)
        acts.append(e)
        w.step(*e)
    return w, np.array(labels, np.float32), np.array(acts, np.float32)


def replay(seed, kind, actions):
    """Rebuild a world's history from its executed actions (no rendering)."""
    w = SimWorld(seed, kind)
    for a in actions:
        w.step(*a)
    return w


def window(w: SimWorld, labels, s, T):
    """Cut a ControlWindows-shaped sample from ticks s..s+T-1 of a world's history."""
    ticks = list(range(s, s + T))
    # LEAD frames lead in (before tick 0 the first frame repeats, as when the live stream is primed), plus one extra
    # in front for the first change map
    idx = [max(g, 0) for g in range(s - LEAD - 1, s + T)]
    frames = torch.from_numpy(np.stack([w.render(g) for g in idx]))
    ov = overview(frames)
    ch, age = frame_maps_of(ov)
    fr = frames[1:]
    ptr = np.array([w.hist[max(g, 0)]["p"] / [W, H] for g in idx[1:]], np.float32)
    ev = [event_features(w.events, g / FPS) for g in ticks]
    gt, gvec, path, pmask = w.goal()
    gf = torch.from_numpy(np.repeat(w.goal_frame()[None], HIST, 0))
    gp = torch.from_numpy(np.repeat((w.goal_point() / [W, H]).astype(np.float32)[None], HIST, 0))
    btn = np.array([w.hist[g]["btn"] for g in ticks], np.float32)
    lab = labels[ticks]
    rel = w.done_at if w.done_at is not None else 10 ** 9
    return {"frames": ov[1:], "crop": crop(fr, torch.from_numpy(ptr)),
            "change": torch.from_numpy(ch).half(), "age": torch.from_numpy(age).half(), "goal_crop": crop(gf, gp),
            "ptr": torch.from_numpy(ptr[LEAD:]), "btn": torch.from_numpy(btn),
            "events": torch.from_numpy(np.stack([e[0] for e in ev])),
            "events_mask": torch.from_numpy(np.stack([e[1] for e in ev])),
            "goal_type": torch.tensor(gt), "goal": torch.from_numpy(gvec),
            "path": torch.from_numpy(path), "path_mask": torch.from_numpy(pmask),
            "next_delta": torch.from_numpy(lab[:, :2] / np.array([W, H], np.float32)),
            "next_btn": torch.from_numpy(lab[:, 2:]),
            "after_release": torch.tensor([g >= rel for g in ticks]),
            "task": f"sim:{w.kind}:{w.seed}", "action": -1}


class SimWindows(torch.utils.data.Dataset):
    """Windows of T ticks from expert episodes (with DART noise), or replayed from stored DAgger episodes."""

    def __init__(self, length=20000, ticks=24, seed=0, episodes=None, noise=True):
        self.length, self.T, self.seed, self.episodes, self.noise = length, ticks, seed, episodes, noise

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        rng = np.random.default_rng((self.seed, i, 7))
        if self.episodes:
            ep = self.episodes[int(rng.integers(len(self.episodes)))]
            w = replay(ep["seed"], ep["kind"], ep["actions"])
            labels = ep["labels"]
        else:
            w, labels, _ = run_episode(int(rng.integers(2 ** 31)), noise=self.noise, rng=rng)
        L = len(labels)
        s = int(rng.integers(0, max(1, min(L - self.T, 30)) + 1))
        s = max(min(s, L - self.T), 0)
        if L < self.T:   # pad a short episode by letting the world idle
            pad = np.zeros((self.T - L, 4), np.float32)
            for a in pad:
                w.step(*a)
            labels = np.concatenate([labels, pad])
        return window(w, labels, s, self.T)


class LiveView:
    """Per-world rolling inputs for closed-loop runs: the last 4 frames, their change and age maps."""

    def __init__(self):
        self.frames = deque(maxlen=HIST)
        self.ovs = deque(maxlen=HIST)
        self.ch = deque(maxlen=HIST)
        self.age_m = deque(maxlen=HIST)
        self.prev = None
        self.age = np.full((17, 30), AGE_CAP, np.float32)

    def push(self, frame):
        ov = overview(torch.from_numpy(frame[None]))
        s = luma601(ov)[0]
        c = change_map(self.prev if self.prev is not None else s, s).numpy()
        self.prev = s
        self.age = np.where(c > CHANGE_T, 0.0, np.minimum(self.age + 1, AGE_CAP)).astype(np.float32)
        self.frames.append(frame)
        self.ovs.append(ov[0])
        self.ch.append(c.astype(np.float32) / 255)
        self.age_m.append(self.age / AGE_CAP)
        while len(self.frames) < HIST:
            self.frames.appendleft(frame)
            self.ovs.appendleft(ov[0])
            self.ch.appendleft(self.ch[0])
            self.age_m.appendleft(self.age_m[0])

    def inputs(self, ptr_hist):
        """ptr_hist: (4, 2) pointer fractions for the 4 frames. Returns overview, crop, change, age tensors."""
        fr = torch.from_numpy(np.stack(self.frames))
        return (torch.stack(list(self.ovs)), crop(fr, torch.from_numpy(np.asarray(ptr_hist, np.float32))),
                torch.from_numpy(np.stack(self.ch)).half(), torch.from_numpy(np.stack(self.age_m)).half())


__all__ = ["SimWorld", "Expert", "SimWindows", "LiveView", "run_episode", "replay", "window", "event_features",
           "TYPES", "KINDS", "W", "H", "FPS", "CROP"]
