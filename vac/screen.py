"""A small synthetic desktop: widgets, a cursor, and four kinds of mouse task.

Everything here is numpy + Pillow only, so data workers never import torch.

Time runs in ticks of 1/30 s. A controller looks at the screen once per block
(3 ticks = 100 ms) and returns the mouse movement and button state for the next
block. Actions take effect LATENCY ticks after the screen was seen, for every
controller, scripted or learned.

Tasks
    click   press and release on a target that stays put
    drag    pick an item up and drop it on a destination
    moving  click a target that drifts, or jumps once while you are on the way
    stop    a click whose target gets covered or disabled on the way: do not press
"""

from __future__ import annotations

import colorsys
import functools

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 640, 360            # screen size in pixels
TICK = 1 / 30              # seconds
BLOCK = 3                  # ticks per decision
LATENCY = 1                # ticks between seeing the screen and the mouse moving (33 ms)
CROP = 128                 # side of the sharp view centred on the cursor
PAD = CROP // 2            # border so a crop near an edge is still a plain slice
WIDE_SCALE = 4             # the whole-screen view is this many times smaller
MAX_BLOCKS = 60            # 6 seconds per attempt

TASKS = ("click", "drag", "moving", "stop")
WORKING, DONE, BLOCKED = 0, 1, 2

# Target looks that training never sees. "unseen" worlds draw the target only from these.
SEEN_WORDS = (
    "Apply Save Open Close Cancel Submit Next Back Edit Copy Paste Print Search Login Help "
    "Share Reply Send Start Stop Retry Reset Export Import Upload Filter Sort View Tools "
    "Format Insert Home Inbox Draft Archive Accept Decline Confirm Update Install Remove "
    "Add New Undo Redo Zoom Play Pause Record Mute Settings Profile Account Logout"
).split()
UNSEEN_WORDS = "Continue Delete Finish Browse Connect Publish Restore Verify Checkout Refresh Join Enable".split()
SEEN_SHAPES = ("circle", "square", "triangle", "plus", "ring", "bars", "diamond", "arrow")
UNSEEN_SHAPES = ("star", "cross", "moon")
UNSEEN_HUES = (0.72, 0.92)  # purple to pink


# ---------------------------------------------------------------- drawing

@functools.lru_cache(maxsize=None)
def _font(name: str, size: int):
    try:
        return ImageFont.truetype(name, size)
    except OSError:
        return ImageFont.load_default()


@functools.lru_cache(maxsize=4096)
def _text_mask(text: str, font: str, size: int) -> np.ndarray:
    f = _font(font, size)
    x0, y0, x1, y1 = f.getbbox(text)
    im = Image.new("L", (max(1, x1 - x0), max(1, y1 - y0)))
    ImageDraw.Draw(im).text((-x0, -y0), text, fill=255, font=f)
    return np.asarray(im, np.float32) / 255


def _line_mask(words, font: str, size: int) -> np.ndarray:
    """A line of text assembled from cached words, which is far faster than drawing it."""
    masks = [_text_mask(w, font, size) for w in words]
    h, gap = max(m.shape[0] for m in masks), size // 3
    out = np.zeros((h, sum(m.shape[1] + gap for m in masks)), np.float32)
    x = 0
    for m in masks:
        out[h - m.shape[0]:, x:x + m.shape[1]] = m
        x += m.shape[1] + gap
    return out


@functools.lru_cache(maxsize=512)
def _shape_mask(shape: str, size: int) -> np.ndarray:
    s = size * 4
    im = Image.new("L", (s, s))
    d = ImageDraw.Draw(im)
    a, b, m = s * 0.12, s * 0.88, s / 2
    if shape == "circle":
        d.ellipse((a, a, b, b), fill=255)
    elif shape == "square":
        d.rectangle((a, a, b, b), fill=255)
    elif shape == "triangle":
        d.polygon([(m, a), (b, b), (a, b)], fill=255)
    elif shape == "plus":
        d.rectangle((m - s * 0.11, a, m + s * 0.11, b), fill=255)
        d.rectangle((a, m - s * 0.11, b, m + s * 0.11), fill=255)
    elif shape == "ring":
        d.ellipse((a, a, b, b), fill=255)
        d.ellipse((s * 0.32, s * 0.32, s * 0.68, s * 0.68), fill=0)
    elif shape == "bars":
        for y in (0.2, 0.44, 0.68):
            d.rectangle((a, s * y, b, s * (y + 0.13)), fill=255)
    elif shape == "diamond":
        d.polygon([(m, a), (b, m), (m, b), (a, m)], fill=255)
    elif shape == "arrow":
        d.polygon([(m, a), (b, m), (m, b)], fill=255)
        d.rectangle((a, m - s * 0.12, m, m + s * 0.12), fill=255)
    elif shape == "star":
        pts = []
        for i in range(10):
            r = s * (0.42 if i % 2 == 0 else 0.18)
            t = np.pi * i / 5 - np.pi / 2
            pts.append((m + r * np.cos(t), m + r * np.sin(t)))
        d.polygon(pts, fill=255)
    elif shape == "cross":
        w = int(s * 0.2)
        d.line((a, a, b, b), fill=255, width=w)
        d.line((a, b, b, a), fill=255, width=w)
    elif shape == "moon":
        d.ellipse((a, a, b, b), fill=255)
        d.ellipse((s * 0.36, a * 0.4, s * 1.02, s * 0.72), fill=0)
    return np.asarray(im.resize((size, size), Image.BOX), np.float32) / 255


def _cursor_sprite():
    """Standard arrow, 12x19, hot spot at the top-left tip."""
    s = 6
    pts = [(0, 0), (0, 16), (4, 12.5), (6.5, 18.5), (9, 17.5), (6.5, 11.5), (11.5, 11.5)]
    body, edge = Image.new("L", (12 * s, 19 * s)), Image.new("L", (12 * s, 19 * s))
    poly = [(x * s, y * s) for x, y in pts]
    ImageDraw.Draw(edge).polygon(poly, fill=255)
    ImageDraw.Draw(body).polygon(poly, fill=255)
    ImageDraw.Draw(body).line(poly + poly[:1], fill=0, width=int(1.6 * s))
    to = lambda im: np.asarray(im.resize((12, 19), Image.BOX), np.float32)[..., None] / 255
    return to(edge), to(body)


CURSOR_ALPHA, CURSOR_WHITE = _cursor_sprite()


def _rgb(h, s, v):
    return np.array(colorsys.hsv_to_rgb(h % 1.0, s, v), np.float32) * 255


def _tint(canvas, mask, colour, x, y):
    """Blend a flat colour through a mask at integer (x, y), clipped to the canvas."""
    h, w = mask.shape[:2]
    x0, y0 = max(0, -x), max(0, -y)
    x1, y1 = min(w, canvas.shape[1] - x), min(h, canvas.shape[0] - y)
    if x1 <= x0 or y1 <= y0:
        return
    m = mask[y0:y1, x0:x1, None]
    region = canvas[y + y0:y + y1, x + x0:x + x1]
    region[:] = (region * (1 - m) + colour * m).astype(np.uint8)


def _blit(canvas, sprite, x, y):
    h, w = sprite.shape[:2]
    x0, y0 = max(0, -x), max(0, -y)
    x1, y1 = min(w, canvas.shape[1] - x), min(h, canvas.shape[0] - y)
    if x1 > x0 and y1 > y0:
        canvas[y + y0:y + y1, x + x0:x + x1] = sprite[y0:y1, x0:x1]


def _widget_hue(rng, unseen: bool) -> float:
    lo, hi = UNSEEN_HUES
    return rng.uniform(lo, hi) if unseen else (hi + rng.uniform(0, 1 - (hi - lo))) % 1.0


def make_widget(rng, unseen: bool, kind: str | None = None) -> np.ndarray:
    """Draw one button or icon and return it as an image."""
    kind = kind or ("button" if rng.random() < 0.65 else "icon")
    hue, dark = _widget_hue(rng, unseen), rng.random() < 0.5
    fill = _rgb(hue, rng.uniform(0.45, 0.95), rng.uniform(0.35, 0.65) if dark else rng.uniform(0.8, 1.0))
    ink = np.full(3, 250 if dark else 20, np.float32)
    if kind == "button":
        words = UNSEEN_WORDS if unseen else SEEN_WORDS
        mask = _text_mask(words[rng.integers(len(words))], ("segoeui.ttf", "arial.ttf")[rng.integers(2)],
                          int(rng.integers(10, 14)))
        h = mask.shape[0] + int(rng.integers(8, 14))
        w = max(mask.shape[1] + int(rng.integers(12, 36)), 30)
        mark, mx, my = mask, (w - mask.shape[1]) // 2, (h - mask.shape[0]) // 2
    else:
        h = w = int(rng.integers(22, 38))
        shapes = UNSEEN_SHAPES if unseen else SEEN_SHAPES
        mark, mx, my = _shape_mask(shapes[rng.integers(len(shapes))], w - 8), 4, 4
    img = np.empty((h, w, 3), np.uint8)
    img[:] = fill
    border = (fill * 0.6).astype(np.uint8)
    img[0], img[-1], img[:, 0], img[:, -1] = border, border, border, border
    _tint(img, mark, ink, mx, my)
    return img


def _make_dialog(rng, w, h):
    light = rng.random() < 0.6
    img = np.empty((h, w, 3), np.uint8)
    img[:] = 244 if light else 48
    img[:16] = _rgb(_widget_hue(rng, False), 0.5, 0.55)
    ink = np.full(3, 60 if light else 210, np.float32)
    for i in range(int(rng.integers(1, 4))):
        words = [SEEN_WORDS[k] for k in rng.integers(len(SEEN_WORDS), size=3)]
        _tint(img, _line_mask(words, "segoeui.ttf", 10), ink, 10, 24 + i * 14)
    for i in range(2):
        b = make_widget(rng, False, "button")
        _blit(img, b, w - (i + 1) * (b.shape[1] + 8), h - b.shape[0] - 8)
    img[0], img[-1], img[:, 0], img[:, -1] = 30, 30, 30, 30
    return img


# ---------------------------------------------------------------- the world

class Box:
    """A drawn thing on the screen. (x, y) is its centre, in float pixels."""

    __slots__ = ("img", "x", "y", "vx", "vy")

    def __init__(self, img, x, y):
        self.img, self.x, self.y, self.vx, self.vy = img, float(x), float(y), 0.0, 0.0

    @property
    def size(self):
        return self.img.shape[1], self.img.shape[0]

    def contains(self, px, py, margin=0.0):
        w, h = self.size
        return abs(px - self.x) <= w / 2 - margin and abs(py - self.y) <= h / 2 - margin

    def overlaps(self, x, y, w, h, gap=6):
        bw, bh = self.size
        return abs(x - self.x) < (w + bw) / 2 + gap and abs(y - self.y) < (h + bh) / 2 + gap

    def draw(self, canvas):
        w, h = self.size
        _blit(canvas, self.img, PAD + int(round(self.x - w / 2)), PAD + int(round(self.y - h / 2)))


class World:
    """One attempt at one task. Step it with blocks of (dx, dy) and button states."""

    def __init__(self, seed: int, task: str, unseen: bool = False):
        assert task in TASKS
        rng = self.rng = np.random.default_rng(seed)
        self.task, self.unseen, self.tick = task, unseen, 0
        self.verb = "drag" if task == "drag" else "click"

        self._paint_background(rng)
        placed: list[Box] = []
        self.item = self.dest = None
        if task == "drag":
            self.item = self._place(rng, placed, make_widget(rng, unseen, "icon"))
            img = np.empty((int(rng.integers(40, 66)), int(rng.integers(44, 90)), 3), np.uint8)
            img[:] = _rgb(_widget_hue(rng, unseen), 0.25, 0.8)
            for s in (slice(0, 2), slice(-2, None)):
                img[s], img[:, s] = 40, 40
            self.dest = self._place(rng, placed, img, away_from=(self.item.x, self.item.y, 90))
            self.target = self.item
        else:
            self.target = self._place(rng, placed, make_widget(rng, unseen))
        for _ in range(int(rng.integers(5, 13))):  # distractors are always ordinary-looking
            box = self._place(rng, placed, make_widget(rng, False), tries=12)
            if box is not None:
                box.draw(self.bg)
        if self.dest is not None:
            self.dest.draw(self.bg)

        while True:  # start the cursor somewhere that leaves some distance to cover
            self.cx, self.cy = rng.uniform(8, W - 8), rng.uniform(8, H - 8)
            if np.hypot(self.cx - self.target.x, self.cy - self.target.y) > 60:
                break
        self.btn, self.held_ticks, self.grabbed = 0, 0, False
        self.popup: Box | None = None
        self.disabled = False
        self.completed_at = self.event_at = None
        self.wrong_presses = self.press_after_event = 0
        self._pressed_on_target = False
        self._schedule_events(rng)

        self.hint = np.array([self.target.x, self.target.y]) + rng.normal(0, 2.0, 2)
        self.dest_hint = (np.array([self.dest.x, self.dest.y]) + rng.normal(0, 2.0, 2)) if self.dest else None
        # Pending actions: what the mouse will still do before a decision made now takes effect.
        self.pending = [(0.0, 0.0, 0)] * LATENCY
        self.prev_block = np.zeros((BLOCK, 3), np.float32)

    # ---- setup
    def _paint_background(self, rng):
        dark = rng.random() < 0.35
        base = rng.uniform(22, 60) if dark else rng.uniform(205, 252)
        self.bg = np.empty((H + 2 * PAD, W + 2 * PAD, 3), np.uint8)
        self.bg[:] = 128
        inner = self.bg[PAD:PAD + H, PAD:PAD + W]
        inner[:] = np.clip(base + rng.normal(0, 5, 3), 0, 255)
        ink = np.full(3, base + 95 if dark else base - 110, np.float32)
        for _ in range(int(rng.integers(0, 4))):  # panels
            w, h = int(rng.integers(120, 360)), int(rng.integers(70, 220))
            x, y = int(rng.integers(0, W - w)), int(rng.integers(0, H - h))
            inner[y:y + h, x:x + w] = np.clip(base + rng.uniform(-16, 16), 0, 255)
            inner[y:y + 12, x:x + w] = _rgb(_widget_hue(rng, False), rng.uniform(0, 0.5), rng.uniform(0.35, 0.75))
        for _ in range(int(rng.integers(4, 16))):  # lines of text
            words = [SEEN_WORDS[k].lower() for k in rng.integers(len(SEEN_WORDS), size=rng.integers(2, 8))]
            mask = _line_mask(words, "arial.ttf", int(rng.integers(9, 12)))
            _tint(inner, mask, ink, int(rng.integers(0, W - 60)), int(rng.integers(0, H - 14)))

    def _place(self, rng, placed, img, away_from=None, tries=400):
        h, w = img.shape[:2]
        for _ in range(tries):
            x, y = rng.uniform(w / 2 + 4, W - w / 2 - 4), rng.uniform(h / 2 + 4, H - h / 2 - 4)
            if any(p.overlaps(x, y, w, h) for p in placed):
                continue
            if away_from and np.hypot(x - away_from[0], y - away_from[1]) < away_from[2]:
                continue
            box = Box(img, x, y)
            placed.append(box)
            return box
        if tries >= 400:
            raise RuntimeError("could not place a required widget")
        return None

    def _schedule_events(self, rng):
        self.jump_tick = self.block_tick = self.popup_tick = None
        if self.task == "moving":
            if rng.random() < 0.6:
                angle, speed = rng.uniform(0, 2 * np.pi), rng.uniform(40, 150) * TICK
                self.target.vx, self.target.vy = speed * np.cos(angle), speed * np.sin(angle)
            else:
                self.jump_tick = int(rng.integers(4, 18))
        elif self.task == "stop":
            # Early enough that nobody has pressed yet: the fastest approach still needs longer.
            dist = np.hypot(self.cx - self.target.x, self.cy - self.target.y)
            self.block_tick = int(rng.integers(2, max(3, int(4 + dist / 45))))
            self.block_kind = "cover" if rng.random() < 0.5 else "disable"
        if self.task != "stop" and rng.random() < 0.25:
            self.popup_tick = int(rng.integers(2, 25))  # harmless popup: carry on

    # ---- dynamics
    @property
    def blocked(self):
        return self.event_at is not None

    @property
    def completed(self):
        return self.completed_at is not None

    def _world_events(self):
        t = self.target
        if self.tick == self.jump_tick and not self.completed:
            w, h = t.size
            for _ in range(200):
                a, r = self.rng.uniform(0, 2 * np.pi), self.rng.uniform(50, 180)
                x, y = t.x + r * np.cos(a), t.y + r * np.sin(a)
                if w / 2 + 4 < x < W - w / 2 - 4 and h / 2 + 4 < y < H - h / 2 - 4:
                    t.x, t.y = x, y
                    break
        if self.tick == self.block_tick:
            self.event_at = self.tick
            if self.block_kind == "cover":
                w, h = int(self.rng.integers(170, 250)), int(self.rng.integers(90, 140))
                x = np.clip(t.x + self.rng.uniform(-30, 30), w / 2 + 2, W - w / 2 - 2)
                y = np.clip(t.y + self.rng.uniform(-15, 15), h / 2 + 2, H - h / 2 - 2)
                self.popup = Box(_make_dialog(self.rng, w, h), x, y)
            else:
                self.disabled = True
                grey = t.img.mean(axis=2, keepdims=True)
                t.img = (0.25 * grey + 0.75 * 165).astype(np.uint8).repeat(3, axis=2)
        if self.tick == self.popup_tick and not self.completed:
            w, h = int(self.rng.integers(120, 200)), int(self.rng.integers(70, 110))
            things = [b for b in (self.target, self.dest) if b is not None]
            for _ in range(60):
                x, y = self.rng.uniform(w / 2, W - w / 2), self.rng.uniform(h / 2, H - h / 2)
                # Keep clear of the target, where it is heading, and the cursor.
                if not any(b.overlaps(x, y, w, h, gap=70 if self.task == "moving" else 14) for b in things):
                    self.popup = Box(_make_dialog(self.rng, w, h), x, y)
                    break

    def _move_target(self):
        t = self.target
        if t.vx or t.vy:
            w, h = t.size
            t.x, t.y = t.x + t.vx, t.y + t.vy
            if not w / 2 + 2 < t.x < W - w / 2 - 2:
                t.vx = -t.vx
                t.x = float(np.clip(t.x, w / 2 + 2, W - w / 2 - 2))
            if not h / 2 + 2 < t.y < H - h / 2 - 2:
                t.vy = -t.vy
                t.y = float(np.clip(t.y, h / 2 + 2, H - h / 2 - 2))

    def _one_tick(self, dx, dy, btn):
        self._world_events()
        self._move_target()
        nx, ny = np.clip(self.cx + dx, 0, W - 1), np.clip(self.cy + dy, 0, H - 1)
        if self.grabbed:
            self.item.x += nx - self.cx
            self.item.y += ny - self.cy
        self.cx, self.cy = float(nx), float(ny)
        if btn and not self.btn:
            if self.completed or self.blocked or not self.target.contains(self.cx, self.cy):
                self.wrong_presses += 1
                self.press_after_event += self.blocked
            else:
                self._pressed_on_target = True
                self.grabbed = self.task == "drag"
        elif self.btn and not btn and self._pressed_on_target:
            if self.task == "drag":
                if self.dest.contains(self.cx, self.cy):
                    self.completed_at = self.tick
            elif self.target.contains(self.cx, self.cy, margin=-3):
                self.completed_at = self.tick
            self._pressed_on_target = self.grabbed = False
        self.held_ticks = self.held_ticks + 1 if btn else 0
        self.btn = int(btn)
        self.tick += 1

    def step(self, block: np.ndarray):
        """block: (BLOCK, 3) array of dx, dy in pixels and button 0/1 for each tick."""
        queue = self.pending + [(float(a), float(b), int(c > 0.5)) for a, b, c in block]
        for dx, dy, btn in queue[:BLOCK]:
            self._one_tick(dx, dy, btn)
        self.pending = queue[BLOCK:]
        self.prev_block = np.asarray(block, np.float32).copy()

    # ---- what a controller sees
    def _compose(self):
        f = self.bg.copy()
        self.target.draw(f)
        if self.popup is not None:
            self.popup.draw(f)
        return f

    def _views(self, f, x, y):
        ix, iy = int(round(x)), int(round(y))
        _draw = f[PAD + iy:PAD + iy + 19, PAD + ix:PAD + ix + 12]
        a = CURSOR_ALPHA[:_draw.shape[0], :_draw.shape[1]]
        _draw[:] = (_draw * (1 - a) + 255 * CURSOR_WHITE[:_draw.shape[0], :_draw.shape[1]] * a).astype(np.uint8)
        crop = f[iy:iy + CROP, ix:ix + CROP].copy()  # the PAD border cancels the half-crop offset
        inner = np.ascontiguousarray(f[PAD:PAD + H, PAD:PAD + W])  # Pillow is slow on strided input
        wide = np.asarray(Image.fromarray(inner).reduce(WIDE_SCALE))
        return crop, wide

    def observe(self):
        """(sharp crop around the cursor, small view of the whole screen)"""
        return self._views(self._compose(), self.cx, self.cy)

    def goal_views(self, which: str = "target"):
        """An imagined screen with the cursor already on the goal.

        "target"  cursor on the thing to click or pick up
        "held"    the picked-up thing held over the drop spot: what a finished carry looks like
        "dest"    cursor on the drop spot with nothing in the way: what the drop spot itself looks like
        """
        x, y = self.hint if which == "target" else self.dest_hint
        home = self.target.x, self.target.y
        if which == "held":
            self.target.x, self.target.y = x, y
        f = self._compose()
        self.target.x, self.target.y = home
        return self._views(f, np.clip(x, 0, W - 1), np.clip(y, 0, H - 1))

    def render(self):
        f = self._compose()
        self._views(f, self.cx, self.cy)
        return f[PAD:PAD + H, PAD:PAD + W].copy()

    # ---- scoring
    def result(self, status: int) -> dict:
        """Judge the attempt given the controller's final status."""
        if self.task == "stop":
            ok = self.wrong_presses == 0 and status == BLOCKED
        else:
            ok = self.completed and self.wrong_presses == 0
        return dict(success=bool(ok), completed=self.completed, wrong_presses=self.wrong_presses,
                    press_after_event=self.press_after_event, status=int(status),
                    seconds=(self.completed_at or self.tick) * TICK)
