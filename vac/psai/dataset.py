"""Training samples cut from the built PSAI data (docs/data_pipeline.md, section 3).

EyeClips        4 consecutive frames (+ crop, change and age maps, pointer targets), optionally with the same clip
                played backwards as a counterfactual pair.
ControlWindows  T ticks (24 in training, 0.8 s) around a pointer action, after LEAD frames of lead-in: frames,
                timestamped pointer events, goal, next step.
CommandSamples  one action: command text, the frame shown when it would be given (after LEAD frames of lead-in),
                and the goal to predict.

Each dataset draws random samples (it is an IterableDataset-style sampler behind a map-style interface):
`ds[i]` returns a fresh random sample seeded by (seed, i), so the same index gives the same sample.
"""
import json
import re
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

from vac.psai.video import CROP, FrameReader, crop, overview

FPS = 30
CHANGE_T = 8          # brightness change (0-255) that counts as "changed"
AGE_CAP = 30          # age map saturates at 1 s
HIST = 4              # frames per clip
# Frames in front of a ControlWindows window's first tick, and of a CommandSamples frame. Stages B and C run the
# frozen eye as the live loop does, one frame at a time against cached keys of the 3 before it (vac.eye.EyeStream),
# and that stream needs history to settle: on real PSAI windows, 16 frames of stream (15 lead + the frame read)
# gave a mean token cosine of 0.998 to a 27-frame stream, 12 gave 0.976, 4 gave 0.80 (2026-12-23).
LEAD = 15
POINTER = ("click", "double_click", "right_click", "drag")
ALL_TYPES = ("click", "double_click", "right_click", "drag", "scroll", "type", "hotkey", "key")


def load_tasks(root, splits=("train",), need_video=True, skip_dups=True):
    """skip_dups: leave out second copies of a recording filed under another task id (see psai_build.py dups)."""
    root = Path(root)
    out = []
    with open(root / "manifest.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["split"] not in splits:
                continue
            if skip_dups and r.get("dup_of"):
                continue
            if need_video and (r.get("excluded") or not (r["aligned"] and r["encoded"])):
                continue
            out.append(json.loads((root / "tasks" / r["id"] / "task.json").read_text(encoding="utf-8")))
    return out


class _Cache:
    """Per-process cache of opened files, oldest dropped first. With 3,000 tasks a loader worker must not keep a
    video handle (with its decoder threads) or a pointer track open for every task it has ever touched."""

    def __init__(self, size, close=None):
        self.size, self.close, self.d = size, close, OrderedDict()

    def get(self, key, make):
        if key in self.d:
            self.d.move_to_end(key)
            return self.d[key]
        v = self.d[key] = make()
        while len(self.d) > self.size:
            _, old = self.d.popitem(last=False)
            if self.close:
                self.close(old)
        return v


READERS = _Cache(24, close=lambda r: r.close())
TRACKS = _Cache(256)
DECODE_THREADS = 2    # per open video; loader workers already run in parallel


class _Task:
    """One built task, opened lazily (so each loader worker opens its own video handle)."""

    def __init__(self, root, t):
        self.t = t
        self.dir = Path(root) / "tasks" / t["id"]
        self._n = None

    @property
    def tr(self):
        return TRACKS.get(self.t["id"], lambda: dict(np.load(self.dir / "track.npz")))

    @property
    def change(self):
        return np.load(self.dir / "change.npy", mmap_mode="r")   # frames x 17 x 30 bytes, read on demand

    @property
    def n(self):
        if self._n is None:
            self._n = min(self.t["video"]["encoded_frames"], len(self.tr["ptr"]))
        return self._n

    @property
    def reader(self):
        return READERS.get(self.t["id"], lambda: FrameReader(self.dir / "video.mp4", threads=DECODE_THREADS))

    def actions(self, types):
        return [a for a in self.t["actions"] if a["type"] in types and not a.get("recorder") and a.get("in_video")
                and HIST <= a["f_down"] < self.n - 1]


def change_and_age(change, order):
    """Change and age maps along a playback order of frame indices.

    The change for a step between adjacent frames a and b is change[max(a, b)] (|b - a| = 1, and the absolute
    difference is the same played forwards or backwards). Returns (change, age) for each position after the
    first, as float32 arrays in [0, 1].
    """
    age = np.full(change.shape[1:], AGE_CAP, np.float32)
    chs, ages = [], []
    for a, b in zip(order, order[1:]):
        c = change[max(a, b)]
        age = np.where(c > CHANGE_T, 0.0, np.minimum(age + 1, AGE_CAP)).astype(np.float32)
        chs.append(c.astype(np.float32) / 255.0)
        ages.append(age / AGE_CAP)
    return np.stack(chs), np.stack(ages)


def frame_maps(task, first, last):
    """Change and age maps (forward playback) for frames first..last, with up to 1 s of history for the age.
    Returns two float16 tensors (last - first + 1, 17, 30) in [0, 1]. Needs first >= 1."""
    order = list(range(max(first - AGE_CAP - 1, 0), last + 1))
    ch, age = change_and_age(task.change, order)
    k = last - first + 1
    return torch.from_numpy(ch[-k:]).half(), torch.from_numpy(age[-k:]).half()


def lead_frames(task, first, last):
    """Raw frames, pointer positions, change and age maps for frames first..last. Frames before frame 1 are
    copies of frame 1 with no change and full age, as if the screen had been still (the live stream is primed
    the same way). Returns raw (k, H, W, 3) uint8 tensor, ptr (k, 2) array, change and age (k, 17, 30) float16."""
    g0 = max(first, 1)
    raw = torch.from_numpy(task.reader.read(g0, last))
    ptr = task.tr["ptr"][g0:last + 1]
    ch, age = frame_maps(task, g0, last)
    pad = g0 - first
    if pad:
        raw = torch.cat([raw[:1].expand(pad, *raw.shape[1:]), raw])
        ptr = np.concatenate([np.repeat(ptr[:1], pad, 0), ptr])
        ch = torch.cat([torch.zeros(pad, *ch.shape[1:], dtype=ch.dtype), ch])
        age = torch.cat([torch.ones(pad, *age.shape[1:], dtype=age.dtype), age])
    return raw, ptr, ch, age


def goal_crop(task, f):
    """Crop clip (HIST frames ending at frame f) around the pointer: what the target looked like at the press."""
    f = int(min(max(f, HIST - 1), task.n - 1))
    raw = torch.from_numpy(task.reader.read(f - HIST + 1, f))
    return crop(raw, torch.from_numpy(task.tr["ptr"][f - HIST + 1:f + 1]))


def _fresh(ch_step, uv_now, uv_prev):
    """True if a patch changed somewhere other than within one patch of the pointer (now or one frame earlier)."""
    gh, gw = ch_step.shape
    m = ch_step > CHANGE_T
    for u, v in (uv_now, uv_prev):
        cx, cy = int(u * gw), int(v * gh)
        m[max(0, cy - 1):cy + 2, max(0, cx - 1):cx + 2] = False
    return bool(m.any())


class EyeClips(torch.utils.data.Dataset):
    def __init__(self, root, splits=("train",), length=100000, pair_prob=1 / 6, near_action=0.8, seed=0):
        self.tasks = [_Task(root, t) for t in load_tasks(root, splits)]
        self.weights = np.array([t.t["video"]["encoded_frames"] for t in self.tasks], np.float64)
        self.weights /= self.weights.sum()
        self.length, self.pair_prob, self.near, self.seed = length, pair_prob, near_action, seed

    def __len__(self):
        return self.length

    def _clip(self, task, frames_by_index, order):
        """Everything for one clip given its playback order (HIST frames, with history in front)."""
        clip = order[-HIST:]
        fr = torch.from_numpy(np.stack([frames_by_index[g] for g in clip]))
        ptr = task.tr["ptr"]
        uv = torch.from_numpy(ptr[clip])
        ch, age = change_and_age(task.change, order)
        ch, age = ch[-HIST:], age[-HIST:]
        step = 1 if order[-1] > order[-2] else -1          # playback direction
        back = [min(max(g - 3 * step, 0), task.n - 1) for g in clip]
        vel = (ptr[clip] - ptr[back]) * (FPS / 3)           # screen fractions per second over the last 0.1 s
        prev = [order[-HIST - 1 + k] for k in range(HIST)]
        fresh = [_fresh(task.change[max(g, p)], ptr[g], ptr[p]) for g, p in zip(clip, prev)]
        return {"frames": overview(fr), "crop": crop(fr, uv), "change": torch.from_numpy(ch).half(),
                "age": torch.from_numpy(age).half(), "ptr": uv, "vel": torch.from_numpy(vel.astype(np.float32)),
                "moving": torch.from_numpy(np.linalg.norm(vel, axis=1) > 0.02),
                "fresh": torch.tensor(fresh)}

    def __getitem__(self, i):
        rng = np.random.default_rng((self.seed, i))
        for _ in range(20):
            task = self.tasks[rng.choice(len(self.tasks), p=self.weights)]
            n = task.n
            if n < 2 * HIST + 2:
                continue
            acts = task.actions(ALL_TYPES)
            if acts and rng.random() < self.near:
                a = acts[rng.integers(len(acts))]
                lo, hi = max(a["f_onset"] - FPS, HIST), min(a["f_up"] + 9, n - HIST - 1)
                f = int(rng.integers(lo, hi + 1)) if hi >= lo else int(rng.integers(HIST, n - HIST))
            else:
                f = int(rng.integers(HIST, n - HIST))
            pair = rng.random() < self.pair_prob
            fwd = list(range(max(f - HIST - AGE_CAP + 1, 0), f + 1))
            rev = list(range(min(f + AGE_CAP + HIST - 1, n - 1), f - 1, -1))
            if len(fwd) < HIST + 1 or (pair and len(rev) < HIST + 1):
                continue
            lo_f, hi_f = f - HIST + 1, (f + HIST - 1 if pair else f)
            raw = task.reader.read(lo_f, hi_f)
            frames = {lo_f + k: raw[k] for k in range(len(raw))}
            out = self._clip(task, frames, fwd)
            out["has_pair"] = torch.tensor(pair)
            p = self._clip(task, frames, rev) if pair else {k: torch.zeros_like(v) for k, v in out.items()
                                                             if k != "has_pair"}
            for k, v in p.items():
                out["pair_" + k] = v
            out["task"], out["frame"] = task.t["id"], f
            return out
        raise RuntimeError("could not draw a sample; are there aligned, encoded tasks?")


def _goal(a):
    """Action type index, target, drag end, scroll direction."""
    t = ALL_TYPES.index(a["type"])
    u, v = a.get("u", -1.0), a.get("v", -1.0)
    eu, ev = a.get("end_u", u), a.get("end_v", v)
    sd = float(np.sign(a.get("dy", 0))) if a["type"] == "scroll" else 0.0
    return t, np.array([u, v, eu, ev, sd], np.float32)


class ControlWindows(torch.utils.data.Dataset):
    """T ticks around a pointer action, with the human's next pointer step as the target."""

    def __init__(self, root, splits=("train",), length=20000, ticks=32, events=16, seed=0):
        self.tasks = [_Task(root, t) for t in load_tasks(root, splits)]
        self.items = [(ti, a) for ti, t in enumerate(self.tasks) for a in t.actions(POINTER)]
        self.length, self.T, self.E, self.seed = length, ticks, events, seed

    def __len__(self):
        return self.length

    def _events(self, task, t_now):
        """Last E pointer events within 0.5 s: [age s, move, down, up, scroll, u, v, extra0, extra1] + mask."""
        et = task.tr["ev_t"]
        j = int(np.searchsorted(et, t_now, side="right"))
        i0 = max(j - self.E, 0)
        x = np.zeros((self.E, 9), np.float32)
        m = np.zeros(self.E, bool)
        for r, k in enumerate(range(i0, j)):
            age = t_now - et[k]
            if age > 0.5:
                continue
            x[r, 0] = age
            x[r, 1 + task.tr["ev_kind"][k]] = 1
            x[r, 5:7] = task.tr["ev_uv"][k]
            x[r, 7:9] = task.tr["ev_extra"][k]
            m[r] = True
        return x, m

    def __getitem__(self, i):
        rng = np.random.default_rng((self.seed, i))
        ti, a = self.items[rng.integers(len(self.items))]
        task = self.tasks[ti]
        n, T = task.n, self.T
        lo = max(a["f_onset"] - 15, HIST)
        hi = max(min(a["f_up"] + 9, n - 2) - T + 1, lo)
        s = int(rng.integers(lo, hi + 1))
        s = min(s, n - T - 1)
        ticks = list(range(s, s + T))
        raw, fptr, ch, age = lead_frames(task, s - LEAD, s + T - 1)     # LEAD + T frames
        # track.npz stores buttons as bool; the simulator gives float32. They must match: DataLoader workers stack a
        # batch into a buffer of the first sample's type, so a mixed PSAI + simulator batch failed (2026-12-23).
        ptr, btn = task.tr["ptr"], task.tr["btn"].astype(np.float32)
        ev = [self._events(task, g / FPS) for g in ticks]
        gtype, gvec = _goal(a)
        return {"frames": overview(raw), "crop": crop(raw, torch.from_numpy(fptr)),
                "change": ch, "age": age, "goal_crop": goal_crop(task, a["f_down"]),
                "ptr": torch.from_numpy(ptr[ticks]), "btn": torch.from_numpy(btn[ticks]),
                "events": torch.from_numpy(np.stack([e[0] for e in ev])),
                "events_mask": torch.from_numpy(np.stack([e[1] for e in ev])),
                "goal_type": torch.tensor(gtype), "goal": torch.from_numpy(gvec),
                "next_delta": torch.from_numpy(ptr[[g + 1 for g in ticks]] - ptr[ticks]),
                "next_btn": torch.from_numpy(btn[[g + 1 for g in ticks]]),
                "after_release": torch.tensor([g >= a["f_up"] for g in ticks]),
                "task": task.t["id"], "action": a["i"]}


# PSAI rule captions contain literal coordinate pairs. Also reject copied rules in model-written labels.
COORDINATES = re.compile(r"(?<!\w)\d+(?:\.\d+)?\s*,\s*\d+(?:\.\d+)?(?!\w)")


def grounded_command(a):
    text = (a.get("command") or "").strip()
    return bool(a.get("useful", True) and text and text != a["rule"] and not COORDINATES.search(text))


class CommandSamples(torch.utils.data.Dataset):
    """One action: what was said, what the screen looked like, and the goal."""

    def __init__(self, root, splits=("train",), length=20000, seed=0, diagnostic=False):
        """Rule captions are allowed only in explicit loader checks and diagnostic fits."""
        # keep duplicate recordings here: their task text is a different wording of the same work
        self.tasks = [_Task(root, t) for t in load_tasks(root, splits, skip_dups=False)]
        candidates = [(ti, a) for ti, t in enumerate(self.tasks) if not t.t.get("login_task")
                      for a in t.actions(ALL_TYPES) if a.get("useful", True)]
        self.eligible = len(candidates)
        self.items = candidates if diagnostic else [(i, a) for i, a in candidates if grounded_command(a)]
        self.length, self.seed, self.diagnostic = length, seed, diagnostic

    def __len__(self):
        return self.length

    def texts(self, task, a):
        if not grounded_command(a):
            return [("rule", a["rule"])] if self.diagnostic else []
        out = [("command", a["command"])]
        out += [("paraphrase", p) for p in a.get("paraphrases") or []]
        if a.get("step") is not None and 0 <= a["step"] < len(task.t["steps"]):
            out.append(("step", task.t["steps"][a["step"]]))
        return [(k, s) for k, s in out if s.strip() and s.strip() != a["rule"] and not COORDINATES.search(s)]

    def __getitem__(self, i):
        rng = np.random.default_rng((self.seed, i))
        ti, a = self.items[rng.integers(len(self.items))]
        task = self.tasks[ti]
        cands = self.texts(task, a)
        src, text = cands[rng.integers(len(cands))]
        f = int(min(max(a["f_onset"] - rng.integers(0, 16), HIST), task.n - 1))
        raw, fptr, ch, age = lead_frames(task, f - LEAD, f)              # LEAD + 1 frames, the last one shown
        prev = [x["command"] for x in task.t["actions"]
                if x["i"] < a["i"] and not x.get("recorder") and grounded_command(x)][-2:]
        gtype, gvec = _goal(a)
        pointer = a["type"] in POINTER
        gc = goal_crop(task, a["f_down"]) if pointer else torch.zeros(HIST, 3, CROP, CROP, dtype=torch.uint8)
        return {"frames": overview(raw), "crop": crop(raw, torch.from_numpy(fptr)),
                "change": ch, "age": age, "goal_crop": gc, "has_look": torch.tensor(pointer),
                "text": text, "text_source": src, "goal_text": task.t["task"],
                "context": " | ".join(prev),
                "goal_type": torch.tensor(gtype), "goal": torch.from_numpy(gvec),
                "type_text": a.get("text", "") if a["type"] == "type" else "",
                "task": task.t["id"], "action": a["i"]}
