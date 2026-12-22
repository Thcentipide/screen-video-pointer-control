"""Endless training clips, made on the fly by worker processes (no torch in here).

Each clip is SEQ consecutive decisions by the expert. Some clips have the mouse knocked
off course or the button pressed by mistake; the label is still what the expert would do
next, which is how the model gets to see recoveries. Other clips replay attempts the model
itself made during training, labelled the same way, so it learns to fix its own mistakes.

The expert's clips are built from fixed seeds, so every training run sees the same ones in
the same order. The replayed attempts differ, because each model makes its own.
"""

from __future__ import annotations

import multiprocessing as mp
import queue
import time
from multiprocessing import shared_memory

import numpy as np

from .control import Expert
from .screen import BLOCK, CROP, H, TASKS, W, WIDE_SCALE, World

TASK_WEIGHTS = (0.2, 0.3, 0.3, 0.2)  # click, drag, moving, stop
N_NUM = 11


def spec(batch: int, seq: int) -> dict[str, tuple[tuple[int, ...], type]]:
    wide = (H // WIDE_SCALE, W // WIDE_SCALE, 3)
    crop = (CROP, CROP, 3)
    return {
        "crop": ((batch, seq, *crop), np.uint8),
        "wide": ((batch, seq, *wide), np.uint8),
        "pos": ((batch, seq, 2), np.float32),
        "num": ((batch, seq, N_NUM), np.float32),
        "prev": ((batch, seq, BLOCK, 3), np.float32),       # last block the controller issued
        "executed": ((batch, seq, BLOCK, 3), np.float32),   # what was really done next
        "label": ((batch, seq, BLOCK, 3), np.float32),      # what the expert would do next
        "status": ((batch, seq), np.int64),
        "goal_id": ((batch, seq), np.int64),                # 0 reach the target, 1 carry it to the drop spot
        "offset": ((batch, seq, 2), np.float32),            # where the goal really is, from the cursor
        "visible": ((batch, seq), np.float32),
        "goal_crop": ((batch, 3, *crop), np.uint8),
        "goal_wide": ((batch, 3, *wide), np.uint8),
        "goal_pos": ((batch, 3, 2), np.float32),
    }


def goal_index(w: World) -> int:
    """Once the button has been sent down in a drag, the goal becomes the destination."""
    return int(w.verb == "drag" and w.prev_block[-1, 2] > 0.5)


def numbers(w: World) -> np.ndarray:
    """Facts the computer knows without looking: cursor, button, instruction, reader's hint."""
    g = goal_index(w)
    hint = w.dest_hint if g else w.hint
    dx, dy = hint[0] - w.cx, hint[1] - w.cy
    return np.array([dx / 320, dy / 320, np.arcsinh(dx / 8) / 4, np.arcsinh(dy / 8) / 4,
                     w.btn, min(w.held_ticks, 12) / 6, w.verb == "click", w.verb == "drag", g,
                     w.cx / W * 2 - 1, w.cy / H * 2 - 1], np.float32)


def norm_pos(x, y):
    return x / W * 2 - 1, y / H * 2 - 1


def goals(w: World):
    """Goal pictures, made when the instruction arrives: target, then for drags held-over-drop-spot
    and the bare drop spot. Clicks only need the first."""
    out = []
    for which, hint in (("target", w.hint), ("held", w.dest_hint), ("dest", w.dest_hint)):
        if hint is None:
            out.append(out[0])
        else:
            out.append((*w.goal_views(which), norm_pos(*hint)))
    return out


def training_world(seed: int):
    rng = np.random.default_rng(seed + 500_000_000)
    return World(seed, TASKS[rng.choice(len(TASKS), p=TASK_WEIGHTS)]), rng


def fill_clip(out: dict, b: int, seed: int, seq: int, driven=None, start: int = 0):
    """driven: actions the model itself chose in this world, replayed here so the expert can correct them."""
    w, rng = training_world(seed)
    expert = Expert()
    for i, (crop, wide, pos) in enumerate(goals(w)):
        out["goal_crop"][b, i], out["goal_wide"][b, i], out["goal_pos"][b, i] = crop, wide, pos
    noisy = rng.random() < 0.6
    # A third of clips start at the first glance, the rest anywhere up to well after the click.
    skip = 0 if rng.random() < 0.33 else int(rng.integers(1, 11))
    if driven is not None:
        skip = start
    for k in range(-skip, seq):
        label, status = expert.act(w)
        done = label.copy()
        if driven is not None:
            if k + skip < len(driven):
                done = driven[k + skip]
        elif noisy:
            if rng.random() < 0.2:
                done[:, :2] += rng.normal(0, 9, 2)
            done[:, :2] += rng.normal(0, 0.8, (BLOCK, 2))
            if rng.random() < 0.02:
                done[int(rng.integers(BLOCK)):, 2] = 1
        if k >= 0:
            out["crop"][b, k], out["wide"][b, k] = w.observe()
            out["pos"][b, k], out["num"][b, k] = norm_pos(w.cx, w.cy), numbers(w)
            out["prev"][b, k], out["executed"][b, k], out["label"][b, k] = w.prev_block, done, label
            g = goal_index(w)
            thing = w.dest if g else w.target
            out["status"][b, k], out["goal_id"][b, k] = status, g
            out["offset"][b, k] = thing.x - w.cx, thing.y - w.cy
            out["visible"][b, k] = not (w.blocked and not w.disabled)
        w.step(done)


def _views(buf, batch, seq):
    out, at = {}, 0
    for name, (shape, dtype) in spec(batch, seq).items():
        n = int(np.prod(shape)) * np.dtype(dtype).itemsize
        out[name] = np.ndarray(shape, dtype, buf, at)
        at += (n + 63) // 64 * 64
    return out


def _worker(names, batch, seq, seed, jobs, ready):
    shms = [shared_memory.SharedMemory(name=n) for n in names]
    views = [_views(s.buf, batch, seq) for s in shms]
    while (job := jobs.get()) is not None:
        index, slot, own = job
        for b in range(batch):
            job = (seed + index * batch + b, seq) if b >= len(own) else (own[b][0], seq, own[b][1], own[b][2])
            while True:
                try:
                    fill_clip(views[slot], b, *job)
                    break
                except MemoryError:  # another program has it; a clip is always rebuilt from scratch
                    time.sleep(10)
        ready.put((index, slot))


class Batches:
    """Iterate over batches start, start+1, ... in order, filled by background workers."""

    def __init__(self, batch: int, seq: int, steps: int, workers: int = 4, seed: int = 0, start: int = 0):
        self.batch, self.seq, self.start, self.steps = batch, seq, start, steps
        self.seed, self.own = seed, []  # own: (world seed, actions) from the model's own attempts
        size = self._size(batch, seq)
        slots = workers + 3
        self.shms = [shared_memory.SharedMemory(create=True, size=size) for _ in range(slots)]
        self.views = [_views(s.buf, batch, seq) for s in self.shms]
        ctx = mp.get_context("spawn")
        self.jobs, self.ready = ctx.Queue(), ctx.Queue()
        args = ([s.name for s in self.shms], batch, seq, seed, self.jobs, self.ready)
        self.procs = [ctx.Process(target=_worker, args=args, daemon=True) for _ in range(workers)]
        for p in self.procs:
            p.start()

    @staticmethod
    def _size(batch, seq):
        return sum((int(np.prod(s)) * np.dtype(d).itemsize + 63) // 64 * 64 for s, d in spec(batch, seq).values())

    def __iter__(self):
        """Yields dicts of arrays that stay valid until the next batch is requested."""
        next_job, waiting = self.start, {}
        end = self.start + self.steps
        for slot in range(len(self.shms)):
            if next_job < end:
                self.jobs.put((next_job, slot, self._pick_own(next_job)))
                next_job += 1
        for want in range(self.start, end):
            while want not in waiting:
                try:
                    index, slot = self.ready.get(timeout=5)
                except queue.Empty:
                    if not all(p.is_alive() for p in self.procs):
                        raise RuntimeError("a data worker died, see its error above") from None
                    continue
                waiting[index] = slot
            slot = waiting.pop(want)
            yield self.views[slot]
            if next_job < end:
                self.jobs.put((next_job, slot, self._pick_own(next_job)))
                next_job += 1

    def _pick_own(self, index):
        """Once there are any, half of each batch replays the model's own attempts."""
        if not self.own:
            return []
        rng = np.random.default_rng([self.seed, index])
        picks = [self.own[i] for i in rng.integers(len(self.own), size=self.batch // 2)]
        return [(s, acts, int(rng.integers(0, len(acts) - self.seq + 1))) for s, acts in picks]

    def close(self):
        for _ in self.procs:
            self.jobs.put(None)
        for p in self.procs:
            p.join(timeout=20)
            if p.is_alive():
                p.terminate()
        self.views = []
        for s in self.shms:
            s.close()
            s.unlink()
