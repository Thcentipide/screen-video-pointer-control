"""Hand-written mouse controllers.

Expert       knows the true state of the world; it produces the training labels.
ScriptedMover only knows what a target reader told it, and how old that news is.

Both use the same movement rule, so any difference in score comes from what they know.
"""

from __future__ import annotations

import numpy as np

from .screen import BLOCK, BLOCKED, DONE, LATENCY, WORKING, World

MAX_SPEED = 38.0   # pixels per tick, about 1,100 pixels per second
MAX_ACCEL = 9.0    # pixels per tick per tick
GAIN = 0.28        # fraction of the remaining distance covered per tick
CLICK_TICKS = 3    # how long a click holds the button down


def plan_block(x, y, vx, vy, btn, held, aim, aim_v, half_size, verb, dest=None, dest_half=None,
               grabbed=False, may_press=True):
    """Move towards `aim`, press once settled on it, and release. Returns a (BLOCK, 3) array."""
    out = np.zeros((BLOCK, 3), np.float32)
    ax, ay = aim
    clicked = False
    for i in range(BLOCK):
        dragging = verb == "drag" and btn and grabbed
        ax, ay = ax + aim_v[0], ay + aim_v[1]
        gx, gy = dest if dragging else (ax, ay)
        half = dest_half if dragging else half_size
        fx, fy = (0.0, 0.0) if dragging else aim_v
        if clicked:
            gx, gy, fx, fy = x, y, 0.0, 0.0
        ex, ey = gx - x - fx, gy - y - fy
        dist = float(np.hypot(ex, ey))
        speed = min(MAX_SPEED, GAIN * dist)
        wx = fx + (ex / dist * speed if dist > 1e-6 else 0.0)
        wy = fy + (ey / dist * speed if dist > 1e-6 else 0.0)
        ddx, ddy = wx - vx, wy - vy
        a = float(np.hypot(ddx, ddy))
        if a > MAX_ACCEL:
            ddx, ddy = ddx * MAX_ACCEL / a, ddy * MAX_ACCEL / a
        vx, vy = vx + ddx, vy + ddy
        x, y = x + vx, y + vy
        settled = (abs(gx - x) < 0.6 * half[0] and abs(gy - y) < 0.6 * half[1]
                   and np.hypot(vx - fx, vy - fy) < 4.0)
        if btn:
            if verb == "drag":
                release = settled if grabbed else True  # holding nothing: let go and try again
            else:
                release = held >= CLICK_TICKS
            if release:
                btn, held, clicked = 0, 0, True
            else:
                held += 1
        elif settled and may_press and not clicked:
            btn, held = 1, 1
            grabbed = verb == "drag"
        out[i] = vx, vy, btn
    return out


def _after_pending(w: World):
    """Cursor state once the already-issued actions have played out."""
    x, y, btn, held, grabbed = w.cx, w.cy, w.btn, w.held_ticks, w.grabbed
    vx = vy = 0.0
    for dx, dy, b in w.pending:
        x, y, vx, vy = x + dx, y + dy, dx, dy
        if b and not btn:
            grabbed = w.verb == "drag" and w.target.contains(x, y)
        elif not b:
            grabbed = False
        held = held + 1 if b else 0
        btn = b
    return x, y, vx, vy, btn, held, grabbed


class Expert:
    """Best reasonable behaviour given the true state. Never anticipates future events."""

    def act(self, w: World):
        idle = np.zeros((BLOCK, 3), np.float32)
        if w.completed:
            return idle, DONE
        if w.blocked:
            return idle, BLOCKED
        x, y, vx, vy, btn, held, grabbed = _after_pending(w)
        t = w.target
        block = plan_block(
            x, y, vx, vy, btn, held,
            aim=(t.x + t.vx * LATENCY, t.y + t.vy * LATENCY), aim_v=(t.vx, t.vy),
            half_size=(t.size[0] / 2, t.size[1] / 2), verb=w.verb,
            dest=(w.dest.x, w.dest.y) if w.dest else None,
            dest_half=(w.dest.size[0] / 2, w.dest.size[1] / 2) if w.dest else None,
            grabbed=grabbed,
        )
        goal = w.dest if w.verb == "drag" else t
        if w.btn and not btn and (w.grabbed or w.verb == "click") and goal.contains(x, y, margin=-3):
            block = idle  # the release that finishes the job is already on its way
        return block, WORKING


class ScriptedMover:
    """Move to where a perfect target reader last saw the target, then click.

    reread=None  the reader runs once, before the attempt starts
    reread=s     the reader runs back to back and each reading takes s seconds. The mover
                 predicts drift from the last two readings, and only presses on a reading
                 whose screenshot was taken after the cursor arrived.
    """

    def __init__(self, reread: float | None = None):
        self.delay = None if reread is None else round(reread * 30)
        self.seen = None        # latest reading: (tick taken, x, y, blocked)
        self.velocity = (0.0, 0.0)
        self.in_flight = None   # (tick it is ready, reading)
        self.arrived = None     # tick the cursor reached the aim point
        self.finished = None

    def _learn(self, reading):
        old, self.seen = self.seen, reading
        gap = reading[0] - old[0]
        if gap > 0:
            v = (reading[1] - old[1]) / gap, (reading[2] - old[2]) / gap
            # Anything faster than 200 px/s is a jump, not a drift.
            self.velocity = v if np.hypot(*v) * 30 < 200 else (0.0, 0.0)

    def _run_reader(self, w: World):
        if self.delay is None:
            return
        if self.in_flight and w.tick >= self.in_flight[0]:
            self._learn(self.in_flight[1])
            self.in_flight = None
        if self.in_flight is None:
            reading = (w.tick, w.target.x, w.target.y, w.blocked)
            if self.delay == 0:
                self._learn(reading)
            else:
                self.in_flight = (w.tick + self.delay, reading)

    def act(self, w: World):
        idle = np.zeros((BLOCK, 3), np.float32)
        if self.seen is None:
            self.seen = (0, *w.hint, False)
        if self.finished is not None:
            return idle, self.finished
        x, y, vx, vy, btn, held, _ = _after_pending(w)
        if not btn:
            self._run_reader(w)
        if self.seen[3] and not btn:
            self.finished = BLOCKED
            return idle, BLOCKED
        t, v = w.target, self.velocity
        age = w.tick + LATENCY - self.seen[0]
        aim = self.seen[1] + v[0] * age, self.seen[2] + v[1] * age
        half = t.size[0] / 2, t.size[1] / 2
        near = abs(aim[0] - x) < 0.6 * half[0] and abs(aim[1] - y) < 0.6 * half[1]
        self.arrived = (self.arrived if self.arrived is not None else w.tick) if near else None
        fresh = self.delay is None or (self.arrived is not None and self.seen[0] >= self.arrived)
        block = plan_block(
            x, y, vx, vy, btn, held, aim=aim, aim_v=v, half_size=half, verb=w.verb,
            dest=tuple(w.dest_hint) if w.dest else None,
            dest_half=(w.dest.size[0] / 2, w.dest.size[1] / 2) if w.dest else None,
            grabbed=bool(btn), may_press=fresh,
        )
        states = [btn, *block[:, 2]]
        if any(a and not b for a, b in zip(states, states[1:])):
            self.finished = DONE  # a script has no way to notice that it missed
        return block, WORKING
