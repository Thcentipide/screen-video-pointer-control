"""Run with: python tests/test_world.py"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from vac.control import Expert, ScriptedMover
from vac.evaluate import run_scripted, test_worlds
from vac.screen import BLOCK, BLOCKED, CROP, DONE, H, LATENCY, TASKS, W, WIDE_SCALE, WORKING, World


def run(w, c, n=60):
    status = WORKING
    for _ in range(n):
        block, status = c.act(w)
        w.step(block)
        if status != WORKING:
            break
    return w.result(status)


def check_same_seed_same_world():
    for task in TASKS:
        a, b = World(7, task), World(7, task)
        run(a, Expert()), run(b, Expert())
        assert np.array_equal(a.render(), b.render()) and (a.cx, a.cy) == (b.cx, b.cy)


def check_views():
    w = World(3, "click")
    crop, wide = w.observe()
    assert crop.shape == (CROP, CROP, 3) and wide.shape == (H // WIDE_SCALE, W // WIDE_SCALE, 3)
    full = w.render()
    x, y = int(round(w.cx)), int(round(w.cy))
    # The middle of the crop is the pixel under the cursor tip.
    if 20 < x < W - 20 and 20 < y < H - 20:
        half = CROP // 2
        assert np.array_equal(crop[half - 10:half + 10, half - 10:half + 10], full[y - 10:y + 10, x - 10:x + 10])
    for x, y in ((0, 0), (W - 1, H - 1)):  # corners must not crash or change shape
        w.cx, w.cy = x, y
        assert w.observe()[0].shape == (CROP, CROP, 3)


def check_latency():
    w = World(1, "click")
    x = w.cx
    block = np.zeros((BLOCK, 3), np.float32)
    block[:, 0] = 5 if x < W / 2 else -5
    w.step(block)
    assert abs(abs(w.cx - x) - 5 * (BLOCK - LATENCY)) < 1e-4
    w.step(np.zeros((BLOCK, 3)))
    assert abs(abs(w.cx - x) - 5 * BLOCK) < 1e-4


def check_expert_and_script():
    for task, floor in dict(click=1.0, drag=1.0, moving=0.8, stop=1.0).items():
        got = np.mean([r["success"] for r in run_scripted(Expert, test_worlds(task, False, 60))])
        assert got >= floor, (task, got)
    blind = run_scripted(lambda: ScriptedMover(None), test_worlds("stop", False, 40))
    assert not any(r["success"] for r in blind)  # it cannot know the target is gone


def check_wrong_press_fails():
    w = World(5, "click")
    block = np.zeros((BLOCK, 3), np.float32)
    block[0, 2] = 1
    w.step(block), w.step(np.zeros((BLOCK, 3)))
    assert w.wrong_presses == 1 and not w.result(DONE)["success"]
    # Reporting "blocked" on a healthy target is also a failure.
    assert not World(5, "click").result(BLOCKED)["success"]


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("check_"):
            f()
            print("ok", name)
