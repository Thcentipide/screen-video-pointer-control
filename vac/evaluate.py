"""Run a controller on a fixed set of attempts and score it.

    python -m vac.evaluate                 # scripted movers
    python -m vac.evaluate runs/NAME/model.pt
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

from .control import Expert, ScriptedMover
from .screen import BLOCKED, DONE, MAX_BLOCKS, TASKS, TICK, WORKING, World

TEST_SEED = 900_000_000  # training seeds stay far below this


def test_worlds(task: str, unseen: bool, n: int):
    base = TEST_SEED + 10_000_000 * unseen + 1_000_000 * TASKS.index(task)
    return [World(base + i, task, unseen) for i in range(n)]


def run_scripted(make_controller, worlds) -> list[dict]:
    out = []
    for w in worlds:
        c, status = make_controller(), WORKING
        for _ in range(MAX_BLOCKS):
            block, status = c.act(w)
            if status != WORKING:
                w.step(block)  # let pending actions land before judging
                break
            w.step(block)
        out.append(w.result(status))
    return out


def interval(k: int, n: int) -> tuple[float, float]:
    """95% Wilson interval for a success rate."""
    z, p = 1.96, k / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return mid - half, mid + half


def summarise(results: list[dict]) -> dict:
    n, k = len(results), sum(r["success"] for r in results)
    done = [r["seconds"] for r in results if r["success"]]
    lo, hi = interval(k, n)
    return dict(n=n, success=k / n, low=lo, high=hi,
                wrong_press=sum(r["wrong_presses"] > 0 for r in results) / n,
                median_seconds=float(np.median(done)) if done else None)


def table(rows: dict[str, dict[str, dict]]) -> str:
    """rows[name][task] -> summary"""
    lines = [f"{'':30s}" + "".join(f"{t:>10s}" for t in TASKS) + f"{'mean':>10s}"]
    for name, by_task in rows.items():
        s = [by_task[t]["success"] * 100 for t in TASKS]
        lines.append(f"{name:30s}" + "".join(f"{v:9.1f}%" for v in s) + f"{np.mean(s):9.1f}%")
    lines.append(f"{'median seconds when successful':30s}")
    for name, by_task in rows.items():
        s = [by_task[t]["median_seconds"] for t in TASKS]
        lines.append(f"{name:30s}" + "".join(f"{v:9.2f}s" if v is not None else f"{'-':>10s}" for v in s))
    return "\n".join(lines)


SCRIPTS = {
    "expert (knows everything)": lambda: Expert(),
    "script, reads once": lambda: ScriptedMover(None),
    "script, 1000 ms reader": lambda: ScriptedMover(1.0),
    "script, 500 ms reader": lambda: ScriptedMover(0.5),
    "script, 250 ms reader": lambda: ScriptedMover(0.25),
    "script, instant reader": lambda: ScriptedMover(0.0),
}


def main():
    n = 300
    out = {}
    if len(sys.argv) > 1:
        from .policy import evaluate_checkpoint
        path = Path(sys.argv[1])
        for looks in (False, True):
            key = "unseen looks" if looks else "seen looks"
            out[key] = {t: summarise(evaluate_checkpoint(path, test_worlds(t, looks, n))) for t in TASKS}
        print(table(out))
        (path.parent / "eval.json").write_text(json.dumps(out, indent=1))
        return
    for name, make in SCRIPTS.items():
        out[name] = {t: summarise(run_scripted(make, test_worlds(t, False, n))) for t in TASKS}
    print(table(out))
    Path("results").mkdir(exist_ok=True)
    Path("results/scripted.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
