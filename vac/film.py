"""Save animations of attempts.

    python -m vac.film runs/NAME/model.pt results/NAME.gif          # a trained model
    python -m vac.film script results/script.gif                    # the script that reads once

Each row is one attempt per task. The label turns green on success and red on failure.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .control import ScriptedMover
from .evaluate import test_worlds
from .screen import H, MAX_BLOCKS, TASKS, W, WORKING


def film(worlds, frames, results, path):
    """frames[i] is a list of images for attempt i; attempts are tiled two per row."""
    longest = min(max(map(len, frames)) + 8, 70)
    sheet = []
    rows = (len(worlds) + 1) // 2
    for t in range(longest):
        page = Image.new("RGB", (2 * (W + 8), rows * (H + 28)), (24, 24, 24))
        draw = ImageDraw.Draw(page)
        for i, (w, f, r) in enumerate(zip(worlds, frames, results)):
            x, y = (i % 2) * (W + 8) + 4, (i // 2) * (H + 28) + 22
            page.paste(Image.fromarray(f[min(t, len(f) - 1)]), (x, y))
            over = t >= len(f) - 1
            word = ("success" if r["success"] else "failed") if over else "running"
            colour = ((90, 220, 120) if r["success"] else (255, 110, 110)) if over else (200, 200, 200)
            draw.text((x, y - 16), f"{w.task}: {word}", fill=colour)
        sheet.append(page.resize((page.width * 3 // 4, page.height * 3 // 4)).quantize(128))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sheet[0].save(path, save_all=True, append_images=sheet[1:], duration=100, loop=0)


def main():
    what, path = sys.argv[1], sys.argv[2]
    worlds = [w for task in TASKS for w in test_worlds(task, True, 2)]
    frames = [[] for _ in worlds]
    if what == "script":
        results = []
        for i, w in enumerate(worlds):
            c, status = ScriptedMover(None), WORKING
            for _ in range(MAX_BLOCKS):
                frames[i].append(w.render())
                block, status = c.act(w)
                w.step(block)
                if status != WORKING:
                    break
            results.append(w.result(status))
    else:
        from .model import load
        from .policy import run_model
        results = run_model(load(what), worlds, record=lambda i, w: frames[i].append(w.render()))
    for f, w in zip(frames, worlds):
        f.append(np.array(w.render()))
    film(worlds, frames, results, path)
    print(path, [(w.task, r["success"]) for w, r in zip(worlds, results)])


if __name__ == "__main__":
    main()
