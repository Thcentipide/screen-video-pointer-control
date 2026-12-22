"""Contact sheets for checking alignment and actions by eye.

Each row is one pointer action: the frame at movement onset and the frame at button-down. A red ring marks
where the event log says the pointer is on that frame; a green cross marks the click target. If alignment is
right, the red ring sits on the pointer drawn in the video.
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from vac.psai.video import FrameReader

W, H = 640, 360


def _ring(d, x, y, r, color, width=3):
    d.ellipse([x - r, y - r, x + r, y + r], outline=color, width=width)


def contact_sheet(root, tid, out_path, rows=6):
    root = Path(root)
    d = root / "tasks" / tid
    t = json.loads((d / "task.json").read_text(encoding="utf-8"))
    ptr = np.load(d / "track.npz")["ptr"]
    acts = [a for a in t["actions"] if a["type"] in ("click", "double_click", "right_click", "drag")
            and not a.get("recorder") and a.get("in_video") and a["f_down"] < len(ptr)]
    if not acts:
        return None
    pick = [acts[i] for i in np.linspace(0, len(acts) - 1, min(rows, len(acts))).round().astype(int)]
    rd = FrameReader(d / "video.mp4")
    sheet = Image.new("RGB", (2 * W, len(pick) * (H + 22)), "white")
    dr = ImageDraw.Draw(sheet)
    for r, a in enumerate(pick):
        for c, f in enumerate((a["f_onset"], a["f_down"])):
            img = Image.fromarray(rd.read(f, f)[0]).resize((W, H), Image.BILINEAR)
            g = ImageDraw.Draw(img)
            px, py = ptr[f, 0] * W, ptr[f, 1] * H
            _ring(g, px, py, 9, (255, 0, 0))
            if c == 1:
                tx, ty = a["u"] * W, a["v"] * H
                g.line([tx - 7, ty, tx + 7, ty], fill=(0, 200, 0), width=2)
                g.line([tx, ty - 7, tx, ty + 7], fill=(0, 200, 0), width=2)
            sheet.paste(img, (c * W, r * (H + 22) + 22))
        dr.text((4, r * (H + 22) + 4), f"A{a['i']} {a['rule']}  onset f{a['f_onset']} / down f{a['f_down']}  "
                f"offset {t['video']['offset_ms']:+.0f} ms", fill=(0, 0, 0))
    rd.close()
    sheet.save(out_path, quality=85)
    return out_path
