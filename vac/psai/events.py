"""Parse one PSAI task: scrub private data, choose its split, turn raw DuckTrack events into actions
and a per-frame pointer track on the video clock.

Positions are fractions of the screen (u = x / width, v = y / height). Times inside this module are
event-clock seconds until `to_video_time` maps them with t_video = t_event - t_start - offset.
"""
import hashlib
import json
import math
import re

import numpy as np

FPS = 30
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
DIGITS = re.compile(r"\d{6,}")
ZW = re.compile("[\u200b\u200c\u200d\ufeff]")

# Keys
MODS = {"ctrl_l": "ctrl", "ctrl_r": "ctrl", "ctrl": "ctrl", "alt_l": "alt", "alt_r": "alt", "alt_gr": "alt",
        "alt": "alt", "cmd": "win", "cmd_l": "win", "cmd_r": "win"}
SHIFT = {"shift", "shift_l", "shift_r"}
IGNORE = {"caps_lock", "None", "num_lock", "scroll_lock", "insert", "print_screen", "menu", "pause"}
EDIT_IN_BURST = {"left", "right", "home", "end"}  # cursor moves while typing keep the burst open
CTRL_CHARS = {chr(i): "ctrl+" + chr(ord("a") + i - 1) for i in range(1, 27) if i not in (9, 10, 13)}

# Thresholds (screen pixels / seconds)
CLICK_PX, DRAG_PX, DOUBLE_S, TYPE_GAP_S, SCROLL_GAP_S, DRAG_MIN_S = 8, 30, 0.5, 1.5, 0.6, 0.4
ONSET_GAP_S, ONSET_MAX_S, HOVER_S, STILL_LEAD_S = 0.3, 3.0, 1.0, 0.3


def scrub(s):
    """Remove emails, long digit runs and zero-width characters from free text."""
    if not s:
        return s
    s = ZW.sub("", s)
    s = EMAIL.sub("[email]", s)
    return DIGITS.sub("[number]", s)


def _h(s):
    return int(hashlib.sha1(s.encode("utf-8")).hexdigest(), 16)


def make_splits(rows, new_app_share=0.05, big_app_share=0.02):
    """Split by taskId (90/5/5), after holding out whole apps as a 'new_app' test set.

    Apps are taken in hash order until they cover new_app_share of tasks; apps bigger than
    big_app_share (generic ones like 'search engine') are never held out. Returns {unique_data_id: split}.
    The driver saves the result and reuses it, so splits stay fixed once made.
    """
    n = len(rows)
    count = {}
    for r in rows:
        a = (r.get("application_website") or "").strip().lower()
        count[a] = count.get(a, 0) + 1
    held, covered = set(), 0
    for a in sorted(count, key=lambda a: _h("app:" + a)):
        if not a or count[a] > big_app_share * n:
            continue
        if covered >= new_app_share * n:
            break
        held.add(a)
        covered += count[a]
    out = {}
    for r in rows:
        a = (r.get("application_website") or "").strip().lower()
        if a in held:
            out[r["unique_data_id"]] = "new_app"
            continue
        h = _h("task:" + r["taskId"]) % 100
        out[r["unique_data_id"]] = "train" if h < 90 else ("val" if h < 95 else "test")
    return out


def clock_start(meta, events):
    """Event-clock time of video frame 0: OBS output start, else the first event."""
    obs = meta.get("obs_record_state_timings") or {}
    t = (obs.get("OBS_WEBSOCKET_OUTPUT_STARTED") or [None])[0]
    if t is not None:
        return float(t), "obs"
    return float(events[0]["time_stamp"]), "first_event"


def clock_stop(meta, events):
    obs = meta.get("obs_record_state_timings") or {}
    t = (obs.get("OBS_WEBSOCKET_OUTPUT_STOPPING") or [None])[0]
    return float(t) if t is not None else float(events[-1]["time_stamp"])


def skeleton(row, split):
    """The private-data-free part of a task: everything except events, metadata and screenshots."""
    login = (row.get("requires_login") or "").strip().lower() == "yes"
    return {
        "id": row["unique_data_id"], "task_id": row["taskId"], "split": split,
        "task": scrub(row.get("task_name") or ""), "app": row.get("application_website") or "",
        "category": row.get("category") or "", "difficulty": row.get("difficulty") or "",
        "benchmark": row.get("benchmark") or "", "login_task": login,
        "steps": [scrub(s) for s in (row.get("reasoning_steps") or [])],
        "video_file": row.get("video_file") or "",
    }


def clean_events(raw, meta, login=False):
    """Keep only what training needs: pointer, button, scroll, key and window-focus events.

    Drops the running-process lists ('app_opened') and app names. Window titles are scrubbed. In login tasks,
    printable keys typed without Ctrl/Alt/Win are stored as '*', so a password can never be rebuilt.
    """
    keep = []
    mods = set()
    for e in sorted(raw, key=lambda e: e["time_stamp"]):
        a = e.get("action")
        if a == "app_opened":
            continue
        if a == "window_focus":
            keep.append({"t": e["time_stamp"], "a": "focus", "title": scrub(e.get("window_title") or "")})
        elif a in ("move", "click", "scroll"):
            d = {"t": e["time_stamp"], "a": a, "x": e.get("x"), "y": e.get("y")}
            if a == "click":
                d["button"], d["down"] = e.get("button") or "left", bool(e.get("pressed"))
            if a == "scroll":
                d["dx"], d["dy"] = e.get("dx") or 0, e.get("dy") or 0
            if d["x"] is None or d["y"] is None:
                continue
            keep.append(d)
        elif a in ("press", "release"):
            k = str(e.get("name"))
            if k in MODS:
                (mods.add if a == "press" else mods.discard)(MODS[k])
            elif login and len(k) == 1 and k.isprintable() and not mods:
                k = "*"
            keep.append({"t": e["time_stamp"], "a": a, "key": k})
    keep.sort(key=lambda d: d["t"])
    return keep


def _dist(ax, ay, bx, by):
    return math.hypot(ax - bx, ay - by)


def find_actions(ev, sw, sh, login):
    """Turn cleaned events into a list of actions (event-clock times, screen pixels)."""
    acts = []
    moves_t = [e["t"] for e in ev if e["a"] == "move"]
    moves_xy = [(e["x"], e["y"]) for e in ev if e["a"] == "move"]
    mt = np.asarray(moves_t)
    title = ""
    down = {}            # button -> open press record
    burst = None         # open typing burst
    mods = set()

    def onset(t_down, x, y):
        """Start of the last continuous pointer movement that ended within HOVER_S before t_down."""
        j = int(np.searchsorted(mt, t_down, side="right")) - 1
        if j < 0 or t_down - mt[j] > HOVER_S:
            return t_down - STILL_LEAD_S, x, y, 0.0
        k = j
        while k > 0 and mt[k] - mt[k - 1] < ONSET_GAP_S and t_down - mt[k - 1] < ONSET_MAX_S:
            k -= 1
        path = sum(_dist(*moves_xy[i], *moves_xy[i + 1]) for i in range(k, j))
        sx, sy = moves_xy[k]
        return float(mt[k]), sx, sy, path

    def close_burst():
        nonlocal burst
        if burst is not None:
            if burst["text"] or burst["enter"] or burst["edited"]:
                if login:
                    burst["text"] = "[typed text]" if burst["text"] else ""
                else:
                    burst["text"] = scrub(burst["text"])
                acts.append(burst)
            burst = None

    for e in ev:
        a, t = e["a"], e["t"]
        if a == "focus":
            title = e["title"]
            continue
        if a == "move":
            for d in down.values():
                d["path"].append((t, e["x"], e["y"]))
            continue
        if a == "click":
            close_burst()
            b = e["button"]
            if e["down"]:
                down[b] = {"t": t, "x": e["x"], "y": e["y"], "path": [(t, e["x"], e["y"])], "title": title}
                continue
            d = down.pop(b, None)
            if d is None:
                continue
            d["path"].append((t, e["x"], e["y"]))
            plen = sum(_dist(p[1], p[2], q[1], q[2]) for p, q in zip(d["path"], d["path"][1:]))
            moved = _dist(d["x"], d["y"], e["x"], e["y"])
            t_on, sx, sy, appr = onset(d["t"], d["x"], d["y"])
            base = {"t_onset": t_on, "t_down": d["t"], "t_up": t, "x": d["x"], "y": d["y"],
                    "start_x": sx, "start_y": sy, "approach_px": appr, "window": d["title"], "button": b}
            # a quick press-release while still moving is a sloppy click, not a drag
            if (plen > DRAG_PX or moved > DRAG_PX) and (t - d["t"] >= DRAG_MIN_S or moved > 100):
                idx = np.linspace(0, len(d["path"]) - 1, 16).round().astype(int)
                base.update(type="drag", end_x=e["x"], end_y=e["y"],
                            path=[[d["path"][i][1] / sw, d["path"][i][2] / sh] for i in idx])
                acts.append(base)
                continue
            prev = acts[-1] if acts else None
            if (b == "left" and prev is not None and prev["type"] == "click" and prev["button"] == "left"
                    and d["t"] - prev["t_up"] < DOUBLE_S and _dist(prev["x"], prev["y"], d["x"], d["y"]) < CLICK_PX):
                prev.update(type="double_click", t_up=t)
                continue
            base.update(type="right_click" if b == "right" else "click", long=t - d["t"] > 0.6)
            acts.append(base)
            continue
        if a == "scroll":
            close_burst()
            prev = acts[-1] if acts else None
            if (prev is not None and prev["type"] == "scroll" and t - prev["t_up"] < SCROLL_GAP_S
                    and _dist(prev["x"], prev["y"], e["x"], e["y"]) < 100):
                prev["t_up"] = t
                prev["dx"] += e["dx"]
                prev["dy"] += e["dy"]
                prev["notches"] += 1
            else:
                acts.append({"type": "scroll", "t_onset": t, "t_down": t, "t_up": t, "x": e["x"], "y": e["y"],
                             "dx": e["dx"], "dy": e["dy"], "notches": 1, "window": title})
            continue
        # keyboard
        k = e["key"]
        if a == "release":
            if k in MODS:
                mods.discard(MODS[k])
            continue
        if k in MODS:
            mods.add(MODS[k])
            continue
        if k in SHIFT or k in IGNORE:
            continue
        if burst is not None and t - burst["t_up"] > TYPE_GAP_S:
            close_burst()
        hot = None
        if k in CTRL_CHARS:
            hot = CTRL_CHARS[k] if "win" not in mods else "win+" + CTRL_CHARS[k]
        elif mods & {"ctrl", "alt", "win"}:
            name = k.lower() if len(k) == 1 else k
            hot = "+".join(m for m in ("ctrl", "alt", "win") if m in mods) + "+" + name
        if hot is not None:
            close_burst()
            acts.append({"type": "hotkey", "keys": hot, "t_onset": t, "t_down": t, "t_up": t, "window": title})
            continue
        ch = " " if k == "space" else (k if len(k) == 1 and k.isprintable() else None)
        if ch is not None or k == "backspace" or (k in EDIT_IN_BURST and burst is not None):
            if burst is None:
                burst = {"type": "type", "text": "", "enter": False, "edited": False, "t_onset": t, "t_down": t,
                         "t_up": t, "window": title}
            burst["t_up"] = t
            if ch is not None:
                burst["text"] += ch
            elif k == "backspace":
                if burst["text"]:
                    burst["text"] = burst["text"][:-1]
                burst["edited"] = True
            else:
                burst["edited"] = True
            continue
        if k == "enter" and burst is not None:
            burst["enter"], burst["t_up"] = True, t
            close_burst()
            continue
        close_burst()
        acts.append({"type": "key", "keys": k, "t_onset": t, "t_down": t, "t_up": t, "window": title})
    close_burst()
    acts.sort(key=lambda d: d["t_down"])
    focus = [(e["t"], e["title"]) for e in ev if e["a"] == "focus"]
    ft = np.array([f[0] for f in focus])
    for a in acts:
        j = int(np.searchsorted(ft, a["t_up"], side="right"))
        a["window_after"] = focus[j][1] if j < len(focus) and focus[j][0] - a["t_up"] < 1.0 else a["window"]
        # clicks that start/stop the DuckTrack recorder are not part of the task
        a["recorder"] = a["window_after"] == "DuckTrack"
    return merge_typing(acts)


MERGE_GAP_S = 5.0
MERGE_KEYS = {"left", "right", "up", "down", "home", "end", "delete"}


def merge_typing(acts):
    """Join typing bursts split by pauses or by cursor keys, when no pointer action came between them."""
    out = []
    for a in acts:
        if a["type"] == "type" and out:
            j = len(out) - 1
            while j >= 0 and out[j]["type"] == "key" and out[j]["keys"] in MERGE_KEYS:
                j -= 1
            prev = out[j] if j >= 0 else None
            if (prev is not None and prev["type"] == "type" and not prev["enter"]
                    and a["t_down"] - prev["t_up"] < MERGE_GAP_S and a["window"] == prev["window"]):
                edited = j < len(out) - 1
                del out[j + 1:]
                if prev["text"] == "[typed text]" or a["text"] == "[typed text]":
                    prev["text"] = "[typed text]"
                else:
                    prev["text"] = scrub(prev["text"] + a["text"])
                prev["enter"] = a["enter"]
                prev["edited"] = prev["edited"] or a["edited"] or edited
                prev["t_up"] = a["t_up"]
                prev["window_after"] = a["window_after"]
                continue
        out.append(a)
    return out


def rule_caption(a):
    """A plain description of the action, made without any AI. Used as fallback text and as labeller input."""
    t = a["type"]
    if t in ("click", "double_click", "right_click"):
        word = {"click": "left-click", "double_click": "double-click", "right_click": "right-click"}[t]
        return f"{word} at ({a['u']:.2f}, {a['v']:.2f})"
    if t == "drag":
        return f"drag from ({a['u']:.2f}, {a['v']:.2f}) to ({a['end_u']:.2f}, {a['end_v']:.2f})"
    if t == "scroll":
        direction = "down" if a["dy"] < 0 else ("up" if a["dy"] > 0 else ("right" if a["dx"] > 0 else "left"))
        return f"scroll {direction} {a['notches']} notch{'es' if a['notches'] != 1 else ''} at ({a['u']:.2f}, {a['v']:.2f})"
    if t == "type":
        s = f"type '{scrub(a['text'])}'" if a["text"] else "edit text"
        return s + (" then press Enter" if a["enter"] else "")
    if t == "hotkey":
        return f"press {a['keys']}"
    return f"press {a['keys']}"


def scrub_task(task):
    """Recheck derived text after merging or importing labels, including older task files."""
    task["task"] = scrub(task["task"])
    task["steps"] = [scrub(s) for s in task["steps"]]
    for a in task.get("actions") or []:
        for key in ("window", "window_after", "command", "target", "text", "keys"):
            if key in a:
                a[key] = scrub(a[key])
        if task.get("login_task") and a.get("text"):
            a["text"] = "[typed text]"
        if a.get("paraphrases"):
            a["paraphrases"] = [scrub(s) for s in a["paraphrases"]]
        a["rule"] = rule_caption(a)
    return task


def to_video(acts, t0, offset_s, sw, sh, n_frames):
    """Map actions to video seconds/frames and screen fractions; add rule captions."""
    out = []
    for i, a in enumerate(acts):
        b = dict(a)
        for k in ("t_onset", "t_down", "t_up"):
            b[k] = round(a[k] - t0 - offset_s, 4)
        for k in ("onset", "down", "up"):
            b["f_" + k] = int(min(max(round(b["t_" + k] * FPS), 0), max(n_frames - 1, 0)))
        if "x" in a:
            b["u"], b["v"] = round(a["x"] / sw, 4), round(a["y"] / sh, 4)
            del b["x"], b["y"]
        if "start_x" in a:
            b["start_u"], b["start_v"] = round(a["start_x"] / sw, 4), round(a["start_y"] / sh, 4)
            b["approach"] = round(a["approach_px"] / sw, 4)
            del b["start_x"], b["start_y"], b["approach_px"]
        if "end_x" in a:
            b["end_u"], b["end_v"] = round(a["end_x"] / sw, 4), round(a["end_y"] / sh, 4)
            del b["end_x"], b["end_y"]
        b["i"] = i
        b["rule"] = rule_caption(b)
        b["in_video"] = 0 <= b["t_down"] <= n_frames / FPS
        out.append(b)
    return out


def track(ev, t0, offset_s, sw, sh, n_frames):
    """Per-frame pointer position and buttons, plus the raw pointer event list, on the video clock."""
    pos = [e for e in ev if e["a"] in ("move", "click", "scroll")]
    et = np.array([e["t"] - t0 - offset_s for e in pos], dtype=np.float64)
    kind = np.array([0 if e["a"] == "move" else (3 if e["a"] == "scroll" else (1 if e["down"] else 2)) for e in pos],
                    dtype=np.uint8)
    uv = np.array([[e["x"] / sw, e["y"] / sh] for e in pos], dtype=np.float32).reshape(-1, 2)
    extra = np.array([[0 if e.get("button", "left") == "left" else 1, 0] if e["a"] == "click"
                      else ([e["dx"], e["dy"]] if e["a"] == "scroll" else [0, 0]) for e in pos],
                     dtype=np.float32).reshape(-1, 2)
    ft = np.arange(n_frames) / FPS
    j = np.searchsorted(et, ft, side="right") - 1
    ptr = np.where(j[:, None] >= 0, uv[np.clip(j, 0, None)] if len(uv) else 0, uv[0] if len(uv) else 0.5)
    btn = np.zeros((n_frames, 2), dtype=bool)
    state = [False, False]
    st = np.zeros((len(pos), 2), dtype=bool)
    for i, (k, x) in enumerate(zip(kind, extra)):
        if k == 1:
            state[int(x[0])] = True
        elif k == 2:
            state[int(x[0])] = False
        st[i] = state
    if len(pos):
        btn = np.where(j[:, None] >= 0, st[np.clip(j, 0, None)], False)
    return {"ptr": ptr.astype(np.float32), "btn": btn, "ev_t": et.astype(np.float32), "ev_kind": kind,
            "ev_uv": uv, "ev_extra": extra}


def load_row(row):
    """Parse the JSON fields of a parquet row."""
    meta = json.loads(row["metadata"]) if row.get("metadata") else {}
    events = json.loads(row["events"]) if row.get("events") else []
    return meta, events
