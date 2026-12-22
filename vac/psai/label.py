"""Stage 5: match each action to the worker's written steps and write user-style commands, using a vision LLM API.

One request per task (split if a task has more than MAX_ACTIONS actions). It carries the goal, the written
steps, the action list with rule captions and window titles, and one image per pointer/typing/scroll action
(the frame just before it, red ring at the target, 2.5x zoom of the target area in a corner).
The model answers JSON. Nothing is sent unless `send` is called; `dry_run` only writes requests and estimates cost.

Providers (PROVIDERS below):
  deepseek  deepseek-flash, paid per token; key in DEEPSEEK_API_KEY.
  nvidia    Kimi K3.1 Pro on NVIDIA's API Catalog (integrate.api.nvidia.com), free trial capped at 40 requests a
            minute; key in MOONSHOT_API_KEY (the name the user chose). It always reasons a little (reasoning_effort
            low) and has no JSON mode, so the answer is parsed out of the text. On 2026-12-22 its API did not
            answer (HTTP 504 after 5 min); NVIDIA's page calls it preview and playground only.
  nemotron  NVIDIA's Nemotron 3.5 Super VL (120B, vision) on the same API, key and cap.
NVIDIA's trial terms allow internal testing and evaluation only, forbid uploading personal data, and let NVIDIA
use what is sent to improve its models: decide before sending PSAI screenshots there.
The key is read from the environment (on Windows also from the user's saved variables) and never written anywhere.
"""
import base64
import io
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from vac.psai.events import scrub, scrub_task
from vac.psai.video import FrameReader

BASE_URL = "https://api.deepseek.com"
MODEL = "deepseek-flash"
MAX_ACTIONS = 40
IMG_TOKENS = 1024          # DeepSeek's stated upper bound per image
OUT_TOKENS_PER_ACTION = 90
CHARS_PER_TOKEN = 3.5
# USD per million tokens, deepseek-flash, from api-docs.deepseek.com/quick_start/pricing on 2026-12-20
PRICE = {"offpeak": {"in": 0.15, "out": 0.60}, "peak": {"in": 0.30, "out": 1.20}}

PROVIDERS = {
    "deepseek": {"url": "https://api.deepseek.com/chat/completions", "model": "deepseek-flash",
                 "key": "DEEPSEEK_API_KEY", "rpm": None, "price": PRICE,
                 "body": {"response_format": {"type": "json_object"}, "thinking": {"type": "disabled"},
                          "temperature": 0.2, "max_tokens": 8000}},
    # Parameters from docs.api.nvidia.com/nim/reference/moonshotai-kimi-k3_1-pro-infer (2026-12-22): temperature
    # 0..1 (default 1), max_tokens up to 65536, reasoning_effort low|medium|high|max; no response_format.
    "nvidia": {"url": "https://integrate.api.nvidia.com/v1/chat/completions", "model": "moonshotai/kimi-k3.1-pro",
               "key": "MOONSHOT_API_KEY", "rpm": 38, "price": None, "retries": 6,
               "body": {"reasoning_effort": "low", "max_tokens": 32768}},
    # NVIDIA's own vision model on the same API and key. 2026-12-22: answered while Kimi timed out (HTTP 504);
    # a 40-action text-only request took 236 s, 11k output tokens of which 8.2k were reasoning.
    "nemotron": {"url": "https://integrate.api.nvidia.com/v1/chat/completions",
                 "model": "nvidia/nemotron-3.5-super-vl-120b-a12b", "key": "MOONSHOT_API_KEY", "rpm": 38,
                 "price": None, "retries": 6, "body": {"max_tokens": 32768}},
    # A model we serve ourselves with vLLM (tools/cloud/modal_app.py label_local: Qwen4-35B-A3B FP8 on one H100).
    # Address, model and thinking come from VAC_LOCAL_URL / VAC_LOCAL_MODEL / VAC_LOCAL_THINKING (off|low); the key
    # is the random --api-key the job gives vLLM. Sampling: Qwen's advice for answers without thinking.
    "local": {"url": "http://127.0.0.1:8000/v1/chat/completions", "model": "Qwen/Qwen4-35B-A3B-FP8",
              "key": "VAC_LOCAL_KEY", "rpm": None, "price": None, "retries": 4,
              "body": {"max_tokens": 8192, "temperature": 0.7, "top_p": 0.8, "top_k": 20,
                       "response_format": {"type": "json_object"}}},
}


# Ways to switch Qwen4's thinking off. The vLLM blog gives the first, the Hugging Face blog the second; the
# self-hosted job tries them in order and keeps the first that answers without reasoning text.
THINKING_OFF = ({"enable_thinking": False}, {"reasoning_effort": "off"})


def provider_conf(provider):
    """PROVIDERS[provider] with what the environment overrides (only the self-hosted provider has any)."""
    P = dict(PROVIDERS[provider])
    if provider == "local":
        P["url"] = os.environ.get("VAC_LOCAL_URL", P["url"])
        P["model"] = os.environ.get("VAC_LOCAL_MODEL", P["model"])
        thinking = os.environ.get("VAC_LOCAL_THINKING", "off")
        body = dict(P["body"])
        if thinking == "off":   # the switch the job found to work (THINKING_OFF), else the vLLM blog's
            body["chat_template_kwargs"] = json.loads(os.environ.get("VAC_LOCAL_KWARGS") or "null") or \
                THINKING_OFF[0]
        else:
            body["chat_template_kwargs"] = {"reasoning_effort": thinking}
            body.update(max_tokens=24576, temperature=1.0, top_p=0.95)
        P["body"] = body
    return P

SYSTEM = """You label recordings of people doing tasks on a Windows computer. The labels train a small agent that \
moves the mouse and types when a user tells it what to do.

You get: the task goal, the step list the worker wrote BEFORE recording (it may be incomplete or out of order), and \
the actions they actually performed, in order. Pointer, typing and scroll actions come with a screenshot taken just \
before the action (just after, for typing). A red ring marks where the click landed; the corner inset is a zoom of \
the area around it.

For EVERY action return one entry:
- "i": the action number as given.
- "step": index (1-based) of the written step this action carries out, or null if none fits (a slip, an extra \
action, a correction).
- "command": what a user would say to an assistant to make it do exactly this action. Name the target by its visible \
text, icon, or place on screen (for example "click the blue Search button", "type Sydney in the destination box", \
"scroll down the results"). Never use pixel coordinates. At most 12 words.
- "target": a short description of the thing acted on, as it looks on screen (empty for keyboard shortcuts).
- "paraphrases": 3 other ways a user might say the same command: one short, one casual, one as if spoken aloud.
- "useful": false if the action was a misclick, had no visible purpose, or was undone right after; else true.

Typed text shown as [typed text] was hidden for privacy: refer to it as "the password" or "the text", never guess it.
Answer with json only, in this form:
{"actions": [{"i": 3, "step": 2, "command": "click the Search button", "target": "blue Search button right of the \
dates box", "paraphrases": ["search", "hit search", "now press search"], "useful": true}]}"""


def _frame_for(a, n):
    if a["type"] in ("click", "double_click", "right_click", "drag"):
        return max(a["f_down"] - 2, 0)
    if a["type"] == "type":
        return min(a["f_up"] + 3, n - 1)
    if a["type"] == "scroll":
        return max(a["f_onset"] - 1, 0)
    return None


def panel(frame, u, v, zoom=2.5, box=160):
    """Frame with a red ring at (u, v) and a zoomed inset of the area around it in the far corner (JPEG bytes)."""
    img = Image.fromarray(frame)
    w, h = img.size
    if u is not None and u >= 0:
        x, y = u * w, v * h
        cx, cy = int(min(max(x - box / 2, 0), w - box)), int(min(max(y - box / 2, 0), h - box))
        inset = img.crop((cx, cy, cx + box, cy + box)).resize((int(box * zoom), int(box * zoom)), Image.LANCZOS)
        di = ImageDraw.Draw(inset)
        ix, iy = (x - cx) * zoom, (y - cy) * zoom
        di.ellipse([ix - 22, iy - 22, ix + 22, iy + 22], outline=(255, 0, 0), width=4)
        d = ImageDraw.Draw(img)
        d.ellipse([x - 16, y - 16, x + 16, y + 16], outline=(255, 0, 0), width=4)
        s = inset.size[0]
        px = 8 if u > 0.5 else w - s - 8
        py = 8 if v > 0.5 else h - s - 8
        d.rectangle([px - 3, py - 3, px + s + 2, py + s + 2], fill=(255, 255, 255))
        img.paste(inset, (px, py))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=85)
    return buf.getvalue()


def _line(a):
    s = f"A{a['i']} [{a['type']}] {a['rule']}"
    if a.get("window"):
        s += f" | window: {a['window'][:90]}"
    return s


def eligible_actions(task):
    """Only label aligned non-login tasks with an actual screenshot opportunity."""
    v = task.get("video") or {}
    n = v.get("encoded_frames") or 0
    if task.get("login_task", True) or v.get("excluded") or not (v.get("aligned") and v.get("encoded") and n):
        return []
    acts = [a for a in task.get("actions") or [] if not a.get("recorder") and a.get("in_video")]
    if not any(f is not None and 0 <= f < n for f in (_frame_for(a, n) for a in acts)):
        return []
    return acts


def build_requests(root, tid, image_dir=None):
    """Requests for one task: list of (actions_in_request, messages, image_files)."""
    root = Path(root)
    d = root / "tasks" / tid
    t = scrub_task(json.loads((d / "task.json").read_text(encoding="utf-8")))
    acts = eligible_actions(t)
    if not acts:
        raise ValueError(f"Task {tid} is not eligible for image labeling")
    rd = FrameReader(d / "video.mp4")
    try:
        return _requests(t, acts, rd, image_dir)
    finally:
        rd.close()


def _requests(t, acts, rd, image_dir):
    n = t["video"]["encoded_frames"]
    out = []
    for c0 in range(0, len(acts), MAX_ACTIONS):
        chunk = acts[c0:c0 + MAX_ACTIONS]
        text = [f"Task goal: {t['task']}", "Written steps:"]
        text += [f"{k + 1}. {s}" for k, s in enumerate(t["steps"])] or ["(none)"]
        text += ["", "Actions performed:"] + [_line(a) for a in chunk]
        content = [{"type": "text", "text": "\n".join(text)}]
        files = []
        for a in chunk:
            f = _frame_for(a, n)
            if f is None or not 0 <= f < n:
                continue
            jpg = panel(rd.read(f, f)[0], a.get("u"), a.get("v"))
            name = f"a{a['i']}.jpg"
            if image_dir is not None:
                Path(image_dir).mkdir(parents=True, exist_ok=True)
                (Path(image_dir) / name).write_bytes(jpg)
            files.append((name, jpg))
            content.append({"type": "text", "text": f"Screenshot for A{a['i']}:"})
            content.append({"type": "image_url", "image_url": {"url": f"file:{name}"}})
        content.append({"type": "text", "text": "Return the json now, one entry per action listed above."})
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]
        out.append(([a["i"] for a in chunk], msgs, files))
    return out


def estimate(msgs, n_actions):
    chars = len(SYSTEM) + sum(len(p["text"]) for p in msgs[1]["content"] if p["type"] == "text")
    imgs = sum(p["type"] == "image_url" for p in msgs[1]["content"])
    return {"in": int(chars / CHARS_PER_TOKEN) + imgs * IMG_TOKENS, "out": n_actions * OUT_TOKENS_PER_ACTION,
            "images": imgs}


def cost(tok_in, tok_out, provider="deepseek"):
    price = PROVIDERS[provider]["price"]
    if provider == "local":
        return {"per_token": 0.0, "note": "paid by GPU time instead"}
    if not price:
        return {"free_trial": 0.0}
    return {k: round(tok_in / 1e6 * p["in"] + tok_out / 1e6 * p["out"], 4) for k, p in price.items()}


def _inline(msgs, files):
    """Replace file: image references with base64 data URLs for sending."""
    data = dict(files)
    content = []
    for p in msgs[1]["content"]:
        if p["type"] == "image_url":
            b64 = base64.b64encode(data[p["image_url"]["url"][5:]]).decode()
            p = {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64}}
        content.append(p)
    return [msgs[0], {"role": "user", "content": content}]


def api_key(name):
    """The key from the environment, or on Windows from the user's saved variables (set after this program
    started). A pasted "Bearer " prefix is removed. Never printed or written."""
    key = os.environ.get(name)
    if not key and sys.platform == "win32":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
                key = winreg.QueryValueEx(k, name)[0]
        except OSError:
            key = None
    if not key:
        raise RuntimeError(f"set the {name} environment variable first")
    key = key.strip()
    return key[7:].strip() if key.lower().startswith("bearer ") else key


class _Rate:
    """Spaces request starts at most rpm per minute across all threads."""

    def __init__(self):
        self.lock, self.next = threading.Lock(), 0.0

    def wait(self, rpm):
        if not rpm:
            return
        with self.lock:
            now = time.monotonic()
            t = max(now, self.next)
            self.next = t + 60.0 / rpm
        time.sleep(max(0.0, t - now))


RATE = _Rate()


def parse_json(txt):
    """The JSON object in a model answer: plain, inside ``` fences, or with text around it."""
    txt = (txt or "").strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", txt, re.S)
    if m:
        txt = m.group(1).strip()
    try:
        return json.loads(txt)
    except json.JSONDecodeError:
        a, b = txt.find("{"), txt.rfind("}")
        if a >= 0 and b > a:
            return json.loads(txt[a:b + 1])
        raise


class Rejected(RuntimeError):
    """The provider refused this input (for example NVIDIA's content screening, HTTP 422). Not retried."""


def retry_wait(code, body, k):
    """Seconds to wait before retry k (0-based) after an HTTP error, or None if the error is not worth retrying."""
    if code == 503 and b"screening" in body:
        return min(60 * 2 ** k, 900)      # NVIDIA's image screening service is down: wait 1, 2, 4, 8, 15 min
    if code == 429:
        return 15 * (k + 1)               # over the rate cap despite the limiter (another client on the key?)
    if code in (500, 502, 503, 504):
        return 5 * 2 ** k
    return None


def post(messages, provider="deepseek", timeout=900, retries=None):
    """POST one chat request. Returns (parsed json, usage dict with seconds and finish_reason added).
    Raises Rejected for refused input, RuntimeError for other failures once retries are used up."""
    P = provider_conf(provider)
    retries = retries or P.get("retries", 4)
    key = api_key(P["key"])
    body = {"model": P["model"], "messages": messages, "stream": False, **P["body"]}
    req = urllib.request.Request(P["url"], data=json.dumps(body).encode(),
                                 headers={"Authorization": "Bearer " + key, "Content-Type": "application/json",
                                          "Accept": "application/json", "User-Agent": "psai-labeller/0.1"})
    for k in range(retries):
        RATE.wait(P["rpm"])
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                resp = json.loads(r.read().decode())
            choice = resp["choices"][0]
            usage = dict(resp.get("usage") or {}, seconds=round(time.time() - t0, 1),
                         finish_reason=choice.get("finish_reason"))
            return parse_json(choice["message"].get("content")), usage
        except urllib.error.HTTPError as e:
            body = e.read()[:300]
            if e.code == 422:
                raise Rejected(f"{provider} HTTP 422: {body!r}") from None
            wait = retry_wait(e.code, body, k)
            if wait is not None and k < retries - 1:
                time.sleep(wait)
                continue
            raise RuntimeError(f"{provider} HTTP {e.code}: {body!r}") from None
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, KeyError, IndexError):
            if k < retries - 1:
                time.sleep(5 * 2 ** k)
                continue
            raise


def send(msgs, files, provider="deepseek", timeout=900, retries=None):
    """Send one labelling request (images inlined). Returns (parsed json, usage dict). retries=None: the
    provider's own setting (NVIDIA: 6, so a screening outage is waited out for about 30 min)."""
    return post(_inline(msgs, files), provider, timeout, retries)


def ping(provider):
    """A tiny request with no task data: checks the address, model name and key."""
    msgs = [{"role": "system", "content": "Answer with json only."},
            {"role": "user", "content": 'Return exactly {"ok": true}'}]
    return post(msgs, provider, timeout=300, retries=1)


def validate(ans, ids, n_steps):
    """Keep well-formed entries for the requested actions; report what is missing."""
    good, problems = {}, []
    for e in (ans or {}).get("actions") or []:
        try:
            i = int(e["i"])
        except (KeyError, TypeError, ValueError):
            problems.append("entry without i")
            continue
        if i not in ids:
            problems.append(f"unknown action {i}")
            continue
        step = e.get("step")
        if step is not None and not (isinstance(step, int) and 1 <= step <= n_steps):
            step = None
        cmd = scrub(str(e.get("command") or "").strip())
        if not cmd or len(cmd.split()) > 20:
            problems.append(f"A{i}: bad command")
            continue
        paras = [scrub(str(p).strip()) for p in (e.get("paraphrases") or []) if str(p).strip()][:3]
        good[i] = {"step": step - 1 if step else None, "command": cmd, "target": scrub(str(e.get("target") or ""))[:200],
                   "paraphrases": paras, "useful": bool(e.get("useful", True))}
    missing = [i for i in ids if i not in good]
    if missing:
        problems.append(f"missing {len(missing)} actions")
    return good, problems


# ------------------------------------------------------------------ live checks (preflight on Modal, psai_label check)
def check_images(seed=0):
    """Two synthetic screenshots, each with a red ring on one side and a large two-digit number. A model that
    really sees images names both sides and both numbers; a guess passes with chance well under 1%."""
    from PIL import ImageDraw, ImageFont
    rng = np.random.default_rng(seed)
    sides = ["right", "left"] if rng.random() < 0.5 else ["left", "right"]
    nums = [int(n) for n in rng.choice(np.arange(12, 99), 2, replace=False)]
    font = ImageFont.load_default(size=80)
    out = []
    for side, n in zip(sides, nums):
        im = Image.new("RGB", (640, 360), (236, 238, 241))
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, 640, 28], fill=(52, 58, 70))                     # a title bar, like a window
        for k in range(4):                                                  # some grey "buttons"
            d.rectangle([30 + 150 * k, 290, 150 + 150 * k, 330], fill=(200, 204, 210))
        cx = 140 if side == "left" else 500
        d.ellipse([cx - 45, 110, cx + 45, 200], outline=(230, 20, 20), width=8)
        d.text((280, 110), str(n), fill=(20, 20, 20), font=font)
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=88)
        out.append((side, n, buf.getvalue()))
    return out


def vision_check(provider, seed=0, timeout=900):
    """Does the provider's model see images? One request, two images. Returns a dict with ok, expected, answer."""
    imgs = check_images(seed)
    content = [{"type": "text", "text": "Two screenshots follow, A then B."}]
    files = []
    for name, (side, n, jpg) in zip("AB", imgs):
        content += [{"type": "text", "text": f"Screenshot {name}:"},
                    {"type": "image_url", "image_url": {"url": f"file:{name}.jpg"}}]
        files.append((f"{name}.jpg", jpg))
    content.append({"type": "text", "text": 'For each screenshot: is the red ring in the left or the right half, and '
                    'what is the large number? Answer json only: {"A": {"side": "left|right", "number": 0}, '
                    '"B": {"side": "left|right", "number": 0}}'})
    msgs = [{"role": "system", "content": "You read screenshots carefully. Answer with json only."},
            {"role": "user", "content": content}]
    t0 = time.time()
    try:
        ans, usage = send(msgs, files, provider, timeout=timeout, retries=2)
    except Exception as e:  # report, do not raise: preflight shows the reason
        return {"ok": False, "error": f"{type(e).__name__}: {str(e)[:300]}", "seconds": round(time.time() - t0, 1)}
    want = {k: {"side": s, "number": n} for k, (s, n, _) in zip("AB", imgs)}
    got = {}
    for k in "AB":
        e = (ans or {}).get(k) or {}
        try:
            got[k] = {"side": str(e.get("side", "")).lower().strip(), "number": int(e.get("number"))}
        except (TypeError, ValueError):
            got[k] = {"side": str(e.get("side", "")).lower().strip(), "number": None}
    return {"ok": got == want, "expected": want, "answer": got, "seconds": usage.get("seconds"),
            "tokens_in": usage.get("prompt_tokens"), "tokens_out": usage.get("completion_tokens")}


def label_check(root, provider, tid=None, timeout=900):
    """Send the first labelling request of one real encoded task and check what comes back: how many of its
    actions got a valid label, the problems, and a few of the commands. Nothing is cached or applied."""
    root = Path(root)
    if tid is None:
        with (root / "manifest.jsonl").open(encoding="utf-8") as f:
            for row in map(json.loads, f):
                if row.get("excluded") or not (row["actions"] and row["aligned"] and row["encoded"]):
                    continue
                if not (root / "tasks" / row["id"] / "video.mp4").is_file():
                    continue
                t = json.loads((root / "tasks" / row["id"] / "task.json").read_text(encoding="utf-8"))
                if eligible_actions(t):
                    tid = row["id"]
                    break
    if tid is None:
        return {"ok": False, "error": "no encoded task eligible for labelling yet"}
    t = json.loads((root / "tasks" / tid / "task.json").read_text(encoding="utf-8"))
    acts, msgs, files = build_requests(root, tid)[0]
    t0 = time.time()
    try:
        ans, usage = send(msgs, files, provider, timeout=timeout, retries=2)
    except Exception as e:
        return {"ok": False, "task": tid, "error": f"{type(e).__name__}: {str(e)[:300]}",
                "seconds": round(time.time() - t0, 1)}
    good, probs = validate(ans, acts, len(t["steps"]))
    cover = len(good) / len(acts) if acts else 0.0
    return {"ok": cover >= 0.9 and usage.get("finish_reason") != "length", "task": tid, "actions": len(acts),
            "images": len(files), "valid": len(good), "coverage": round(cover, 3), "problems": probs[:6],
            "finish_reason": usage.get("finish_reason"), "seconds": usage.get("seconds"),
            "tokens_in": usage.get("prompt_tokens"), "tokens_out": usage.get("completion_tokens"),
            "sample": [{"action": i, "command": g["command"], "target": g["target"]} for i, g in list(good.items())[:4]]}
