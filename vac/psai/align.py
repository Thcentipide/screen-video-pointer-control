"""Find the clock offset between a PSAI event log and its video.

The pointer is drawn into the video, so at the right offset the picture changes in a small box around the
logged pointer position whenever the log says the pointer moved. For each candidate offset (one-frame steps)
we compare the change near the logged pointer with the change in a box half a screen away.
Convention: t_event = t_video + t_start + offset, so t_video = t_event - t_start - offset.
"""
import av
import numpy as np

W, H = 480, 270
FPS = 30


def sampled_diffs(path, max_samples):
    """Decode a video once at small size; keep |frame[i+1] - frame[i]| (uint8) for about max_samples values of i."""
    with av.open(str(path)) as c:
        st = c.streams.video[0]
        st.codec_context.thread_type = "AUTO"
        n = st.frames
        if not n and st.duration:
            n = int(float(st.duration * st.time_base) * FPS)
        step = max(1, ((n or 0) - 1) // max_samples)
        times, diffs, prev = [], {}, None
        for i, f in enumerate(c.decode(st)):
            times.append(float(f.pts * st.time_base))
            g = f.to_ndarray(width=W, height=H, format="gray").astype(np.int16)
            if prev is not None and (i - 1) % step == 0:
                diffs[i - 1] = np.abs(g - prev).astype(np.uint8)
            prev = g
    return np.asarray(times), diffs


def find_offset(path, moves, t_start, screen_w=1920, screen_h=1080, max_ms=1500, max_samples=1500, half=8,
                min_px=4, still=1.0):
    """moves: list of (t_event, x, y) pointer positions (moves, clicks, scrolls). Returns offset_ms and diagnostics.

    Score for an offset = hit rate: among sampled frame pairs where the rest of the screen is nearly still
    (mean change < `still`) and the log says the pointer moved at least `min_px` screen pixels, the share where
    the box around the logged pointer changed clearly more than the screen as a whole. A ratio of mean changes
    was tried first and was misled by page loads that coincide with pointer motion.
    """
    times, diffs = sampled_diffs(path, max_samples)
    out = {"offset_ms": 0, "score": None, "score_at_0": None, "used": 0, "frames": len(times)}
    if len(diffs) < 10 or len(moves) < 20:
        return out
    sx, sy = W / screen_w, H / screen_h
    keys = [i for i in sorted(diffs) if diffs[i].mean() < still]
    gmean = {i: float(diffs[i].mean()) for i in keys}
    mt = np.array([m[0] for m in moves])
    mxy = np.array([[m[1], m[2]] for m in moves], dtype=np.float64)

    def pos(te):
        return mxy[max(int(np.searchsorted(mt, te, side="right")) - 1, 0)]

    curve = {}
    kmax = int(round(max_ms / 1000 * FPS))
    for k in range(-kmax, kmax + 1):
        off = k / FPS
        hits = n = 0
        for i in keys:
            p0, p1 = pos(times[i] + t_start + off), pos(times[i + 1] + t_start + off)
            if np.hypot(*(p1 - p0)) < min_px:
                continue
            x, y = int(p1[0] * sx), int(p1[1] * sy)
            if not (0 <= x < W and 0 <= y < H):
                continue
            near = float(diffs[i][max(0, y - half):y + half, max(0, x - half):x + half].mean())
            n += 1
            hits += near > 3 * gmean[i] + 0.5
        if n >= 15:
            curve[k] = (hits / n, n)
    if not curve:
        return out
    best = max(curve, key=lambda k: curve[k][0])
    far = [v[0] for k, v in curve.items() if abs(k - best) > 3]
    return {"offset_ms": round(best * 1000 / FPS, 1), "score": round(curve[best][0], 3),
            "score_at_0": round(curve[0][0], 3) if 0 in curve else None,
            "best_far": round(max(far), 3) if far else None, "used": curve[best][1], "frames": len(times),
            "edge": abs(best) == kmax}
