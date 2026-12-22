"""Time fine-tuning steps of the LeVJEPA ViT-B eye on the 4 GB RTX 3050.

One training sample = an overview clip (4 frames, 480x272) plus a cursor crop clip (4 frames, 160x160),
encoded whole-clip with the block-causal mask, exactly as in vac/levjepa.Encoder.forward.
Measures, per batch size: student forward+backward (with and without per-block activation
checkpointing), a no-grad teacher forward (for JEPA targets), the AdamW step, and peak GPU memory.
Weights are the real converted ViT-B checkpoint, trained in fp32 master weights under bf16 autocast.

Run: .venv/Scripts/python.exe -I bench/train_cost.py
"""
import json
import sys
import time
from pathlib import Path

import torch
from torch.utils.checkpoint import checkpoint

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vac.levjepa import Encoder  # noqa: E402

DEV = "cuda"
OVERVIEW = (272, 480)
CROP = (160, 160)
FRAMES = 4


def encode(enc: Encoder, video: torch.Tensor, ckpt: bool) -> torch.Tensor:
    """Same maths as Encoder.forward, with optional checkpointing around each block."""
    video = (video - enc.mean) / enc.std
    B, _, T, H, W = video.shape
    h, w = H // 16, W // 16
    x = enc.patch_embed(video)
    x = torch.cat([enc.cls_token.expand(B, -1, -1).to(x.dtype), x], 1)
    frame = torch.arange(T, device=x.device).repeat_interleave(h * w)
    n = frame.numel()
    mask = torch.zeros(n + 1, n + 1, dtype=torch.bool, device=x.device)
    mask[0] = True
    mask[1:, 1:] = frame[:, None] >= frame[None, :]
    tab = enc.tables(*enc.grid(torch.arange(T, device=x.device), h, w), x.dtype, 1)
    for blk in enc.blocks:
        if ckpt:
            x = checkpoint(lambda y, b=blk: b(y, tab, 1, None, mask)[0], x, use_reentrant=False)
        else:
            x, _ = blk(x, tab, 1, None, mask)
    return enc.norm(x)


def timed(fn, reps):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / reps * 1000


def main():
    blob = torch.load(ROOT / "weights/levjepa_vit-b.pt", map_location="cpu", weights_only=True)
    student = Encoder("B")
    student.load_state_dict(blob["ema"], strict=True)
    student = student.to(DEV).train()
    teacher = Encoder("B")
    teacher.load_state_dict(blob["ema"], strict=True)
    teacher = teacher.to(DEV, torch.bfloat16).eval().requires_grad_(False)
    del blob
    opt = torch.optim.AdamW(student.parameters(), lr=1e-5, fused=True)
    head = torch.nn.Linear(768, 768, device=DEV)  # stands in for the small per-patch heads

    results = []
    for ckpt in (True, False):
        for B in (1, 2, 4, 8):
            ov = torch.rand(B, 3, FRAMES, *OVERVIEW, device=DEV)
            cr = torch.rand(B, 3, FRAMES, *CROP, device=DEV)

            def train_step():
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = head(encode(student, ov, ckpt)).float().pow(2).mean()
                    loss = loss + head(encode(student, cr, ckpt)).float().pow(2).mean()
                loss.backward()

            def teacher_step():
                with torch.no_grad():
                    teacher(ov.bfloat16(), grid="raw")
                    teacher(cr.bfloat16(), grid="raw")

            def opt_step():
                opt.step()
                opt.zero_grad(set_to_none=False)

            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            try:
                train_step()  # warm-up; also creates gradients
                opt_step()   # creates optimiser state
                fb = timed(train_step, 5)
                te = timed(teacher_step, 5)
                op = timed(opt_step, 5)
                peak = torch.cuda.max_memory_allocated() / 2**30
                row = dict(ckpt=ckpt, batch=B, fwd_bwd_ms=round(fb, 1), teacher_ms=round(te, 1),
                           adamw_ms=round(op, 1), peak_gb=round(peak, 2),
                           ms_per_sample=round((fb + te) / B, 1))
            except torch.OutOfMemoryError:
                row = dict(ckpt=ckpt, batch=B, oom=True)
            opt.zero_grad(set_to_none=True)
            del ov, cr
            torch.cuda.empty_cache()
            print(row, flush=True)
            results.append(row)

    out = ROOT / "results" / f"train_cost_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.write_text(json.dumps(dict(overview=OVERVIEW, crop=CROP, frames=FRAMES, rows=results), indent=1))
    print("saved", out)


if __name__ == "__main__":
    main()
