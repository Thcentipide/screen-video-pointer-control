"""Time the other two training jobs on the 4 GB RTX 3050: the action head (controller) and a LoRA
fine-tune of a Qwen3-0.6B-shaped language model. Random weights for the language model (shape stand-in,
nothing downloaded); the real ViT-B eye for the controller's inputs.

A. Controller: frozen ViT-B encodes a 4-frame 480x272 overview + 4-frame 160 crop (no grad), the
   replay benchmark's head (goal tokens attend to the visual tokens, then a 3x1024 MLP) trains on top.
B. SLM: 28 Qwen3-0.6B-shaped layers, frozen bf16 base, rank-16 LoRA on every linear layer, a trainable
   projection from eye tokens into the model, per-layer checkpointing; sequence = visual + text tokens.

Run: .venv/Scripts/python.exe -I bench/stack_train_cost.py
"""
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))
from vac.levjepa import Encoder  # noqa: E402
from replay import LB, Head  # noqa: E402

DEV = "cuda"


def timed(fn, reps=5):
    fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / reps * 1000


class LoRA(nn.Module):
    def __init__(self, base: nn.Linear, r=16):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.a = nn.Parameter(torch.randn(r, base.in_features, device=DEV) * 0.01)
        self.b = nn.Parameter(torch.zeros(base.out_features, r, device=DEV))

    def forward(self, x):
        return self.base(x) + (x @ self.a.to(x.dtype).t()) @ self.b.to(x.dtype).t()


def add_lora(m: nn.Module):
    for name, child in m.named_children():
        if isinstance(child, nn.Linear):
            setattr(m, name, LoRA(child))
        else:
            add_lora(child)


def controller(results):
    blob = torch.load(ROOT / "weights/levjepa_vit-b.pt", map_location="cpu", weights_only=True)
    eye = Encoder("B")
    eye.load_state_dict(blob["ema"], strict=True)
    eye = eye.to(DEV, torch.float16).eval().requires_grad_(False)
    del blob
    head = Head(768).to(DEV).train()
    n_head = sum(p.numel() for p in head.parameters())
    opt = torch.optim.AdamW(head.parameters(), lr=1e-4, fused=True)
    for B in (8, 32):
        ov = torch.rand(B, 3, 4, 272, 480, device=DEV, dtype=torch.float16)
        cr = torch.rand(B, 3, 4, 160, 160, device=DEV, dtype=torch.float16)
        goal = torch.randn(B, 4, 1024, device=DEV)
        cur = torch.randn(B, 8, device=DEV)
        with torch.no_grad():
            vis_fixed = torch.cat([eye(ov), eye(cr)], 1)

        def eye_fwd():
            with torch.no_grad():
                return torch.cat([eye(ov), eye(cr)], 1)

        def head_step(vis):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = head(vis, goal, cur).float().pow(2).mean()
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)

        torch.cuda.reset_peak_memory_stats()
        e = timed(eye_fwd)
        h = timed(lambda: head_step(vis_fixed))
        row = dict(job="controller", head_params_m=round(n_head / 1e6, 1), batch=B,
                   eye_fwd_ms_per_sample=round(e / B, 1), head_step_ms_per_sample=round(h / B, 2),
                   peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
        print(row, flush=True)
        results.append(row)
        del ov, cr, vis_fixed
    del eye, head, opt
    torch.cuda.empty_cache()


def slm(results, vis_tok=256, txt_tok=64):
    torch.set_default_dtype(torch.bfloat16)
    with torch.device(DEV):
        layers = nn.ModuleList([LB(1024, 16, 8, 128, 3072) for _ in range(28)])
    torch.set_default_dtype(torch.float32)
    layers.requires_grad_(False)
    add_lora(layers)
    proj = nn.Sequential(nn.Linear(768, 1024), nn.GELU(), nn.Linear(1024, 1024)).to(DEV)
    readout = nn.Linear(1024, 1024).to(DEV)
    params = [p for p in list(layers.parameters()) + list(proj.parameters()) + list(readout.parameters())
              if p.requires_grad]
    base = sum(p.numel() for p in layers.parameters() if not p.requires_grad)
    opt = torch.optim.AdamW(params, lr=1e-4, fused=True)
    for B in (4, 8, 16):
        vis = torch.randn(B, vis_tok, 768, device=DEV)
        txt = torch.randn(B, txt_tok, 1024, device=DEV, dtype=torch.bfloat16)

        def step():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                x = torch.cat([proj(vis).to(torch.bfloat16), txt], 1)
                for l in layers:
                    x = checkpoint(l, x, use_reentrant=False)
                loss = readout(x[:, -1]).float().pow(2).mean()
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t = timed(step)
        tok = B * (vis_tok + txt_tok)
        row = dict(job="slm_lora", base_params_m=round(base / 1e6), trainable_m=round(sum(p.numel() for p in params) / 1e6, 1),
                   batch=B, seq=vis_tok + txt_tok, ms_per_sample=round(t / B, 1),
                   tokens_per_s=round(tok / t * 1000), peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
        print(row, flush=True)
        results.append(row)


def main():
    results = []
    controller(results)
    slm(results)
    out = ROOT / "results" / f"stack_train_cost_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.write_text(json.dumps(results, indent=1))
    print("saved", out)


if __name__ == "__main__":
    main()
