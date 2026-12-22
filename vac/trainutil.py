"""Shared training plumbing for tools/train_*.py.

- one GPU, or several with torchrun (DistributedDataParallel; each rank draws its own random samples)
- bf16 autocast, gradient clipping, and a finite-loss guard (a non-finite loss on any rank skips the step on all)
- warm-up then cosine learning rate
- logging to stdout and runs/<run>/log.jsonl, checkpoints with resume
- --overfit N: train on one fixed batch for N steps (the laptop check before any rented time)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist

ROOT = Path(__file__).resolve().parents[1]


def common_args(p: argparse.ArgumentParser, steps=20000, batch=16, lr=3e-4, workers=6):
    p.add_argument("--run", required=True, help="output folder name under runs/")
    p.add_argument("--data", type=Path, default=ROOT / "data" / "psai_built")
    p.add_argument("--steps", type=int, default=steps)
    p.add_argument("--batch", type=int, default=batch, help="per GPU")
    p.add_argument("--lr", type=float, default=lr)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--workers", type=int, default=workers, help="loader processes per GPU")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--resume", action="store_true", help="continue from runs/<run>/last.pt")
    p.add_argument("--overfit", type=int, default=0, help="train N steps on one fixed batch, then stop")
    p.add_argument("--ckpt", action=argparse.BooleanOptionalAction, default=True,
                   help="activation checkpointing (saves memory; off is faster on big GPUs)")
    return p


STOPPED = 3   # exit code of a training script stopped on request; train_all.sh then stops instead of going on
_DICTS = {}


def control_flag(keys):
    """On Modal: is any of these keys set in the control Dict named by VAC_CONTROL_DICT? False elsewhere or on error."""
    name = os.environ.get("VAC_CONTROL_DICT")
    if not name:
        return False
    try:
        import modal
        d = _DICTS.get(name) or _DICTS.setdefault(name, modal.Dict.from_name(name))
        return any(bool(d.get(k, False)) for k in keys)
    except Exception:  # control store unreachable: keep training
        return False


class Trainer:
    def __init__(self, args):
        self.a = args
        self.world = int(os.environ.get("WORLD_SIZE", 1))
        self.rank = int(os.environ.get("RANK", 0))
        self.local = int(os.environ.get("LOCAL_RANK", 0))
        if self.world > 1:
            dist.init_process_group("nccl")
        self.dev = torch.device("cuda", self.local) if torch.cuda.is_available() else torch.device("cpu")
        if self.dev.type == "cuda":
            torch.cuda.set_device(self.dev)
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        torch.manual_seed(args.seed * 1000 + self.rank)
        self.out = ROOT / "runs" / args.run
        if self.main:
            self.out.mkdir(parents=True, exist_ok=True)
            (self.out / "args.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=1))
        self.skipped = 0
        self.t0 = time.time()

    @property
    def main(self):
        return self.rank == 0

    def data_seed(self):
        """Each rank draws different random samples."""
        return self.a.seed * 100003 + self.rank * 7919

    def wrap(self, module):
        if self.world > 1:
            return torch.nn.parallel.DistributedDataParallel(module, device_ids=[self.local])
        return module

    def loader(self, ds, batch=None, workers=None, collate=None):
        w = self.a.workers if workers is None else workers
        return torch.utils.data.DataLoader(
            ds, batch_size=batch or self.a.batch, num_workers=w, pin_memory=self.dev.type == "cuda",
            persistent_workers=w > 0, prefetch_factor=4 if w > 0 else None, drop_last=True, collate_fn=collate)

    def batches(self, loader):
        """Endless stream of batches moved to the GPU; with --overfit, the same first batch every time."""
        if self.a.overfit:
            b = self.to(next(iter(loader)))
            while True:
                yield b
        while True:
            for b in loader:
                yield self.to(b)

    def to(self, b):
        if isinstance(b, dict):
            return {k: self.to(v) for k, v in b.items()}
        if isinstance(b, torch.Tensor):
            return b.to(self.dev, non_blocking=True)
        return b

    def autocast(self):
        return torch.autocast(self.dev.type, dtype=torch.bfloat16, enabled=self.dev.type == "cuda")

    def lr_at(self, step, base=None):
        base = self.a.lr if base is None else base
        total = self.a.overfit or self.a.steps
        warm = 0 if self.a.overfit else min(self.a.warmup, total // 10)
        if step < warm:
            return base * (step + 1) / warm
        x = (step - warm) / max(total - warm, 1)
        return base * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(x, 1.0))))

    def set_lr(self, opt, step):
        for g in opt.param_groups:
            g["lr"] = self.lr_at(step, g.get("base_lr", self.a.lr))

    def step(self, loss, opt, params, clip=1.0):
        """Backward, finite check on every rank, clip, update. Returns the gradient norm, or None if skipped."""
        ok = torch.isfinite(loss.detach()).float()
        if self.world > 1:
            dist.all_reduce(ok, op=dist.ReduceOp.MIN)
        if ok.item() < 1:
            opt.zero_grad(set_to_none=True)
            self.skipped += 1
            return None
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(params, clip)
        if not torch.isfinite(gn):
            opt.zero_grad(set_to_none=True)
            self.skipped += 1
            return None
        opt.step()
        opt.zero_grad(set_to_none=True)
        return float(gn)

    def mean(self, x: float) -> float:
        """Average a number over ranks."""
        if self.world == 1:
            return x
        t = torch.tensor([x], device=self.dev, dtype=torch.float64)
        dist.all_reduce(t)
        return float(t.item() / self.world)

    def mean_dict(self, m: dict) -> dict:
        """Average a dict of numbers over ranks. A key a rank lacks, or holds as NaN, is left out of that key's mean
        on that rank (so ranks may report different keys without the collective calls getting out of step)."""
        local = {k: float(v) for k, v in m.items()}
        if self.world == 1:
            return {k: v for k, v in local.items() if math.isfinite(v)}
        keys = [None] * self.world
        dist.all_gather_object(keys, sorted(local))
        allk = sorted(set().union(*keys))
        t = torch.zeros(len(allk), 2, device=self.dev, dtype=torch.float64)
        for i, k in enumerate(allk):
            v = local.get(k, float("nan"))
            if math.isfinite(v):
                t[i, 0], t[i, 1] = v, 1.0
        dist.all_reduce(t)
        return {k: float(t[i, 0] / t[i, 1]) for i, k in enumerate(allk) if t[i, 1] > 0}

    def log(self, step, **m):
        if not self.main:
            return
        m = {"step": step, "time_h": round((time.time() - self.t0) / 3600, 3), "skipped": self.skipped, **m}
        with open(self.out / "log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(m) + "\n")
        print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in m.items()), flush=True)

    def save(self, name, **state):
        if not self.main:
            return
        p = self.out / name
        torch.save(state, p.with_suffix(".tmp"))
        p.with_suffix(".tmp").replace(p)

    def stop_requested(self, step, every=10):
        """True once a stop was asked for: the file runs/<run>/STOP, or (on Modal) the control Dict's "stop:train"
        or "stop:<run>" flag. Rank 0 checks every `every` steps and shares the answer, so all ranks stop together."""
        if step % every:
            return False
        flag = 0.0
        if self.main:
            flag = float((self.out / "STOP").exists() or control_flag(("stop:train", f"stop:{self.a.run}")))
        if self.world > 1:
            t = torch.tensor([flag], device=self.dev)
            dist.broadcast(t, 0)
            flag = float(t.item())
        if flag:
            self.log(step, stopped_on_request=1)
        return bool(flag)

    def load_last(self):
        p = self.out / "last.pt"
        if self.a.resume and p.exists():
            return torch.load(p, map_location="cpu", weights_only=True)
        return None

    def done(self):
        if self.world > 1:
            dist.barrier()
            dist.destroy_process_group()


def unwrap(m):
    return m.module if hasattr(m, "module") else m


def param_groups(named, lr, wd=0.05):
    """AdamW groups: no weight decay on biases, norms and learned tokens."""
    decay, no = [], []
    for n, p in named:
        if not p.requires_grad:
            continue
        (no if p.ndim < 2 or n.endswith((".bias", "token", "query", "queries")) else decay).append(p)
    return [{"params": decay, "weight_decay": wd, "base_lr": lr, "lr": lr},
            {"params": no, "weight_decay": 0.0, "base_lr": lr, "lr": lr}]
