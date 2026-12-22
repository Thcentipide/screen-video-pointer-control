"""Train one controller.

    python train.py --name intact_sadl --method intact_sadl --steps 4000

Methods
    imitate       copy the expert only: same network, no world model
    intact        INTACT: copy the expert + predict the next state + explain each change
    intact_sadl   INTACT with the SADL anti-collapse loss
"""

from __future__ import annotations

import argparse
import copy
import ctypes
import json
import math
import time
from pathlib import Path

import torch

from .data import Batches
from .evaluate import summarise, table, test_worlds
from .model import Config, Controller, save
from .policy import practise, run_model
from .screen import TASKS

METHODS = {
    "imitate": dict(forward=0.0, sigreg=0.0, sadl=0.0, local=0.0),
    "intact": dict(sadl=0.0),
    "intact_sadl": dict(),
}


def free_memory_gb() -> float:
    """How much more memory Windows can hand out to any program."""
    class Status(ctypes.Structure):
        _fields_ = [("size", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
            (n, ctypes.c_ulonglong) for n in ("ram", "ram_free", "commit", "commit_free", "v", "v_free", "x")]
    s = Status(size=ctypes.sizeof(Status))
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
    return s.commit_free / 2**30


def wait_for_memory(step, low=0.5, enough=1.5, minutes=60):
    """Other apps may need the memory more. Give some back, wait, and carry on when there is room again."""
    if free_memory_gb() >= low:
        return
    torch.cuda.empty_cache()
    print(f"paused at step {step}: the computer is nearly out of memory", flush=True)
    for _ in range(minutes * 6):
        time.sleep(10)
        if free_memory_gb() >= enough:
            print("carrying on", flush=True)
            return
    raise RuntimeError(f"gave up at step {step} after {minutes} minutes without memory; continue with --resume")


def steady(step, job):
    """Run a job that needs extra memory. If there is none, wait and start the job again from scratch."""
    while True:
        wait_for_memory(step, low=0.9)
        try:
            return job()
        except (MemoryError, torch.OutOfMemoryError):
            print(f"ran out of memory at step {step}, trying again", flush=True)
            time.sleep(20)


def score(model, n, looks=(False, True)):
    return {("unseen looks" if u else "seen looks"): {t: summarise(run_model(model, test_worlds(t, u, n)))
                                                      for t in TASKS} for u in looks}


@torch.no_grad()
def average(slow, model, step):
    """slow is a running average of the weights over roughly the last 500 steps."""
    keep = min(0.998, step / (step + 10))
    for a, b in zip(slow.state_dict().values(), model.state_dict().values()):
        a.lerp_(b, 1 - keep) if a.is_floating_point() else a.copy_(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--method", choices=METHODS, required=True)
    ap.add_argument("--memory", action="store_true")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seq", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--final-n", type=int, default=300)
    ap.add_argument("--resume", action="store_true", help="continue a run that was cut off")
    ap.add_argument("--practise-from", type=int, default=400, help="step at which it starts on its own mistakes")
    ap.add_argument("--practise-every", type=int, default=200)
    ap.add_argument("--practise-n", type=int, default=192)
    a = ap.parse_args()

    out = Path("runs") / a.name
    out.mkdir(parents=True, exist_ok=a.resume)
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    config = Config(seq=a.seq, memory=a.memory, **METHODS[a.method])
    model = Controller(config).cuda().train()
    slow = copy.deepcopy(model).eval().requires_grad_(False)  # averaged weights: these drive, get scored, get saved
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{a.name}: {n_params / 1e6:.1f}M parameters", flush=True)
    if not a.resume:
        (out / "args.json").write_text(json.dumps(vars(a) | {"parameters": n_params, "config": vars(config)}, indent=1))

    decay = [p for p in model.parameters() if p.ndim > 1]
    rest = [p for p in model.parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([dict(params=decay, weight_decay=1e-3), dict(params=rest, weight_decay=0.0)],
                            lr=a.lr, fused=True)
    warm = 200
    rate = lambda s: min(1, (s + 1) / warm) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * s / a.steps)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, rate)

    begin, own = 0, []
    if a.resume:
        blob = torch.load(out / "state.pt", map_location="cuda", weights_only=True)
        model.load_state_dict(blob["model"]), slow.load_state_dict(blob["slow"])
        opt.load_state_dict(blob["opt"]), sched.load_state_dict(blob["sched"])
        begin, own = blob["step"], [(s, x.cpu().numpy()) for s, x in blob["own"]]
        print(f"continuing from step {begin}", flush=True)
        rows = (out / "log.jsonl").read_text().splitlines()  # forget what came after the saved state
        (out / "log.jsonl").write_text("".join(r + "\n" for r in rows if json.loads(r)["step"] <= begin))

    def keep(step):
        """Everything needed to continue; written to one side first so a crash cannot spoil the last good copy."""
        save(slow, out / "model.pt", step=step)
        torch.save(dict(model=model.state_dict(), slow=slow.state_dict(), opt=opt.state_dict(), step=step,
                        sched=sched.state_dict(), own=[(s, torch.from_numpy(x)) for s, x in data.own]), out / "state.tmp")
        (out / "state.tmp").replace(out / "state.pt")

    data = Batches(a.batch, a.seq, a.steps - begin, a.workers, seed=a.seed * 100_000_000, start=begin)
    data.own = own
    log = (out / "log.jsonl").open("a")
    began, waited = time.time(), 0.0
    try:
        t0 = time.time()
        for step, arrays in enumerate(data, begin + 1):
            waited += time.time() - t0
            batch = {k: torch.from_numpy(v).cuda() for k, v in arrays.items()}
            with torch.autocast("cuda", torch.bfloat16):
                loss, parts = model.losses(batch)
            if not torch.isfinite(loss):
                raise RuntimeError(f"loss is {loss.item()} at step {step}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            average(slow, model, step)
            if step >= a.practise_from and step % a.practise_every == 0 and step < a.steps:
                first = 500_000_000 + a.seed * 100_000_000 + step * 1000
                data.own += steady(step, lambda: practise(slow, range(first, first + a.practise_n)))
            if step % 50 == 0 or step == 1:
                row = {"step": step, "minutes": round((time.time() - began) / 60, 2),
                       "waiting_for_data": round(waited / (time.time() - began), 3),
                       "gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2), "grad": norm.item(),
                       **{k: round(v.item(), 4) for k, v in parts.items()}}
                log.write(json.dumps(row) + "\n")
                log.flush()
                if step % 200 == 0 or step == 1:
                    print(" ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()),
                          flush=True)
            if a.eval_every and step % a.eval_every == 0 and step < a.steps:
                quick = steady(step, lambda: score(slow, 60, looks=(False,)))
                print(table(quick), flush=True)
                log.write(json.dumps({"step": step, "eval": quick}) + "\n")
            if step % 250 == 0 and step < a.steps:
                keep(step)
            if step % 10 == 0:
                wait_for_memory(step)
            t0 = time.time()
        keep(a.steps)
    finally:
        data.close()
    final = steady(a.steps, lambda: score(slow, a.final_n))
    (out / "eval.json").write_text(json.dumps(final, indent=1))
    (out / "state.pt").unlink(missing_ok=True)
    print(table(final), flush=True)
    print(f"finished in {(time.time() - began) / 60:.1f} minutes", flush=True)
