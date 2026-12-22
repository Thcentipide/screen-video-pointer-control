"""Stage B: train the controller on a frozen eye. See docs/training.md.

  imitate   windows of T ticks (about 0.8 s) around PSAI pointer actions mixed with simulator episodes from the
            scripted expert (with DART noise). Learns the next pointer step and button state.
  dagger    closed-loop rounds in the simulator: the controller drives, the expert labels every state it visits,
            the labelled episodes join the training mix (PSAI and fresh expert windows stay in it). The expert's
            share of the driving (beta) halves each round.
Both report closed-loop success per simulator task kind on fixed held-out worlds.

Laptop check:  python -I tools/train_controller.py imitate --run ctl_overfit --overfit 150 --batch 2 --ticks 8 --workers 0
               python -I tools/train_controller.py dagger --run ctl_dag_test --init runs/ctl_overfit/controller.pt \\
                      --rounds 1 --episodes 8 --round-steps 20 --batch 2 --ticks 8 --workers 0 --eval-per-kind 2
Rented GPUs:   torchrun --nproc_per_node=8 tools/train_controller.py imitate --run ctl1 --eye runs/eye1/eye.pt
               torchrun --nproc_per_node=8 tools/train_controller.py dagger --run ctl2 --eye runs/eye1/eye.pt \\
                      --init runs/ctl1/controller.pt
Output: runs/<run>/controller.pt, last.pt, log.jsonl
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vac.controller import Controller, losses, to_pixels  # noqa: E402
from vac.eye import EyeStream, crop_tokens, eye_autocast, load_frozen, stream_features  # noqa: E402
from vac.psai.dataset import HIST, LEAD, ControlWindows  # noqa: E402
from vac.psai.video import crop  # noqa: E402
from vac.sim import (FPS, KINDS, MAX_TICKS, Expert, H, LiveView, SimWindows, SimWorld, W,  # noqa: E402
                     event_features)
from vac.trainutil import STOPPED, Trainer, common_args, param_groups, unwrap  # noqa: E402

EVAL_SEED = 900_000_000
POOL = ThreadPoolExecutor(min(16, os.cpu_count() or 4))   # rendering and resizing release the GIL


class Mix(torch.utils.data.Dataset):
    """Draw each sample from one of several datasets with fixed shares; PSAI windows get an empty drawing path."""

    def __init__(self, parts, length, seed, names=("psai", "sim", "dagger")):
        keep = [i for i, (d, p) in enumerate(parts) if d is not None and p > 0]
        self.ds = [parts[i][0] for i in keep]
        self.names = [names[i] if i < len(names) else f"part{i}" for i in keep]
        self.p = np.array([parts[i][1] for i in keep], np.float64)
        self.p /= self.p.sum()
        self.length, self.seed = length, seed

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        k = np.random.default_rng((self.seed, i, 99)).choice(len(self.ds), p=self.p)
        t0 = time.perf_counter()
        x = self.ds[k][i]
        if "path" not in x:
            x["path"] = torch.zeros(16, 2)
            x["path_mask"] = torch.zeros(16, dtype=torch.bool)
        x["load_s"] = time.perf_counter() - t0          # how long this window took to build, in its loader process
        x["src"] = int(k)
        return x


def window_features(eye, b, T):
    """Frozen-eye tokens for every tick of a batch of windows, plus the goal crop's tokens, in bf16 for the
    controller. The eye streams the window's LEAD + T frames, each encoded once, as the live loop runs it
    (vac.eye.EyeStream); the LEAD lead-in frames let the stream settle before the first tick. Run under
    eye_autocast()."""
    assert b["frames"].shape[1] == T + LEAD, (b["frames"].shape, T, LEAD)
    f = stream_features(eye, b["frames"], b["crop"], b["change"], b["age"], skip=LEAD, dtype=torch.bfloat16)
    return f["ov"], f["cr"], crop_tokens(eye, b["goal_crop"]).to(torch.bfloat16)


def forward(tr, ctl, eye, b, T, look_drop, gen):
    with torch.no_grad(), eye_autocast(tr.dev):
        ov, cr, gtok = window_features(eye, b, T)
    drop = torch.rand(b["goal_type"].shape[0], generator=gen).to(tr.dev) < look_drop
    with tr.autocast():
        out, _ = ctl(ov, cr, drop, b["goal_type"], b["goal"], b["path"], b["path_mask"], b["ptr"], b["btn"],
                     b["events"], b["events_mask"], goal_tokens=gtok)
    return losses(out, b)


@torch.no_grad()
def rollout(tr, eye, ctl, seeds, kinds, beta, rng, extra=12):
    """Run worlds in lockstep. Each tick the expert labels the state; the controller's action is executed, or the
    expert's with probability beta. Returns one episode dict per world."""
    ctl = unwrap(ctl)
    ctl.eval()
    worlds = [SimWorld(int(s), k) for s, k in zip(seeds, kinds)]
    experts = [Expert(np.random.default_rng(int(s) + 1)) for s in seeds]
    views = [LiveView() for _ in worlds]
    n = len(worlds)
    goals = [w.goal() for w in worlds]
    gt = torch.tensor([g[0] for g in goals], device=tr.dev)
    gv = torch.from_numpy(np.stack([g[1] for g in goals])).to(tr.dev)
    path = torch.from_numpy(np.stack([g[2] for g in goals])).to(tr.dev)
    pmask = torch.from_numpy(np.stack([g[3] for g in goals])).to(tr.dev)
    gf = torch.from_numpy(np.stack([np.repeat(w.goal_frame()[None], HIST, 0) for w in worlds]))
    gp = [torch.from_numpy(np.repeat((w.goal_point() / [W, H]).astype(np.float32)[None], HIST, 0)) for w in worlds]
    gcrop = torch.stack([crop(gf[i], gp[i]) for i in range(n)]).to(tr.dev)
    with eye_autocast(tr.dev):
        gtok = crop_tokens(eye, gcrop).to(torch.bfloat16)
    with tr.autocast():
        glook = ctl.look(gtok)
    no_drop = torch.zeros(n, dtype=torch.bool, device=tr.dev)
    acts, labels = [[] for _ in worlds], [[] for _ in worlds]
    finished = [False] * n
    h = None
    s_ov, s_cr = EyeStream(eye), EyeStream(eye)          # one stream per view, all worlds batched
    def observe(i):
        w, v = worlds[i], views[i]
        v.push(w.render())
        hp = [w.hist[max(len(w.hist) - HIST + k, 0)]["p"] / [W, H] for k in range(HIST)]
        return v.inputs(np.array(hp, np.float32))

    for _ in range(MAX_TICKS + extra):
        ins = list(POOL.map(observe, range(n)))
        ov, cr, ch, ag = (torch.stack(x).to(tr.dev) for x in zip(*ins))
        ev = [event_features(w.events, w.t / FPS) for w in worlds]
        evx = torch.from_numpy(np.stack([e[0] for e in ev])).to(tr.dev)
        evm = torch.from_numpy(np.stack([e[1] for e in ev])).to(tr.dev)
        ptr = torch.tensor(np.stack([w.p / [W, H] for w in worlds]), dtype=torch.float32, device=tr.dev)
        btn = torch.tensor([w.btn for w in worlds], dtype=torch.float32, device=tr.dev)
        with eye_autocast(tr.dev):
            maps = torch.stack([ch[:, -1].float(), ag[:, -1].float()], 1)       # the newest frame's change and age
            if s_ov.m == 0:                                  # first tick: the screen as if still (LiveView pads so)
                s_ov.prime(ov[:, -1], maps)
                s_cr.prime(cr[:, -1])
            f_ov, f_cr = s_ov.step(ov[:, -1], maps), s_cr.step(cr[:, -1])
        with tr.autocast():
            out, h = ctl.step(f_ov.to(torch.bfloat16), f_cr.to(torch.bfloat16), glook, no_drop, gt, gv, path,
                              pmask, ptr, btn, evx, evm, h)
        px = to_pixels(out[:, :2], W, H).cpu().numpy()
        press = (out[:, 2:] > 0).float().cpu().numpy()
        for i, w in enumerate(worlds):
            if finished[i]:
                continue
            lab = experts[i].act(w)
            a = lab if rng.random() < beta else np.array([*px[i], *press[i]], np.float32)
            labels[i].append(lab)
            acts[i].append(a)
            w.step(*a)
            if w.t >= MAX_TICKS or (w.done_at is not None and w.t >= w.done_at + extra):
                finished[i] = True
        if all(finished):
            break
    ctl.train()
    return [{"seed": int(s), "kind": w.kind, "actions": np.array(a, np.float32), "labels": np.array(l, np.float32),
             "success": w.success} for s, w, a, l in zip(seeds, worlds, acts, labels)]


def save_buffer(path, buffer, rounds):
    """DAgger episodes are a few numbers each (seed, kind, actions, labels), so the buffer is saved as JSON."""
    eps = [{"seed": e["seed"], "kind": e["kind"], "actions": e["actions"].tolist(), "labels": e["labels"].tolist(),
            "success": bool(e["success"])} for e in buffer]
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"rounds": rounds, "episodes": eps}))
    os.replace(tmp, path)


def load_buffer(path):
    d = json.loads(path.read_text())
    return [{"seed": e["seed"], "kind": e["kind"], "actions": np.array(e["actions"], np.float32),
             "labels": np.array(e["labels"], np.float32), "success": e["success"]} for e in d["episodes"]], d["rounds"]


def success_by_kind(eps):
    out = {}
    for k in KINDS:
        s = [e["success"] for e in eps if e["kind"] == k]
        if s:
            out[f"sim_{k}"] = float(np.mean(s))
    out["sim_all"] = float(np.mean([e["success"] for e in eps]))
    return out


def evaluate(tr, eye, ctl, a, val_loader, gen):
    m = {}
    if val_loader is not None:
        sums, n = {}, 0
        it = iter(val_loader)
        ctl.eval()
        with torch.no_grad():
            for _ in range(a.val_batches):
                b = tr.to(next(it))
                if "path" not in b:
                    b["path"] = torch.zeros(b["goal"].shape[0], 16, 2, device=tr.dev)
                    b["path_mask"] = torch.zeros(b["goal"].shape[0], 16, dtype=torch.bool, device=tr.dev)
                _, met = forward(tr, unwrap(ctl), eye, b, a.ticks, 0.0, gen)
                for k, v in met.items():
                    sums[k] = sums.get(k, 0.0) + float(v)
                n += 1
        ctl.train()
        m.update(tr.mean_dict({"val_psai_" + k: v / n for k, v in sums.items()}))
    seeds = [EVAL_SEED + 1000 * j + i for j in range(len(KINDS)) for i in range(a.eval_per_kind)]
    kinds = [k for k in KINDS for _ in range(a.eval_per_kind)]
    eps = rollout(tr, eye, ctl, seeds, kinds, 0.0, np.random.default_rng(0))
    m.update(tr.mean_dict(success_by_kind(eps)))
    return m


def train_steps(tr, a, ctl, eye, opt, trainable, ds, start, steps, total, gen, val_loader, tag=""):
    """Train steps [start, steps). Returns True if a stop was requested (checkpoint saved)."""
    batches = tr.batches(tr.loader(ds))
    t_last, seen, wait, load = time.time(), 0, 0.0, {}
    names = getattr(ds, "names", [])
    for step in range(start, steps):
        t_wait = time.time()
        b = next(batches)
        wait += time.time() - t_wait                       # time this GPU sat waiting for the loaders
        if "load_s" in b:
            for s, t in zip(b.pop("src").tolist(), b.pop("load_s").tolist()):
                n, tot = load.get(s, (0, 0.0))
                load[s] = (n + 1, tot + t)
        tr.set_lr(opt, step)
        loss, met = forward(tr, ctl, eye, b, a.ticks, a.look_drop, gen)
        gn = tr.step(loss, opt, trainable)
        seen += b["goal"].shape[0]
        if step % a.log_every == 0 or step == steps - 1:
            dt = time.time() - t_last
            data = {"data_wait": wait / dt}
            data.update({f"load_ms_{names[s] if s < len(names) else s}": 1000 * tot / n for s, (n, tot) in load.items()})
            tr.log(step, stage=tag, loss=tr.mean(float(loss)), grad=gn or float("nan"), lr=opt.param_groups[0]["lr"],
                   windows_per_s=round(seen * tr.world / dt, 1), **tr.mean_dict({**met, **data}))
            t_last, seen, wait, load = time.time(), 0, 0.0, {}
        if not a.overfit and step > start and (step % a.eval_every == 0 or step == steps - 1):
            tr.log(step, stage=tag, **evaluate(tr, eye, ctl, a, val_loader, gen))
        stopped = tr.stop_requested(step)
        if (step > start and step % a.save_every == 0) or step == steps - 1 or stopped:
            m = unwrap(ctl)
            tr.save("controller.pt", model=m.state_dict(), step=step + 1, ticks=a.ticks)
            tr.save("last.pt", model=m.state_dict(), opt=opt.state_dict(), step=step + 1)
        if stopped:
            return True
    return False


def main():
    p = common_args(argparse.ArgumentParser(description=__doc__.split("\n")[0]), steps=10000, batch=16, lr=3e-4,
                    workers=8)
    p.add_argument("stage", choices=["imitate", "dagger"])
    p.add_argument("--eye", type=Path, default=ROOT / "weights" / "levjepa_vit-b.pt",
                   help="frozen eye: runs/<eye run>/eye.pt after stage A (default: the pretrained eye)")
    p.add_argument("--ticks", type=int, default=24)
    p.add_argument("--sim-frac", type=float, default=0.5, help="share of simulator windows in the mix")
    p.add_argument("--look-drop", type=float, default=0.3)
    p.add_argument("--val-batches", type=int, default=10)
    p.add_argument("--eval-per-kind", type=int, default=30)
    p.add_argument("--init", type=Path, help="dagger: controller.pt to start from")
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--episodes", type=int, default=256, help="dagger: worlds rolled out per round per GPU")
    p.add_argument("--round-steps", type=int, default=2000)
    p.add_argument("--beta0", type=float, default=0.5)
    p.add_argument("--dagger-frac", type=float, default=0.4, help="share of DAgger episodes in the mix")
    a = p.parse_args()
    tr = Trainer(a)

    eye = load_frozen(a.eye, tr.dev)                       # fp16 on a GPU (see vac.eye.EYE_DTYPE)
    ctl = Controller(eye.dim).to(tr.dev)
    if a.stage == "dagger":
        if not a.init:
            p.error("dagger needs --init runs/<imitate run>/controller.pt")
        ctl.load_state_dict(torch.load(a.init, map_location="cpu", weights_only=True)["model"])
    opt = torch.optim.AdamW(param_groups(ctl.named_parameters(), a.lr), betas=(0.9, 0.98), fused=tr.dev.type == "cuda")
    start = 0
    last = tr.load_last()
    if last:
        ctl.load_state_dict(last["model"])
        opt.load_state_dict(last["opt"])
        start = last["step"]
        print(f"resumed at step {start}")
    trainable = [q for q in ctl.parameters() if q.requires_grad]
    ddp = tr.wrap(ctl)
    gen = torch.Generator().manual_seed(a.seed * 17 + tr.rank)

    def psai(split, seed, length):
        try:
            ds = ControlWindows(a.data, (split,), length=length, ticks=a.ticks, seed=seed)
            return ds if ds.items else None
        except FileNotFoundError:
            return None

    n_total = (a.overfit or a.steps) * a.batch + 1000
    train_psai = psai("train", tr.data_seed(), n_total)
    val_psai = None if a.overfit else psai("val", 4242, a.val_batches * a.batch)
    val_loader = tr.loader(val_psai, workers=min(a.workers, 2)) if val_psai else None
    if tr.main:
        print(f"PSAI train windows from {len(train_psai.items) if train_psai else 0} pointer actions; "
              f"val {'yes' if val_psai else 'none'}; controller {sum(q.numel() for q in trainable) / 1e6:.1f}M params; "
              f"GPUs {tr.world}")
    sim = SimWindows(length=n_total, ticks=a.ticks, seed=tr.data_seed() + 1)

    if a.stage == "imitate":
        ds = Mix([(train_psai, 1 - a.sim_frac), (sim, a.sim_frac)], n_total, tr.data_seed() + 2)
        stopped = train_steps(tr, a, ddp, eye, opt, trainable, ds, start, a.overfit or a.steps, a.steps, gen,
                              val_loader, "imitate")
    else:
        stopped = False
        buf_path = tr.out / f"dagger_buffer_rank{tr.rank}.json"
        buffer, rolled, step = [], 0, start
        if start and buf_path.exists():          # resuming: keep the episodes and skip finished rounds
            buffer, rolled = load_buffer(buf_path)
            print(f"rank {tr.rank}: {len(buffer)} stored DAgger episodes from {rolled} rounds")
        rng = np.random.default_rng([a.seed, tr.rank, rolled])
        a.steps = a.rounds * a.round_steps     # for the learning-rate schedule
        for r in range(start // a.round_steps, a.rounds):
            beta = a.beta0 * 0.5 ** r
            if r >= rolled:
                seeds = rng.integers(10 ** 6, 8 * 10 ** 8, a.episodes)
                kinds = [KINDS[k] for k in rng.choice(len(KINDS), a.episodes)]
                t0 = time.time()
                eps = rollout(tr, eye, ddp, seeds, kinds, beta, rng)
                buffer += eps
                rolled = r + 1
                save_buffer(buf_path, buffer, rolled)
                tr.log(step, stage=f"dagger round {r}", beta=beta, rollout_s=round(time.time() - t0, 1),
                       buffer=len(buffer) * tr.world,
                       **tr.mean_dict({"roll_" + k: v for k, v in success_by_kind(eps).items()}))
            dag = SimWindows(length=n_total, ticks=a.ticks, seed=tr.data_seed() + 3 + r, episodes=buffer)
            ds = Mix([(train_psai, (1 - a.sim_frac) * (1 - a.dagger_frac)), (sim, a.sim_frac * (1 - a.dagger_frac)),
                      (dag, a.dagger_frac)], n_total, tr.data_seed() + 10 + r)
            end = (r + 1) * a.round_steps
            if train_steps(tr, a, ddp, eye, opt, trainable, ds, step, end, a.steps, gen, val_loader, f"dagger {r}"):
                stopped = True
                break
            step = end
    tr.done()
    if stopped:
        sys.exit(STOPPED)


if __name__ == "__main__":
    main()
