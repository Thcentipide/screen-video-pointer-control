"""Stage A: fine-tune the ViT-B eye on PSAI screen video. See docs/training.md.

Each sample is 4 consecutive frames (480x272 overview + 160x160 crop at the pointer) with change and age maps;
about 1 in 6 also gets its counterfactual pair (the same frames played backwards, ending on the same frame).
Losses:
  JEPA     the student sees the clip with patches dropped (15% of earlier frames, 60% of the last frame in
           blocks); a small predictor fills in the teacher's features there. Overview patches that changed
           count 4x, so the loss is spent where the screen moves.
  heads    pointer position and velocity (last 0.1 s), moving or still, screen changed away from the pointer.
           On a pair the final frame is identical, so only the history can give the opposite velocity.
Teacher: the original pretrained eye, frozen (default), or an EMA of the student (--teacher ema).

Laptop check:  python -I tools/train_eye.py --run eye_overfit --overfit 150 --batch 2 --workers 0
Rented GPUs:   torchrun --nproc_per_node=8 tools/train_eye.py --run eye1 --batch 32 --no-ckpt
Output: runs/<run>/eye.pt (loadable by vac.eye.Eye.load and vac.levjepa.load_encoder), last.pt, log.jsonl
"""
import argparse
import copy
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vac.eye import (CR_HW, FRAMES, OV_H, OV_W, Eye, EyeHeads, Predictor, encode, eye_autocast,  # noqa: E402
                     make_keep, maps_of)
from vac.psai.dataset import CHANGE_T, EyeClips  # noqa: E402
from vac.trainutil import STOPPED, Trainer, common_args, param_groups, unwrap  # noqa: E402


def gather(b):
    """Main clips plus the pairs that exist, as one batch."""
    hp = b["has_pair"].bool()
    cat = lambda k: torch.cat([b[k], b["pair_" + k][hp]])  # noqa: E731
    return {k: cat(k) for k in ("frames", "crop", "change", "age", "ptr", "vel", "moving", "fresh")}, int(hp.sum())


class EyeStep(nn.Module):
    """Everything trained in stage A, with the loss computed in forward (so DDP sees one module)."""

    def __init__(self, student: Eye, teacher: Eye, ckpt: bool):
        super().__init__()
        self.eye, self.teacher = student, teacher
        self.pred = Predictor(student.dim)
        self.heads = EyeHeads(student.dim)
        self.ckpt = ckpt

    def forward(self, x, masks):
        (ko, do), (kc, dc) = masks
        maps = maps_of(x["change"], x["age"])
        with torch.no_grad(), eye_autocast(x["frames"].device):    # the frozen teacher's targets in fp16, not bf16
            t_ov = encode(self.teacher, x["frames"], maps if self.teacher.motion is not None else None)
            t_cr = encode(self.teacher, x["crop"])
            tgt_ov = F.layer_norm(t_ov[:, 1:].float(), (t_ov.shape[-1],))[:, do]
            tgt_cr = F.layer_norm(t_cr[:, 1:].float(), (t_cr.shape[-1],))[:, dc]
        s_ov = encode(self.eye, x["frames"], maps, ko, self.ckpt)
        s_cr = encode(self.eye, x["crop"], None, kc, self.ckpt)
        enc = self.eye.enc
        p_ov = self.pred(enc, s_ov, ko, do, FRAMES, OV_H, OV_W).float()
        p_cr = self.pred(enc, s_cr, kc, dc, FRAMES, CR_HW, CR_HW).float()
        changed = (x["change"].float() > CHANGE_T / 255).flatten(1)[:, do]
        w = 1 + 3 * changed.float()
        l_ov = (F.smooth_l1_loss(p_ov, tgt_ov, reduction="none").mean(-1) * w).sum() / w.sum()
        l_cr = F.smooth_l1_loss(p_cr, tgt_cr)
        h = self.heads(s_ov, s_cr)
        ptr, vel = x["ptr"][:, -1].float(), x["vel"][:, -1].float()
        l_ptr = F.l1_loss(h[:, :2], ptr) * 10
        l_vel = F.smooth_l1_loss(h[:, 2:4], vel, beta=0.1)   # screen/s; L1 above 0.1 so small moves still count
        l_mov = F.binary_cross_entropy_with_logits(h[:, 4], x["moving"][:, -1].float())
        l_fresh = F.binary_cross_entropy_with_logits(h[:, 5], x["fresh"][:, -1].float())
        loss = l_ov + 0.5 * l_cr + l_ptr + l_vel + 0.2 * l_mov + 0.2 * l_fresh
        px = torch.hypot((h[:, 0] - ptr[:, 0]) * 1920, (h[:, 1] - ptr[:, 1]) * 1080)
        return loss, {"jepa_ov": l_ov.detach(), "jepa_crop": l_cr.detach(), "ptr": l_ptr.detach(),
                      "vel": l_vel.detach(), "moving": l_mov.detach(), "fresh": l_fresh.detach(),
                      "ptr_px": px.median().detach()}, h.detach()


def new_masks(gen, dev):
    return (make_keep(FRAMES, OV_H, OV_W, 0.15, 0.6, gen, dev), make_keep(FRAMES, CR_HW, CR_HW, 0.10, 0.5, gen, dev))


@torch.no_grad()
def evaluate(tr, step_mod, loader, n_batches, gen):
    """Validation losses; pointer error; on pairs that move, how often both clips get the right direction."""
    m = unwrap(step_mod)
    m.eval()
    sums, n, both, pairs = {}, 0, 0, 0
    it = iter(loader)
    for _ in range(n_batches):
        b = tr.to(next(it))
        x, n_pair = gather(b)
        with tr.autocast():
            _, met, h = m(x, new_masks(gen, tr.dev))
        for k, v in met.items():
            sums[k] = sums.get(k, 0.0) + float(v)
        n += 1
        if n_pair:
            B = b["frames"].shape[0]
            hp = b["has_pair"].bool()
            v_main, v_pair = x["vel"][:B][hp][:, -1].float(), x["vel"][B:][:, -1].float()
            p_main, p_pair = h[:B][hp][:, 2:4], h[B:][:, 2:4]
            moving = b["moving"][hp][:, -1].bool()
            ok = ((p_main * v_main).sum(1) > 0) & ((p_pair * v_pair).sum(1) > 0)
            both += int(ok[moving].sum())
            pairs += int(moving.sum())
    m.train()
    out = {"val_" + k: v / max(n, 1) for k, v in sums.items()}
    if pairs:
        out["val_pairs_both_right"] = both / pairs
    out = tr.mean_dict(out)
    out["val_moving_pairs"] = pairs
    return out


def main():
    p = common_args(argparse.ArgumentParser(description=__doc__.split("\n")[0]), steps=10000, batch=32, lr=3e-4,
                    workers=8)
    p.add_argument("--weights", type=Path, default=ROOT / "weights" / "levjepa_vit-b.pt")
    p.add_argument("--enc-lr", type=float, default=2e-5, help="learning rate of the pretrained encoder")
    p.add_argument("--teacher", choices=["frozen", "ema"], default="frozen")
    p.add_argument("--ema", type=float, default=0.9995)
    p.add_argument("--motion", action=argparse.BooleanOptionalAction, default=True,
                   help="feed change and age maps into the overview patches")
    p.add_argument("--pair-prob", type=float, default=1 / 6)
    p.add_argument("--val-batches", type=int, default=25)
    a = p.parse_args()
    tr = Trainer(a)

    student = Eye.load(a.weights, motion=a.motion)
    teacher = copy.deepcopy(student) if a.teacher == "ema" else Eye.load(a.weights, motion=False)
    teacher.requires_grad_(False).eval()
    model = EyeStep(student, teacher, a.ckpt).to(tr.dev)
    enc_params = [(n, q) for n, q in model.named_parameters() if n.startswith("eye.enc.")]
    other = [(n, q) for n, q in model.named_parameters() if not n.startswith(("eye.enc.", "teacher."))]
    opt = torch.optim.AdamW(param_groups(enc_params, a.enc_lr) + param_groups(other, a.lr), betas=(0.9, 0.95),
                            fused=tr.dev.type == "cuda")
    start = 0
    last = tr.load_last()
    if last:
        model.load_state_dict(last["model"])
        opt.load_state_dict(last["opt"])
        start = last["step"]
        print(f"resumed at step {start}")
    ddp = tr.wrap(model)
    trainable = [q for q in model.parameters() if q.requires_grad]

    n_total = (a.overfit or a.steps) * a.batch + 1000
    ds = EyeClips(a.data, ("train",), length=n_total, pair_prob=a.pair_prob, seed=tr.data_seed())
    val = None if a.overfit else EyeClips(a.data, ("val",), length=a.val_batches * a.batch, pair_prob=1.0, seed=12345)
    if val is not None and not val.tasks:
        print("warning: no encoded validation tasks; validation skipped")
        val = None
    if tr.main:
        print(f"train tasks {len(ds.tasks)}, val tasks {len(val.tasks) if val else 0}; GPUs {tr.world}; batch {a.batch} per GPU "
              f"(+ pairs); trainable {sum(q.numel() for q in trainable) / 1e6:.1f}M")
    batches = tr.batches(tr.loader(ds))
    val_loader = tr.loader(val, workers=min(a.workers, 2)) if val else None
    gen = torch.Generator().manual_seed(a.seed * 31 + tr.rank)
    steps = a.overfit or a.steps
    t_last, seen = time.time(), 0
    stopped = False
    for step in range(start, steps):
        b = next(batches)
        x, _ = gather(b)
        masks = new_masks(gen, tr.dev)
        tr.set_lr(opt, step)
        with tr.autocast():
            loss, met, _ = ddp(x, masks)
        gn = tr.step(loss, opt, trainable)
        if a.teacher == "ema" and gn is not None:
            with torch.no_grad():
                for pt, ps in zip(model.teacher.parameters(), model.eye.parameters()):
                    pt.lerp_(ps.detach().to(pt.dtype), 1 - a.ema)
        seen += x["frames"].shape[0]
        if step % a.log_every == 0 or step == steps - 1:
            dt = time.time() - t_last
            tr.log(step, loss=tr.mean(float(loss)), grad=gn or float("nan"), lr=opt.param_groups[-1]["lr"],
                   clips_per_s=round(seen * tr.world / dt, 1), **tr.mean_dict(met))
            t_last, seen = time.time(), 0
        if val_loader and step > 0 and (step % a.eval_every == 0 or step == steps - 1):
            tr.log(step, **evaluate(tr, ddp, val_loader, a.val_batches, gen))
        stopped = tr.stop_requested(step)
        if (step > 0 and step % a.save_every == 0) or step == steps - 1 or stopped:
            tr.save("eye.pt", **student.blob(), step=step + 1)
            tr.save("last.pt", model=model.state_dict(), opt=opt.state_dict(), step=step + 1)
        if stopped:
            break
    tr.done()
    if stopped:
        sys.exit(STOPPED)


if __name__ == "__main__":
    main()
