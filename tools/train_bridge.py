"""Stage C: train the bridge (Qwen3-0.6B + LoRA + screen MLP + goal head) on PSAI commands. See docs/training.md.

Each sample is one PSAI action: a phrasing of it (the DeepSeek command or a paraphrase, the matched written step,
or a matched step), the task goal, the two previous commands, and the frame shown when the command would be
given (the frozen eye streams the LEAD frames before it first, in fp16, as the live loop does). The goal to predict: action type, target, drag end, scroll direction, the text
to type, and the target's look in the frozen controller's LookPool space (needs --controller).
Train it after the eye (stage A) and the controller (stage B): small model first, then the connector, the
language model last, with the small models frozen.

Production runs require language labels. Smoke and overfit checks may use rules and save diagnostic files only.

Laptop check:  python -I tools/train_bridge.py --run bridge_overfit --overfit 120 --batch 2 --workers 0 \\
                      --controller runs/ctl_overfit/controller.pt
Rented GPUs:   torchrun --nproc_per_node=8 tools/train_bridge.py --run bridge1 --eye runs/eye1/eye.pt \\
                      --controller runs/ctl2/controller.pt --batch 32 --no-ckpt
Output: runs/<run>/bridge.pt (trainable weights only), last.pt, log.jsonl
"""
import argparse
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vac.bridge import Bridge, losses, prompt_parts  # noqa: E402
from vac.controller import Controller  # noqa: E402
from vac.eye import crop_tokens, eye_autocast, load_frozen, stream_features  # noqa: E402
from vac.psai.dataset import LEAD, CommandSamples  # noqa: E402
from vac.qwen3 import load_qwen3  # noqa: E402
from vac.trainutil import STOPPED, Trainer, common_args, param_groups, unwrap  # noqa: E402

IM_END = "<|im_end|>"


class BridgeStep(torch.nn.Module):
    """Trainable bridge plus the frozen eye and controller look pooling; loss in forward (one module for DDP)."""

    def __init__(self, bridge, eye, ctl, tok, ckpt):
        super().__init__()
        self.bridge, self.eye, self.ctl, self.tok, self.ckpt = bridge, eye, ctl, tok, ckpt

    def encode_text(self, b):
        pre, post, typ = [], [], []
        for k in range(len(b["text"])):
            p, q = prompt_parts(b["goal_text"][k], b["context"][k], b["text"][k])
            pre.append(self.tok.encode(p, add_special_tokens=False).ids)
            post.append(self.tok.encode(q, add_special_tokens=False).ids)
            t = b["type_text"][k]
            t = "" if t == "[typed text]" else t   # login tasks: the real text was scrubbed
            typ.append(self.tok.encode(t + IM_END, add_special_tokens=False).ids if t else [])
        return pre, post, typ

    def forward(self, b):
        with torch.no_grad():
            with eye_autocast(b["frames"].device):
                # the frame shown, streamed after LEAD lead-in frames as the live loop sees it (vac.eye.EyeStream)
                f = stream_features(self.eye, b["frames"], b["crop"], b["change"], b["age"], skip=LEAD, cls=True)
                f = {k: v[:, -1] for k, v in f.items()}
                gtok = crop_tokens(self.eye, b["goal_crop"]).to(torch.bfloat16) if self.ctl is not None else None
            look_t = None if gtok is None else self.ctl.look(gtok)
        vis = self.bridge.screen_tokens(f["ov"], f["cr"], f["ov_cls"], f["cr_cls"])
        out = self.bridge(*self.encode_text(b), vis, ckpt=self.ckpt)
        return losses(out, b, look_t)


@torch.no_grad()
def evaluate(tr, model, loader, n_batches, split):
    m = unwrap(model)
    m.eval()
    sums, counts = {}, {}
    it = iter(loader)
    for _ in range(n_batches):
        b = tr.to(next(it))
        with tr.autocast():
            _, met = m(b)
        for k, v in met.items():
            if torch.isfinite(v):
                sums[k] = sums.get(k, 0.0) + float(v)
                counts[k] = counts.get(k, 0) + 1
    m.train()
    return tr.mean_dict({f"{split}_{k}": v / counts[k] for k, v in sums.items()})


def bridge_data(a):
    """Check coverage before creating a run, initializing NCCL or loading any weights."""
    diagnostic = bool(a.overfit or a.smoke)
    train = CommandSamples(a.data, length=(a.overfit or a.steps) * a.batch + 1000, diagnostic=diagnostic)
    if diagnostic:
        if not train.items:
            raise SystemExit("No eligible training actions. Encode the videos first.")
        print("DIAGNOSTIC ONLY. Rule captions may reveal answers. No validation or production checkpoint.")
        return train, {}

    def require_labels(split, ds):
        n = len(ds.items)
        print(f"{split}: {n}/{ds.eligible} eligible actions have usable commands")
        if not n or n * 2 < ds.eligible:
            raise SystemExit(f"Bridge blocked on {split}. Require usable commands for at least 50% of eligible "
                             "actions. Check video encoding and run tools/psai_label.py apply after labeling.")

    require_labels("train", train)
    vals = {}
    for split in ("val", "new_app"):
        vals[split] = CommandSamples(a.data, (split,), length=a.val_batches * a.batch, seed=777)
        require_labels(split, vals[split])
    return train, vals


def main():
    p = common_args(argparse.ArgumentParser(description=__doc__.split("\n")[0]), steps=6000, batch=16, lr=2e-4,
                    workers=6)
    p.add_argument("--eye", type=Path, default=ROOT / "weights" / "levjepa_vit-b.pt")
    p.add_argument("--controller", type=Path, help="controller.pt from stage B (gives the look targets)")
    p.add_argument("--qwen", type=Path, default=ROOT / "downloads" / "qwen3-0.6b")
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--check-labels", action="store_true", help="validate command coverage and exit before GPU setup")
    p.add_argument("--smoke", action="store_true", help="up to 30 diagnostic steps, rule captions permitted")
    p.add_argument("--val-batches", type=int, default=20)
    p.add_argument("--qwen-layers", type=int, help="keep only the first N layers: a code test on a small machine")
    a = p.parse_args()
    diagnostic = bool(a.overfit or a.smoke)
    if diagnostic and (a.check_labels or a.resume):
        p.error("diagnostic runs cannot be resumed or used to check label coverage")
    if a.smoke and (a.steps > 30 or a.overfit):
        p.error("--smoke requires --steps 30 or fewer and cannot be combined with --overfit")
    ds, validation = bridge_data(a)
    if a.check_labels:
        return
    tr = Trainer(a)
    ds.seed = tr.data_seed()
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(a.qwen / "tokenizer.json"))

    eye = load_frozen(a.eye, tr.dev)                       # fp16 on a GPU (see vac.eye.EYE_DTYPE)
    ctl = None
    if a.controller:
        ctl = Controller(eye.dim)
        ctl.load_state_dict(torch.load(a.controller, map_location="cpu", weights_only=True)["model"])
        ctl = ctl.to(tr.dev, torch.bfloat16).eval().requires_grad_(False)
    qwen = load_qwen3(a.qwen, device=tr.dev, dtype=torch.bfloat16, layers=a.qwen_layers)
    bridge = Bridge(qwen, eye.dim, r=a.lora_rank).to(tr.dev)
    for n_, q in bridge.named_parameters():   # trainable parts in float32, Qwen's own weights stay bf16
        if q.requires_grad:
            q.data = q.data.float()
    model = BridgeStep(bridge, eye, ctl, tok, a.ckpt)
    trainable = [q for q in bridge.parameters() if q.requires_grad]
    opt = torch.optim.AdamW(param_groups([(n, q) for n, q in bridge.named_parameters() if q.requires_grad], a.lr),
                            betas=(0.9, 0.98), fused=tr.dev.type == "cuda")
    start = 0
    last = tr.load_last()
    if last:
        if last.get("language_only") is not True:
            raise SystemExit("Refusing to resume a bridge checkpoint with unverified labels. Use a fresh run.")
        bridge.load_state_dict(last["model"], strict=False)
        opt.load_state_dict(last["opt"])
        start = last["step"]
        print(f"resumed at step {start}")
    ddp = tr.wrap(model)

    if tr.main:
        print(f"train: {len(ds.items)} actions; LoRA on {bridge.n_lora} layers; trainable "
              f"{sum(q.numel() for q in trainable) / 1e6:.1f}M; GPUs {tr.world}")
    vals = {split: tr.loader(v, workers=min(a.workers, 2)) for split, v in validation.items()}
    batches = tr.batches(tr.loader(ds))
    steps = a.overfit or a.steps
    t_last, seen = time.time(), 0
    stopped = False
    for step in range(start, steps):
        b = next(batches)
        tr.set_lr(opt, step)
        with tr.autocast():
            loss, met = ddp(b)
        gn = tr.step(loss, opt, trainable)
        seen += b["goal"].shape[0]
        if step % a.log_every == 0 or step == steps - 1:
            dt = time.time() - t_last
            tr.log(step, loss=tr.mean(float(loss)), grad=gn or float("nan"), lr=opt.param_groups[0]["lr"],
                   samples_per_s=round(seen * tr.world / dt, 1),
                   **tr.mean_dict(met))
            t_last, seen = time.time(), 0
        if vals and step > start and (step % a.eval_every == 0 or step == steps - 1):
            for split, ld in vals.items():
                tr.log(step, **evaluate(tr, ddp, ld, a.val_batches, split))
        stopped = tr.stop_requested(step)
        if (step > start and step % a.save_every == 0) or step == steps - 1 or stopped:
            keep = {k: q.detach().float().cpu() for k, q in bridge.named_parameters() if q.requires_grad}
            tr.save("diagnostic_bridge.pt" if diagnostic else "bridge.pt", model=keep, step=step + 1,
                    lora_rank=a.lora_rank, language_only=not diagnostic)
            if not diagnostic:
                tr.save("last.pt", model=keep, opt=opt.state_dict(), step=step + 1, language_only=True)
        if stopped:
            break
    tr.done()
    if stopped:
        sys.exit(STOPPED)


if __name__ == "__main__":
    main()
