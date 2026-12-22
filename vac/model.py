"""The fast controller: a small INTACT world model adapted to screens.

Taken unchanged from the released SADL/INTACT code (third_party/SADL, MIT licence):
    IntentActionActor   the shared intent-to-action head
    ARPredictor         the action-conditioned latent predictor
    Embedder, MLP       action embedding and projector
    SIGReg, CanonicalCapacityMatching ("reference_excitation_free_energy")   the SADL loss

Added here because a screen needs it:
    two views per frame      a sharp crop at the cursor and the whole screen, small
    imagined goal states     the same two views with the cursor on the target, and for drags a
                             second stage with the thing held over the drop spot
    Finder                   locates the goal in the current frame, since targets move
    button and status heads  clicks are not smooth movements
    memory (optional)        a GRU over past frames
"""

from __future__ import annotations

import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

_SADL = Path(__file__).parents[1] / "third_party" / "SADL" / "src" / "model"
sys.path.insert(0, str(_SADL))
from collapse_study.regularizers import CanonicalCapacityMatching  # noqa: E402
from module import MLP, ARPredictor, Embedder, IntentActionActor, SIGReg  # noqa: E402

from .data import N_NUM  # noqa: E402
from .screen import BLOCK, CROP, H, W, WIDE_SCALE  # noqa: E402

CROP_PATCH, WIDE_PATCH = 16, 10


@dataclass
class Config:
    dim: int = 192
    depth: int = 6
    heads: int = 3
    seq: int = 8
    memory: bool = False
    recompute: int = 5      # encoder layers recomputed in the backward pass to save memory
    # Loss weights. forward, sigreg, local and sadl follow the papers; the rest are ours.
    forward: float = 1.0
    sigreg: float = 0.02
    sadl: float = 0.01
    local: float = 0.1
    goal: float = 0.1
    button: float = 0.1
    status: float = 0.1
    finder: float = 0.1


def squash(px: torch.Tensor) -> torch.Tensor:
    """Pixels per tick to a scale where 1 px of error matters near the target, not mid-flight."""
    return torch.asinh(px / 3) / 1.5


def unsquash(a: torch.Tensor) -> torch.Tensor:
    return 3 * torch.sinh(1.5 * a)


class Block(nn.Module):
    def __init__(self, dim, heads, context=False):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.nc = nn.LayerNorm(dim) if context else None
        self.q, self.kv, self.out = nn.Linear(dim, dim), nn.Linear(dim, 2 * dim), nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x, context=None):
        q = self.n1(x)
        c = q if context is None else self.nc(context)
        split = lambda t: t.unflatten(-1, (self.heads, -1)).transpose(1, 2)
        k, v = self.kv(c).chunk(2, -1)
        a = F.scaled_dot_product_attention(split(self.q(q)), split(k), split(v))
        x = x + self.out(a.transpose(1, 2).flatten(2))
        return x + self.mlp(self.n2(x))


class Encoder(nn.Module):
    """Both views and the cursor position in, one state vector and the patch tokens out."""

    def __init__(self, c: Config):
        super().__init__()
        n_crop = (CROP // CROP_PATCH) ** 2
        n_wide = (H // WIDE_SCALE // WIDE_PATCH) * (W // WIDE_SCALE // WIDE_PATCH)
        self.crop = nn.Conv2d(3, c.dim, CROP_PATCH, CROP_PATCH)
        self.wide = nn.Conv2d(3, c.dim, WIDE_PATCH, WIDE_PATCH)
        self.cls = nn.Parameter(torch.zeros(1, 1, c.dim))
        self.at = nn.Parameter(torch.randn(1, n_crop + n_wide, c.dim) * 0.02)
        self.pos = nn.Sequential(nn.Linear(2 + 2 * 2 * 6, c.dim), nn.GELU(), nn.Linear(c.dim, c.dim))
        self.blocks = nn.ModuleList(Block(c.dim, c.heads) for _ in range(c.depth))
        self.recompute = c.recompute
        self.norm = nn.LayerNorm(c.dim)
        self.register_buffer("freq", torch.pi * 2.0 ** torch.arange(6), persistent=False)

    def forward(self, crop, wide, pos):
        as_image = lambda t: t.permute(0, 3, 1, 2).float() / 127.5 - 1
        patches = torch.cat([self.crop(as_image(crop)).flatten(2), self.wide(as_image(wide)).flatten(2)], 2)
        waves = (pos[..., None] * self.freq).flatten(1)
        where = self.pos(torch.cat([pos, waves.sin(), waves.cos()], -1))[:, None]
        x = torch.cat([self.cls.expand(len(crop), -1, -1), where, patches.transpose(1, 2) + self.at], 1)
        for i, block in enumerate(self.blocks):
            if self.training and i < self.recompute:  # saves GPU memory, changes nothing else
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        x = self.norm(x)
        return x[:, 0], x[:, 1:]


class Finder(nn.Module):
    """Where is the thing in the goal picture now? Pick the patch it is in, then the spot inside it."""

    def __init__(self, c: Config):
        super().__init__()
        self.ask = nn.Linear(2 * c.dim + N_NUM, c.dim)
        self.blocks = nn.ModuleList(Block(c.dim, c.heads, context=True) for _ in range(2))
        self.norm, self.key = nn.LayerNorm(c.dim), nn.Linear(c.dim, c.dim)
        self.spot = nn.Sequential(nn.Linear(2 * c.dim, c.dim), nn.GELU(), nn.Linear(c.dim, 2))
        self.seen = nn.Linear(c.dim, 1)
        grid = lambda rows, cols: torch.stack(torch.meshgrid(
            torch.arange(cols) + 0.5, torch.arange(rows) + 0.5, indexing="xy"), -1).flatten(0, 1)
        n, self.cell = CROP // CROP_PATCH, WIDE_PATCH * WIDE_SCALE
        self.n, self.cols = n, W // self.cell
        self.register_buffer("near", grid(n, n) * CROP_PATCH - CROP / 2, persistent=False)
        self.register_buffer("far", grid(H // self.cell, W // self.cell) * self.cell, persistent=False)
        self.register_buffer("unit", torch.tensor([float(CROP_PATCH)] * n * n + [float(self.cell)] * len(self.far)),
                             persistent=False)

    @staticmethod
    def cursor(pos):
        return (pos.float() + 1) / 2 * pos.new_tensor([W, H], dtype=torch.float32)

    def forward(self, goal_h, goal_center, tokens, num, pos):
        q = self.ask(torch.cat([goal_h, goal_center, num.to(goal_h.dtype)], -1))[:, None]
        for block in self.blocks:
            q = block(q, tokens)
        r, patches = self.norm(q[:, 0]), tokens[:, 1:]
        score = (self.key(patches) @ r[..., None])[..., 0].float() / r.shape[-1] ** 0.5
        inside = self.spot(torch.cat([patches, r[:, None].expand_as(patches)], -1)).float()
        centre = torch.cat([self.near.expand(len(r), -1, -1), self.far - self.cursor(pos)[:, None]], 1)
        guess = centre + inside * self.unit[:, None]  # every patch's answer, in pixels from the cursor
        best = guess[torch.arange(len(r), device=r.device), score.argmax(-1)]
        return r, dict(score=score, guess=guess, seen=self.seen(r)[:, 0].float(), offset=best.detach())

    def loss(self, found, offset, seen, pos):
        """offset: the true one, in pixels from the cursor."""
        at = offset + self.cursor(pos)
        near = (offset.abs() < CROP / 2 - 0.5).all(-1)
        a = ((offset + CROP / 2) / CROP_PATCH).long().clamp(0, self.n - 1)
        b = (at / self.cell).long().clamp(min=0)
        right = torch.where(near, a[:, 1] * self.n + a[:, 0],
                            self.n ** 2 + b[:, 1].clamp(max=H // self.cell - 1) * self.cols
                            + b[:, 0].clamp(max=self.cols - 1))
        guess = found["guess"][torch.arange(len(at), device=at.device), right]
        miss = ((guess - offset) / self.unit[right][:, None]).abs().mean(-1)
        pick = F.cross_entropy(found["score"], right, reduction="none")
        return ((pick + 2 * miss) * seen).sum() / seen.sum().clamp_min(1) + F.binary_cross_entropy_with_logits(
            found["seen"], seen)


def spot_numbers(found: dict) -> torch.Tensor:
    """The located target in the same form as the reader's hint in data.numbers."""
    d = found["offset"]
    return torch.cat([d / 320, torch.asinh(d / 8) / 4, found["seen"].detach().sigmoid()[:, None]], -1)


class Controller(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c, d = c, c.dim
        self.encoder = Encoder(c)
        self.projector = MLP(d, 1024, d, norm_fn=nn.BatchNorm1d)
        self.action_encoder = Embedder(input_dim=BLOCK * 3, emb_dim=d)
        self.predictor = ARPredictor(num_frames=c.seq, depth=3, heads=6, dim_head=32, mlp_dim=768,
                                     input_dim=d, hidden_dim=d, dropout=0.1)
        self.pred_proj = MLP(d, 1024, d, norm_fn=None)
        self.finder = Finder(c)
        self.num = nn.Sequential(nn.Linear(N_NUM + 5, 128), nn.GELU(), nn.Linear(128, 128))
        self.no_side = nn.Parameter(torch.zeros(d + 128))
        side = d + 128 + (d if c.memory else 0)
        self.actor = IntentActionActor(embed_dim=d, action_emb_dim=d + side, action_dim=BLOCK * 2,
                                       hidden_dim=512, depth=3)
        self.decide = nn.Sequential(nn.Linear(3 * d + side, 512), nn.LayerNorm(512), nn.GELU(),
                                    nn.Linear(512, 256), nn.GELU(), nn.Linear(256, BLOCK + 3))
        self.memory = nn.GRU(2 * d + d + 128, d, batch_first=True) if c.memory else None
        self.no_memory = nn.Parameter(torch.zeros(d)) if c.memory else None
        self.reg = CanonicalCapacityMatching(
            SIGReg(knots=17, num_proj=512), output_weight=max(c.sigreg, 1e-9), bridge_weight=c.sadl,
            ridge=1e-3, snr=9.0, mode="reference_excitation_free_energy", demand_alpha=0.5)

    # ---- pieces
    def encode(self, crop, wide, pos):
        h, tokens = self.encoder(crop, wide, pos)
        return h, self.projector(h), tokens

    @staticmethod
    def stages(h, z, tokens, batch):
        """Goal pictures to one (what to look for, state to reach, close-up) per stage: reach, then carry.

        Carrying aims for the state with the thing held over the drop spot, but looks for the bare
        drop spot, because the held thing hides it.
        """
        n = CROP // CROP_PATCH  # close-up: the four crop patches around the cursor tip
        mid = tokens[:, [1 + r * n + k for r in (n // 2 - 1, n // 2) for k in (n // 2 - 1, n // 2)]].mean(1)
        h, z, mid = (t.unflatten(0, (batch, 3)) for t in (h, z, mid))
        return h[:, [0, 2]], z[:, [0, 1]], mid[:, [0, 2]]

    def encode_goal(self, crop, wide, pos):
        """(B, 3, ...) goal pictures in; (B, 2, dim) tensors out, one entry per stage."""
        return self.stages(*self.encode(crop.flatten(0, 1), wide.flatten(0, 1), pos.flatten(0, 1)), len(crop))

    def embed_actions(self, block):
        """block: (B, T, BLOCK, 3) in pixels and button state."""
        return self.action_encoder(torch.cat([squash(block[..., :2]), block[..., 2:]], -1).flatten(2))

    def motion_nll(self, z, intent, context, target, use=None):
        mean, log_std = self.actor(z, intent, context)
        nll = (0.5 * ((target - mean).square() * torch.exp(-2 * log_std) + 2 * log_std)).mean(-1)
        return nll.mean() if use is None else (nll * use).sum() / use.sum().clamp_min(1)

    # ---- training
    def losses(self, b: dict) -> tuple[torch.Tensor, dict]:
        c, (B, T) = self.c, b["status"].shape
        # Goals and frames share one encoder call, so batch norm sees a single population.
        crop = torch.cat([b["crop"].flatten(0, 1), b["goal_crop"].flatten(0, 1)])
        wide = torch.cat([b["wide"].flatten(0, 1), b["goal_wide"].flatten(0, 1)])
        pos = torch.cat([b["pos"].flatten(0, 1), b["goal_pos"].flatten(0, 1)])
        h_all, tokens = self.encoder(crop, wide, pos)
        z_all = self.projector(h_all)
        n = B * T
        h, z = h_all[:n], z_all[:n].unflatten(0, (B, T))
        goal_h, goal_z, goal_mid = (t[torch.arange(B, device=t.device)[:, None], b["goal_id"]]
                                    for t in self.stages(h_all[n:], z_all[n:], tokens[n:], B))

        prev = self.embed_actions(b["prev"])
        act = self.embed_actions(b["executed"])
        r, found = self.finder(goal_h.flatten(0, 1), goal_mid.flatten(0, 1), tokens[:n], b["num"].flatten(0, 1), pos[:n])
        num = self.num(torch.cat([b["num"].flatten(0, 1), spot_numbers(found)], -1)).unflatten(0, (B, T))
        r = r.unflatten(0, (B, T))
        side = torch.cat([r, num], -1)
        null = self.no_side.expand(B, T, -1)
        if self.memory is not None:
            mem = self.memory(torch.cat([z, prev, side], -1))[0]
            side = torch.cat([side, mem], -1)
            null = torch.cat([null, self.no_memory.expand(B, T, -1)], -1)

        intent = goal_z.detach() - z
        log = {}
        target = squash(b["label"][..., :2]).flatten(2)
        # Movement only counts while the job is still on. Once it is done or blocked the status head
        # ends the attempt; teaching "stay still" there makes the model freeze at the start too,
        # because a blocked screen and a fresh one both show a still cursor far from the target.
        working = (b["status"] == 0).float()
        log["goal"] = self.motion_nll(z, intent, torch.cat([prev, side], -1), target, working)
        out = self.decide(torch.cat([z, intent, prev, side], -1)).float()
        press = b["label"][..., 2]
        log["button"] = F.binary_cross_entropy_with_logits(out[..., :BLOCK], press)
        log["status"] = F.cross_entropy(out[..., BLOCK:].flatten(0, 1), b["status"].flatten())
        seen, offset = b["visible"].flatten(), b["offset"].flatten(0, 1)
        log["finder"] = self.finder.loss(found, offset, seen, pos[:n])
        total = (c.goal * log["goal"] + c.button * log["button"] + c.status * log["status"]
                 + c.finder * log["finder"])

        if c.local > 0:
            # What action turned this frame into the next one? Same head, real next state as the intent.
            done = squash(b["executed"][:, :-1, :, :2]).flatten(2)
            log["local"] = self.motion_nll(z[:, :-1], z[:, 1:] - z[:, :-1],
                                           torch.cat([prev, null], -1)[:, :-1], done)
            total = total + c.local * log["local"]
        if c.forward > 0:
            p = self.predictor(z[:, :-1], act[:, :-1])
            p = self.pred_proj(p.flatten(0, 1)).unflatten(0, (B, T - 1))
            log["forward"] = F.mse_loss(p.float(), z[:, 1:].float())
            total = total + c.forward * log["forward"]
        if c.sigreg > 0:
            # One pool of B*T samples: our batches are too small for a separate test per time step.
            with torch.autocast(h.device.type, enabled=False):  # these statistics need full precision
                reg = self.reg(h[:, None].float(), z_all[:n][None].float())
            total = total + (reg["loss"] if c.sadl > 0 else c.sigreg * reg["sigreg_loss"])
            log["sigreg"], log["sadl"] = reg["sigreg_loss"], reg["spectral_penalty"]
        log["loss"] = total
        with torch.no_grad():
            mean, _ = self.actor(z, intent, torch.cat([prev, side], -1))
            err = (unsquash(mean.float()) - b["label"][..., :2].flatten(2)).abs().mean(-1)
            log["move_err_px"] = (err * working).sum() / working.sum().clamp_min(1)
            miss = (found["offset"] - offset).norm(dim=-1)[seen > 0]
            log["find_err_px"], log["found_within_8px"] = miss.median(), (miss < 8).float().mean()
            with torch.autocast(h.device.type, enabled=False):
                log.update(health(h))
        return total, {k: v.detach() for k, v in log.items()}

    # ---- control
    @torch.inference_mode()
    def act(self, crop, wide, pos, num, prev, goal, state=None):
        """One decision for a batch of screens. goal = the current stage of encode_goal."""
        h, z, tokens = self.encode(crop, wide, pos)
        prev = self.embed_actions(prev[:, None])[:, 0]
        r, found = self.finder(goal[0], goal[2], tokens, num, pos)
        side = torch.cat([r, self.num(torch.cat([num, spot_numbers(found)], -1))], -1)
        if self.memory is not None:
            mem, state = self.memory(torch.cat([z, prev, side], -1)[:, None], state)
            side = torch.cat([side, mem[:, 0]], -1)
        intent = goal[1] - z
        mean, _ = self.actor(z, intent, torch.cat([prev, side], -1))
        out = self.decide(torch.cat([z, intent, prev, side], -1)).float()
        move = unsquash(mean.float()).unflatten(1, (BLOCK, 2)).clamp(-60, 60)
        press = (out[:, :BLOCK] > 0).float()
        return torch.cat([move, press[..., None]], -1), out[:, BLOCK:].softmax(-1), state


def health(h: torch.Tensor) -> dict:
    """Collapse check. `varies` is the share of the encoder output that differs between screens."""
    h = h.float()
    centred = h - h.mean(0)
    varies = centred.square().sum() / h.square().sum().clamp_min(1e-9)
    p = torch.linalg.eigvalsh(centred.T @ centred).clamp_min(0)
    p = p / p.sum().clamp_min(1e-12)
    return {"varies": varies, "rank": torch.exp(-(p * p.clamp_min(1e-12).log()).sum())}


def save(model: Controller, path, **extra):
    torch.save({"config": asdict(model.c), "model": model.state_dict(), **extra}, path)


def load(path, device="cuda") -> Controller:
    blob = torch.load(path, map_location="cpu", weights_only=True)
    model = Controller(Config(**blob["config"]))
    model.load_state_dict(blob["model"])
    return model.to(device).eval()
