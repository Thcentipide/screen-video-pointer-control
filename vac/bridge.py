"""The bridge: Qwen3-0.6B reads the screen (through the frozen eye) and a command, and states the goal the
controller should reach (docs/training.md, stage C).

Sequence:  <system + task + what was done so far> [162 screen tokens] <command> [8 goal queries] [text to type]
  - screen tokens: the eye's last-frame tokens, overview pooled 2x2 (9 x 15) and crop pooled 2x2 (5 x 5), plus the
    two [CLS] tokens, each mapped into Qwen's embedding space by a small trainable MLP;
  - goal queries: 8 learned embeddings after the command. Their hidden states at layers 7, 14, 21 and 28 are read
    by the goal head (reading several layers beat the last layer alone in VLA-Adapter, arXiv 2509.09372);
  - text to type: for typing actions Qwen writes it with its own language head, trained with teacher forcing.
Goal head outputs: action type (9), target (u, v), drag end, scroll direction, and the target's look (LOOK_K
vectors in the controller's LookPool space: INTACT's goal in latent space, scored against the frozen controller's
pooling of the real goal crop).
Trainable: rank-16 LoRA on every linear layer of Qwen, the screen MLP, the queries and the head. Qwen's own
weights, the eye and the controller stay frozen.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from vac.controller import LOOK_K, N_TYPES
from vac.qwen3 import rope_tables

SYSTEM = "You operate the mouse and keyboard of a Windows PC. Read the screen and the command, then act."
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
READ_LAYERS = (7, 14, 21, 28)
N_QUERY = 8
N_VIS = 135 + 25 + 2


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=16, alpha=32):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.a = nn.Parameter(torch.empty(r, base.in_features))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
        self.b = nn.Parameter(torch.zeros(base.out_features, r))
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.a.to(x.dtype)), self.b.to(x.dtype)) * self.scale


def add_lora(module: nn.Module, r=16, alpha=32):
    n = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and name in LORA_TARGETS:
            setattr(module, name, LoRALinear(child, r, alpha))
            n += 1
        else:
            n += add_lora(child, r, alpha)
    return n


def prompt_parts(goal_text, context, command):
    pre = (f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\nTask: {goal_text}\n"
           f"Done so far: {context or 'nothing yet'}\nScreen:")
    post = f"\nCommand: {command}<|im_end|>\n<|im_start|>assistant\n"
    return pre, post


class Bridge(nn.Module):
    def __init__(self, qwen, d_eye=768, r=16, look_k=LOOK_K):
        super().__init__()
        self.qwen = qwen.requires_grad_(False)
        self.n_lora = add_lora(self.qwen.layers, r)
        D = qwen.c["hidden_size"]
        self.D, self.d_eye, self.look_k = D, d_eye, look_k
        L = qwen.c["num_hidden_layers"]
        self.read_layers = tuple(round(L * k / 4) for k in (1, 2, 3, 4)) if L != 28 else READ_LAYERS
        self.proj = nn.Sequential(nn.LayerNorm(d_eye), nn.Linear(d_eye, D), nn.GELU(), nn.Linear(D, D))
        self.vis_pos = nn.Parameter(torch.zeros(N_VIS, D))
        self.query = nn.Parameter(torch.randn(N_QUERY, D) * 0.02)
        self.read = nn.Sequential(nn.LayerNorm(len(READ_LAYERS) * D), nn.Linear(len(READ_LAYERS) * D, 1024), nn.GELU())
        self.head = nn.Sequential(nn.Linear(N_QUERY * 1024, 1024), nn.GELU())
        self.out_type = nn.Linear(1024, N_TYPES)
        self.out_xy = nn.Linear(1024, 4)       # target u, v and drag end u, v
        self.out_scroll = nn.Linear(1024, 3)   # up / none / down
        self.out_look = nn.Linear(1024, look_k * d_eye)

    def screen_tokens(self, ov, cr, ov_cls, cr_cls):
        """Eye tokens (N, 510, C), (N, 100, C), (N, C), (N, C) -> (N, 162, D)."""
        N, C = ov.shape[0], ov.shape[-1]
        o = F.avg_pool2d(ov.float().view(N, 17, 30, C).permute(0, 3, 1, 2), 2, ceil_mode=True).flatten(2).transpose(1, 2)
        c = F.avg_pool2d(cr.float().view(N, 10, 10, C).permute(0, 3, 1, 2), 2).flatten(2).transpose(1, 2)
        x = torch.cat([o, c, ov_cls.float()[:, None], cr_cls.float()[:, None]], 1)
        return self.proj(x) + self.vis_pos

    def run(self, x, ckpt):
        """Qwen layers over embeddings x (N, L, D), checkpointed. Returns {layer: hidden} for READ_LAYERS."""
        pos = torch.arange(x.shape[1], device=x.device)
        cos, sin = rope_tables(pos, self.qwen.c["head_dim"], self.qwen.c["rope_theta"])
        hs = {}
        for i, layer in enumerate(self.qwen.layers):
            if ckpt and torch.is_grad_enabled():
                x = checkpoint(layer, x, cos, sin, use_reentrant=False)
            else:
                x = layer(x, cos, sin)
            if i + 1 in self.read_layers:
                hs[i + 1] = x
        return hs

    def forward(self, ids_pre, ids_post, ids_type, vis, ckpt=True):
        """ids_*: lists (one per sample) of token id lists; vis (N, 162, D) from screen_tokens.
        Returns dict of head outputs and the language-model logits for the typed text (or None)."""
        emb = self.qwen.embed_tokens
        dev = vis.device
        dt = emb.weight.dtype
        seqs, q_at, type_at = [], [], []
        for k in range(len(ids_pre)):
            pre = emb(torch.tensor(ids_pre[k], device=dev))
            post = emb(torch.tensor(ids_post[k], device=dev))
            typ = emb(torch.tensor(ids_type[k], device=dev)) if ids_type[k] else pre[:0]
            q0 = len(ids_pre[k]) + vis.shape[1] + len(ids_post[k])
            seqs.append(torch.cat([pre, vis[k].to(dt), post, self.query.to(dt), typ]))
            q_at.append(q0)
            # position j predicts the token at j + 1: the last query predicts the first typed token
            type_at.append(list(range(q0 + N_QUERY - 1, q0 + N_QUERY - 1 + len(ids_type[k]))))
        L = max(s.shape[0] for s in seqs)
        x = torch.stack([F.pad(s, (0, 0, 0, L - s.shape[0])) for s in seqs])  # right padding: causal, so harmless
        hs = self.run(x, ckpt)
        idx = torch.tensor(q_at, device=dev)[:, None] + torch.arange(N_QUERY, device=dev)
        rows = torch.arange(len(seqs), device=dev)[:, None]
        q = torch.cat([hs[l][rows, idx] for l in self.read_layers], -1)          # (N, 8, 4D)
        z = self.head(self.read(q.float()).flatten(1))
        out = {"type": self.out_type(z), "xy": self.out_xy(z), "scroll": self.out_scroll(z),
               "look": self.out_look(z).view(-1, self.look_k, self.d_eye)}
        pairs = [(k, j) for k in range(len(seqs)) for j in type_at[k]]
        if pairs:
            kk = torch.tensor([p[0] for p in pairs], device=dev)
            jj = torch.tensor([p[1] for p in pairs], device=dev)
            h = self.qwen.norm(hs[self.read_layers[-1]][kk, jj])
            out["lm_logits"] = F.linear(h, emb.weight).float()
            out["lm_target"] = torch.tensor([t for k in range(len(seqs)) for t in ids_type[k]], device=dev)
        return out


POINTER_TYPES = (0, 1, 2, 3)   # click, double_click, right_click, drag
DRAG, SCROLL = 3, 4


def losses(out, b, look_target=None):
    """Type CE; target L1 (pointer and scroll actions); drag end L1; scroll direction CE; look cosine; typed text CE."""
    gt = b["goal_type"]
    g = b["goal"].float()
    l_type = F.cross_entropy(out["type"].float(), gt)
    has_xy = (g[:, 0] >= 0).float()
    xy = out["xy"].float()
    l_xy = (F.l1_loss(xy[:, :2], g[:, :2], reduction="none").sum(-1) * has_xy).sum() / has_xy.sum().clamp(min=1) * 10
    is_drag = (gt == DRAG).float()
    l_end = (F.l1_loss(xy[:, 2:], g[:, 2:4], reduction="none").sum(-1) * is_drag).sum() / is_drag.sum().clamp(min=1) * 10
    is_scroll = gt == SCROLL
    l_scroll = F.cross_entropy(out["scroll"][is_scroll].float(), (g[is_scroll, 4] + 1).long()) if is_scroll.any() \
        else out["scroll"].sum() * 0
    loss = l_type + l_xy + 0.5 * l_end + 0.3 * l_scroll
    m = {"type": l_type.detach(), "xy": l_xy.detach(), "end": l_end.detach(), "scroll": l_scroll.detach()}
    if look_target is not None:
        hl = b["has_look"].float()
        cos = F.cosine_similarity(out["look"].float(), look_target.float(), dim=-1).mean(-1)
        l_look = ((1 - cos) * hl).sum() / hl.sum().clamp(min=1)
        loss = loss + l_look
        nan = torch.tensor(float("nan"), device=cos.device)
        m["look"] = l_look.detach() if hl.sum() > 0 else nan            # NaN = no sample had a target crop
        m["look_cos"] = ((cos * hl).sum() / hl.sum()).detach() if hl.sum() > 0 else nan
    else:
        loss = loss + out["look"].sum() * 0   # keeps the look head in the graph (multi-GPU needs every weight used)
    if "lm_logits" in out:
        l_lm = F.cross_entropy(out["lm_logits"], out["lm_target"])
        loss = loss + 0.5 * l_lm
        m["typed_text"] = l_lm.detach()
    with torch.no_grad():
        m["type_acc"] = (out["type"].argmax(-1) == gt).float().mean()
        px = torch.hypot((xy[:, 0] - g[:, 0]) * 1920, (xy[:, 1] - g[:, 1]) * 1080)
        sel = has_xy.bool()
        m["xy_px_median"] = px[sel].median() if sel.any() else torch.tensor(float("nan"))
        m["xy_within_40px"] = (px[sel] < 40).float().mean() if sel.any() else torch.tensor(float("nan"))
    return loss, m
