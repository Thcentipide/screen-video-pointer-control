"""The controller: the fast motor part, INTACT Direct style (docs/training.md, stage B).

Each tick (30 Hz) it reads:
  - the frozen eye's tokens for the 4-frame clip ending now: 510 overview patches and 100 crop patches,
    each tagged with where it is (screen position for the overview, offset from the pointer for the crop);
  - the goal: type, target (u, v), end point, scroll direction, a 16-point path for drawing, and the "look" of
    the target (LookPool tokens of the crop at the moment of the press, the INTACT goal in latent space);
  - INTACT's "goal minus current": the goal look minus the look of what is under the pointer now;
  - the pointer now (position, buttons) and the last 16 raw pointer events of the past 0.5 s.
Thirteen query tokens attend to the visual tokens (2 blocks), a GRU carries memory across ticks, and a small MLP
gives the next pointer step and the two button states. The goal look is dropped at random in training so the
controller also works from the plain goal when the bridge's look prediction is poor.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

N_TYPES = 9                 # click, double_click, right_click, drag, scroll, type, hotkey, key, draw
DELTA_PX = 10.0             # output unit: 10 px of a 1920 x 1080 screen per tick
SCREEN = (1920.0, 1080.0)
LOOK_K = 4


def fourier(x, n=6):
    """(..., k) values in [0, 1] -> (..., k * 2n) sin/cos features."""
    f = (2.0 ** torch.arange(n, device=x.device, dtype=torch.float32)) * math.pi
    a = x.float()[..., None] * f
    return torch.cat([a.sin(), a.cos()], -1).flatten(-2)


def _grid(h, w):
    v, u = torch.meshgrid((torch.arange(h) + 0.5) / h, (torch.arange(w) + 0.5) / w, indexing="ij")
    return torch.stack([u, v], -1).reshape(-1, 2)


class LookPool(nn.Module):
    """K learned queries over crop tokens -> (N, K, d_eye): what is under the pointer."""

    def __init__(self, d_eye=768, k=LOOK_K, heads=8):
        super().__init__()
        self.q = nn.Parameter(torch.randn(k, d_eye) * 0.02)
        self.attn = nn.MultiheadAttention(d_eye, heads, batch_first=True)
        self.norm = nn.LayerNorm(d_eye)

    def forward(self, tokens):
        y, _ = self.attn(self.q.expand(tokens.shape[0], -1, -1).to(tokens.dtype), tokens, tokens, need_weights=False)
        return self.norm(y)


class XBlock(nn.Module):
    def __init__(self, d, heads=6):
        super().__init__()
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.sa = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ca = nn.MultiheadAttention(d, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, q, kv):
        x = self.n1(q)
        q = q + self.sa(x, x, x, need_weights=False)[0]
        q = q + self.ca(self.n2(q), kv, kv, need_weights=False)[0]
        return q + self.mlp(self.n3(q))


class Controller(nn.Module):
    def __init__(self, d_eye=768, d=384, gru=512, depth=2, look_k=LOOK_K):
        super().__init__()
        self.d, self.look_k = d, look_k
        self.look = LookPool(d_eye, look_k)
        self.vis = nn.Linear(d_eye, d)
        self.pos_ov = nn.Linear(24, d)
        self.pos_cr = nn.Linear(24, d)
        self.register_buffer("grid_ov", _grid(17, 30), persistent=False)
        self.register_buffer("grid_cr", _grid(10, 10), persistent=False)
        self.goal_type = nn.Embedding(N_TYPES, d)
        self.goal_num = nn.Sequential(nn.Linear(48 + 1, d), nn.GELU(), nn.Linear(d, d))
        self.path = nn.Sequential(nn.Linear(16 * 25, d), nn.GELU(), nn.Linear(d, d))
        self.state = nn.Sequential(nn.Linear(24 + 2, d), nn.GELU(), nn.Linear(d, d))
        self.ev = nn.Sequential(nn.Linear(9 + 24, d), nn.GELU(), nn.Linear(d, d))
        self.look_in = nn.Linear(d_eye, d)
        self.no_look = nn.Parameter(torch.zeros(look_k, d))
        self.kind = nn.Parameter(torch.randn(5 + 2 * look_k, d) * 0.02)   # which query is which
        self.blocks = nn.ModuleList(XBlock(d) for _ in range(depth))
        self.to_gru = nn.Linear((5 + 2 * look_k) * d, gru)
        self.gru = nn.GRU(gru, gru, batch_first=True)
        self.head = nn.Sequential(nn.Linear(gru + d, 512), nn.GELU(), nn.Linear(512, 4))

    def goal_look(self, goal_crop_tokens):
        return self.look(goal_crop_tokens)

    def queries(self, cr, goal_look, drop_look, goal_type, goal, path, path_mask, ptr, btn, events, events_mask):
        """Per-tick query tokens. All tick tensors are flattened (N = batch x ticks); goal tensors are per tick too."""
        cur = self.look(cr)
        gl = self.look_in(goal_look)
        diff = self.look_in(goal_look - cur)
        drop = drop_look.view(-1, 1, 1)
        gl = torch.where(drop, self.no_look.to(gl.dtype).expand_as(gl), gl)
        diff = torch.where(drop, torch.zeros_like(diff), diff)
        num = torch.cat([fourier(goal[:, :4].clamp(0, 1)), goal[:, 4:5]], -1)
        pth = torch.cat([fourier(path.clamp(0, 1)), path_mask[..., None].float()], -1).flatten(1)
        ev_x = torch.cat([events, fourier(events[..., 5:7].clamp(0, 1))], -1)
        m = events_mask[..., None].float()
        ev = (self.ev(ev_x) * m).sum(1) / m.sum(1).clamp(min=1)
        st = self.state(torch.cat([fourier(ptr.clamp(0, 1)), btn], -1))
        q = torch.cat([self.goal_type(goal_type)[:, None], self.goal_num(num)[:, None], self.path(pth)[:, None],
                       st[:, None], ev[:, None], gl, diff], 1)
        return q + self.kind.to(q.dtype), st

    def tick_summary(self, ov, cr, **kw):
        """ov (N, 510, d_eye), cr (N, 100, d_eye) -> (N, gru input), state token (N, d)."""
        vis = torch.cat([self.vis(ov) + self.pos_ov(fourier(self.grid_ov)),
                         self.vis(cr) + self.pos_cr(fourier(self.grid_cr))], 1)
        q, st = self.queries(cr, **kw)
        for blk in self.blocks:
            q = blk(q, vis)
        return self.to_gru(q.flatten(1)), st

    def forward(self, ov, cr, drop_look, goal_type, goal, path, path_mask, ptr, btn, events, events_mask,
                goal_tokens=None, goal_look=None, h0=None):
        """Sequences: ov (B, T, 510, C), cr (B, T, 100, C), ptr (B, T, 2), btn (B, T, 2), events (B, T, 16, 9),
        events_mask (B, T, 16); drop_look (B,), goal_type (B,), goal (B, 5), path (B, 16, 2), path_mask (B, 16);
        the goal look either from the eye's tokens of the goal crop (goal_tokens (B, 100, C)) or given directly
        (goal_look (B, K, C), e.g. from the bridge). Returns (B, T, 4): step in DELTA_PX units (x, y) and two
        button logits; GRU state."""
        if goal_look is None:
            goal_look = self.look(goal_tokens)
        B, T = ov.shape[:2]
        rep = lambda x: x[:, None].expand(B, T, *x.shape[1:]).reshape(B * T, *x.shape[1:])  # noqa: E731
        z, st = self.tick_summary(ov.flatten(0, 1), cr.flatten(0, 1), goal_look=rep(goal_look),
                                  drop_look=rep(drop_look), goal_type=rep(goal_type), goal=rep(goal), path=rep(path),
                                  path_mask=rep(path_mask), ptr=ptr.flatten(0, 1), btn=btn.flatten(0, 1),
                                  events=events.flatten(0, 1), events_mask=events_mask.flatten(0, 1))
        y, h = self.gru(z.view(B, T, -1).float(), h0)
        out = self.head(torch.cat([y, st.view(B, T, -1).float()], -1))
        return out.float(), h


    @torch.no_grad()
    def step(self, ov, cr, goal_look, drop_look, goal_type, goal, path, path_mask, ptr, btn, events, events_mask,
             h=None):
        """One tick for N worlds (closed loop). Same inputs as forward without the time axis; h is the GRU state."""
        z, st = self.tick_summary(ov, cr, goal_look=goal_look, drop_look=drop_look, goal_type=goal_type, goal=goal,
                                  path=path, path_mask=path_mask, ptr=ptr, btn=btn, events=events,
                                  events_mask=events_mask)
        y, h = self.gru(z[:, None].float(), h)
        return self.head(torch.cat([y[:, 0], st.float()], -1)).float(), h


def delta_target(next_delta):
    """Screen-fraction step -> DELTA_PX units."""
    return next_delta * torch.tensor(SCREEN, device=next_delta.device) / DELTA_PX


def to_pixels(out_xy, w, h):
    """Model step (DELTA_PX units) -> pixels on a w x h screen."""
    return out_xy * DELTA_PX / torch.tensor(SCREEN, device=out_xy.device) * torch.tensor([w, h], device=out_xy.device)


def losses(out, b, burn_in=4, btn_pos_weight=4.0):
    """Huber loss on the step and weighted BCE on the buttons, both after a short burn-in of the GRU."""
    tgt = delta_target(b["next_delta"].float())
    m = torch.ones_like(tgt[..., 0])
    m[:, :burn_in] = 0
    l_step = (F.smooth_l1_loss(out[..., :2], tgt, reduction="none").sum(-1) * m).sum() / m.sum()
    pw = torch.tensor(btn_pos_weight, device=out.device)
    l_btn = (F.binary_cross_entropy_with_logits(out[..., 2:], b["next_btn"].float(), pos_weight=pw,
                                                reduction="none").sum(-1) * m).sum() / m.sum()
    err_px = (torch.linalg.vector_norm((out[..., :2] - tgt) * DELTA_PX, dim=-1) * m).sum() / m.sum()
    pred_b = out[..., 2:] > 0
    acc = ((pred_b == (b["next_btn"] > 0.5)).all(-1).float() * m).sum() / m.sum()
    return l_step + l_btn, {"move": l_step.detach(), "btn": l_btn.detach(), "step_err_px": err_px.detach(),
                            "btn_acc": acc.detach()}
