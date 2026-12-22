"""Qwen3 (0.6B) in plain PyTorch, so the 30 Hz loop can run it with fixed buffers and CUDA graphs.

Matches the Hugging Face Qwen3ForCausalLM layout (weights load by the same names):
  embed -> 28 x [RMSNorm -> attention (q/k/v/o, no bias; per-head RMSNorm on q and k before RoPE;
  16 query heads, 8 key/value heads, head_dim 128; RoPE theta 1e6, rotate-half layout) -> residual ->
  RMSNorm -> SwiGLU MLP (gate/up 3072, down) -> residual] -> RMSNorm -> tied LM head.

Extras for this project: `embeds` lets projected eye tokens be placed in the sequence instead of word
tokens; `hidden_layers` returns chosen layers' hidden states for the goal readout; a simple KV cache
lets a command prompt be prefilled once and extended.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        dt = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(dt)


def rope_tables(pos: torch.Tensor, hd: int, theta: float):
    inv = 1.0 / theta ** (torch.arange(0, hd, 2, device=pos.device, dtype=torch.float32) / hd)
    f = pos.float()[:, None] * inv[None]
    emb = torch.cat([f, f], -1)
    return emb.cos(), emb.sin()


def rotate(x, cos, sin):
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat([-b, a], -1) * sin


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        d, self.h, self.kv, self.hd = c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        self.q_proj = nn.Linear(d, self.h * self.hd, bias=False)
        self.k_proj = nn.Linear(d, self.kv * self.hd, bias=False)
        self.v_proj = nn.Linear(d, self.kv * self.hd, bias=False)
        self.o_proj = nn.Linear(self.h * self.hd, d, bias=False)
        self.q_norm = RMSNorm(self.hd, c["rms_norm_eps"])
        self.k_norm = RMSNorm(self.hd, c["rms_norm_eps"])

    def forward(self, x, cos, sin, cache=None):
        B, N, _ = x.shape
        q = self.q_norm(self.q_proj(x).unflatten(-1, (self.h, self.hd))).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).unflatten(-1, (self.kv, self.hd))).transpose(1, 2)
        v = self.v_proj(x).unflatten(-1, (self.kv, self.hd)).transpose(1, 2)
        cos, sin = cos.to(q.dtype), sin.to(q.dtype)
        q, k = rotate(q, cos, sin), rotate(k, cos, sin)
        past = 0
        if cache is not None:
            if cache.get("k") is not None:
                past = cache["k"].shape[2]
                k = torch.cat([cache["k"], k], 2)
                v = torch.cat([cache["v"], v], 2)
            cache["k"], cache["v"] = k, v
        if past == 0:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=N > 1, enable_gqa=True)
        else:  # new tokens see all cached tokens and earlier new tokens
            allow = torch.ones(N, past + N, dtype=torch.bool, device=x.device).tril(past)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=allow, enable_gqa=True)
        return self.o_proj(y.transpose(1, 2).flatten(2))


class MLP(nn.Module):
    def __init__(self, c):
        super().__init__()
        d, f = c["hidden_size"], c["intermediate_size"]
        self.gate_proj = nn.Linear(d, f, bias=False)
        self.up_proj = nn.Linear(d, f, bias=False)
        self.down_proj = nn.Linear(f, d, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Layer(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.input_layernorm = RMSNorm(c["hidden_size"], c["rms_norm_eps"])
        self.self_attn = Attention(c)
        self.post_attention_layernorm = RMSNorm(c["hidden_size"], c["rms_norm_eps"])
        self.mlp = MLP(c)

    def forward(self, x, cos, sin, cache=None):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, cache)
        return x + self.mlp(self.post_attention_layernorm(x))


class Qwen3(nn.Module):
    def __init__(self, c: dict):
        super().__init__()
        self.c = c
        self.embed_tokens = nn.Embedding(c["vocab_size"], c["hidden_size"])
        self.layers = nn.ModuleList(Layer(c) for _ in range(c["num_hidden_layers"]))
        self.norm = RMSNorm(c["hidden_size"], c["rms_norm_eps"])

    def forward(self, ids=None, embeds=None, start: int = 0, caches=None, hidden_layers=(), logits=True):
        """ids (B, N) and/or embeds (B, N, d). Returns (logits or None, {layer: hidden state}).
        Layer index 0 = embeddings, i = output of layer i, as in Hugging Face hidden_states."""
        x = self.embed_tokens(ids) if embeds is None else embeds
        pos = torch.arange(start, start + x.shape[1], device=x.device)
        cos, sin = rope_tables(pos, self.c["head_dim"], self.c["rope_theta"])
        hs = {0: x} if 0 in hidden_layers else {}
        for i, layer in enumerate(self.layers):
            x = layer(x, cos, sin, None if caches is None else caches[i])
            if i + 1 in hidden_layers:
                hs[i + 1] = x
        x = self.norm(x)
        out = F.linear(x, self.embed_tokens.weight) if logits else None
        return out, hs

    def new_caches(self):
        return [dict(k=None, v=None) for _ in self.layers]


def load_qwen3(folder, device="cuda", dtype=torch.bfloat16, layers: int | None = None) -> Qwen3:
    """Load from the downloaded Hugging Face folder (safetensors only; no code from the download runs).
    Tensors are read one at a time straight to the device, so RAM use stays low. layers=N keeps only the first
    N layers (a quick test of the training code on a small machine; the model is then not useful)."""
    from safetensors import safe_open

    folder = Path(folder)
    c = json.loads((folder / "config.json").read_text())
    if layers:
        c = dict(c, num_hidden_layers=layers)
    sd = {}
    with safe_open(str(folder / "model.safetensors"), framework="pt", device=str(device)) as f:
        for k in f.keys():
            n = k.removeprefix("model.")
            if k == "lm_head.weight" or (n.startswith("layers.") and int(n.split(".")[1]) >= c["num_hidden_layers"]):
                continue                                   # the LM head is tied to the embeddings
            sd[n] = f.get_tensor(k).to(dtype)
    with torch.device("meta"):   # no float32 copy in RAM: the loaded tensors become the weights
        m = Qwen3(c)
    m.load_state_dict(sd, strict=True, assign=True)
    return m.to(device=device, dtype=dtype).eval().requires_grad_(False)
