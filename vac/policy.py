"""Run a trained controller on many attempts at once."""

from __future__ import annotations

import numpy as np
import torch

from .data import goal_index, goals, norm_pos, numbers, training_world
from .model import Controller, load
from .screen import MAX_BLOCKS, WORKING

STOP_CONFIDENCE = 0.9  # how sure the model must be before it reports done or blocked


def run_model(model: Controller, worlds, device="cuda", batch: int = 100, record=None) -> list[dict]:
    """record: optional callable(world index, world) invoked before every decision."""
    results = []
    for start in range(0, len(worlds), batch):
        results += _run(model, worlds[start:start + batch], device, record, start)
    return results


def _run(model, worlds, device, record, first, limit=MAX_BLOCKS, acts=None):
    """acts: if given, collects every action and keeps going after the model says it is finished."""
    n = len(worlds)
    to = lambda a, t=None: torch.as_tensor(np.stack(a), dtype=t).to(device)
    with torch.inference_mode(), torch.autocast(device, torch.bfloat16, enabled=device == "cuda"):
        # Goal pictures are taken and encoded once, when the instruction arrives.
        g = [goals(w) for w in worlds]
        encoded = model.encode_goal(*(to([np.stack([p[k] for p in x]) for x in g], t)
                                      for k, t in ((0, None), (1, None), (2, torch.float32))))
        rows = torch.arange(n, device=device)
        state, status = None, np.zeros(n, int)
        live = np.ones(n, bool)
        for _ in range(limit):
            if not live.any():
                break
            views = [w.observe() for w in worlds]
            if record:
                for i, w in enumerate(worlds):
                    if live[i]:
                        record(first + i, w)
            stage = torch.tensor([goal_index(w) for w in worlds], device=device)
            goal = tuple(t[rows, stage] for t in encoded)
            blocks, p, state = model.act(
                to([v[0] for v in views]), to([v[1] for v in views]),
                to([norm_pos(w.cx, w.cy) for w in worlds], torch.float32),
                to([numbers(w) for w in worlds]), to([w.prev_block for w in worlds]), goal, state)
            blocks, p = blocks.cpu().numpy(), p.cpu().numpy()
            for i in np.flatnonzero(live):
                worlds[i].step(blocks[i])
                if acts is not None:
                    acts[i].append(blocks[i])
                    continue
                k = int(p[i].argmax())
                if k != WORKING and p[i, k] > STOP_CONFIDENCE:
                    status[i], live[i] = k, False
    return [w.result(s) for w, s in zip(worlds, status)]


def practise(model: Controller, seeds, blocks: int = 18, batch: int = 96) -> list[tuple[int, np.ndarray]]:
    """Let the model drive on training worlds and note its actions, for the expert to correct."""
    out = []
    for i in range(0, len(seeds), batch):
        worlds = [training_world(s)[0] for s in seeds[i:i + batch]]
        acts = [[] for _ in worlds]
        _run(model, worlds, "cuda", None, 0, blocks, acts)
        out += [(s, np.stack(a)) for s, a in zip(seeds[i:i + batch], acts)]
    return out


def evaluate_checkpoint(path, worlds) -> list[dict]:
    return run_model(load(path), worlds)
