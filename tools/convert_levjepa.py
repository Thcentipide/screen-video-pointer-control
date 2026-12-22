"""Turn a downloaded LeVJEPA full-state checkpoint into plain tensors, without running pickled code.

torch.load(weights_only=True) only rebuilds tensors and basic containers; anything else in the pickle
makes it stop with an error naming the object, instead of executing it.
Usage: python -I tools/convert_levjepa.py <downloaded .pt> <size S|B> <output .pt>
"""
import sys
import numpy as np
import torch

# The only non-tensor objects in these files (checked with tools/pickle_globals.py) are one numpy uint32 array (random-number state).
SAFE = [np._core.multiarray._reconstruct, np.ndarray, np.dtype, np.dtypes.UInt32DType]

src, size, out = sys.argv[1], sys.argv[2], sys.argv[3]
with torch.serialization.safe_globals(SAFE):
    state = torch.load(src, map_location="cpu", weights_only=True, mmap=True)
print("top-level keys:", sorted(state.keys()) if isinstance(state, dict) else type(state))
cfg = state["config"]["model"]
print("model config:", {k: cfg[k] for k in sorted(cfg)})
print("augmentation mean/std:", state["config"]["augmentation"]["mean"], state["config"]["augmentation"]["std"])


def plain(d, drop=()):
    out = {}
    for k, v in d.items():
        k = k.replace("_orig_mod.", "")
        for p in drop:
            if k.startswith(p):
                k = k[len(p):]
        out[k] = v.detach().clone().contiguous().float()
    return out


ema = state["ema"]["parameters"]
print("ema type:", type(ema).__name__, "entries:", len(ema))
if not isinstance(ema, dict):  # a list in parameter order
    raise SystemExit("EMA is not a name->tensor mapping; inspect before converting")
model = state["model"]
print("model entries:", len(model), "first keys:", list(model)[:4], "last keys:", list(model)[-6:])
enc_online = plain({k: v for k, v in model.items() if "projector" not in k}, drop=("encoder.", "module.encoder."))
proj = plain({k: v for k, v in model.items() if "projector" in k}, drop=("projector.", "module.projector."))
blob = {"config": {k: (v if isinstance(v, (int, float, str, bool)) else str(v)) for k, v in cfg.items()},
        "ema": plain(ema, drop=("encoder.", "module.encoder.")), "online": enc_online, "projector": proj,
        "source": src, "size": size}
torch.save(blob, out)
print("saved", out, "| ema tensors", len(blob["ema"]), "| online", len(enc_online), "| projector", len(proj),
      "| ema parameters", sum(v.numel() for v in blob["ema"].values()))
