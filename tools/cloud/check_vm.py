"""Check that this machine can run the pipeline: GPUs, bf16, the x264 encoder, CPU threads, free disk.

python -I tools/cloud/check_vm.py
"""
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ok = True


def say(good, msg):
    global ok
    ok &= bool(good)
    print(("  ok    " if good else "  FAIL  ") + msg)


import torch  # noqa: E402

print(f"python {sys.version.split()[0]}, torch {torch.__version__} (CUDA {torch.version.cuda})")
say(torch.cuda.is_available(), "CUDA available")
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"        GPU {i}: {p.name}, {p.total_memory / 2**30:.0f} GB")
if torch.cuda.is_available():
    say(torch.cuda.is_bf16_supported(), "bfloat16 supported")
    a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    torch.cuda.synchronize()
    say(torch.isfinite(a @ a).all().item(), "matrix multiply on the GPU")

import av  # noqa: E402

try:
    av.codec.Codec("libx264", "w")
    say(True, f"PyAV {av.__version__} has the libx264 encoder")
except Exception as e:  # noqa: BLE001
    say(False, f"PyAV {av.__version__} lacks libx264 ({e}); encode cannot run")

n = os.cpu_count() or 1
say(n >= 8, f"{n} CPU threads (encode uses one per video; loaders need about 6 per GPU)")
free = shutil.disk_usage(ROOT).free / 1e9
say(free >= 70, f"{free:.0f} GB free disk here (need about 70: 17 GB source videos, 46 GB encoded, weights)")
for p in ("data/psai_built/manifest.jsonl", "weights/levjepa_vit-b.pt"):
    say((ROOT / p).exists(), f"{p} present (from the bundle)")
print("all checks passed" if ok else "some checks failed")
sys.exit(0 if ok else 1)
