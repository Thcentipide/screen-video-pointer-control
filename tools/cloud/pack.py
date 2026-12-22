"""Build the private training archive locally. Run python -I tools/cloud/pack.py [--with-qwen].

Only export the training inputs. Labels must already be applied to task.json. Event logs, screenshots,
videos, request/response caches, keys and local run outputs must stay outside the archive.
"""
import argparse
import json
import re
import sys
import tarfile
import tempfile
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.cloud.get_qwen import FILES as QWEN_FILES  # noqa: E402
from vac.psai.events import scrub_task  # noqa: E402


def training_files(root):
    """Restrict the data subtree to the manifest, split metadata, task files and pointer tracks."""
    built = root / "data" / "psai_built"
    manifest = built / "manifest.jsonl"
    splits = json.loads((built / "splits.json").read_text())
    seen, owners = set(), {}
    yield manifest
    yield built / "splits.json"
    with manifest.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            tid = row["id"]
            if not re.fullmatch(r"[A-Za-z0-9_-]+", tid) or tid in seen:
                raise ValueError("Invalid or repeated recording ID in manifest")
            seen.add(tid)
            path = built / "tasks" / tid / "task.json"
            t = json.loads(path.read_bytes())
            if t["id"] != tid or splits[tid] != row["split"] or t["split"] != row["split"]:
                raise ValueError(f"Inconsistent task or split for {tid}")
            before = json.dumps(t)
            if json.dumps(scrub_task(t)) != before:
                raise ValueError(f"Unscrubbed task {tid}. Run tools/psai_build.py scrub first.")
            for group in (("task", t["task_id"]), ("video", t.get("dup_of") or tid)):
                if group[1] and owners.setdefault(group, t["split"]) != t["split"]:
                    raise ValueError("Split conflict. Run tools/psai_build.py dups first.")
            yield path
            yield path.with_name("track.npz")
    if not seen:
        raise ValueError("Empty manifest")


def bundle_files(root, with_qwen=False):
    for folder in ("vac", "tools", "bench"):
        yield from sorted((root / folder).rglob("*.py"))
    for name in ("train.py", "README.md", "docs/data_pipeline.md", "docs/training.md",
                 "tools/cloud/requirements.txt", "tools/cloud/setup_vm.sh", "tools/cloud/prepare_data.sh",
                 "tools/cloud/train_all.sh"):
        yield root / name
    yield from training_files(root)
    qwen = root / "downloads" / "qwen3-0.6b"
    yield qwen / "_lfs_digests.txt"
    if with_qwen:
        for name in QWEN_FILES:
            yield qwen / name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "dist" / "vac_bundle.tar.gz")
    ap.add_argument("--with-qwen", action="store_true")
    a = ap.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    # Publish only after every file has passed validation and gzip has closed successfully.
    with tempfile.TemporaryDirectory(dir=a.out.parent) as tmp:
        slim = Path(tmp) / "eye.pt"
        blob = torch.load(ROOT / "weights/levjepa_vit-b.pt", map_location="cpu", weights_only=True, mmap=True)
        torch.save({k: blob[k] for k in ("ema", "size", "source")}, slim)
        del blob
        archive = Path(tmp) / "bundle.tar.gz"
        with tarfile.open(archive, "w:gz", compresslevel=4, dereference=True) as tar:
            for path in bundle_files(ROOT, a.with_qwen):
                if not path.is_file() or path.resolve() != path:
                    raise ValueError(f"Missing or linked input: {path}")
                tar.add(path, arcname=path.relative_to(ROOT).as_posix(), recursive=False)
            tar.add(slim, arcname="weights/levjepa_vit-b.pt", recursive=False)
            n = len(tar.members)
        archive.replace(a.out)
    print(f"{n} files -> {a.out} ({a.out.stat().st_size / 1e9:.2f} GB) in {time.time() - t0:.0f}s")
    print("Private dataset. Keep the bundle off public storage.")


if __name__ == "__main__":
    main()
