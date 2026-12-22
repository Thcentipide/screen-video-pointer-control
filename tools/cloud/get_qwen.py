"""Download Qwen3-0.6B (Apache-2.0) into downloads/qwen3-0.6b and check it against the SHA-256 digests the
laptop's copy matched (downloads/qwen3-0.6b/_lfs_digests.txt, shipped in the bundle). Skips files already there
and correct. Only weights, tokenizer and config files are fetched; no code from the repository runs.

python -I tools/cloud/get_qwen.py
"""
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPO = "Qwen/Qwen3-0.6B"
DEST = ROOT / "downloads" / "qwen3-0.6b"
FILES = ["config.json", "generation_config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
         "vocab.json", "merges.txt", "LICENSE"]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    from huggingface_hub import hf_hub_download
    digests = dict(line.split() for line in (DEST / "_lfs_digests.txt").read_text().splitlines() if line.strip())
    for name in FILES:
        if not (DEST / name).exists():
            hf_hub_download(REPO, name, local_dir=DEST)
            print(f"  fetched {name}")
    bad = [n for n, d in digests.items() if sha256(DEST / n) != d]
    if bad:
        print(f"DIGEST MISMATCH: {bad}; delete them and rerun")
        sys.exit(1)
    print(f"Qwen3-0.6B ready in {DEST}; digests match for {sorted(digests)}")


if __name__ == "__main__":
    main()
