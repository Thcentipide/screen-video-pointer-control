"""Check vac/qwen3.py against the Hugging Face transformers Qwen3 on the downloaded Qwen3-0.6B.
Runs in float32 on the CPU (or --device cuda), offline. Checks: tied LM head, logits and hidden states,
KV-cache prefill + extension, the embeds path, and a short greedy continuation from both models.
Usage: python -I tools/check_qwen3.py <qwen folder> [--device cpu|cuda]
"""
import os
import sys
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402
from transformers import AutoModelForCausalLM  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vac.qwen3 import load_qwen3  # noqa: E402

folder = Path(sys.argv[1])
dev = sys.argv[sys.argv.index("--device") + 1] if "--device" in sys.argv else "cpu"
torch.manual_seed(0)

with safe_open(str(folder / "model.safetensors"), "pt") as f:
    same = torch.equal(f.get_tensor("lm_head.weight"), f.get_tensor("model.embed_tokens.weight"))
print("lm_head.weight identical to embed_tokens.weight:", same)

tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
ours = load_qwen3(folder, device=dev, dtype=torch.float32)
ref = AutoModelForCausalLM.from_pretrained(str(folder), dtype=torch.float32, local_files_only=True).to(dev).eval()

prompts = ["The capital of France is",
           "Click the blue Submit button in the bottom right corner of the form, then wait for the page to load.",
           "def fibonacci(n):\n    if n < 2:\n        return n\n    return"]
worst = 0.0
with torch.no_grad():
    for p in prompts:
        ids = torch.tensor([tok.encode(p).ids], device=dev)
        r = ref(ids, output_hidden_states=True)
        lo, hs = ours(ids, hidden_layers=(1, 14, 27))
        d_logits = (lo - r.logits).abs().max().item()
        d_hs = {k: (hs[k] - r.hidden_states[k]).abs().max().item() for k in hs}
        same_top = torch.equal(lo.argmax(-1), r.logits.argmax(-1))
        worst = max(worst, d_logits)
        print(f"{len(ids[0]):3d} tokens | max |logit diff| {d_logits:.2e} | hidden diffs {', '.join(f'L{k} {v:.1e}' for k, v in d_hs.items())} "
              f"| same argmax everywhere: {same_top}")

    ids = torch.tensor([tok.encode(prompts[1]).ids], device=dev)
    full, _ = ours(ids)
    caches = ours.new_caches()
    a, _ = ours(ids[:, :10], caches=caches)
    b, _ = ours(ids[:, 10:], start=10, caches=caches)
    print("KV cache prefill+extend vs full: max diff", torch.cat([a, b], 1).sub(full).abs().max().item())
    e, _ = ours(embeds=ours.embed_tokens(ids))
    print("embeds path vs ids path: max diff", (e - full).abs().max().item())

    for name, m in (("ours", ours), ("ref", ref)):
        ids = torch.tensor([tok.encode(prompts[0]).ids], device=dev)
        for _ in range(12):
            lo = m(ids)[0] if name == "ours" else m(ids).logits
            ids = torch.cat([ids, lo[:, -1:].argmax(-1)], 1)
        print(f"greedy ({name}):", repr(tok.decode(ids[0].tolist())))
print("PASS" if worst < 1e-3 else "CHECK: logits differ by more than 1e-3")
