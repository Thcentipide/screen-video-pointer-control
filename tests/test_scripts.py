"""Checks on the shell scripts that run on cloud machines."""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ShellScriptTest(unittest.TestCase):
    def test_no_cut_pipes_under_pipefail(self):
        # 2026-12-23: "nvidia-smi ... | head -1" on a 2-GPU machine ended train_all.sh with exit 141. head stops
        # reading after one line, the writer gets SIGPIPE, and pipefail turns that into a failure. One GPU
        # prints one line, so the laptop never showed it. Use -i 0, sed -n, or awk instead.
        bad = []
        for sh in sorted((ROOT / "tools").rglob("*.sh")):
            text = sh.read_text(encoding="utf-8")
            if "pipefail" not in text:
                continue
            for n, line in enumerate(text.splitlines(), 1):
                code = line.split("#", 1)[0]
                if re.search(r"\|\s*(head\b|grep\s+-[a-zA-Z]*[qm])", code):
                    bad.append(f"{sh.relative_to(ROOT)}:{n}: {line.strip()}")
        self.assertEqual(bad, [])

    def test_stage_sizes_are_samples_not_steps(self):
        # 2026-12-23: the old per-GPU step defaults asked 8 GPUs for 5-100x the planned samples.
        # Sizes are now samples; steps = ceil(samples / (batch x GPUs)).
        import os
        import shutil
        import subprocess
        bash = shutil.which("bash")
        if os.name == "nt":       # on Windows "bash" may be WSL's, which cannot see this folder; use Git's bash
            git = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Git" / "bin" / "bash.exe"
            bash = str(git) if git.exists() else None
        if not bash:
            self.skipTest("no usable bash here")
        out = {}
        for g in (8, 2):
            env = dict(os.environ, DRY="1", GPUS=str(g), GPU_MEM_MB="81559", WORKERS="10", RUN="v1", SMOKE="0")
            env.pop("STAGES", None)
            r = subprocess.run([bash, "tools/cloud/train_all.sh"], cwd=ROOT, env=env, capture_output=True, text=True,
                               timeout=60)
            self.assertEqual(r.returncode, 0, r.stderr)
            out[g] = r.stdout
        self.assertIn("train_eye.py --run v1_eye --batch 32 --no-ckpt --workers 10 --resume --steps 1954", out[8])
        self.assertIn("imitate --run v1_ctl --eye runs/v1_eye/eye.pt --batch 16 --workers 10 --resume --steps 98", out[8])
        self.assertIn("--rounds 3 --round-steps 33 --episodes 32", out[8])
        self.assertIn("--resume --steps 2344", out[8])
        self.assertIn("--steps 391", out[2])                      # same samples on 2 GPUs: 4x the steps
        self.assertIn("--rounds 3 --round-steps 131 --episodes 128", out[2])


if __name__ == "__main__":
    unittest.main()
