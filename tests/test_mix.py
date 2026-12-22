"""PSAI controller windows and simulator windows must have the same keys, dtypes and shapes: they are mixed in one
batch, and DataLoader workers stack a batch into a buffer of the first sample's type (2026-12-23: bool buttons
from track.npz against float32 from the simulator stopped the cloud smoke test). Needs encoded tasks in
data/psai_built; skipped without them."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
BUILT = ROOT / "data" / "psai_built"


class MixTest(unittest.TestCase):
    def test_psai_and_sim_windows_match(self):
        import torch
        from vac.psai.dataset import ControlWindows
        from vac.sim import SimWindows
        try:
            ps = ControlWindows(BUILT, splits=("train",), length=4, ticks=24)
        except Exception as e:
            self.skipTest(f"no encoded PSAI tasks here: {e}")
        if not ps.items:
            self.skipTest("no encoded PSAI pointer actions here")
        a, b = ps[0], SimWindows(length=4, ticks=24, seed=1)[0]
        a.setdefault("path", torch.zeros(16, 2))                 # what train_controller.Mix adds to PSAI windows
        a.setdefault("path_mask", torch.zeros(16, dtype=torch.bool))
        self.assertEqual(set(a), set(b))
        for k in a:
            if isinstance(a[k], torch.Tensor):
                self.assertEqual((a[k].dtype, a[k].shape), (b[k].dtype, b[k].shape), k)
        from vac.psai.dataset import LEAD
        self.assertEqual(a["frames"].shape[0], LEAD + 24)        # lead-in frames for the eye stream, then 24 ticks
        self.assertEqual(a["crop"].shape[0], LEAD + 24)
        self.assertEqual(a["change"].shape[0], LEAD + 24)


class LeadFramesTest(unittest.TestCase):
    def test_lead_in_before_the_video_starts_repeats_frame_one(self):
        import numpy as np
        import torch
        from vac.psai.dataset import lead_frames

        class Reader:
            def read(self, a, b):                       # frame g is filled with the value g
                return np.stack([np.full((4, 6, 3), g, np.uint8) for g in range(a, b + 1)])

        class Task:
            reader = Reader()
            tr = {"ptr": np.stack([np.full(2, g / 100, np.float32) for g in range(40)])}
            change = np.stack([np.full((17, 30), 50 if g % 2 else 0, np.uint8) for g in range(40)])

        raw, ptr, ch, age = lead_frames(Task(), -3, 5)           # 9 frames: 4 copies of frame 1, then 2..5
        self.assertEqual(raw.shape, (9, 4, 6, 3))
        self.assertEqual(raw[:, 0, 0, 0].tolist(), [1, 1, 1, 1, 1, 2, 3, 4, 5])
        self.assertTrue(np.allclose(ptr[:, 0], [0.01] * 5 + [0.02, 0.03, 0.04, 0.05]))
        self.assertEqual((ch.dtype, ch.shape, age.shape), (torch.float16, (9, 17, 30), (9, 17, 30)))
        self.assertTrue((ch[:4] == 0).all() and (age[:4] == 1).all())   # padded frames: still screen
        raw2, _, ch2, _ = lead_frames(Task(), 3, 5)                       # no padding inside the video
        self.assertEqual(raw2[:, 0, 0, 0].tolist(), [3, 4, 5])
        self.assertEqual(ch2.shape[0], 3)


class MixTimingTest(unittest.TestCase):
    def test_mix_reports_source_and_load_time(self):
        import torch
        from torch.utils.data import default_collate
        sys.path.insert(0, str(ROOT / "tools"))
        from train_controller import Mix

        class Part(torch.utils.data.Dataset):
            def __init__(self, v):
                self.v = v

            def __len__(self):
                return 100

            def __getitem__(self, i):
                return {"goal": torch.full((5,), float(self.v))}

        m = Mix([(Part(0), 0.5), (None, 0.3), (Part(2), 0.5)], 40, 3)
        self.assertEqual(m.names, ["psai", "dagger"])                 # the empty part is dropped with its name
        b = default_collate([m[i] for i in range(16)])
        self.assertEqual(b["src"].dtype, torch.int64)
        self.assertTrue(((b["src"] == 0) | (b["src"] == 1)).all())
        self.assertTrue((b["goal"][:, 0] == 2 * b["src"]).all())     # src names the part the window came from
        self.assertTrue((b["load_s"] >= 0).all() and b["path"].shape == (16, 16, 2))


if __name__ == "__main__":
    unittest.main()
