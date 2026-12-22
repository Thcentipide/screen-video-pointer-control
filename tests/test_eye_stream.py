"""EyeStream (training-time stream of the frozen eye) against whole-clip encoding and the live vac.levjepa.Stream,
with a small random encoder on the CPU in float32."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from vac.eye import Eye, EyeStream, encode, stream_features  # noqa: E402
from vac.levjepa import Stream  # noqa: E402

H, W = 64, 96          # 4 x 6 patches
N = (H // 16) * (W // 16)


def small_eye(seed=0):
    torch.manual_seed(seed)
    eye = Eye("S", motion=True).eval()
    for p in eye.parameters():                      # random weights, motion layer included (it starts at zero)
        torch.nn.init.normal_(p, std=0.02)
    return eye


class EyeStreamTest(unittest.TestCase):
    def test_first_full_step_equals_whole_clip(self):
        eye = small_eye()
        g = torch.Generator().manual_seed(1)
        video = torch.randint(0, 256, (2, 4, 3, H, W), dtype=torch.uint8, generator=g)
        maps = torch.rand(2, 4, 2, H // 16, W // 16, generator=g)
        whole = encode(eye, video, maps)                              # (B, 1 + 4N, C), [CLS] first
        s = EyeStream(eye, cls=True)
        for j in range(4):
            out = s.step(video[:, j], maps[:, j])
        torch.testing.assert_close(out[:, 1:], whole[:, 1 + 3 * N:], atol=1e-4, rtol=1e-4)   # last frame's patches
        torch.testing.assert_close(out[:, 0], whole[:, 0], atol=1e-4, rtol=1e-4)            # [CLS] sees the clip

    def test_matches_live_stream(self):
        eye = small_eye(2)
        enc = eye.enc
        g = torch.Generator().manual_seed(3)
        frames = torch.randint(0, 256, (9, 3, H, W), dtype=torch.uint8, generator=g)
        live = Stream(enc, H // 16, W // 16, past=3, every=1, graphs=False)
        norm = lambda f: ((f.float() / 255 - enc.mean[:, :, 0]) / enc.std[:, :, 0])  # noqa: E731
        live.prime(norm(frames[:1]))
        ours = EyeStream(eye)
        ours.prime(frames[:1])
        for j in range(1, 9):
            want = live.step(norm(frames[j:j + 1]), path="ref")
            got = ours.step(frames[j:j + 1])
            torch.testing.assert_close(got, want, atol=1e-4, rtol=1e-4, msg=f"frame {j}")

    def test_stream_features_shapes_and_window(self):
        eye = small_eye(4)
        g = torch.Generator().manual_seed(5)
        fr = torch.randint(0, 256, (2, 7, 3, H, W), dtype=torch.uint8, generator=g)
        cr = torch.randint(0, 256, (2, 7, 3, 32, 32), dtype=torch.uint8, generator=g)
        ch, ag = torch.rand(2, 7, H // 16, W // 16, generator=g), torch.rand(2, 7, H // 16, W // 16, generator=g)
        f = stream_features(eye, fr, cr, ch, ag, dtype=torch.bfloat16)
        ov, c = f["ov"], f["cr"]
        self.assertEqual(sorted(f), ["cr", "ov"])
        self.assertEqual((ov.shape, c.shape, ov.dtype), ((2, 4, N, 384), (2, 4, 4, 384), torch.bfloat16))
        whole = encode(eye, fr[:, :4], torch.stack([ch[:, :4], ag[:, :4]], 2))   # tick 0 = whole first clip
        torch.testing.assert_close(ov[:, 0].float(), whole[:, 1 + 3 * N:], atol=2e-2, rtol=2e-2)
        g = stream_features(eye, fr, cr, ch, ag, cls=True)        # [CLS] leaves the patches alone
        torch.testing.assert_close(g["ov"], stream_features(eye, fr, cr, ch, ag)["ov"].float(), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(g["ov_cls"][:, 0], whole[:, 0], atol=1e-4, rtol=1e-4)
        self.assertEqual(g["cr_cls"].shape, (2, 4, 384))


if __name__ == "__main__":
    unittest.main()
