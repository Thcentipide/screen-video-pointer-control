"""Offline regression tests. No model weights, live API, GPU or PSAI recordings are needed."""
import io
import json
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.cloud import pack
from tools.psai_build import connected_splits, stage_dups, write_manifest
from tools.psai_label import cmd_apply, cmd_send, ids_to_label
from tools.train_bridge import bridge_data
from vac.psai import events, label
from vac.psai.dataset import CommandSamples, TRACKS


def click(i):
    return dict(i=i, type="click", f_down=7, f_up=8, f_onset=5, in_video=True, u=.3, v=.5,
                rule="left-click at (0.30, 0.50)")


class PipelineTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(TRACKS.d.clear)
        self.root = Path(tmp.name).resolve()
        self.out = self.root / "data" / "psai_built"
        self.videos = self.root / "videos"
        self.videos.mkdir()
        self.args = SimpleNamespace(out=self.out, videos=self.videos, data=self.out, smoke=False,
                                    steps=100, overfit=0, batch=1, val_batches=1, limit=1, yes=False)

    def task(self, tid, split="train", actions=None, **overrides):
        d = self.out / "tasks" / tid
        d.mkdir(parents=True)
        t = dict(id=tid, task_id=tid, split=split, task="test", app="app", steps=[], login_task=False,
                 video=dict(source="file", aligned=True, encoded=True, encoded_frames=15, frames=15),
                 actions=actions if actions is not None else [click(0)])
        t.update(overrides)
        (d / "task.json").write_text(json.dumps(t))
        (d / "video.mp4").write_bytes(b"fixture")
        np.savez(d / "track.npz", ptr=np.zeros((15, 2), np.float32))
        return d

    def index(self):
        rows = write_manifest(self.out)
        (self.out / "splits.json").write_text(json.dumps({r["id"]: r["split"] for r in rows}))

    def test_privacy_after_merge(self):
        def part(text):
            return dict(type="type", text=events.scrub(text), t_up=1, t_down=1, window="", window_after="",
                        enter=False, edited=False)
        for left, right, masked in (("person@", "example.org", "[email]"), ("123", "456", "[number]")):
            a, = events.merge_typing([part(left), part(right)])
            self.assertEqual(a["text"], masked)
            self.assertIn(masked, events.rule_caption(a))

    def test_legacy_text_scrubbed_at_request_boundary(self):
        a = dict(click(0), type="type", text="person@example.org", enter=False, rule="type person@example.org")
        self.task("a", actions=[a], steps=["Call 123456"])
        with patch.object(label, "FrameReader") as reader:
            reader.return_value.read.return_value = np.zeros((1, 12, 12, 3), np.uint8)
            with patch.object(label, "panel", return_value=b"jpeg"):
                (_, messages, images), = label.build_requests(self.out, "a")
            reader.return_value.close.assert_called_once()
        self.assertEqual(len(images), 1)
        self.assertNotIn("person@", str(messages))
        self.assertNotIn("123456", str(messages))
        self.assertIn("[email]", str(messages))

    def test_pilot_filters_before_limit(self):
        self.task("a", login_task=True)
        self.task("b", video={"aligned": True, "encoded": False})
        self.task("c", actions=[dict(click(0), recorder=True)])
        self.task("d", actions=[dict(click(0), type="key", keys="tab")])
        self.task("e", video={"aligned": True, "encoded": True, "excluded": "bad"})
        self.task("f")
        self.index()
        self.assertEqual(ids_to_label(self.out, 1), ["f"])
        with self.assertRaises(SystemExit):
            ids_to_label(self.out, 2)
        with self.assertRaises(ValueError):
            label.build_requests(self.out, "a")
        with patch.object(label, "send") as sender, self.assertRaises(SystemExit):
            cmd_send(self.args)
        sender.assert_not_called()

    def test_transitive_splits(self):
        ids = dict(a="one", b="two", c="two", d="three", e="other")
        groups = [["a", "b"], ["c", "d"]]
        splits = dict(a="train", b="val", c="val", d="new_app", e="train")
        fixed = connected_splits(ids, groups, splits)
        self.assertEqual(fixed, dict(a="new_app", b="new_app", c="new_app", d="new_app", e="train"))
        self.assertEqual(fixed, connected_splits(ids, groups[::-1], fixed))

    def test_deduplication_preserves_distinct_recordings(self):
        for tid, split, task, video in (("a", "train", "x", b"V"), ("b", "val", "y", b"V"),
                                        ("c", "val", "y", b"W")):
            self.task(tid, split, task_id=task)
            (self.videos / (tid + ".mp4")).write_bytes(video)
        self.index()
        stage_dups(self.args)
        stage_dups(self.args)
        rows = list(map(json.loads, (self.out / "manifest.jsonl").read_text().splitlines()))
        self.assertEqual([r["split"] for r in rows], ["val"] * 3)
        self.assertEqual([r["dup_of"] for r in rows], [None, "a", None])

    def test_unlabeled_data_blocked_except_diagnostics(self):
        self.task("a")
        self.index()
        with self.assertRaisesRegex(SystemExit, "Bridge blocked"):
            bridge_data(self.args)
        self.args.smoke = True
        ds, vals = bridge_data(self.args)
        self.assertEqual(len(ds.items), 1)
        self.assertFalse(vals)

    def test_partial_labels_and_validation(self):
        for split in ("train", "val", "new_app"):
            self.task(split, split, actions=[click(0), click(1)])
        self.index()
        responses = self.out / "labels" / "responses"
        responses.mkdir(parents=True)
        for split in ("train", "val", "new_app"):
            result = {"answers": {"1": {"command": "Click save", "paraphrases": ["Click (0.30, 0.50)"]}},
                      "problems": []}
            (responses / (split + ".json")).write_text(json.dumps(result))
            cmd_apply(self.args)
            if split != "new_app":
                with self.assertRaisesRegex(SystemExit, "Bridge blocked"):
                    bridge_data(self.args)
        ds, vals = bridge_data(self.args)
        for dataset in (ds, *vals.values()):
            self.assertEqual(len(dataset.items), 1)
            idx, a = dataset.items[0]
            self.assertEqual(dataset.texts(dataset.tasks[idx], a), [("command", "Click save")])
        self.assertTrue(all(json.loads(r)["labelled"] for r in (self.out / "manifest.jsonl").read_text().splitlines()))

    def test_reject_rule_labels_and_slips(self):
        self.task("a", actions=[dict(click(0), command="Click (0.30, 0.50)"),
                                dict(click(1), command="Click save", useful=False),
                                dict(click(2), command="   ")])
        self.index()
        self.assertEqual(CommandSamples(self.out).items, [])

    def test_real_tar_allowlist(self):
        d = self.task("a")
        self.index()
        for f in (d / "events.json.gz", d / ".env", self.out / "labels/images/f.jpg",
                  self.out / "labels/requests/a.json", self.out / "labels/responses/a.json",
                  self.out / "qa/a.jpg", self.out / "secrets.txt"):
            f.parent.mkdir(exist_ok=True, parents=True)
            f.write_bytes(b"private")
        data = io.BytesIO()
        with tarfile.open(fileobj=data, mode="w") as tar:
            for path in pack.training_files(self.root):
                tar.add(path, arcname=path.relative_to(self.out).as_posix())
        data.seek(0)
        with tarfile.open(fileobj=data) as tar:
            self.assertEqual(set(tar.getnames()), {"manifest.jsonl", "splits.json", "tasks/a/task.json",
                                                   "tasks/a/track.npz"})

    def test_archive_rejects_unscrubbed_or_leaking_inputs(self):
        self.task("a", task="Email person@example.org")
        self.index()
        with self.assertRaisesRegex(ValueError, "Unscrubbed"):
            list(pack.training_files(self.root))
        path = self.out / "tasks/a/task.json"
        path.write_text(path.read_text().replace("person@example.org", "[email]"))
        self.task("b", "val", task_id="a")
        self.index()
        with self.assertRaisesRegex(ValueError, "Split conflict"):
            list(pack.training_files(self.root))


if __name__ == "__main__":
    unittest.main()
