"""Offline tests of the dashboard's status module, the local dashboard server, stop-on-request in training, and
the Modal wrapper's plain helpers (with a stand-in for the modal package)."""
import base64
import importlib
import json
import os
import sys
import tempfile
import threading
import time
import types
import unittest
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools" / "cloud"))
sys.path.insert(0, str(ROOT / "tests"))
import fake_volume  # noqa: E402
import runstatus as R  # noqa: E402


class StatusTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.now = time.time()

    def tearDown(self):
        self.tmp.cleanup()

    def test_collect_reads_every_part(self):
        fake_volume.build(self.root, self.now)
        d = R.collect(self.root, self.now)
        self.assertEqual({j["job"] for j in d["jobs"]}, {"download", "encode", "preflight", "label", "train"})
        lab = d["labels"]["nemotron"]
        self.assertEqual((lab["tasks_done"], lab["tasks_failed"], lab["tasks_total"]), (392, 8, 3000))
        self.assertGreater(lab["coverage"], 0.98)
        self.assertTrue(lab["eta_min"] > 0)
        self.assertEqual(lab["samples"][0]["command"], "open the Settings menu")
        run = d["runs"][0]
        self.assertEqual((run["run"], run["step"], run["total_steps"]), ("v1_eye", 1200, 20000))
        self.assertAlmostEqual(run["steps_per_h"], 600, delta=1)
        self.assertIn("val_loss", run["evals"])
        self.assertEqual(len(d["gpu"]["latest"]), 8)
        self.assertEqual(d["data"]["encoded"], 3080)
        self.assertGreater(d["cost_usd"], 70)                    # 2 h on 8 H100s dominates
        msgs = " ".join(a["message"] for a in d["alerts"])
        self.assertIn("8 tasks failed", msgs)
        self.assertNotIn("not a number", msgs)
        json.dumps(d, allow_nan=False)                           # what the dashboard serves must be strict JSON

    def test_nan_loss_raises_an_error_alert(self):
        fake_volume.build(self.root, self.now, nan_run=True)
        d = R.collect(self.root, self.now)
        self.assertTrue(any(a["level"] == "error" and "not a number" in a["message"] for a in d["alerts"]))
        json.dumps(d, allow_nan=False)

    def test_dead_container_is_flagged(self):
        fake_volume.build(self.root, self.now, stale_train=True)
        d = R.collect(self.root, self.now)
        self.assertTrue(any("container may have died" in a["message"] for a in d["alerts"]))

    def test_idle_gpus_and_rising_loss(self):
        fake_volume.build(self.root, self.now)
        with (self.root / "status" / "gpu.jsonl").open("w") as f:
            for k in range(40):
                f.write(json.dumps({"time": self.now - 1200 + 30 * k, "index": 0, "util": 12, "mem_used": 1,
                                    "mem_total": 80}) + "\n")
        with (self.root / "runs" / "v1_eye" / "log.jsonl").open("a") as f:
            for s in range(1220, 1400, 20):
                f.write(json.dumps({"step": s, "time_h": s / 600, "skipped": 0, "loss": 5.0, "grad": 1.0}) + "\n")
        msgs = " ".join(a["message"] for a in R.collect(self.root, self.now)["alerts"])
        self.assertIn("busy over 10 min", msgs)
        self.assertIn("loss is rising", msgs)

    def test_write_status_merges_and_keeps_start(self):
        a = R.write_status(self.root, "x", state="running", detail="one")
        time.sleep(0.01)
        b = R.write_status(self.root, "x", detail="two")
        self.assertEqual((b["state"], b["detail"], b["started"]), ("running", "two", a["started"]))

    def test_job_cost(self):
        s = {"state": "done", "started": 0, "ended": 3600, "resources": {"gpu": "H100:8", "cpu": 48, "mem_gib": 256}}
        self.assertAlmostEqual(R.job_cost(s), 8 * 4.29 + 48 * 0.0472 + 256 * 0.008, places=1)

    def test_basic_auth(self):
        ok = "Basic " + base64.b64encode(b"anyone:s3cret").decode()
        self.assertTrue(R.check_basic_auth(ok, "s3cret"))
        self.assertFalse(R.check_basic_auth(ok, "other"))
        self.assertFalse(R.check_basic_auth(None, "s3cret"))
        self.assertFalse(R.check_basic_auth("Basic !!!", "s3cret"))
        self.assertFalse(R.check_basic_auth(ok, ""))             # no password configured: nobody gets in

    def test_empty_volume(self):
        d = R.collect(self.root, self.now)
        self.assertEqual((d["jobs"], d["runs"], d["labels"], d["gpu"]), ([], [], {}, None))


class SelfHostedLabelStatusTest(unittest.TestCase):
    def test_spend_budget_and_alerts(self):
        now = time.time()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_volume.build(root, now)
            prog = root / "data" / "psai_built" / "labels" / "progress_local.jsonl"
            prog.write_text("".join(json.dumps({"tid": f"q{k}", "status": "sent", "time": now - 60 + k, "labels": 5,
                                                "expected": 5, "requests": 1}) + "\n" for k in range(40)))
            R.write_status(root, "label", provider="local", tasks_total=100, max_usd=10, pilot=True,
                           spend={"spent_usd": 4.0, "projected_usd": 12.5, "tasks_per_h": 300},
                           full_run_projection=7.2, thinking_off=True)
            d = R.collect(root, now)
            L = d["labels"]["local"]
            self.assertEqual((L["tasks_done"], L["tasks_total"], L["max_usd"], L["full_run_projection"]),
                             (40, 100, 10, 7.2))
            self.assertIsNone(d["labels"]["nemotron"]["tasks_total"])     # the job's total is not the other's
            msgs = [a["message"] for a in d["alerts"]]
            self.assertTrue(any("over the $10 budget" in m for m in msgs), msgs)
            R.write_status(root, "label", budget_hit=True, state="stopped")
            msgs = [a["message"] for a in R.collect(root, now)["alerts"]]
            self.assertTrue(any("stopped at the $10 budget" in m for m in msgs), msgs)


class LocalDashboardTest(unittest.TestCase):
    def test_serves_page_status_and_stop(self):
        from http.server import ThreadingHTTPServer
        import dash_local
        with tempfile.TemporaryDirectory() as tmp:
            fake_volume.build(Path(tmp))
            srv = ThreadingHTTPServer(("127.0.0.1", 0), dash_local.make_handler(tmp))
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            base = f"http://127.0.0.1:{srv.server_address[1]}"
            try:
                self.assertIn(b"VAC runs", urllib.request.urlopen(base + "/").read())
                d = json.loads(urllib.request.urlopen(base + "/api/status").read())
                self.assertIn("alerts", d)
                req = urllib.request.Request(base + "/api/stop/label", data=b"{}", method="POST")
                with self.assertRaises(urllib.error.HTTPError):          # no X-Requested-By header
                    urllib.request.urlopen(req)
                req.add_header("X-Requested-By", "vac-dashboard")
                urllib.request.urlopen(req).read()
                self.assertTrue((Path(tmp) / "data" / "psai_built" / "labels" / "STOP").exists())
            finally:
                srv.shutdown()
                srv.server_close()


class StopTest(unittest.TestCase):
    def make(self, run):
        from vac.trainutil import Trainer
        return Trainer(SimpleNamespace(seed=0, run=run, log_every=1))

    def test_stop_file(self):
        run = f"_test_stop_{os.getpid()}"
        try:
            tr = self.make(run)
            self.assertFalse(tr.stop_requested(0))
            (tr.out / "STOP").touch()
            self.assertFalse(tr.stop_requested(3))               # only checked every 10 steps
            self.assertTrue(tr.stop_requested(10))
        finally:
            import shutil
            shutil.rmtree(ROOT / "runs" / run, ignore_errors=True)

    def test_modal_control_flag(self):
        from vac import trainutil
        fake = types.ModuleType("modal")
        flags = {"stop:train": True}
        fake.Dict = SimpleNamespace(from_name=lambda name: SimpleNamespace(get=lambda k, d=None: flags.get(k, d)))
        trainutil._DICTS.clear()
        with patch.dict(sys.modules, {"modal": fake}), patch.dict(os.environ, {"VAC_CONTROL_DICT": "vac-control"}):
            self.assertTrue(trainutil.control_flag(("stop:train",)))
            self.assertFalse(trainutil.control_flag(("stop:other",)))
        trainutil._DICTS.clear()
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("VAC_CONTROL_DICT", None)
            self.assertFalse(trainutil.control_flag(("stop:train",)))


def fake_modal():
    """Just enough of the modal package for tools/cloud/modal_app.py to import."""
    m = types.ModuleType("modal")

    class Img:
        def __getattr__(self, name):
            return lambda *a, **k: self

    class App:
        def __init__(self, name):
            self.name = name

        def function(self, **k):
            return lambda f: f

        def local_entrypoint(self, **k):
            return lambda f: f

    m.App = App
    m.Image = SimpleNamespace(debian_slim=lambda **k: Img(), from_registry=lambda *a, **k: Img())
    m.Volume = SimpleNamespace(from_name=lambda *a, **k: SimpleNamespace(commit=lambda: None, reload=lambda: None))
    m.Dict = SimpleNamespace(from_name=lambda *a, **k: {})
    m.Secret = SimpleNamespace(from_name=lambda *a, **k: None)
    m.asgi_app = lambda **k: (lambda f: f)
    m.concurrent = lambda **k: (lambda f: f)
    return m


class ModalHelpersTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict(sys.modules, {"modal": fake_modal()}):
            sys.modules.pop("modal_app", None)
            cls.M = importlib.import_module("modal_app")

    def test_every_job_is_defined(self):
        for name in ("download", "encode_chunk", "verify", "data", "label", "train", "train_check", "preflight",
                     "preflight_gpu", "dashboard", "status_json", "upload", "status", "fetch",
                     "get_label_model", "label_local", "label_selfhost"):
            self.assertTrue(callable(getattr(self.M, name)), name)

    def test_start_args_validate_dashboard_input(self):
        M = self.M
        self.assertEqual(M.start_args("label", {"provider": "nemotron"}), ("label", {"provider": "nemotron"}, "label"))
        self.assertEqual(M.start_args("train", {"run": "v2", "stages": "eye controller"}),
                         ("train", {"run": "v2", "stages": "eye controller"}, "train"))
        self.assertEqual(M.start_args("train_smoke", {})[0], "train_check")
        for job, body in [("label", {"provider": "deepseek"}), ("train", {"run": "../x"}),
                          ("train", {"stages": "eye rm"}), ("shell", {})]:
            with self.assertRaises(ValueError):
                M.start_args(job, body)

    def test_start_args_for_self_hosted_labels(self):
        M = self.M
        self.assertEqual(M.start_args("label_local_pilot", {}),
                         ("label_selfhost", {"limit": 100, "max_usd": 3.0, "thinking": "off"}, "label"))
        self.assertEqual(M.start_args("label_local", {"max_usd": "8"}),
                         ("label_selfhost", {"limit": 0, "max_usd": 8.0, "thinking": "off"}, "label"))
        for body in ({"max_usd": "abc"}, {"max_usd": "-1"}, {"max_usd": "500"}, {"thinking": "high"}):
            with self.assertRaises(ValueError):
                M.start_args("label_local", body)

    def test_job_heartbeat_keeps_a_long_step_fresh(self):
        M = self.M
        with tempfile.TemporaryDirectory() as d, patch.object(M, "VOL", d):
            p = Path(d, "status", "encode.json")
            job = M.Job("encode", {"cpu": 1}, register=False)
            t0 = json.loads(p.read_text())["updated"]
            time.sleep(0.05)
            beat = threading.Thread(target=job._beat, kwargs={"every": 0.02}, daemon=True)
            beat.start()
            time.sleep(0.2)
            self.assertGreater(json.loads(p.read_text())["updated"], t0)     # no progress, still looks alive
            job.finish("done")
            beat.join(1)
            self.assertFalse(beat.is_alive())                                 # stops once the job ends
            self.assertEqual(json.loads(p.read_text())["state"], "done")

    def test_stage_label_tasks_copies_only_chosen_tasks(self):
        with tempfile.TemporaryDirectory() as d:
            src, dst = Path(d, "vol"), Path(d, "local")
            for tid in ("t1", "t2", "t3"):
                (src / "tasks" / tid).mkdir(parents=True)
                (src / "tasks" / tid / "task.json").write_text("{}")
                (src / "tasks" / tid / "video.mp4").write_bytes(b"x" * 10)
                (src / "tasks" / tid / "track.npz").write_bytes(b"y")
            (src / "manifest.jsonl").write_text("")
            try:
                nf, nb, _ = self.M.stage_label_tasks(src, dst, ["t1", "t3"])
            except OSError as e:                     # symlinks need developer mode on Windows
                self.skipTest(f"no symlinks here: {e}")
            self.assertEqual((nf, nb), (4, 2 * (2 + 10)))
            self.assertTrue((dst / "tasks" / "t3" / "video.mp4").exists())
            self.assertFalse((dst / "tasks" / "t2").exists())
            self.assertFalse((dst / "tasks" / "t1" / "track.npz").exists())
            (dst / "labels" / "progress_local.jsonl").write_text("{}\n")      # writes land in the volume
            self.assertTrue((src / "labels" / "progress_local.jsonl").exists())

    def test_pick_label_ids_takes_the_first_eligible_tasks(self):
        import tools.psai_label as PL
        with patch.object(PL, "ids_to_label", lambda out, limit=0: ["a", "b", "c"]):
            self.assertEqual(self.M.pick_label_ids(Path("."), 2), (["a", "b", "c"], ["a", "b"]))
            self.assertEqual(self.M.pick_label_ids(Path("."), 0), (["a", "b", "c"], ["a", "b", "c"]))
            with self.assertRaises(SystemExit):
                self.M.pick_label_ids(Path("."), 5)

    def test_send_uses_a_given_task_list_without_rescanning(self):
        import tools.psai_label as PL

        def no_scan(*a, **k):
            raise AssertionError("rescanned every task file")

        with tempfile.TemporaryDirectory() as d, patch.object(PL, "ids_to_label", no_scan), \
                patch.object(PL, "_send_one", lambda out, tid, provider: (tid, "cached", None)):
            counts = PL.cmd_send(SimpleNamespace(out=Path(d), provider="local", limit=2, workers=2, yes=True,
                                                 ids=["a", "b"]))
        self.assertEqual(counts, {"cached": 2})

    def test_project_cost(self):
        p = self.M.project_cost(3600, 1800, 100, 300, 5.0)       # 1 h so far, 200 tasks an hour, 200 left
        self.assertEqual((p["spent_usd"], p["tasks_per_h"], p["hours_left"], p["projected_usd"]), (5.0, 200, 1.0, 10.0))
        self.assertIsNone(self.M.project_cost(600, 0, 0, 300, 5.0)["projected_usd"])
        self.assertEqual(self.M.project_cost(3600, 1800, 300, 300, 5.0)["projected_usd"], 5.0)

    def test_pick_thinking_off(self):
        A, B, C = {"a": 1}, {"b": 1}, {"c": 1}

        def post(kw):
            if kw is B:
                raise RuntimeError("HTTP 400 unknown kwarg")
            msg = {"content": "42", "reasoning": "let me think" if kw is A else None}
            return {"choices": [{"message": msg}], "usage": {"completion_tokens": 3}}

        kw, notes = self.M.pick_thinking_off(post, (A, B, C))
        self.assertIs(kw, C)
        self.assertEqual(len(notes), 3)
        self.assertIn("RuntimeError", notes[1])
        kw, _ = self.M.pick_thinking_off(lambda k: {"choices": [{"message": {"content": "<think>x</think>42"}}]}, (A,))
        self.assertIsNone(kw)

    def test_model_dir_and_quiet_lines(self):
        self.assertEqual(self.M.model_dir("Qwen/Qwen4-35B-A3B-FP8").name, "Qwen__Qwen4-35B-A3B-FP8")
        self.assertTrue(any(q in 'INFO "POST /v1/chat/completions HTTP/1.1" 200' for q in self.M.QUIET))

    def test_encode_todo_and_copy(self):
        M = self.M
        with tempfile.TemporaryDirectory() as tmp:
            built, vids = Path(tmp, "built"), Path(tmp, "videos")
            vids.mkdir()
            specs = {"a": {"source": "x"}, "b": {"source": "x", "excluded": True}, "c": {"source": "x", "encoded": True},
                     "d": {"source": "x"}, "e": {}}
            for tid, v in specs.items():
                (built / "tasks" / tid).mkdir(parents=True)
                (built / "tasks" / tid / "task.json").write_text(json.dumps({"video": v}))
            for tid in "abc":
                (vids / f"{tid}.mp4").write_bytes(b"0")
            for f in ("video.mp4", "change.npy"):
                (built / "tasks" / "c" / f).write_bytes(b"1")
            todo, missing = M.encode_todo(built, vids)
            self.assertEqual((todo, missing), (["a"], ["d"]))
            (built / "manifest.jsonl").write_text("{}\n")
            (built / "splits.json").write_text("{}")
            n, size = M.copy_training_data(built, Path(tmp, "local"))
            self.assertEqual(n, 5 + 2)                           # 5 task.json + c's video and change map
            self.assertTrue(Path(tmp, "local", "tasks", "c", "video.mp4").exists())

    def test_clean_and_chunks(self):
        self.assertEqual(self.M.clean({"a": [1.0, float("nan"), float("inf")]}), {"a": [1.0, None, None]})
        self.assertEqual(self.M.chunks(list(range(5)), 2), [[0, 1], [2, 3], [4]])

    def test_setup_links_data_folders(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, volr = Path(tmp, "code"), Path(tmp, "vol")
            code.mkdir()
            cwd = os.getcwd()
            try:
                self.M.setup(local_data=str(Path(tmp, "local")), code=str(code), vol_root=str(volr))
            except OSError as e:                                 # Windows without symlink rights
                self.skipTest(f"symlinks not allowed here: {e}")
            finally:
                os.chdir(cwd)
            def target(p):                                       # Windows adds a \\?\ prefix
                return os.readlink(p).removeprefix("\\\\?\\").replace("\\", "/")
            self.assertTrue((code / "runs").is_symlink())
            self.assertEqual(target(code / "data"), Path(tmp, "local").as_posix())
            self.assertEqual(target(code / "weights"), (volr / "weights").as_posix())


if __name__ == "__main__":
    unittest.main()
