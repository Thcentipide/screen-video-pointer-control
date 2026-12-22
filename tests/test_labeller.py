"""Offline tests of the labeller's request path: payloads, retries, rate limit, key handling, progress and stop.
The network is mocked; nothing is sent."""
import io
import json
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tools.psai_label as PL  # noqa: E402
from vac.psai import label as L  # noqa: E402


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def answer(content, finish="stop"):
    return FakeResponse(json.dumps({"choices": [{"message": {"content": content}, "finish_reason": finish}],
                                    "usage": {"prompt_tokens": 10, "completion_tokens": 5}}).encode())


def http_error(code, body):
    return urllib.error.HTTPError("https://x", code, "err", {}, io.BytesIO(body))


MSGS = [{"role": "system", "content": "s"},
        {"role": "user", "content": [{"type": "text", "text": "look"},
                                     {"type": "image_url", "image_url": {"url": "file:a1.jpg"}}]}]
FILES = [("a1.jpg", b"\xff\xd8fakejpeg")]


class Base(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict("os.environ", {"MOONSHOT_API_KEY": "Bearer nvapi-test", "DEEPSEEK_API_KEY": "sk-test"})
        self.env.start()
        self.sleeps = []
        self.p_sleep = patch.object(L.time, "sleep", side_effect=self.sleeps.append)
        self.p_sleep.start()
        self.p_rate = patch.object(L.RATE, "wait", lambda rpm: None)
        self.p_rate.start()

    def tearDown(self):
        patch.stopall()


class PayloadTest(Base):
    def capture(self, provider):
        seen = {}

        def fake(req, timeout):
            seen["url"], seen["headers"] = req.full_url, dict(req.header_items())
            seen["body"] = json.loads(req.data)
            return answer('{"actions": []}')

        with patch.object(L.urllib.request, "urlopen", side_effect=fake):
            ans, usage = L.send(MSGS, FILES, provider)
        return seen, ans, usage

    def test_nemotron_sends_data_url_images_and_no_json_mode(self):
        seen, ans, usage = self.capture("nemotron")
        self.assertEqual(seen["url"], "https://integrate.api.nvidia.com/v1/chat/completions")
        b = seen["body"]
        self.assertEqual(b["model"], "nvidia/nemotron-3.5-super-vl-120b-a12b")
        self.assertNotIn("response_format", b)
        self.assertFalse(b["stream"])
        img = b["messages"][1]["content"][1]
        self.assertEqual(img["type"], "image_url")
        self.assertTrue(img["image_url"]["url"].startswith("data:image/jpeg;base64,"))
        self.assertEqual(seen["headers"]["Authorization"], "Bearer nvapi-test")   # "Bearer " not doubled
        self.assertEqual(seen["headers"]["User-agent"], "psai-labeller/0.1")
        self.assertEqual(ans, {"actions": []})
        self.assertEqual(usage["finish_reason"], "stop")

    def test_deepseek_uses_json_mode(self):
        seen, _, _ = self.capture("deepseek")
        self.assertEqual(seen["body"]["response_format"], {"type": "json_object"})

    def test_original_messages_keep_file_references(self):
        self.capture("nemotron")
        self.assertEqual(MSGS[1]["content"][1]["image_url"]["url"], "file:a1.jpg")


class RetryTest(Base):
    def test_screening_outage_is_waited_out(self):
        replies = [http_error(503, b'{"error":{"message":"content safety screening is temporarily unavailable"}}'),
                   http_error(503, b"screening unavailable"), answer('{"ok": true}')]

        def fake(req, timeout):
            r = replies.pop(0)
            if isinstance(r, Exception):
                raise r
            return r

        with patch.object(L.urllib.request, "urlopen", side_effect=fake):
            ans, _ = L.post(MSGS, "nemotron")
        self.assertEqual(ans, {"ok": True})
        self.assertEqual(self.sleeps, [60, 120])

    def test_rejected_input_is_not_retried(self):
        with patch.object(L.urllib.request, "urlopen", side_effect=http_error(422, b"input rejected by screening")):
            with self.assertRaises(L.Rejected):
                L.post(MSGS, "nemotron")
        self.assertEqual(self.sleeps, [])

    def test_gives_up_after_retries(self):
        with patch.object(L.urllib.request, "urlopen", side_effect=http_error(504, b"gateway timeout")):
            with self.assertRaises(RuntimeError):
                L.post(MSGS, "nemotron", retries=3)
        self.assertEqual(self.sleeps, [5, 10])

    def test_retry_wait_table(self):
        self.assertEqual(L.retry_wait(503, b"screening", 0), 60)
        self.assertEqual(L.retry_wait(503, b"screening", 9), 900)
        self.assertEqual(L.retry_wait(429, b"", 1), 30)
        self.assertEqual(L.retry_wait(502, b"", 2), 20)
        self.assertIsNone(L.retry_wait(401, b"bad key", 0))
        self.assertIsNone(L.retry_wait(400, b"", 0))

    def test_send_uses_provider_retries(self):
        with patch.object(L, "post", return_value=({}, {})) as p:
            L.send(MSGS, FILES, "nemotron")
        self.assertIsNone(p.call_args.args[3])          # post then uses PROVIDERS["nemotron"]["retries"] = 6


class LocalProviderTest(Base):
    """The self-hosted provider: address, model and thinking switch come from the environment the Modal job sets."""
    ENV = {"VAC_LOCAL_URL": "http://127.0.0.1:9/v1/chat/completions", "VAC_LOCAL_MODEL": "Qwen/test",
           "VAC_LOCAL_KEY": "local-test-key"}

    def capture(self, extra=None):
        seen = {}

        def fake(req, timeout):
            seen["url"], seen["headers"], seen["body"] = req.full_url, dict(req.header_items()), json.loads(req.data)
            return answer('{"A": 1}')

        with patch.dict("os.environ", dict(self.ENV, **(extra or {}))), \
                patch.object(L.urllib.request, "urlopen", side_effect=fake):
            ans, _ = L.send(MSGS, FILES, "local")
        self.assertEqual(ans, {"A": 1})
        return seen

    def test_env_sets_address_model_key_and_thinking_off(self):
        seen = self.capture()
        b = seen["body"]
        self.assertEqual(seen["url"], self.ENV["VAC_LOCAL_URL"])
        self.assertEqual(seen["headers"]["Authorization"], "Bearer local-test-key")
        self.assertEqual(b["model"], "Qwen/test")
        self.assertEqual(b["chat_template_kwargs"], L.THINKING_OFF[0])
        self.assertEqual(b["response_format"], {"type": "json_object"})
        self.assertTrue(b["messages"][1]["content"][1]["image_url"]["url"].startswith("data:image/jpeg;base64,"))

    def test_switch_found_by_the_job_is_used(self):
        b = self.capture({"VAC_LOCAL_KWARGS": '{"reasoning_effort": "off"}'})["body"]
        self.assertEqual(b["chat_template_kwargs"], {"reasoning_effort": "off"})

    def test_thinking_low_gets_room_and_qwen_sampling(self):
        b = self.capture({"VAC_LOCAL_THINKING": "low"})["body"]
        self.assertEqual(b["chat_template_kwargs"], {"reasoning_effort": "low"})
        self.assertEqual((b["max_tokens"], b["temperature"]), (24576, 1.0))

    def test_round_trip_through_a_real_local_server(self):
        """A stand-in for vLLM on 127.0.0.1: the key is checked and the JSON answer comes back parsed."""
        import http.server
        got = {}

        class H(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                got["auth"] = self.headers.get("Authorization")
                got["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                ok = got["auth"] == "Bearer local-test-key"
                out = json.dumps({"choices": [{"message": {"content": '{"ok": true}', "reasoning": None},
                                               "finish_reason": "stop"}],
                                  "usage": {"prompt_tokens": 7, "completion_tokens": 3}}).encode()
                self.send_response(200 if ok else 401)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

            def log_message(self, *a):
                pass

        srv = http.server.HTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            url = f"http://127.0.0.1:{srv.server_address[1]}/v1/chat/completions"
            with patch.dict("os.environ", dict(self.ENV, VAC_LOCAL_URL=url)):
                ans, usage = L.post([{"role": "user", "content": "hi"}], "local", timeout=10)
        finally:
            srv.shutdown()
        self.assertEqual(ans, {"ok": True})
        self.assertEqual((usage["prompt_tokens"], usage["completion_tokens"]), (7, 3))
        self.assertEqual(got["body"]["model"], "Qwen/test")
        self.assertIsNone(L.PROVIDERS["local"]["rpm"])           # no rate cap on our own server

    def test_cost_is_paid_by_gpu_time(self):
        self.assertEqual(L.cost(1e6, 1e6, "local")["per_token"], 0.0)


class SmallPartsTest(unittest.TestCase):
    def test_parse_json_variants(self):
        for txt in ['{"a": 1}', '```json\n{"a": 1}\n```', 'Here you go:\n{"a": 1}\nDone.', '```\n{"a": 1}```']:
            self.assertEqual(L.parse_json(txt), {"a": 1}, txt)
        with self.assertRaises(ValueError):
            L.parse_json("no json here")

    def test_api_key_strips_bearer(self):
        with patch.dict("os.environ", {"K1": "  Bearer nvapi-x ", "K2": "nvapi-y", "K3": "bearer z"}):
            self.assertEqual(L.api_key("K1"), "nvapi-x")
            self.assertEqual(L.api_key("K2"), "nvapi-y")
            self.assertEqual(L.api_key("K3"), "z")

    def test_rate_limiter_spaces_requests_across_threads(self):
        r, starts = L._Rate(), []
        lock = threading.Lock()

        def go():
            r.wait(600)                                   # 10 a second -> 0.1 s apart
            with lock:
                starts.append(time.monotonic())

        ts = [threading.Thread(target=go) for _ in range(5)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        starts.sort()
        gaps = [b - a for a, b in zip(starts, starts[1:])]
        self.assertGreater(min(gaps), 0.07)
        self.assertLess(starts[-1] - starts[0], 1.0)

    def test_check_images_differ_and_are_jpeg(self):
        imgs = L.check_images(seed=1)
        self.assertEqual({imgs[0][0], imgs[1][0]}, {"left", "right"})
        self.assertNotEqual(imgs[0][1], imgs[1][1])
        self.assertTrue(all(j[:2] == b"\xff\xd8" for _, _, j in imgs))

    def test_vision_check_scores_answers(self):
        imgs = L.check_images(seed=0)
        right = {k: {"side": s, "number": n} for k, (s, n, _) in zip("AB", imgs)}
        with patch.object(L, "send", return_value=(right, {"seconds": 2})):
            self.assertTrue(L.vision_check("nemotron")["ok"])
        wrong = {"A": right["B"], "B": right["A"]}
        with patch.object(L, "send", return_value=(wrong, {"seconds": 2})):
            self.assertFalse(L.vision_check("nemotron")["ok"])
        with patch.object(L, "send", side_effect=RuntimeError("nemotron HTTP 503: screening")):
            v = L.vision_check("nemotron")
            self.assertFalse(v["ok"])
            self.assertIn("screening", v["error"])


class SendOneTest(unittest.TestCase):
    """tools/psai_label.py _send_one with build_requests and send mocked."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name)
        (self.out / "tasks" / "t1").mkdir(parents=True)
        (self.out / "labels").mkdir()
        (self.out / "tasks" / "t1" / "task.json").write_text(json.dumps({"id": "t1", "steps": ["open it"]}))
        self.reqs = [([1, 2], [{"role": "system", "content": "s"}, {"role": "user", "content": []}], [])]

    def tearDown(self):
        self.tmp.cleanup()

    def progress(self):
        p = self.out / "labels" / "progress_nemotron.jsonl"
        return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []

    def test_failure_is_logged_and_not_cached(self):
        with patch.object(L, "build_requests", return_value=self.reqs), \
                patch.object(L, "send", side_effect=RuntimeError("nemotron HTTP 504")):
            tid, status, r = PL._send_one(self.out, "t1", "nemotron")
        self.assertEqual(status, "failed")
        self.assertFalse((PL.responses_dir(self.out, "nemotron") / "t1.json").exists())
        self.assertEqual(self.progress()[0]["status"], "failed")

    def test_success_is_cached_and_logged(self):
        ans = {"actions": [{"i": 1, "command": "open the menu", "step": 1}, {"i": 2, "command": "click save"}]}
        with patch.object(L, "build_requests", return_value=self.reqs), \
                patch.object(L, "send", return_value=(ans, {"prompt_tokens": 7, "completion_tokens": 3,
                                                            "finish_reason": "length"})):
            tid, status, r = PL._send_one(self.out, "t1", "nemotron")
        self.assertEqual(status, "sent")
        saved = json.loads((PL.responses_dir(self.out, "nemotron") / "t1.json").read_text())
        self.assertEqual(set(saved["answers"]), {"1", "2"})
        rec = self.progress()[0]
        self.assertEqual((rec["labels"], rec["expected"], rec["truncated"], rec["tokens_in"]), (2, 2, 1, 7))
        with patch.object(L, "send", side_effect=AssertionError("must not send again")):
            self.assertEqual(PL._send_one(self.out, "t1", "nemotron")[1], "cached")

    def test_rejected_chunk_keeps_the_rest(self):
        with patch.object(L, "build_requests", return_value=self.reqs * 2), \
                patch.object(L, "send", side_effect=[L.Rejected("422"), ({"actions": [{"i": 1, "command": "go"}]}, {})]):
            _, status, r = PL._send_one(self.out, "t1", "nemotron")
        self.assertEqual(status, "sent")
        self.assertTrue(any("rejected" in p for p in r["problems"]))
        self.assertEqual(set(r["answers"]), {"1"})

    def test_stop_file_stops_new_tasks(self):
        (self.out / "labels" / "STOP").touch()
        with patch.object(L, "send", side_effect=AssertionError("must not send")):
            self.assertEqual(PL._send_one(self.out, "t1", "nemotron")[1], "stopped")

    def test_check_command_without_yes_sends_no_task(self):
        with patch.object(L, "vision_check", return_value={"ok": True}), \
                patch.object(L, "label_check", side_effect=AssertionError("must not send task data")):
            r = PL.cmd_check(SimpleNamespace(out=self.out, provider="nemotron", yes=False))
        self.assertFalse(r["ok"])


if __name__ == "__main__":
    unittest.main()
