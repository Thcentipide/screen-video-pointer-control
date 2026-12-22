"""The Modal dashboard, served on this machine for a local folder (the laptop's own runs and labels, or a copy of
the volume made with `modal volume get`). Listens on 127.0.0.1 only; no password.

  python -I tools/cloud/dash_local.py [--root .] [--port 8765]
Stop buttons write STOP files that the local scripts honour: runs/<run>/STOP for training (every run with a recent
log line) and data/psai_built/labels/STOP for labelling. Starting and cancelling jobs only works on Modal.
"""
import argparse
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import runstatus as R  # noqa: E402

JOBS = ("preflight", "preflight_gpu", "download", "data", "encode", "verify", "label", "train")


def clean(x):
    if isinstance(x, float):
        return x if x == x and abs(x) != float("inf") else None
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    return x


def make_handler(root):
    root = Path(root)

    class H(BaseHTTPRequestHandler):
        def send(self, code, body, ctype="application/json"):
            data = body if isinstance(body, bytes) else body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype + "; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path == "/":
                return self.send(200, (HERE / "dashboard.html").read_bytes(), "text/html")
            if self.path == "/api/status":
                return self.send(200, json.dumps(clean(R.collect(root))))
            if self.path.startswith("/api/log/"):
                job = self.path.rsplit("/", 1)[1]
                if job not in JOBS:
                    return self.send(404, "unknown job", "text/plain")
                p = root / "status" / f"{job}.log"
                return self.send(200, p.read_text(encoding="utf-8", errors="replace")[-65536:] if p.exists() else "",
                                 "text/plain")
            return self.send(404, '{"message": "not found"}')

        def do_POST(self):
            if self.headers.get("X-Requested-By") != "vac-dashboard":
                return self.send(403, '{"message": "missing X-Requested-By header"}')
            parts = self.path.strip("/").split("/")
            if len(parts) == 3 and parts[:2] == ["api", "stop"] and parts[2] in ("train", "label"):
                made = []
                if parts[2] == "label":
                    p = root / "data" / "psai_built" / "labels" / "STOP"
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.touch()
                    made.append(str(p.relative_to(root)))
                else:
                    for d in (root / "runs").glob("*"):
                        log = d / "log.jsonl"
                        if log.exists() and time.time() - log.stat().st_mtime < 900:
                            (d / "STOP").touch()
                            made.append(str((d / "STOP").relative_to(root)))
                return self.send(200, json.dumps({"message": "wrote " + (", ".join(made) or "nothing (no recent run)")
                                                  + ". Delete the file before the next run."}))
            return self.send(400, json.dumps({"message": "on the laptop only Stop for train and label works; "
                                                         "start and cancel jobs on Modal"}))

    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=HERE.parents[1])
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(a.root))
    print(f"dashboard for {a.root} at http://127.0.0.1:{a.port}/", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
