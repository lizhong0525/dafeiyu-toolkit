#!/usr/bin/env python3
"""Serve the checker on 127.0.0.1 with a threaded handler and a re-audit API.

``python -m http.server`` is single-threaded and keeps HTTP/1.1 connections
alive, so an open browser tab blocks every later request. Threading fixes that
while still binding loopback only. ``GET /api/audit`` re-runs the audit script
and answers with the fresh JSON so the page can refresh itself.
"""

from __future__ import annotations

import argparse
import functools
import subprocess
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
parser_audit_script = HERE / "audit_skills.py"
parser_audit_json = HERE / "skills-audit.json"

AUDIT_SCRIPT = parser_audit_script
AUDIT_JSON = parser_audit_json


class Handler(SimpleHTTPRequestHandler):
    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, fmt: str, *args) -> None:  # noqa: D401
        print(f"{self.address_string()} {fmt % args}", flush=True)

    def do_GET(self) -> None:  # noqa: N802 - http.server API
        if self.path.startswith("/api/audit"):
            self._run_audit()
            return
        super().do_GET()

    def _run_audit(self) -> None:
        try:
            result = subprocess.run(
                [sys.executable, str(AUDIT_SCRIPT)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=120,
            )
        except Exception as exc:  # noqa: BLE001
            self._json(500, {"error": f"{type(exc).__name__}: {exc}"})
            return
        if result.returncode != 0:
            self._json(500, {"error": (result.stderr or result.stdout or "").strip()[-1500:]})
            return
        self._json(200, AUDIT_JSON.read_text(encoding="utf-8"))

    def _json(self, status: int, payload: str) -> None:
        body = payload.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--dir", default=str(HERE))
    args = parser.parse_args()
    handler = functools.partial(Handler, directory=args.dir)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    print(f"http://127.0.0.1:{args.port}/skills-checker.html", flush=True)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
