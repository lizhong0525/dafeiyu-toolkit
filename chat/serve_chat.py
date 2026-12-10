#!/usr/bin/env python3
"""Serve the 大肥鱼 chat page on loopback only.

The page must be opened over http:// rather than file:// because the browser
sends Origin: null from file:// and Ollama refuses that cross-origin call.
Threading matters as well: a single-threaded handler keeps HTTP/1.1 connections
alive, so one open tab blocks every later request.
"""

from __future__ import annotations

import argparse
import functools
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent


class Handler(SimpleHTTPRequestHandler):
    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, fmt: str, *args) -> None:  # noqa: D401
        print(f"{self.address_string()} {fmt % args}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--dir", default=str(HERE))
    args = parser.parse_args()

    for port in range(args.port, args.port + 30):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", port), functools.partial(Handler, directory=args.dir))
        except OSError:
            continue
        print(f"聊天页面：http://127.0.0.1:{port}/", flush=True)
        server.serve_forever()
    raise SystemExit("8770-8799 都被占用，先关掉旧服务")


if __name__ == "__main__":
    raise SystemExit(main())
