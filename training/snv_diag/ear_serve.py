from __future__ import annotations

import mimetypes
import re
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve()
PORT = int(sys.argv[2])


class H(BaseHTTPRequestHandler):
    def log_message(self, *a: object) -> None:
        return

    def do_HEAD(self) -> None:
        self.serve(False)

    def do_GET(self) -> None:
        self.serve(True)

    def serve(self, body: bool) -> None:
        rel = self.path.split("?", 1)[0].lstrip("/")
        p = (ROOT / rel).resolve()
        if p.is_dir():
            p = p / "index.html"
        if ROOT not in p.parents or not p.is_file() or len(Path(rel).parts) < 2:
            self.send_error(404)
            return
        n = p.stat().st_size
        a, b, code = 0, n - 1, 200
        m = re.match(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
        if m and (m.group(1) or m.group(2)):
            if m.group(1):
                a = int(m.group(1))
                b = min(int(m.group(2)), n - 1) if m.group(2) else n - 1
            else:
                a = max(0, n - int(m.group(2)))
            if a > b or a >= n:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{n}")
                self.end_headers()
                return
            code = 206
        self.send_response(code)
        self.send_header("Content-Type", mimetypes.guess_type(p.name)[0] or "application/octet-stream")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(b - a + 1))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Robots-Tag", "noindex")
        if code == 206:
            self.send_header("Content-Range", f"bytes {a}-{b}/{n}")
        self.end_headers()
        if body:
            with p.open("rb") as f:
                f.seek(a)
                self.wfile.write(f.read(b - a + 1))


ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
