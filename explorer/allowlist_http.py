"""Allowlisted HTTP handler shared by the standalone listening dashboards.

A dashboard serves exactly three things: its page (`/`), its metadata
(`/api/data`), and audio files it enumerated at startup. Nothing is decoded or
translated from the request path, there are no directory listings and no
arbitrary file routes, so a public tunnel exposes only the selected audio.

The server object must carry:
    page_body    bytes   HTML for `/`
    data_body    bytes   JSON for `/api/data`
    audio_files  dict    exact route -> (resolved audio root, path)
"""

import os
import re
import stat
from http.server import BaseHTTPRequestHandler


def byte_range(value, size):
    """Return inclusive bounds for one byte range, or raise ValueError for 416."""
    match = re.fullmatch(r"bytes=([0-9]*)-([0-9]*)", value.strip())
    if match is None or not any(match.groups()) or size == 0:
        raise ValueError("Invalid byte range")
    first, last = match.groups()
    if first:
        start = int(first)
        end = min(int(last), size - 1) if last else size - 1
    else:
        suffix = int(last)
        if suffix == 0:
            raise ValueError("Empty suffix range")
        start, end = max(0, size - suffix), size - 1
    if start >= size or start > end:
        raise ValueError("Unsatisfiable byte range")
    return start, end


class Handler(BaseHTTPRequestHandler):
    server_version = "Listen/1.0"
    sys_version = ""
    protocol_version = "HTTP/1.1"

    def send_headers(self, status, content_type, length, extra=()):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(length))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        for key, value in extra:
            self.send_header(key, value)
        self.end_headers()
        self.close_connection = True

    def body(self, body, content_type, status=200):
        self.send_headers(status, content_type, len(body))
        if self.command != "HEAD":
            self.wfile.write(body)

    def audio(self, entry):
        audio_root, path = entry
        try:
            # Recheck containment in case a file was replaced by a symlink after startup.
            path = path.resolve(strict=True)
            if not path.is_relative_to(audio_root):
                raise FileNotFoundError
            handle = path.open("rb")
        except (OSError, RuntimeError):
            self.body(b"Audio unavailable\n", "text/plain; charset=utf-8", 404)
            return
        with handle:
            info = os.fstat(handle.fileno())
            if not stat.S_ISREG(info.st_mode):
                self.body(b"Audio unavailable\n", "text/plain; charset=utf-8", 404)
                return
            size = info.st_size
            start, end = 0, size - 1
            requested = self.headers.get("Range")
            # Without representation validators, an If-Range request gets the full file.
            if self.headers.get("If-Range") is not None:
                requested = None
            extra = [("Accept-Ranges", "bytes")]
            if requested is not None:
                try:
                    start, end = byte_range(requested, size)
                except ValueError:
                    self.send_headers(416, "audio/wav", 0, extra + [("Content-Range", f"bytes */{size}")])
                    return
                extra.append(("Content-Range", f"bytes {start}-{end}/{size}"))
            length = end - start + 1
            self.send_headers(206 if requested is not None else 200, "audio/wav", length, extra)
            if self.command == "HEAD":
                return
            handle.seek(start)
            remaining = length
            while remaining:
                chunk = handle.read(min(65536, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        # Do not decode or translate paths: only exact server-owned routes are valid.
        route = self.path.split("?", 1)[0]
        try:
            if route == "/":
                self.body(self.server.page_body, "text/html; charset=utf-8")
            elif route == "/api/data":
                self.body(self.server.data_body, "application/json; charset=utf-8")
            elif route in self.server.audio_files:
                self.audio(self.server.audio_files[route])
            else:
                self.body(b"Not found\n", "text/plain; charset=utf-8", 404)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
