from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import cv2

from common.config import StreamConfig


@dataclass
class _FramePacket:
    sequence: int = 0
    jpeg_bytes: bytes | None = None
    status: dict[str, Any] | None = None


class _SharedStreamState:
    def __init__(self) -> None:
        self.packet = _FramePacket()
        self.closed = False
        self.condition = threading.Condition()

    def publish(self, jpeg_bytes: bytes, status: dict[str, Any]) -> None:
        with self.condition:
            self.packet = _FramePacket(
                sequence=self.packet.sequence + 1,
                jpeg_bytes=jpeg_bytes,
                status=status,
            )
            self.condition.notify_all()

    def wait_for_frame(self, last_sequence: int, timeout: float = 5.0) -> _FramePacket | None:
        with self.condition:
            self.condition.wait_for(
                lambda: self.closed or self.packet.sequence != last_sequence,
                timeout=timeout,
            )
            if self.closed:
                return None
            return self.packet

    def snapshot(self) -> _FramePacket:
        with self.condition:
            return self.packet

    def close(self) -> None:
        with self.condition:
            self.closed = True
            self.condition.notify_all()


class MjpegStreamingServer:
    def __init__(self, config: StreamConfig) -> None:
        self.config = config
        self.state = _SharedStreamState()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if not self.config.enabled or self._server is not None:
            return

        state = self.state

        class StreamHandler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                if self.path in {"/", "/index.html"}:
                    self._serve_index()
                    return
                if self.path == "/status":
                    self._serve_status()
                    return
                if self.path == "/snapshot.jpg":
                    self._serve_snapshot()
                    return
                if self.path == "/stream":
                    self._serve_stream()
                    return
                self.send_error(HTTPStatus.NOT_FOUND, "Not found")

            def _serve_index(self) -> None:
                body = """<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Edge PPE Stream</title>
  <style>
    body { background: #111; color: #eee; font-family: sans-serif; margin: 0; }
    header { padding: 12px 16px; background: #1b1b1b; }
    main { display: grid; gap: 12px; padding: 12px; }
    img { width: min(100%, 1280px); border: 1px solid #333; background: #000; }
    pre { background: #1b1b1b; border: 1px solid #333; padding: 12px; overflow: auto; }
  </style>
</head>
<body>
  <header><strong>Edge PPE Stream</strong></header>
  <main>
    <img src="/stream" alt="stream">
    <pre id="status">Waiting for frames...</pre>
  </main>
  <script>
    async function refreshStatus() {
      try {
        const response = await fetch('/status');
        const data = await response.json();
        document.getElementById('status').textContent = JSON.stringify(data, null, 2);
      } catch (error) {
        document.getElementById('status').textContent = String(error);
      }
    }
    refreshStatus();
    setInterval(refreshStatus, 1000);
  </script>
</body>
</html>
"""
                payload = body.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def _serve_status(self) -> None:
                packet = state.snapshot()
                payload = json.dumps(packet.status or {}, ensure_ascii=False).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def _serve_snapshot(self) -> None:
                packet = state.snapshot()
                if packet.jpeg_bytes is None:
                    self.send_error(HTTPStatus.SERVICE_UNAVAILABLE, "No frame available yet")
                    return
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(packet.jpeg_bytes)))
                self.end_headers()
                self.wfile.write(packet.jpeg_bytes)

            def _serve_stream(self) -> None:
                self.send_response(HTTPStatus.OK)
                self.send_header("Age", "0")
                self.send_header("Cache-Control", "no-cache, private")
                self.send_header("Pragma", "no-cache")
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                last_sequence = -1
                try:
                    while True:
                        packet = state.wait_for_frame(last_sequence, timeout=10.0)
                        if packet is None:
                            return
                        if packet.jpeg_bytes is None:
                            continue
                        last_sequence = packet.sequence
                        self.wfile.write(b"--frame\r\n")
                        self.wfile.write(b"Content-Type: image/jpeg\r\n")
                        self.wfile.write(f"Content-Length: {len(packet.jpeg_bytes)}\r\n\r\n".encode("ascii"))
                        self.wfile.write(packet.jpeg_bytes)
                        self.wfile.write(b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    return

            def log_message(self, format: str, *args: object) -> None:
                return

        self._server = ThreadingHTTPServer((self.config.bind_host, self.config.bind_port), StreamHandler)
        self._thread = threading.Thread(target=self._server.serve_forever, name="edge-stream-server", daemon=True)
        self._thread.start()

    def publish(self, frame, status: dict[str, Any]) -> None:
        if not self.config.enabled:
            return
        ok, encoded = cv2.imencode(
            ".jpg",
            frame,
            [int(cv2.IMWRITE_JPEG_QUALITY), int(self.config.jpeg_quality)],
        )
        if not ok:
            return
        self.state.publish(encoded.tobytes(), status)

    def stop(self) -> None:
        self.state.close()
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
