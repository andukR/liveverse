#!/usr/bin/env python3
"""Local slide display server with Server-Sent Events updates."""

from __future__ import annotations

import argparse
import json
import mimetypes
import queue
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

from live_scripture_presenter import __version__


BASE_DIR = Path(__file__).resolve().parent
SLIDE_DIR = BASE_DIR / "slide_display"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765

CURRENT_SLIDE = {
    "ref": "Иоанна 20:24-29",
    "verse": "Иисус говорит ему: ты поверил, потому что увидел Меня; блаженны невидевшие и уверовавшие.",
    "source": "initial",
}
CLIENTS: list[queue.Queue] = []
STATE_LOCK = threading.Lock()


def event_payload(payload: dict) -> bytes:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")


def broadcast(payload: dict) -> None:
    with STATE_LOCK:
        clients = list(CLIENTS)
    for client in clients:
        client.put(payload)


class SlideHandler(BaseHTTPRequestHandler):
    server_version = f"LiveVerseSlideServer/{__version__}"

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def do_GET(self) -> None:
        if self.path == "/events":
            self.handle_events()
            return
        if self.path == "/api/current":
            self.send_json(CURRENT_SLIDE)
            return
        self.serve_static()

    def do_POST(self) -> None:
        if self.path != "/api/current":
            self.send_error(404)
            return

        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError:
            self.send_error(400, "Invalid JSON")
            return

        slide = {
            "ref": str(payload.get("ref") or "").strip(),
            "verse": str(payload.get("verse") or "").strip(),
            "source": str(payload.get("source") or "live"),
            "asr": str(payload.get("asr") or "").strip(),
            "detected_text": str(payload.get("detected_text") or "").strip(),
        }
        if not slide["ref"]:
            slide["ref"] = slide["detected_text"] or "Найдена ссылка"
        if not slide["verse"]:
            slide["verse"] = slide["asr"] or slide["detected_text"] or "Текст цитаты пока не найден."

        with STATE_LOCK:
            CURRENT_SLIDE.clear()
            CURRENT_SLIDE.update(slide)
        broadcast(slide)
        self.send_json({"ok": True, "slide": slide})

    def handle_events(self) -> None:
        client: queue.Queue = queue.Queue()
        with STATE_LOCK:
            CLIENTS.append(client)
            initial = dict(CURRENT_SLIDE)

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()

        try:
            self.wfile.write(event_payload(initial))
            self.wfile.flush()
            while True:
                payload = client.get()
                self.wfile.write(event_payload(payload))
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            with STATE_LOCK:
                if client in CLIENTS:
                    CLIENTS.remove(client)

    def serve_static(self) -> None:
        requested = "/" if self.path == "/" else unquote(self.path.split("?", 1)[0])
        relative = "index.html" if requested == "/" else requested.lstrip("/")
        path = (SLIDE_DIR / relative).resolve()
        try:
            path.relative_to(SLIDE_DIR.resolve())
        except ValueError:
            self.send_error(403)
            return
        if not path.exists() or not path.is_file():
            self.send_error(404)
            return

        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def send_json(self, payload: dict) -> None:
        data = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(data)


def run_server(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), SlideHandler)
    print(f"Slide display: http://{host}:{port}", flush=True)
    server.serve_forever()
    return server


def start_server_thread(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), SlideHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    print(f"Slide display: http://{host}:{port}", flush=True)
    return server


def main() -> int:
    parser = argparse.ArgumentParser(description="Serve slide display and accept live Bible reference updates.")
    parser.add_argument("--version", action="version", version=f"LiveVerse {__version__}")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args()
    run_server(args.host, args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
