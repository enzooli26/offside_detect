"""Loopback HTTP transport and static assets for the workbench."""

from __future__ import annotations

import json
import re
import shutil
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from urllib.parse import urlsplit

import cv2

from ..broadcast import read_frame
from ..broadcast.football import availability, download
from ..broadcast.pose import WEIGHTS as POSE
from .media import NAMES
from .workspace import Workspace

STATIC = Path(__file__).resolve().parents[1] / "static"
ASSETS = {"/": ("index.html", "text/html; charset=utf-8")}
for name in ("app", "state", "ui", "modules", "source", "canvas", "review", "timeline"):
    ASSETS[f"/{name}.js"] = (f"{name}.js", "text/javascript")
for name in ("app", "base", "setup", "viewer", "responsive"):
    ASSETS[f"/{name}.css"] = (f"{name}.css", "text/css")


class AppServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, workspace: Workspace):
        self.workspace = workspace
        super().__init__(address, Handler)


class Handler(BaseHTTPRequestHandler):
    server: AppServer

    def log_message(self, *args):
        pass

    def json_response(self, value: dict, status=200) -> None:
        body = json.dumps(value, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def trusted_request(self) -> bool:
        expected = f"127.0.0.1:{self.server.server_port}"
        if self.headers.get("Host") != expected:
            return False
        origin = self.headers.get("Origin")
        return origin is None or origin == f"http://{expected}"

    def send_file(self, path: Path, content_type: str, download=False) -> None:
        if not path.is_file():
            self.json_response({"error": "文件尚未生成或不存在。"}, 404)
            return
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(path.stat().st_size))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        if download:
            self.send_header(
                "Content-Disposition", f'attachment; filename="{path.name}"'
            )
        self.end_headers()
        with path.open("rb") as file:
            shutil.copyfileobj(file, self.wfile)

    def jpeg(self, frame):
        if frame.shape[1] > 1600:
            frame = cv2.resize(
                frame, (1600, round(frame.shape[0] * 1600 / frame.shape[1]))
            )
        body = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 94])[1].tobytes()
        self.send_response(200)
        self.send_header("Content-Type", "image/jpeg")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        try:
            if not self.trusted_request():
                self.json_response({"error": "仅允许本机页面访问。"}, 403)
                return
            route = urlsplit(self.path).path
            if route == "/api/health":
                self.json_response({"app": "offside-studio-v012", "assets": "esm-v1"})
            elif route == "/api/samples":
                self.json_response(
                    {
                        "samples": [p.name for p in self.server.workspace.samples],
                        "model": availability(),
                        "pose": POSE.status(),
                    }
                )
            elif match := re.fullmatch(r"/api/samples/(\d+)\.jpg", route):
                samples = self.server.workspace.samples
                if int(match[1]) >= len(samples):
                    raise ValueError("本地样本不存在。")
                self.jpeg(read_frame(samples[int(match[1])], 0))
            elif match := re.fullmatch(r"/api/jobs/([a-f0-9]{32})/frames/(\d+)", route):
                job = self.server.workspace.snapshot(match[1])
                if (
                    job["status"] != "complete"
                    or int(match[2]) >= job["result"]["frames_read"]
                ):
                    raise ValueError("帧号超出范围。")
                source = self.server.workspace.root / match[1] / NAMES["video"]
                self.jpeg(read_frame(source, int(match[2])))
            elif route in ASSETS:
                name, mime = ASSETS[route]
                self.send_file(STATIC / name, mime)
            elif match := re.fullmatch(r"/api/jobs/([a-f0-9]{32})", route):
                self.json_response(self.server.workspace.snapshot(match[1]))
            elif match := re.fullmatch(
                r"/files/([a-f0-9]{32})/(analysis\.mp4|report\.json|(?:event|source)-\d+\.jpg|source\.jpg|overview\.jpg)",
                route,
            ):
                self.server.workspace.snapshot(match[1])
                name = match[2]
                self.send_file(
                    self.server.workspace.root / match[1] / name,
                    "image/jpeg"
                    if name.endswith(".jpg")
                    else "video/mp4"
                    if name.endswith(".mp4")
                    else "application/json",
                    download=not name.endswith(".jpg"),
                )
            else:
                self.json_response({"error": "页面不存在。"}, 404)
        except (ValueError, OSError) as error:
            self.json_response({"error": str(error)}, 400)

    def settings(self, allow_empty=False):
        length = int(self.headers.get("Content-Length", "0"))
        if allow_empty and length == 0:
            return {}
        if not 0 < length <= 4096:
            raise ValueError("请求参数无效。")
        data = json.loads(self.rfile.read(length))
        if not isinstance(data, dict):
            raise ValueError("请求参数无效。")
        return data

    def do_POST(self):
        try:
            if not self.trusted_request():
                self.json_response({"error": "仅允许本机页面访问。"}, 403)
                return
            route = urlsplit(self.path).path
            workspace = self.server.workspace
            if route == "/api/pose-model":
                if POSE.status()["download"]:
                    POSE.install()
                self.json_response(POSE.status())
            elif route == "/api/model":
                if availability()["download"]:
                    download()
                self.json_response(availability())
            elif route == "/api/jobs":
                self.json_response({"id": workspace.create()}, 201)
            elif match := re.fullmatch(r"/api/samples/(\d+)", route):
                data = self.settings(allow_empty=True)
                source = workspace.samples[int(match[1])]
                job_id = workspace.create()
                shutil.copyfile(source, workspace.root / job_id / NAMES["video"])
                workspace.start(job_id, 0.7, "broadcast", data.get("modules"))
                self.json_response({"id": job_id}, 202)
            elif route == "/api/demo":
                self.json_response({"id": workspace.demo()}, 202)
            elif match := re.fullmatch(
                r"/api/jobs/([a-f0-9]{32})/(video|calibration|events)", route
            ):
                job_id, kind = match.groups()
                length = int(self.headers.get("Content-Length", "0"))
                workspace.upload(job_id, kind, length, self.rfile)
                self.json_response({"ok": True})
            elif match := re.fullmatch(r"/api/jobs/([a-f0-9]{32})/start", route):
                data = self.settings()
                workspace.start(
                    match[1],
                    float(data.get("threshold", 0.7)),
                    str(data.get("mode", "fixed")),
                    data.get("modules"),
                )
                self.json_response(workspace.snapshot(match[1]), 202)
            elif match := re.fullmatch(r"/api/jobs/([a-f0-9]{32})/review", route):
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 8192:
                    raise ValueError("复核参数无效。")
                payload = json.loads(self.rfile.read(length))
                self.json_response(workspace.adjudicate(match[1], payload))
            elif route == "/api/shutdown":
                self.json_response({"ok": True})
                Thread(target=self.server.shutdown, daemon=True).start()
            else:
                self.json_response({"error": "接口不存在。"}, 404)
        except Exception as error:
            self.json_response({"error": f"无法继续：{error}"}, 400)
