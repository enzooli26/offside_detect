"""Manage jobs, their input files, asynchronous analysis and saved reviews."""

from __future__ import annotations

import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
from typing import BinaryIO

import cv2
import numpy as np

from ..broadcast import Modules
from ..broadcast import adjudicate as adjudicate_broadcast
from ..broadcast import analyze as analyze_broadcast
from ..fixed.automatic import analyze_video
from ..fixed.pipeline import run_video
from ..fixed.renderer import render_frame
from ..fixed.rules import evaluate
from .demo import create_demo
from .media import NAMES, probe_video, validate_annotations, write_image, write_report


class Workspace:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.samples = sorted(
            (self.root.parent / "kaggle" / "Offside_clips").glob(
                "Offside_clip_[1-8].mp4"
            )
        )
        self.jobs: dict[str, dict] = {}
        self.uploads: set[tuple[str, str]] = set()
        self.lock = Lock()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="offside")

    def create(self) -> str:
        job_id = uuid.uuid4().hex
        (self.root / job_id).mkdir()
        with self.lock:
            self.jobs[job_id] = {
                "id": job_id,
                "status": "uploading",
                "progress": 0,
                "message": "等待导入素材",
            }
        return job_id

    def update(self, job_id: str, **values) -> None:
        with self.lock:
            self.jobs[job_id].update(values)

    def snapshot(self, job_id: str) -> dict:
        with self.lock:
            if job_id not in self.jobs:
                raise ValueError("任务不存在；服务重启后请重新导入。")
            return dict(self.jobs[job_id])

    def upload(self, job_id: str, kind: str, length: int, stream: BinaryIO) -> None:
        """Reserve an input until its complete temporary file has been published."""
        limit = 4 * 1024**3 if kind == "video" else 20 * 1024**2
        if not 0 < length <= limit:
            raise ValueError("文件为空或过大（视频限 4 GB，JSON 限 20 MB）。")
        path = self.root / job_id / NAMES[kind]
        partial = path.with_suffix(".uploading")
        with self.lock:
            job = self.jobs.get(job_id)
            if (
                job is None
                or job["status"] != "uploading"
                or (job_id, kind) in self.uploads
            ):
                raise ValueError("任务不存在、正在接收该文件或已开始。")
            self.uploads.add((job_id, kind))
        try:
            with partial.open("wb") as file:
                remaining = length
                while remaining:
                    chunk = stream.read(min(1024**2, remaining))
                    if not chunk:
                        raise ValueError("文件传输中断，请重新导入。")
                    file.write(chunk)
                    remaining -= len(chunk)
            partial.replace(path)
        finally:
            try:
                partial.unlink(missing_ok=True)
            finally:
                with self.lock:
                    self.uploads.discard((job_id, kind))

    def validate(self, job_id: str, threshold: float) -> tuple:
        return validate_annotations(self.root / job_id, threshold)

    def start(
        self, job_id: str, threshold: float, mode: str = "fixed", modules=None
    ) -> None:
        with self.lock:
            if job_id not in self.jobs or self.jobs[job_id]["status"] != "uploading":
                raise ValueError("任务不存在或已开始。")
            if any((job_id, kind) in self.uploads for kind in NAMES):
                raise ValueError("文件仍在导入，请稍后开始分析。")
            self.jobs[job_id]["status"] = "validating"
        directory = self.root / job_id
        try:
            if mode not in ("fixed", "broadcast"):
                raise ValueError("分析模式无效。")
            video = directory / NAMES["video"]
            if not video.is_file():
                raise ValueError("请先导入比赛视频。")
            manual = any(
                (directory / NAMES[kind]).is_file()
                for kind in ("calibration", "events")
            )
            config = Modules.parse(modules)
            if config != Modules() and (manual or mode != "broadcast"):
                raise ValueError("可选检测模块仅支持转播镜头。")
            config.validate()
            if manual:
                inputs = self.validate(job_id, threshold)
            else:
                _, fps, count = probe_video(video)
        except Exception:
            self.update(job_id, status="uploading")
            raise
        self.update(job_id, status="queued", message="等待分析")
        if manual:
            self.executor.submit(self.process, job_id, threshold, inputs)
        else:
            self.executor.submit(
                self.process_automatic, job_id, fps, count, mode, config.report()
            )

    def adjudicate(self, job_id: str, payload: dict) -> dict:
        with self.lock:
            job = self.jobs.get(job_id)
            if (
                job is None
                or job["status"] != "complete"
                or job["result"].get("mode") != "broadcast_review"
            ):
                raise ValueError("请先完成转播视频的候选扫描。")
            result = dict(job["result"])
            review = adjudicate_broadcast(result, payload)
            reviews = [
                item
                for item in result.get("reviews", [])
                if item["frame"] != review["frame"]
            ]
            result["reviews"] = sorted(
                reviews + [review], key=lambda item: item["frame"]
            )
            write_report(self.root / job_id, result)
            job["result"] = result
            return result

    def process_automatic(
        self, job_id: str, fps: float, count: int, mode: str, modules=None
    ) -> None:
        directory = self.root / job_id
        self.update(
            job_id, status="running", progress=1, message="正在检查机位和球场线"
        )

        def progress(fraction, message):
            start, span = (67, 30) if message == "正在生成结果视频" else (4, 62)
            self.update(
                job_id, progress=start + round(span * min(fraction, 1)), message=message
            )

        def save_preview(index, canvas, source, event):
            if index == 0:
                write_image(directory / "overview.jpg", canvas)
            if event is not None:
                event["preview"] = f"event-{index}.jpg"
                event["source"] = f"source-{index}.jpg"
                write_image(directory / event["preview"], canvas)
                write_image(directory / event["source"], source)

        try:
            analyze = analyze_broadcast if mode == "broadcast" else analyze_video
            kwargs = {"modules": modules} if mode == "broadcast" else {}
            result = analyze(
                directory / NAMES["video"],
                directory / "analysis.mp4",
                fps,
                count,
                progress,
                save_preview,
                **kwargs,
            )
            result["preview"] = "overview.jpg"
            write_report(directory, result)
            self.update(
                job_id,
                status="complete",
                progress=100,
                message="分析完成",
                result=result,
            )
        except Exception as error:
            self.update(job_id, status="failed", message=f"分析失败：{error}")

    def process(self, job_id: str, threshold: float, inputs: tuple) -> None:
        directory = self.root / job_id
        calibration, events, tracks, fps, count = inputs
        self.update(job_id, status="running", message="正在生成鸟瞰视频")
        try:

            def progress(done, total):
                self.update(
                    job_id,
                    progress=min(96, round(done * 96 / max(total, 1))),
                    frames_done=done,
                )

            result = run_video(
                directory / NAMES["video"],
                calibration,
                events,
                directory / "analysis.mp4",
                threshold,
                tracks,
                progress,
            )
            result["input"] = "用户导入视频"
            result["output"] = "analysis.mp4"
            result["threshold"] = threshold
            result["events"] = []
            capture = cv2.VideoCapture(str(directory / NAMES["video"]))
            try:
                for i, event in enumerate(events):
                    decision = evaluate(event, calibration, threshold)
                    image_name = f"event-{i}.jpg"
                    write_image(
                        directory / image_name,
                        render_frame(
                            np.zeros((1, 1, 3), np.uint8), calibration, decision
                        ),
                    )
                    capture.set(cv2.CAP_PROP_POS_FRAMES, event.frame)
                    ok, source = capture.read()
                    source_name = f"source-{i}.jpg"
                    if ok:
                        write_image(directory / source_name, source)
                    result["events"].append(
                        {
                            "frame": event.frame,
                            "time_seconds": round(event.frame / fps, 3),
                            "status": decision.status,
                            "message": decision.message,
                            "offside_players": decision.offside_players,
                            "preview": image_name,
                            "source": source_name if ok else "source.jpg",
                        }
                    )
            finally:
                capture.release()
            write_report(directory, result)
            self.update(
                job_id,
                status="complete",
                progress=100,
                message="鸟瞰结果已生成",
                result=result,
            )
        except Exception as error:
            self.update(job_id, status="failed", message=f"生成失败：{error}")

    def demo(self) -> str:
        job_id = self.create()
        directory = self.root / job_id
        create_demo(directory)
        self.start(job_id, 0.7)
        return job_id
