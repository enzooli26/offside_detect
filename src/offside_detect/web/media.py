"""On-disk job inputs, first-frame checks and annotated video validation."""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

from ..fixed.geometry import FieldCalibration
from ..fixed.pipeline import load_events, load_tracks

NAMES = {
    "video": "input.video",
    "calibration": "calibration.json",
    "events": "events.json",
}


def write_image(path: Path, frame: np.ndarray) -> None:
    ok, encoded = cv2.imencode(".jpg", frame)
    if not ok:
        raise ValueError("预览图片生成失败。")
    path.write_bytes(encoded.tobytes())


def probe_video(path: Path):
    capture = cv2.VideoCapture(str(path))
    try:
        ok, frame = capture.read()
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if not ok or not math.isfinite(fps) or fps <= 0 or count <= 0:
            raise ValueError("无法读取视频，请更换为可解码的视频。")
        return frame, fps, count
    finally:
        capture.release()


def validate_annotations(directory: Path, threshold: float) -> tuple:
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("干扰提示阈值必须在 0 到 1 之间。")
    if any(not (directory / name).is_file() for name in NAMES.values()):
        raise ValueError("请提供视频、标定和事件三个文件。")
    calibration = FieldCalibration.from_json(directory / NAMES["calibration"])
    w, h = calibration.output_size
    if w < 100 or h < 100 or w > 3840 or h > 3840 or w % 2 or h % 2:
        raise ValueError("鸟瞰输出宽高须为 100–3840 之间的偶数。")
    if (
        not np.isfinite(calibration.homography).all()
        or calibration.length_m <= 0
        or calibration.width_m <= 0
    ):
        raise ValueError("球场尺寸或标定矩阵无效。")
    events = load_events(directory / NAMES["events"])
    tracks = load_tracks(directory / NAMES["events"])
    if not events:
        raise ValueError("事件文件里没有传球事件，请至少提供一个事件。")
    frame, fps, count = probe_video(directory / NAMES["video"])
    seen = set()
    for event in events:
        if event.frame in seen:
            raise ValueError("同一帧包含重复事件，请合并后重新导入。")
        seen.add(event.frame)
        end = event.end_frame if event.end_frame is not None else event.frame
        if event.frame < 0 or end < event.frame or end >= count:
            raise ValueError(
                f"事件帧 {event.frame} 超出视频范围（0–{count - 1}）或结束帧无效。"
            )
    if any(index < 0 or index >= count for index in tracks):
        raise ValueError("跟踪帧号超出视频范围。")
    write_image(directory / "source.jpg", frame)
    return calibration, events, tracks, fps, count


def write_report(directory: Path, result: dict) -> None:
    """Publish the complete snapshot only after it is serialized and written."""
    dest = directory / "report.json"
    temp = dest.with_suffix(".tmp")
    data = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    try:
        temp.write_text(data, encoding="utf-8")
        temp.replace(dest)
    finally:
        temp.unlink(missing_ok=True)
