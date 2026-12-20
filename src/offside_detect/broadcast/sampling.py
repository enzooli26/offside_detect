"""Pitch mask, camera motion, white top-hat ball detection and frame sampling."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .tracking import Tracker


@dataclass
class Sample:
    index: int
    offset: tuple
    spots: list
    cut: bool
    frozen: bool


def turf(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0], None, [90], [0, 90]).ravel()
    hue = int(hist[26:82].argmax()) + 26
    return cv2.inRange(hsv, (max(22, hue - 15), 28, 25), (min(98, hue + 18), 255, 255))


def ball_spots(frame, mask):
    b, g, r = cv2.split(frame)
    light = cv2.min(cv2.min(b, g), r)
    top = cv2.morphologyEx(light, cv2.MORPH_TOPHAT, np.ones((11, 11), np.uint8))
    bright = cv2.inRange(light, 105, 255) & cv2.inRange(top, 42, 255)
    n, _, stats, centers = cv2.connectedComponentsWithStats(bright)
    x, y, w, h, area = stats.T
    keep = np.flatnonzero(
        (area >= 2)
        & (area <= 99)
        & (w <= 14)
        & (h <= 11)
        & (w <= 2.8 * h)
        & (h <= 2 * w)
        & (area >= 0.42 * w * h)
    )
    if not len(keep):
        return []
    support = cv2.blur(mask, (19, 19))
    u, v = centers[keep].astype(int).T
    keep = keep[(support[v, u] > 192) & (v > mask.shape[0] * 0.16)]
    peaks = cv2.dilate(light, np.ones((5, 5), np.uint8))
    u, v = centers[keep].astype(int).T
    keep = keep[(peaks[v, u] >= 124) | (area[keep] >= 6)]
    # Reject white boots, striped shirts and strings of highlights along painted lines.
    # Compare centre neighbourhood with an outer grass annulus.
    u, v = centers[keep].round().astype(int).T
    inner = cv2.blur(mask, (11, 11))[v, u].astype(float)
    ring = (support[v, u] * 361.0 - inner * 121.0) / 240.0
    crowding = cv2.blur(bright, (19, 19))[v, u] * (361.0 / 255) - area[keep]
    score = peaks[v, u] + np.minimum(area[keep], 20) * 2 - crowding * 1.3
    # On a ball the surrounding grass is more uniform than on painted lines or boots.
    angles = np.linspace(0, 2 * np.pi, 20, endpoint=False)
    radii = np.maximum(5, np.maximum(w[keep], h[keep]) * 0.52 + 2)
    xs = np.clip(
        np.rint(u[:, None] + radii[:, None] * np.cos(angles)).astype(int),
        0,
        mask.shape[1] - 1,
    )
    ys = np.clip(
        np.rint(v[:, None] + radii[:, None] * np.sin(angles)).astype(int),
        0,
        mask.shape[0] - 1,
    )
    surroundings = light[ys, xs]
    uniform = np.std(surroundings, axis=1)
    score = score - 3 * uniform
    order = np.argsort(-score)
    keep = keep[
        order[(ring[order] > 207) & (uniform[order] < 16) & (crowding[order] < 20)]
    ]
    return [tuple(map(float, p)) for p in centers[keep[:7]]]


def motion(prev, current):
    if prev is None:
        return 0.0, 0.0, True, False
    delta = cv2.mean(cv2.absdiff(prev, current))[0]
    if delta < 0.18:
        return 0.0, 0.0, False, True
    corners = cv2.goodFeaturesToTrack(prev, 80, 0.008, 9)
    if corners is None:
        return 0.0, 0.0, delta > 24, False
    points, ok, err = cv2.calcOpticalFlowPyrLK(
        prev, current, corners, None, winSize=(15, 15), maxLevel=2
    )
    flow = (points - corners)[(ok > 0) & (err < 20)]
    if len(flow) < 7:
        return 0.0, 0.0, delta > 18, False
    dx, dy = np.median(flow, axis=0)
    return float(dx * 2), float(dy * 2), False, False


def scan(path: Path, fps, count, progress, detector=None):
    capture = cv2.VideoCapture(str(path))
    width, height = (int(capture.get(k)) for k in (3, 4))
    size = (640, min(640, max(100, round(320 * height / width) * 2)))
    stride = max(1, round(fps / 15))
    samples = []
    prev = None
    ox = oy = 0.0
    i = 0
    tracking = detector is not None and detector.modules.tracking != "classic"
    if tracking:
        detector.tracker = Tracker(detector.modules.tracking, fps)
    track_prev = None
    try:
        while capture.grab():
            if tracking or i % stride == 0:
                ok, raw = capture.retrieve()
                if not ok:
                    raise ValueError("无法解码视频帧。")
                frame = cv2.resize(raw, size)
                gray = cv2.cvtColor(
                    cv2.resize(frame, None, fx=0.5, fy=0.5), cv2.COLOR_BGR2GRAY
                )
                mask = turf(frame)
                visible = cv2.countNonZero(mask) > 0.32 * mask.size
                if tracking:
                    tx, ty, reset, _ = motion(track_prev, gray)
                    detector.track(i, frame, mask, tx, ty, reset, visible)
                    track_prev = gray
            if i % stride == 0:
                dx, dy, cut, frozen = motion(prev, gray)
                ox, oy = (0.0, 0.0) if cut else (ox + dx, oy + dy)
                spots = ball_spots(frame, mask) if visible else []
                if visible and detector:
                    spots = detector.spots(i, frame, spots)
                samples.append(
                    Sample(
                        i,
                        (ox, oy),
                        spots,
                        cut or not visible,
                        frozen and visible,
                    )
                )
                prev = gray
            i += 1
            if i % max(1, round(fps)) == 0:
                progress(i / max(count, 1), "正在补偿镜头运动并定位出球")
    finally:
        capture.release()
    if not samples:
        raise ValueError("视频没有可解码的帧。")
    return samples, size, stride, i
