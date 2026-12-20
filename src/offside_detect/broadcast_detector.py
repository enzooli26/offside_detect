"""Classical, shot-local flight proposals for broadcast football video."""

from dataclasses import dataclass
from math import hypot
from pathlib import Path
import cv2
import numpy as np


@dataclass
class Sample:
    index: int
    offset: tuple
    spots: list
    cut: bool
    frozen: bool


@dataclass
class Proposal:
    frame: int
    ball: tuple | None
    vector: tuple
    score: float
    reason: str
    end: int
    trace: tuple = ()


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
        from .tracking import Tracker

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


def flights(samples, fps, stride):
    """Grow competing constant velocity hypotheses in pan-compensated coordinates."""
    frames = [[(x - s.offset[0], y - s.offset[1]) for x, y in s.spots] for s in samples]
    # Remove pitch texture and static paint after compensating camera pan.
    moving = []
    for i, points in enumerate(frames):
        prev = frames[i - 1] if i and not samples[i].cut else []
        after = frames[i + 1] if i + 1 < len(frames) and not samples[i + 1].cut else []
        moving.append(
            [
                (x, y)
                for x, y in points
                if not (
                    any(hypot(x - a, y - b) < 2.1 for a, b in prev)
                    and any(hypot(x - a, y - b) < 2.1 for a, b in after)
                )
            ]
        )
    frames = moving
    for i, s in enumerate(samples[:-3]):
        if samples[i + 1].cut:
            continue
        for x, y in frames[i]:
            for gap, u, v in [
                (g, a, b)
                for g in (1, 2)
                for a, b in frames[i + g]
                if not samples[i + g].cut
            ]:
                speed = hypot(u - x, v - y) / gap
                if not 45 * stride / fps <= speed <= 48:
                    continue
                track = [(i, x, y), (i + gap, u, v)]
                error = 0.0
                for k in range(i + gap + 1, min(i + 22, len(samples))):
                    j, a, b = track[-1]
                    if k - j > 3 or samples[k].cut:
                        break
                    m, c, d = track[max(0, len(track) - 4)]
                    vx, vy = (a - c) / (j - m), (b - d) / (j - m)
                    px, py = a + vx * (k - j), b + vy * (k - j)
                    match = min(
                        ((hypot(xx - px, yy - py), xx, yy) for xx, yy in frames[k]),
                        default=None,
                    )
                    if match and match[0] < min(11, 4 + 0.22 * speed) * (k - j):
                        error += match[0] / (k - j)
                        track.append((k, match[1], match[2]))
                if len(track) < 4:
                    continue
                j, ex, ey = track[-1]
                travel = hypot(ex - x, ey - y)
                if travel < 21 or travel * fps < 52 * (j - i) * stride:
                    continue
                # Reject screen-fixed graphics.
                distance = hypot(
                    ex + samples[j].offset[0] - x - s.offset[0],
                    ey + samples[j].offset[1] - y - s.offset[1],
                )
                if distance < 14:
                    continue
                residual = error / (len(track) - 2)
                score = travel * (len(track) / (j - i + 1)) / (1 + residual * 0.28)
                # Isolated strong peaks maintain a high rank through the flight.
                ranks = [frames[idx].index((tx, ty)) for idx, tx, ty in track]
                score *= 1.35 - 0.16 * sum(ranks) / len(ranks)
                score *= min(1.0, 0.35 + distance / travel)
                if score < 10:
                    continue
                # Rewind to likely contact occluded by the player.
                rewind = min(s.index, round(fps * 0.12))
                while rewind and any(
                    t.cut for t in samples[(s.index - rewind) // stride + 1 : i + 1]
                ):
                    rewind -= 1
                begin = s.index - rewind
                ox, oy = samples[begin // stride].offset
                end, fx, fy = track[min(3, len(track) - 1)]
                ball = (
                    x + ox - (fx - x) * rewind / ((end - i) * stride),
                    y + oy - (fy - y) * rewind / ((end - i) * stride),
                )
                if 0 <= ball[0] < 640 and ball[1] > 0:
                    yield Proposal(
                        begin,
                        ball,
                        (ex - x, ey - y),
                        score,
                        "flight",
                        samples[j].index,
                        tuple(
                            (
                                samples[k].index,
                                a + samples[k].offset[0],
                                b + samples[k].offset[1],
                            )
                            for k, a, b in track[:5]
                        ),
                    )


def proposals(samples, fps, stride):
    candidates = list(flights(samples, fps, stride))
    still = None
    for s in samples:
        if s.frozen and not s.cut:
            if still is None:
                still = s.index - stride
            if fps * 0.8 <= s.index - still < fps * 0.8 + stride and still > 0:
                candidates.append(Proposal(still, None, (0, 0), 100, "freeze", s.index))
        else:
            still = None
    # Local suppression keeps the search linear in video duration.
    buckets = {}
    for p in sorted(candidates, key=lambda item: -item.score):
        bucket = int(p.frame / fps)
        if all(
            abs(other.frame - p.frame) > 0.06 * fps
            or (
                other.ball
                and p.ball
                and hypot(other.ball[0] - p.ball[0], other.ball[1] - p.ball[1]) > 85
            )
            for b in (bucket - 1, bucket, bucket + 1)
            for other in buckets.get(b, ())
        ):
            buckets.setdefault(bucket, []).append(p)
    return sorted([p for rows in buckets.values() for p in rows], key=lambda p: p.frame)
