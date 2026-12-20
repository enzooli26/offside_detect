"""Optional, local YOLO26n inference. No model download on import or analysis."""

from pathlib import Path

import cv2
import numpy as np

from .players import assign_colors, players, shirt_color
from .weights import Weights

REVISION = "ba5f89bcd6b69028b8bc27fd189481ceac12ee18"
CHECKSUM = "38d112feae489138ff643863a81832236bfbb0c6785a221169a3ce91f3a74e71"
URL = f"https://huggingface.co/lukasiktar11/football-player-detector2/resolve/{REVISION}/best.onnx"
MODEL = Path(".local/models/football-yolo26n.onnx")
SIZE = 9805973


def weights():
    return Weights(MODEL, URL, SIZE, CHECKSUM, "YOLO26n")


def availability():
    return weights().status()


def download():
    weights().install()


def session():
    return weights().session()


def decode(rows, width, height, scale, left, top):
    """Map the pinned model's end-to-end xyxy outputs out of the letterbox."""
    balls, people = [], []
    for x, y, u, v, conf, kind in rows[rows[:, 4] >= 0.08].tolist():
        x, u = max(0, (x - left) / scale), min(width, (u - left) / scale)
        y, v = max(0, (y - top) / scale), min(height, (v - top) / scale)
        if u <= x or v <= y:
            continue
        if kind == 0 and max(u - x, v - y) <= 24:
            balls.append(((x + u) / 2, (y + v) / 2, conf))
        elif kind == 1 and conf >= 0.14 and v - y >= 7 and v < height:
            people.append((int(x), int(y), min(width, round(u)), round(v), conf))
    return sorted(balls, key=lambda b: -b[2])[:4], people


def predict(frame):
    h, w = frame.shape[:2]
    scale = 640 / max(h, w)
    nw, nh = round(w * scale), round(h * scale)
    left, top = (640 - nw) // 2, (640 - nh) // 2
    image = np.full((640, 640, 3), 114, np.uint8)
    image[top : top + nh, left : left + nw] = (
        cv2.resize(frame, (nw, nh)) if (w, h) != (nw, nh) else frame
    )
    blob = cv2.dnn.blobFromImage(image, 1 / 255, swapRB=True)
    net = session()
    rows = net.run(None, {net.get_inputs()[0].name: blob})[0][0]
    return decode(rows, w, h, scale, left, top)


def fuse(classical, balls):
    """Keep classical coverage. Let the network add isolated or non-white balls."""
    points = list(classical)
    extra = []
    for x, y, conf in balls:
        if conf < 0.08 or any(
            (x - u) ** 2 + (y - v) ** 2 < 25 for u, v in points + extra
        ):
            continue
        extra.append((x, y))
    return extra[:2] + points


class Detector:
    """Job-local memoization: never reuse detections across different videos."""

    def __init__(self, modules):
        self.modules = modules
        self.cache = {}
        self.tracks = {}
        self.tracker = None
        self.calls = 0

    def get(self, index, frame):
        if index not in self.cache:
            self.cache[index] = predict(frame)
            self.calls += 1
        return self.cache[index]

    def spots(self, index, frame, classic):
        if self.modules.ball == "classic":
            return classic
        return fuse(classic, self.get(index, frame)[0])

    def players(self, index, frame, mask):
        if index in self.tracks:
            return self.tracks[index]
        if self.modules.players == "classic":
            return None

        found, colors = [], []
        for x, y, u, v, conf in sorted(
            self.get(index, frame)[1], key=lambda row: -row[4]
        ):
            if u - x < 2 or v - y < 7:
                continue
            foot = [(x + u) // 2, v - 1]
            # Duplicate boxes would occupy two places in the opponent ordering.
            duplicate = False
            for other in found:
                a, b, c, d = other["box"]
                intersection = max(0, min(u, c) - max(x, a)) * max(
                    0, min(v, d) - max(y, b)
                )
                if intersection > 0.70 * (
                    (u - x) * (v - y) + (c - a) * (d - b) - intersection
                ):
                    duplicate = True
                    break
            if duplicate:
                continue
            area = mask[max(0, v - 6) : v + 9, max(0, x - 6) : u + 6]
            if area.size == 0 or area.mean() < 42:
                continue
            colors.append(shirt_color(frame, mask, (x, y, u, v)))
            found.append(
                {
                    "foot": foot,
                    "height": v - y,
                    "team": None,
                    "box": [x, y, u, v],
                    "confidence": round(conf, 3),
                }
            )
        return assign_colors(found, colors)

    def track(self, index, image, mask, dx, dy, cut, visible):
        people = []
        if visible:
            people = self.players(index, image, mask)
            if people is None:
                people = players(image, mask)
        self.tracks[index] = self.tracker.update(people, dx, dy, cut or not visible)
        for p in self.tracks[index]:
            # Only smooth a measured foot when the model agrees with its box.
            x, y = p["filtered_foot"]
            if (
                p["track_hits"] >= 3
                and 0 <= x < image.shape[1]
                and 0 <= y < image.shape[0]
                and abs(x - p["foot"][0]) + abs(y - p["foot"][1]) < 0.18 * p["height"]
            ):
                p["observed_foot"] = p["foot"]
                p["foot"] = [x, y]

    def support(self, item):
        if self.modules.ball != "fusion":
            return 0
        return sum(
            any(
                (x - u) ** 2 + (y - v) ** 2 < 36
                for u, v, _ in self.cache.get(i, ([], []))[0]
            )
            for i, x, y in item.trace
        )

    def summary(self):
        return {
            "name": "YOLO26n football",
            "revision": REVISION,
            "sha256": CHECKSUM,
            "provider": "CPUExecutionProvider",
            "inference_frames": self.calls,
            "frames_with_ball": sum(bool(balls) for balls, _ in self.cache.values())
            if self.modules.ball == "fusion"
            else None,
        }
