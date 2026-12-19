"""Optional, local YOLO26n inference. No model download on import or analysis."""

from dataclasses import asdict, dataclass
from functools import lru_cache
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import cv2
import numpy as np

REVISION = "ba5f89bcd6b69028b8bc27fd189481ceac12ee18"
CHECKSUM = "38d112feae489138ff643863a81832236bfbb0c6785a221169a3ce91f3a74e71"
URL = f"https://huggingface.co/lukasiktar11/football-player-detector2/resolve/{REVISION}/best.onnx"
MODEL = Path(".local/models/football-yolo26n.onnx")
SIZE = 9805973


@dataclass(frozen=True)
class Modules:
    ball: str = "classic"
    players: str = "classic"
    timing: str = "classic"

    @classmethod
    def parse(cls, data):
        if data is None:
            return cls()
        valid = {"ball": "fusion", "players": "yolo", "timing": "refine"}
        if not isinstance(data, dict) or any(
            k not in valid or v not in ("classic", valid[k]) for k, v in data.items()
        ):
            raise ValueError("无效的转播检测模块。")
        return cls(**data)

    @property
    def neural(self):
        return self.ball == "fusion" or self.players == "yolo"

    def report(self):
        return asdict(self)


def verify(data):
    if len(data) != SIZE or sha256(data).hexdigest() != CHECKSUM:
        raise ValueError("YOLO26n 模型校验失败，请重新下载。")
    return data


def availability():
    if find_spec("onnxruntime") is None:
        return {
            "ready": False,
            "download": False,
            "message": "请安装 onnxruntime 后重启工作台。",
        }
    try:
        if MODEL.stat().st_size == SIZE:
            verify(MODEL.read_bytes())
            return {"ready": True, "download": False, "message": "YOLO26n 已就绪"}
    except (OSError, ValueError):
        pass
    if MODEL.exists():
        return {
            "ready": False,
            "download": False,
            "message": "模型文件无效，请移走 .local/models/football-yolo26n.onnx 后刷新。",
        }
    return {
        "ready": False,
        "download": True,
        "message": "使用 YOLO 需下载足球模型（9.8 MB）。",
    }


def download():
    if availability()["ready"]:
        return
    if MODEL.exists():
        verify(MODEL.read_bytes())
        return
    try:
        with urlopen(URL, timeout=60) as source:
            data = verify(source.read(SIZE + 1))
    except OSError as exc:
        raise ValueError("无法下载模型，请检查网络后重试。") from exc
    MODEL.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(dir=MODEL.parent, delete=False) as tmp:
        tmp.write(data)
    path = Path(tmp.name)
    try:
        try:
            MODEL.hardlink_to(path)
        except FileExistsError:
            verify(MODEL.read_bytes())
    finally:
        path.unlink(missing_ok=True)


@lru_cache(maxsize=1)
def session():
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(
        verify(MODEL.read_bytes()), opts, providers=["CPUExecutionProvider"]
    )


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
        if self.modules.players == "classic":
            return None
        from .position import assign_colors

        found, colors = [], []
        for x, y, u, v, conf in self.get(index, frame)[1]:
            if u - x < 2 or v - y < 7:
                continue
            foot = [(x + u) // 2, v - 1]
            area = mask[max(0, v - 6) : v + 9, max(0, x - 6) : u + 6]
            if area.size == 0 or area.mean() < 42:
                continue
            dx = (u - x) // 5
            roi = frame[y + (v - y) // 5 : y + (v - y) * 3 // 5, x + dx : u - dx]
            shirt = mask[y + (v - y) // 5 : y + (v - y) * 3 // 5, x + dx : u - dx]
            pixels = roi[shirt == 0]
            if len(pixels) < 4:
                pixels = roi.reshape(-1, 3)
            colors.append(np.median(pixels, axis=0))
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


if __name__ == "__main__":
    download()
    print("Verified", MODEL)
