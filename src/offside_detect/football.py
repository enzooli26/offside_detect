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
    body: str = "classic"
    tracking: str = "classic"

    @classmethod
    def parse(cls, data):
        if data is None:
            return cls()
        valid = {
            "ball": ("fusion",),
            "players": ("yolo",),
            "timing": ("refine",),
            "body": ("pose",),
            "tracking": ("kalman", "bytetrack"),
        }
        if not isinstance(data, dict) or any(
            k not in valid or v not in ("classic", *valid[k]) for k, v in data.items()
        ):
            raise ValueError("无效的转播检测模块。")
        return cls(**data)

    @property
    def neural(self):
        return self.ball == "fusion" or self.players == "yolo"

    def validate(self):
        if self.neural:
            state = availability()
            if not state["ready"]:
                raise ValueError(state["message"])
        if self.body == "pose":
            from .pose import availability as pose_status

            state = pose_status()
            if not state["ready"]:
                raise ValueError(state["message"])

    def report(self):
        return asdict(self)


@dataclass(frozen=True)
class Weights:
    path: Path
    url: str
    size: int
    checksum: str
    label: str

    def verify(self, data):
        if len(data) != self.size or sha256(data).hexdigest() != self.checksum:
            raise ValueError(f"{self.label} 模型校验失败，请重新下载。")
        return data

    def status(self):
        if find_spec("onnxruntime") is None:
            return dict(
                ready=False, download=False, message="请安装 onnxruntime 后重启工作台。"
            )
        try:
            if self.path.stat().st_size == self.size:
                self.verify(self.path.read_bytes())
                return dict(ready=True, download=False, message=f"{self.label} 已就绪")
        except (OSError, ValueError):
            pass
        if self.path.exists():
            return dict(
                ready=False,
                download=False,
                message=f"请移走无效模型 {self.path.as_posix()} 后刷新。",
            )
        return dict(
            ready=False,
            download=True,
            message=f"{self.label} · {self.size / 1e6:.1f} MB",
        )

    def install(self):
        if self.path.exists():
            self.verify(self.path.read_bytes())
            return
        # Fixed revision on both hosts, same byte count and pinned digest.
        for url in (self.url, self.url.replace("huggingface.co", "hf-mirror.com")):
            try:
                with urlopen(url, timeout=25) as source:
                    data = self.verify(source.read(self.size + 1))
                break
            except OSError:
                continue
        else:
            raise ValueError("无法下载模型，请检查网络后重试。")
        self.path.parent.mkdir(exist_ok=True, parents=True)
        with NamedTemporaryFile(dir=self.path.parent, delete=False) as tmp:
            tmp.write(data)
        path = Path(tmp.name)
        try:
            self.path.hardlink_to(path)
        except FileExistsError:
            self.verify(self.path.read_bytes())
        finally:
            path.unlink(missing_ok=True)

    @lru_cache(maxsize=2)
    def session(self):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 1
        return ort.InferenceSession(
            self.verify(self.path.read_bytes()),
            opts,
            providers=["CPUExecutionProvider"],
        )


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
        from .position import assign_colors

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

    def track(self, index, image, mask, dx, dy, cut, visible):
        from .position import players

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


if __name__ == "__main__":
    download()
    print("Verified", MODEL)
