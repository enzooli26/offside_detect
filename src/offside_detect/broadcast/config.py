"""The independently selectable broadcast analysis methods."""

from dataclasses import asdict, dataclass

from . import pose
from .football import availability

MODULE_OPTIONS = {
    "ball": ("fusion",),
    "players": ("yolo",),
    "timing": ("refine",),
    "body": ("pose",),
    "tracking": ("kalman", "bytetrack"),
}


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
        if not isinstance(data, dict) or any(
            k not in MODULE_OPTIONS or v not in ("classic", *MODULE_OPTIONS[k])
            for k, v in data.items()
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
            state = pose.availability()
            if not state["ready"]:
                raise ValueError(state["message"])

    def report(self):
        return asdict(self)
