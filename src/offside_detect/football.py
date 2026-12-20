"""Compatibility imports. New code uses offside_detect.broadcast.football."""

from .broadcast.config import Modules
from .broadcast.football import (
    CHECKSUM,
    MODEL,
    REVISION,
    SIZE,
    URL,
    Detector,
    availability,
    decode,
    download,
    fuse,
    predict,
    session,
    weights,
)
from .broadcast.weights import Weights

__all__ = [
    "Detector",
    "decode",
    "predict",
    "fuse",
    "weights",
    "availability",
    "download",
    "session",
    "MODEL",
    "URL",
    "SIZE",
    "CHECKSUM",
    "REVISION",
    "Weights",
    "Modules",
]
if __name__ == "__main__":
    download()
    print("Verified", MODEL)
