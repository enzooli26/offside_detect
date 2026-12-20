"""Broadcast video analysis and manual review in image coordinates."""

from .config import Modules
from .football import Detector
from .pipeline import add_geometry, analyze, describe, rank, read_frame
from .renderer import overlay, render
from .review import adjudicate

__all__ = [
    "analyze",
    "read_frame",
    "rank",
    "describe",
    "add_geometry",
    "adjudicate",
    "overlay",
    "render",
    "Modules",
    "Detector",
]
