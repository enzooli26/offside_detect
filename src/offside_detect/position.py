"""Compatibility imports. New code uses offside_detect.broadcast.position."""

from .broadcast.players import assign_colors, check_kit, inspect_frame, players
from .broadcast.position import axis_point, compare, line_slope, position_evidence

__all__ = [
    "axis_point",
    "line_slope",
    "compare",
    "position_evidence",
    "players",
    "assign_colors",
    "inspect_frame",
    "check_kit",
]
