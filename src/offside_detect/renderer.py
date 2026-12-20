"""Compatibility imports. New code uses offside_detect.fixed.renderer."""

from .fixed.renderer import (
    PART_COLORS,
    STATUS_COLORS,
    TEAM_COLORS,
    draw_decision,
    draw_field,
    draw_track_observation,
    render_frame,
)

__all__ = [
    "draw_field",
    "draw_decision",
    "draw_track_observation",
    "render_frame",
    "PART_COLORS",
    "TEAM_COLORS",
    "STATUS_COLORS",
]
