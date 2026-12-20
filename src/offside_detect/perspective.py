"""Compatibility imports. New code uses offside_detect.broadcast.perspective."""

from .broadcast.perspective import (
    align,
    axis,
    coefficients,
    consensus,
    end_view,
    markings,
    merged,
    paint,
    project,
    recover,
)

__all__ = [
    "axis",
    "coefficients",
    "merged",
    "paint",
    "markings",
    "end_view",
    "project",
    "consensus",
    "align",
    "recover",
]
