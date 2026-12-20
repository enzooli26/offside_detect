"""Compatibility imports. New code uses offside_detect.fixed.field."""

from .fixed.field import Pitch, estimate_pitch, grass_mask, intersection

__all__ = ["Pitch", "grass_mask", "intersection", "estimate_pitch"]
