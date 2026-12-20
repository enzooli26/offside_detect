"""Compatibility imports. New code uses offside_detect.broadcast.tracking."""

from .broadcast.tracking import Track, Tracker, assignment, costs, measurement

__all__ = ["assignment", "measurement", "Track", "costs", "Tracker"]
