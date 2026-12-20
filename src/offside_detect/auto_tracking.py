"""Compatibility imports. New code uses offside_detect.fixed.tracking."""

from .fixed.tracking import Detection, Track, Tracker, assign_teams, detect

__all__ = ["Detection", "Track", "Tracker", "detect", "assign_teams"]
