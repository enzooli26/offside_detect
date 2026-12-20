"""Compatibility imports. New code uses offside_detect.fixed.pipeline."""

from .fixed.pipeline import load_events, load_tracks, run_video

__all__ = ["load_events", "load_tracks", "run_video"]
