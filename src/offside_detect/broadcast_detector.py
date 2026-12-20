"""Compatibility imports. New code uses offside_detect.broadcast.sampling."""

from .broadcast.flight import Proposal, flights, proposals
from .broadcast.sampling import Sample, ball_spots, motion, scan, turf

__all__ = [
    "Sample",
    "turf",
    "ball_spots",
    "motion",
    "scan",
    "Proposal",
    "flights",
    "proposals",
]
