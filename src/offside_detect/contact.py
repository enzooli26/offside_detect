"""Compatibility imports. New code uses offside_detect.broadcast.contact."""

from .broadcast.contact import (
    Observation,
    associate,
    best_contact,
    nearest,
    refine,
    window,
)

__all__ = ["Observation", "associate", "window", "nearest", "best_contact", "refine"]
