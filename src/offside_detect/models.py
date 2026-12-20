"""Compatibility imports. New code uses offside_detect.fixed.models."""

from .fixed.models import DecisionEvent, PlayerObservation

__all__ = ["PlayerObservation", "DecisionEvent"]
