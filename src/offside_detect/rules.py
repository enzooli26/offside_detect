"""Compatibility imports. New code uses offside_detect.fixed.rules."""

from .fixed.rules import (
    VALID_PARTS,
    EffectivePoint,
    OffsideDecision,
    effective_point,
    evaluate,
)

__all__ = [
    "EffectivePoint",
    "OffsideDecision",
    "effective_point",
    "evaluate",
    "VALID_PARTS",
]
