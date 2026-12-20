"""Compatibility imports. New code uses offside_detect.broadcast.pose."""

from .broadcast.pose import (
    BONES,
    PARTS,
    REVISION,
    WEIGHTS,
    availability,
    infer,
    leading_point,
    locate,
)

__all__ = [
    "REVISION",
    "WEIGHTS",
    "BONES",
    "PARTS",
    "availability",
    "infer",
    "locate",
    "leading_point",
]
if __name__ == "__main__":
    WEIGHTS.install()
    print("Verified", WEIGHTS.path)
