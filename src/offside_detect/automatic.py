"""Compatibility imports. New code uses offside_detect.fixed.automatic."""

from .fixed.automatic import analyze_video, sampled_background
from .fixed.passes import (
    field_observations,
    infer_directions,
    judge_pass,
    nearest_player,
    pass_candidates,
)
from .fixed.renderer import write_review_video

__all__ = [
    "analyze_video",
    "sampled_background",
    "nearest_player",
    "pass_candidates",
    "field_observations",
    "infer_directions",
    "judge_pass",
    "write_review_video",
]
