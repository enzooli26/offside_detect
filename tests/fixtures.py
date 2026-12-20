"""Deterministic inputs for rule, pose and tracking tests."""

import numpy as np

from offside_detect.fixed.geometry import FieldCalibration
from offside_detect.fixed.models import DecisionEvent


def box(x, conf=0.9):
    return dict(box=[x, 25, x + 14, 60], confidence=conf, foot=[x + 7, 59], height=35)


def identity_calibration():
    image = np.asarray([[0, 0], [68, 0], [68, 105], [0, 105]], dtype=np.float32)
    field = image.copy()
    return FieldCalibration(
        105, 68, image, field, np.eye(3, dtype=np.float32), (680, 1050)
    )


def event(players, **overrides):
    value = {
        "frame": 10,
        "attacking_team": "A",
        "defending_team": "D",
        "attack_direction": 1,
        "defensive_line_complete": True,
        "players": players,
    }
    value.update(overrides)
    return DecisionEvent.from_json(value)
