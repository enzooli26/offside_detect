"""Generate the annotated synthetic example entirely on disk."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .media import NAMES


def create_demo(directory: Path) -> None:
    calibration = {
        "length_m": 105,
        "width_m": 68,
        "image_points": [[0, 0], [319, 0], [319, 239], [0, 239]],
        "field_points": [[0, 0], [68, 0], [68, 105], [0, 105]],
        "output_size": [544, 840],
    }
    events = []
    for i, (y, complete) in enumerate([(69, True), (81, True), (79, False)]):
        events.append(
            {
                "frame": i * 8,
                "end_frame": i * 8 + 7,
                "attacking_team": "A",
                "defending_team": "D",
                "ball_field_point": [34, 64],
                "defensive_line_complete": complete,
                "players": [
                    {
                        "player_id": "A9",
                        "team": "A",
                        "effective_part": "head",
                        "effective_field_point": [28, y],
                        "receives_pass": True,
                    },
                    {
                        "player_id": "D4",
                        "team": "D",
                        "effective_part": "torso",
                        "effective_field_point": [31, 74],
                    },
                    {
                        "player_id": "D1",
                        "team": "D",
                        "effective_part": "foot",
                        "effective_field_point": [34, 94],
                    },
                ],
            }
        )
    (directory / NAMES["calibration"]).write_text(
        json.dumps(calibration), encoding="utf-8"
    )
    (directory / NAMES["events"]).write_text(
        json.dumps({"events": events}), encoding="utf-8"
    )
    writer = cv2.VideoWriter(
        str(directory / "demo.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 8, (320, 240)
    )
    try:
        if not writer.isOpened():
            raise ValueError("无法创建演示视频。")
        for i in range(24):
            frame = np.full((240, 320, 3), (36, 92, 44), np.uint8)
            cv2.putText(
                frame,
                "SYNTHETIC DEMO",
                (20, 110),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
            )
            writer.write(frame)
    finally:
        writer.release()
    (directory / "demo.mp4").rename(directory / NAMES["video"])
