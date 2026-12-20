"""Contact refinement and short-window association."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from offside_detect.broadcast import analyze, football
from offside_detect.broadcast.config import Modules
from offside_detect.broadcast.contact import associate, refine
from offside_detect.broadcast.flight import Proposal
from offside_detect.broadcast.football import Detector
from tools.controlled import clip


class TimingTests(unittest.TestCase):
    def test_association_compensates_camera_and_prioritizes_strong_boxes(self):
        tracks = {}

        def player(x, q):
            return {"foot": [x, 100], "height": 20, "confidence": q}

        associate(tracks, [player(10, 0.9)], 0, (0, 0))
        result = associate(tracks, [player(30, 0.16), player(32, 0.83)], 1, (20, 0))
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["foot"], [32, 100])
        result = associate(tracks, [player(33, 0.19)], 2, (20, 0))
        self.assertEqual(result[0]["track_id"], 1)
        self.assertEqual(associate(tracks, [player(33, 0.19)], 7, (20, 0)), [])

    def test_no_evidence_and_replay_do_not_move(self):
        flight = Proposal(10, (120, 40), (8, 0), 100, "flight", 20)
        still = Proposal(38, None, (0, 0), 100, "freeze", 60)
        with (
            patch("offside_detect.broadcast.contact.window", return_value={}) as read,
            patch("offside_detect.broadcast.contact.cv2.VideoCapture"),
        ):
            result = refine(
                "video",
                [(100, flight, {}), (100, still, {})],
                Detector(Modules()),
                (640, 360),
                25,
                70,
                lambda *_: None,
            )
        read.assert_called_once()
        self.assertEqual(
            [(r[1].frame, r[3]["status"]) for r in result],
            [(10, "fallback"), (38, "skipped")],
        )

    def test_full_rate_refinement_without_weights(self):
        with (
            TemporaryDirectory() as tmp,
            patch.object(football, "predict", side_effect=AssertionError),
        ):
            path = Path(tmp) / "pass.mp4"
            fps, count, contact = clip(path, 0, True, False)
            options = {"timing": "refine"}
            report = analyze(path, None, fps, count, modules=options)
            self.assertIsNone(report["model"])
            event = min(report["events"], key=lambda e: abs(e["frame"] - contact))
            self.assertLessEqual(abs(event["frame"] - contact), 2)
            timing = event["timing"]
            self.assertEqual(timing["status"], "refined")
            self.assertGreater(timing["later_frame"], event["frame"])
            self.assertGreater(timing["separation_gain_px"], 0)
            self.assertEqual(event["time_seconds"], round(event["frame"] / fps, 3))
            self.assertIn(
                timing["track_id"],
                [p["track_id"] for p in event["evidence"]["players"]],
            )
