"""V008 shot-local flight tracking and image-plane geometry."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2

from offside_detect.broadcast import adjudicate, analyze
from offside_detect.broadcast.flight import proposals
from offside_detect.broadcast.position import compare
from offside_detect.broadcast.sampling import Sample
from offside_detect.fixed.rules import evaluate
from tests.fixtures import event, identity_calibration
from tools.controlled import clip


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.report = {"review_size": [640, 360], "frames_read": 30, "fps": 25}
        self.values = dict(
            frame=5,
            direction="right",
            half="opponent",
            attacker=[390, 220],
            defender=[345, 100],
            ball=[120, 210],
            reference=[100, 40, 100, 300],
        )

    def review(self, **values):
        return adjudicate(self.report, self.values | values)

    def test_half_and_direction(self):
        self.assertEqual(self.review()["status"], "offside_position_candidate")
        self.assertEqual(self.review(half="own")["status"], "ground_onside")
        self.assertEqual(self.review(half="unknown")["status"], "half_uncertain")
        self.assertEqual(self.review(direction="left")["status"], "ground_onside")
        self.assertEqual(
            self.review(direction="down", reference=[0, 50, 639, 50])["measurement"][
                "margin_px"
            ],
            10,
        )
        self.assertEqual(
            self.review(direction="up", reference=[0, 50, 639, 50])["measurement"][
                "margin_px"
            ],
            -120,
        )

    def test_ball_carries_boundary(self):
        measure = self.review(ball=[420, 200])["measurement"]
        self.assertEqual(measure["boundary"], "ball")
        self.assertEqual(measure["relation"], "behind")
        self.assertEqual(self.review(ball=[388, 100])["status"], "position_uncertain")

    def test_vanishing_point_and_empty_references(self):
        measurement = compare(
            [640, 360],
            "right",
            [340, 200],
            [300, 100],
            [160, 200],
            [200, 0, 100, 200],
            [400, 0, 500, 200],
        )
        self.assertEqual(measurement["projection"], "vanishing_point")
        self.assertEqual(measurement["margin_px"], 40)
        for params in [
            dict(frame=-1),
            dict(frame=30),
            dict(reference=[100, 200, 110, 200]),
            dict(attacker=[640, 200]),
            dict(ball=[float("nan"), 220]),
            dict(second=[0, 0, 200, 200]),
        ]:
            with self.assertRaises(ValueError):
                self.review(**params)

    def test_low_side_of_uncertainty_band_and_level(self):
        def check(uncertainty, y):
            players = [
                dict(
                    team="D",
                    player_id=str(i),
                    effective_part="foot",
                    effective_field_point=[23, i],
                )
                for i in (75, 90)
            ]
            players.append(
                dict(
                    team="A",
                    player_id="a",
                    effective_part="foot",
                    effective_field_point=[23, y],
                    uncertainty_m=uncertainty,
                )
            )
            return evaluate(
                event(players, ball_field_point=[14, 60]), identity_calibration()
            ).status

        self.assertEqual(check(0.3, 74.9), "position_uncertain")
        self.assertEqual(check(0, 75), "onside")
        self.assertEqual(check(0.1, 76), "potential_interference")


class MotionTests(unittest.TestCase):
    def test_frozen_replay_without_invented_ball(self):
        samples = [Sample(i, (0, 0), [], False, i > 3) for i in range(21)]
        (event,) = proposals(samples, 15, 1)
        self.assertEqual((event.frame, event.reason, event.ball), (3, "freeze", None))

    def test_generated_pass_and_declared_count_mismatch(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.mp4"
            output = Path(tmp) / "review.mp4"
            fps, count, contact = clip(path, 0, True, False)
            result = analyze(path, output, fps, count + 2)
            self.assertEqual(result["frames_read"], count)
            self.assertEqual(result["declared_frames"], count + 2)
            self.assertIn("仅覆盖", result["message"])
            hit = min(result["events"], key=lambda e: abs(e["frame"] - contact))
            self.assertLessEqual(abs(hit["frame"] - contact), fps / 4)
            self.assertEqual(hit["status"], "estimate_ahead")
            cap = cv2.VideoCapture(str(output))
            try:
                self.assertTrue(cap.read()[0])
                self.assertGreater(cap.get(cv2.CAP_PROP_FRAME_COUNT), count)
            finally:
                cap.release()

    def test_pan_and_cut(self):
        samples = [
            Sample(i, (4 * i, 0), [(20 + 14 * i, 150)], False, False) for i in range(6)
        ]
        self.assertTrue(proposals(samples, 15, 1))
        samples[3].cut = True
        self.assertFalse(proposals(samples, 15, 1))
        for s in samples:
            s.cut = False
            s.spots = [(100 + s.offset[0], 100)]
        self.assertFalse(proposals(samples, 15, 1))
