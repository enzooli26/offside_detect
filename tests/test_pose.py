"""Pose regression tests without network/model dependencies."""

from unittest import TestCase
from unittest.mock import patch

import numpy as np

from offside_detect.broadcast.config import Modules
from offside_detect.broadcast.players import check_kit
from offside_detect.broadcast.pose import leading_point, locate
from tests.fixtures import box

SIZE = (640, 360)


class PoseTests(TestCase):
    def test_filter_outlier_kit(self):
        im = np.full((100, 160, 3), (40, 125, 60), np.uint8)
        team = []
        for i in range(5):
            x = 10 + i * 20
            team.append(dict(team=0, box=[x, 20, x + 10, 60]))
            im[20:60, x : x + 10] = (240, 240, 240) if i < 4 else (10, 227, 235)
        check_kit(im, team)
        self.assertIsNone(team[-1]["team"])
        self.assertTrue(all(p["team"] == 0 for p in team[:-1]))

    def test_arm_exclusion_and_fallback(self):
        p = box(25)
        p["keypoints"] = [None] * 17
        p["keypoints"][9] = [46, 37, 0.98]
        p["keypoints"][7] = [44, 31, 0.98]
        p["keypoints"][5] = [41, 31, 0.2]
        self.assertEqual(leading_point(p, lambda p: p[0]), p["foot"])
        p["keypoints"][5][2] = 0.9
        self.assertEqual(leading_point(p, lambda p: p[0]), [41, 59])
        self.assertEqual(p["part"], "shoulder")

    def test_tile_decoding_and_missing_pose(self):
        people = [box(25), box(95)]
        row = np.float32([80, 106, 46, 145, 0.83] + [80, 106, 0.8] * 17)
        with patch("offside_detect.broadcast.pose.infer", return_value=row[None]):
            stats = locate(np.zeros((720, 1280, 3), np.uint8), SIZE, people)
        self.assertEqual(stats["located"], 1)
        self.assertEqual(people[0]["keypoints"][0], [32, 42.5, 0.8])
        self.assertNotIn("keypoints", people[1])

    def test_optional_pose_weights_and_invalid_options(self):
        for opt in ({"body": "yolo"}, {"tracking": "invalid"}, {"body": []}):
            with self.assertRaises(ValueError):
                Modules.parse(opt)
        with patch(
            "offside_detect.broadcast.pose.availability",
            return_value=dict(ready=False, message="missing"),
        ):
            with self.assertRaisesRegex(ValueError, "missing"):
                Modules(body="pose").validate()
            Modules(tracking="bytetrack").validate()
