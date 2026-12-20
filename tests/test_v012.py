"""Geometry, tracking and pose regression tests without network/model dependencies."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np

from offside_detect.broadcast import analyze
from offside_detect.football import Modules
from offside_detect.perspective import consensus, project, recover, markings, align
from offside_detect.position import position_evidence, compare, check_kit
from offside_detect.pose import leading_point, locate
from offside_detect.tracking import Tracker, assignment
from tools.controlled import clip

SIZE = (640, 360)
FIRST = [200, 0, 100, 200]
SECOND = [400, 0, 500, 200]


class PerspectiveTests(TestCase):
    def test_projection_and_order_use_same_vanishing_point(self):
        fit = consensus([FIRST, SECOND], SIZE)
        np.testing.assert_allclose(fit["vanishing"], [300, -200], atol=0.01)
        self.assertAlmostEqual(project([300, 100], 200, fit, False), 300, places=3)
        result = compare(
            SIZE,
            "right",
            [280, 200],
            [300, 100],
            [160, 200],
            *fit["references"],
            geometry=fit,
        )
        self.assertEqual(result["margin_px"], -20)
        self.assertEqual(result["projection"], "vanishing_point")
        self.assertEqual(
            compare(
                SIZE, "right", [280, 200], [300, 100], [160, 200], *fit["references"]
            )["margin_px"],
            -20,
        )
        self.assertEqual(
            compare(SIZE, "right", [280, 200], [300, 100], [160, 200], FIRST)[
                "margin_px"
            ],
            30,
        )

    def test_fragments_sides_and_intersecting_lines_do_not_count(self):
        for lines in (
            [],
            [FIRST],
            [FIRST, [202, 0, 102, 200]],
            [FIRST, [100, 200, 40, 320]],
            [FIRST, [80, 0, 180, 200]],
            [FIRST, [200, 0, 450, 0]],
        ):
            self.assertIsNone(consensus(lines, SIZE), lines)

    def test_multi_line_consensus_resists_outlier(self):
        fit = consensus([FIRST, SECOND, [300, 0, 300, 250], [10, 10, 35, 220]], SIZE)
        self.assertEqual(fit["inliers"], 3)
        np.testing.assert_allclose(fit["vanishing"], [300, -200], atol=0.01)
        fit = consensus([[10, 80, 620, 80], [12, 250, 550, 250]], SIZE, True)
        self.assertIsNone(fit["vanishing"])
        self.assertEqual(fit["inliers"], 2)

    def test_actual_paint_and_player_ordering(self):
        image = np.full((360, 640, 3), (42, 130, 45), np.uint8)

        def paint(line):
            cv2.line(image, tuple(line[:2]), tuple(line[2:]), (239, 239, 239), 3)

        paint(FIRST)
        evidence = dict(
            players=[
                dict(foot=[x, y], team=team)
                for x, y, team in [
                    (80, 100, 0),
                    (280, 200, 0),
                    (300, 100, 1),
                    (470, 180, 1),
                    (220, 100, 1),
                ]
            ],
            passer=[80, 100],
            ball=[85, 100],
            direction="right",
            flight_vector=[100, 0],
            size=SIZE,
        )
        position_evidence(image, evidence, Modules(), [])
        self.assertEqual(evidence["geometry_status"], "insufficient_lines")
        self.assertNotIn("estimate", evidence)
        paint(SECOND)
        position_evidence(image, evidence, Modules(), [])
        self.assertEqual(evidence["estimate"]["defender"], [300, 100])
        self.assertEqual(evidence["estimate"]["relation"], "behind")
        self.assertEqual(evidence["geometry"]["inliers"], 2)

    def test_transfer_from_neighbor_with_common_paint(self):
        rng = np.random.default_rng(11)
        base = np.full((360, 640, 3), (43, 140, 60), np.uint8)
        for x, y in rng.integers([15, 15], [625, 345], size=(200, 2)):
            cv2.circle(base, (int(x), int(y)), 2, (44, 95, 47), -1)
        cv2.line(base, (170, 20), (170, 340), (229, 229, 229), 3)
        previous = base.copy()
        cv2.line(previous, (470, 20), (470, 340), (229, 229, 229), 3)
        now = cv2.warpAffine(base, np.float32([[1, 0, 4], [0, 1, 0]]), SIZE)
        lines = markings(now, now, False)
        self.assertIsNone(consensus(lines, SIZE))
        self.assertIsNone(align(np.zeros_like(base), now))
        geometry = recover(now, lines, [(12, previous)], False)
        self.assertEqual(geometry["source"], "neighbor")
        self.assertAlmostEqual(geometry["references"][1][0], 474, delta=2)
        self.assertIsNone(recover(now, [[90, 20, 90, 340]], [(12, previous)], False))


def box(x, conf=0.9):
    return dict(box=[x, 25, x + 14, 60], confidence=conf, foot=[x + 7, 59], height=35)


class TrackingTests(TestCase):
    def test_optimal_assignment_allows_unmatched(self):
        matrix = np.array([[0.10, 0.20], [0.11, 0.9], [1, 1]])
        self.assertEqual(set(assignment(matrix, 0.5)), {(1, 0), (0, 1)})
        self.assertEqual(assignment(np.zeros((0, 2)), 0.4), [])

    def test_two_stages_recovery_and_cut(self):
        tr = Tracker("bytetrack", 25)
        self.assertEqual(tr.update([box(1, 0.2)]), [])
        first = tr.update([box(10)])[0]["track_id"]
        found = tr.update([box(36, 0.18)], dx=25)
        self.assertEqual(found[0]["track_id"], first)
        self.assertEqual(tr.recovered, 1)
        self.assertEqual(tr.update([]), [])
        self.assertEqual(tr.update([box(38)])[0]["track_id"], first)
        self.assertNotEqual(tr.update([box(38)], cut=True)[0]["track_id"], first)

    def test_kalman_smooths_and_expires(self):
        tr = Tracker("kalman", 25)
        a = tr.update([box(1)])[0]
        b = tr.update([box(5)])[0]
        self.assertEqual(a["track_id"], b["track_id"])
        self.assertTrue(8 < b["filtered_foot"][0] < 12)
        self.assertEqual(tr.update([box(7, 0.15)]), [])
        for _ in range(16):
            tr.update([])
        self.assertNotEqual(tr.update([box(8)])[0]["track_id"], a["track_id"])

    def test_track_without_timing_or_neural_models(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "pass.mp4"
            fps, count, _ = clip(path, 0, True, False)
            for mode in ["kalman", "bytetrack"]:
                report = analyze(path, None, fps, count, modules={"tracking": mode})
                self.assertIsNone(report["model"])
                frames = report["tracking"]["frames"]
                self.assertEqual(len(frames), count)
                self.assertTrue(
                    set(t[0] for t in frames[0]) & set(t[0] for t in frames[1])
                )
                self.assertTrue(report["events"])
                for e in report["events"]:
                    self.assertNotIn("timing", e)
                    self.assertTrue(
                        all("track_id" in p for p in e["evidence"]["players"])
                    )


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
        with patch("offside_detect.pose.infer", return_value=row[None]):
            stats = locate(np.zeros((720, 1280, 3), np.uint8), SIZE, people)
        self.assertEqual(stats["located"], 1)
        self.assertEqual(people[0]["keypoints"][0], [32, 42.5, 0.8])
        self.assertNotIn("keypoints", people[1])

    def test_optional_pose_weights_and_invalid_options(self):
        for opt in ({"body": "yolo"}, {"tracking": "invalid"}, {"body": []}):
            with self.assertRaises(ValueError):
                Modules.parse(opt)
        with patch(
            "offside_detect.pose.availability",
            return_value=dict(ready=False, message="missing"),
        ):
            with self.assertRaisesRegex(ValueError, "missing"):
                Modules(body="pose").validate()
            Modules(tracking="bytetrack").validate()
