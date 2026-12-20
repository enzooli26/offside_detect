"""Perspective regression tests without network/model dependencies."""

from unittest import TestCase

import cv2
import numpy as np

from offside_detect.broadcast.config import Modules
from offside_detect.broadcast.perspective import (
    align,
    consensus,
    markings,
    project,
    recover,
)
from offside_detect.broadcast.position import compare, position_evidence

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
        self.assertEqual(evidence["estimate"]["defender"], [470, 180])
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
