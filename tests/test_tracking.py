"""Tracking regression tests without network/model dependencies."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from offside_detect.broadcast import analyze
from offside_detect.broadcast.tracking import Tracker, assignment
from tests.fixtures import box
from tools.controlled import clip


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
