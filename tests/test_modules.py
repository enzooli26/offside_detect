"""Optional broadcast modules. Tests never download weights."""

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from offside_detect import football
from offside_detect.broadcast import analyze
from offside_detect.broadcast_detector import Proposal
from offside_detect.contact import associate, refine
from offside_detect.football import Detector, Modules, decode, fuse
from tools.controlled import clip


class DetectorTests(unittest.TestCase):
    def test_strict_selection_and_optional_model(self):
        self.assertEqual(Modules.parse(None), Modules())
        self.assertFalse(Modules.parse({"timing": "refine"}).neural)
        self.assertTrue(Modules.parse({"ball": "fusion"}).neural)
        self.assertTrue(Modules.parse({"players": "yolo"}).neural)
        for invalid in (
            [],
            "fusion",
            {"other": "classic"},
            {"players": "fusion"},
            {"timing": False},
        ):
            with self.assertRaises(ValueError):
                Modules.parse(invalid)
        with patch("offside_detect.football.find_spec", return_value=None):
            with self.assertRaisesRegex(ValueError, "onnxruntime"):
                analyze("missing", None, 25, 2, modules={"ball": "fusion"})

    def test_invalid_download_never_installed_or_overwritten(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "net.onnx"
            with (
                patch.object(football, "MODEL", path),
                patch.object(football, "urlopen", return_value=BytesIO(b"broken")),
            ):
                with self.assertRaisesRegex(ValueError, "校验失败"):
                    football.download()
                self.assertFalse(path.exists())
                path.write_bytes(b"other file")
                with self.assertRaisesRegex(ValueError, "校验失败"):
                    football.download()
                self.assertEqual(path.read_bytes(), b"other file")

    def test_letterbox_offsets_and_fusion(self):
        rows = np.array(
            [
                [90, 170, 96, 176, 0.7, 0],
                [130, 150, 150, 190, 0.8, 1],
                [90, 70, 96, 76, 0.9, 0],
                [10, 150, 20, 180, 0.02, 1],
            ]
        )
        balls, people = decode(rows, 640, 360, 1, 0, 140)
        self.assertEqual(balls, [(93, 33, 0.7)])
        self.assertEqual(people, [(130, 10, 150, 50, 0.8)])
        self.assertEqual(fuse([(94, 34)], balls), [(94, 34)])
        self.assertEqual(fuse([(40, 30)], balls), [(93, 33), (40, 30)])

    def test_job_scoped_inference_and_independent_switches(self):
        image = np.zeros((360, 640, 3), np.uint8)
        grass = np.full(image.shape[:2], 255, np.uint8)
        neural = Detector(Modules("fusion", "yolo"))
        with patch.object(
            football,
            "predict",
            return_value=([(93, 33, 0.7)], [(130, 10, 150, 50, 0.8)]),
        ) as predict:
            self.assertEqual(neural.spots(2, image, []), [(93, 33)])
            self.assertEqual(neural.players(2, image, grass)[0]["foot"], [140, 49])
            self.assertEqual(predict.call_count, 1)
            self.assertEqual(Detector(Modules(players="yolo")).spots(2, image, []), [])
            self.assertIsNone(Detector(Modules(ball="fusion")).players(2, image, grass))
            self.assertEqual(predict.call_count, 1)
            Detector(neural.modules).spots(2, image, [])
            self.assertEqual(predict.call_count, 2)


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
            patch("offside_detect.contact.window", return_value={}) as read,
            patch("offside_detect.contact.cv2.VideoCapture"),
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
