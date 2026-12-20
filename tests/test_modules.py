"""Optional broadcast modules. Tests never download weights."""

import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from offside_detect.broadcast import analyze, football, weights
from offside_detect.broadcast.config import Modules
from offside_detect.broadcast.football import Detector, decode, fuse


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
        with patch("offside_detect.broadcast.weights.find_spec", return_value=None):
            with self.assertRaisesRegex(ValueError, "onnxruntime"):
                analyze("missing", None, 25, 2, modules={"ball": "fusion"})

    def test_invalid_download_never_installed_or_overwritten(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "net.onnx"
            with (
                patch.object(football, "MODEL", path),
                patch.object(weights, "urlopen", return_value=BytesIO(b"broken")),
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
