"""Keep the original scripting API usable after splitting the package."""

import unittest
from importlib import import_module

from offside_detect import broadcast, web
from offside_detect.broadcast import pipeline as broadcast_pipeline
from offside_detect.web.server import AppServer


class ImportTests(unittest.TestCase):
    def test_stable_entry_points(self):
        self.assertIs(web.AppServer, AppServer)
        self.assertIs(broadcast.analyze, broadcast_pipeline.analyze)

    def test_legacy_imports_share_implementation(self):
        paths = {
            "automatic": ("fixed.automatic", "analyze_video"),
            "auto_field": ("fixed.field", "estimate_pitch"),
            "auto_tracking": ("fixed.tracking", "Tracker"),
            "broadcast_detector": ("broadcast.sampling", "Sample"),
            "contact": ("broadcast.contact", "refine"),
            "football": ("broadcast.config", "Modules"),
            "geometry": ("fixed.geometry", "FieldCalibration"),
            "models": ("fixed.models", "DecisionEvent"),
            "perspective": ("broadcast.perspective", "consensus"),
            "pipeline": ("fixed.pipeline", "run_video"),
            "pose": ("broadcast.pose", "locate"),
            "position": ("broadcast.position", "compare"),
            "renderer": ("fixed.renderer", "render_frame"),
            "rules": ("fixed.rules", "evaluate"),
            "tracking": ("broadcast.tracking", "Tracker"),
        }
        for old, (new, name) in paths.items():
            with self.subTest(module=old):
                previous = import_module("offside_detect." + old)
                current = import_module("offside_detect." + new)
                self.assertIs(getattr(previous, name), getattr(current, name))
