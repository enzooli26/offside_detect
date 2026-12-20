"""Exercise real HTTP uploads, validation, jobs, rendering, and downloads."""

import json
import re
import tempfile
import time
import unittest
from http.client import HTTPConnection
from io import BytesIO
from pathlib import Path
from threading import Thread

import cv2
import numpy as np

from offside_detect.web import AppServer, Workspace
from offside_detect.web.media import write_report


class WebTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        Path(".local").mkdir(exist_ok=True)
        cls.directory = tempfile.TemporaryDirectory(dir=".local")
        cls.workspace = Workspace(Path(cls.directory.name) / "jobs")
        cls.server = AppServer(("127.0.0.1", 0), cls.workspace)
        cls.thread = Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()
        cls.workspace.executor.shutdown(wait=True)
        cls.directory.cleanup()

    def request(self, method, path, body=None, headers=None):
        connection = HTTPConnection("127.0.0.1", self.server.server_port, timeout=20)
        connection.request(method, path, body=body, headers=headers or {})
        response = connection.getresponse()
        data = response.read()
        status = response.status
        connection.close()
        return status, data

    def wait_for_job(self, job_id):
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            status, body = self.request("GET", f"/api/jobs/{job_id}")
            self.assertEqual(status, 200)
            job = json.loads(body)
            if job["status"] in ("complete", "failed"):
                self.assertEqual(job["status"], "complete", job)
                return job
            time.sleep(0.05)
        self.fail("job did not complete in 30 seconds")

    def test_frontend_imports_are_served(self):
        status, html = self.request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn(b'type="module" src="/app.js"', html)
        pending = ["/app.js", "/app.css"]
        visited = set()
        while pending:
            route = pending.pop()
            if route in visited:
                continue
            status, source = self.request("GET", route)
            self.assertEqual(status, 200, route)
            visited.add(route)
            for name in re.findall(r'(?:from|@import) "\./([^"]+)"', source.decode()):
                pending.append("/" + name)
        self.assertTrue({"/canvas.js", "/review.js", "/responsive.css"} <= visited)

    def test_invalid_report_preserves_previous_review(self):
        folder = self.workspace.root / self.workspace.create()
        write_report(folder, {"reviews": [{"frame": 3}]})
        with self.assertRaises(ValueError):
            write_report(folder, {"invalid": float("nan")})
        saved = json.loads((folder / "report.json").read_text(encoding="utf8"))
        self.assertEqual(saved["reviews"], [{"frame": 3}])
        self.assertFalse((folder / "report.tmp").exists())

    def test_interrupted_upload_can_be_retried(self):
        job = self.workspace.create()
        with self.assertRaisesRegex(ValueError, "传输中断"):
            self.workspace.upload(job, "video", 5, BytesIO(b"abc"))
        folder = self.workspace.root / job
        self.assertFalse(list(folder.iterdir()))
        self.workspace.upload(job, "video", 5, BytesIO(b"abcde"))
        self.assertEqual((folder / "input.video").read_bytes(), b"abcde")

    def test_demo_generates_three_events_images_and_video(self):
        status, body = self.request("POST", "/api/demo")
        self.assertEqual(status, 202, body)
        job_id = json.loads(body)["id"]
        job = self.wait_for_job(job_id)
        self.assertEqual(job["progress"], 100)
        self.assertEqual(
            [e["status"] for e in job["result"]["events"]],
            ["onside", "offside_receiver", "insufficient_defensive_visibility"],
        )
        for name in ("event-1.jpg", "source-1.jpg", "analysis.mp4", "report.json"):
            code, data = self.request("GET", f"/files/{job_id}/{name}")
            self.assertEqual(code, 200)
            self.assertGreater(len(data), 100)

    def test_upload_and_tracks_pipeline_then_reject_out_of_range_frame(self):
        source = Path(self.directory.name) / "upload.mp4"
        writer = cv2.VideoWriter(
            str(source), cv2.VideoWriter_fourcc(*"mp4v"), 8, (160, 120)
        )
        self.assertTrue(writer.isOpened())
        for _ in range(4):
            writer.write(np.full((120, 160, 3), 90, np.uint8))
        writer.release()
        _, body = self.request("POST", "/api/jobs")
        job_id = json.loads(body)["id"]
        calibration = {
            "image_points": [[0, 0], [159, 0], [159, 119], [0, 119]],
            "field_points": [[0, 0], [68, 0], [68, 105], [0, 105]],
            "output_size": [272, 420],
        }
        players = [
            {
                "player_id": "A9",
                "team": "A",
                "effective_part": "head",
                "effective_field_point": [25, 80],
            }
        ]
        observation = {
            "frame": 1,
            "players": players,
            "ball_field_point": [30, 70],
            "defensive_line_complete": False,
        }
        events = {"events": [observation], "tracks": [observation]}
        for kind, data in [
            ("video", source.read_bytes()),
            ("calibration", json.dumps(calibration).encode()),
            ("events", json.dumps(events).encode()),
        ]:
            code, response = self.request("POST", f"/api/jobs/{job_id}/{kind}", data)
            self.assertEqual(code, 200, response)
        code, data = self.request(
            "POST", f"/api/jobs/{job_id}/start", b'{"threshold":0.7}'
        )
        self.assertEqual(code, 202, data)
        self.wait_for_job(job_id)
        _, body = self.request("POST", "/api/jobs")
        other = json.loads(body)["id"]
        for name in ("input.video", "calibration.json", "events.json"):
            (self.workspace.root / other / name).write_bytes(
                (self.workspace.root / job_id / name).read_bytes()
            )
        events["events"][0]["frame"] = 9999
        (self.workspace.root / other / "events.json").write_text(
            json.dumps(events), encoding="utf-8"
        )
        code, data = self.request("POST", f"/api/jobs/{other}/start", b"{}")
        self.assertEqual(code, 400)
        self.assertIn("超出", json.loads(data)["error"])

    def test_broadcast_options_for_sample_and_uploaded_clip(self):
        from tools.controlled import clip

        path = Path(self.directory.name) / "pass.mp4"
        clip(path, 0, True, False)
        payload = b'{"mode":"broadcast","modules":{"timing":"refine"}}'
        _, body = self.request("POST", "/api/jobs")
        job_id = json.loads(body)["id"]
        base = "/api/jobs/" + job_id
        self.assertEqual(
            self.request("POST", base + "/video", path.read_bytes())[0], 200
        )
        for invalid in (
            b'{"modules":{"timing":"refine"}}',
            b'{"mode":"broadcast","modules":{"players":"bad"}}',
        ):
            self.assertEqual(self.request("POST", base + "/start", invalid)[0], 400)
        self.assertEqual(self.request("POST", base + "/start", payload)[0], 202)
        uploaded = self.wait_for_job(job_id)["result"]
        self.assertEqual(
            uploaded["modules"],
            {
                "ball": "classic",
                "players": "classic",
                "timing": "refine",
                "tracking": "classic",
                "body": "classic",
            },
        )
        self.assertTrue(uploaded["events"])
        samples = self.workspace.samples
        self.workspace.samples = [path]
        try:
            self.assertIn("model", json.loads(self.request("GET", "/api/samples")[1]))
            for data in (payload, None):
                status, response = self.request("POST", "/api/samples/0", data)
                self.assertEqual(status, 202, response)
                sample = self.wait_for_job(json.loads(response)["id"])["result"]
                self.assertEqual(
                    sample["modules"]["timing"], "refine" if data else "classic"
                )
                if data:
                    self.assertEqual(sample["events"], uploaded["events"])
        finally:
            self.workspace.samples = samples

    def test_broadcast_scrub_and_supplement_missing_contact(self):
        path = Path(self.directory.name) / "empty-pitch.mp4"
        writer = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*"mp4v"), 15, (640, 360)
        )
        self.assertTrue(writer.isOpened())
        for _ in range(12):
            writer.write(np.full((360, 640, 3), (31, 140, 70), np.uint8))
        writer.release()
        _, body = self.request("POST", "/api/jobs")
        job_id = json.loads(body)["id"]
        base = "/api/jobs/" + job_id
        self.assertEqual(
            self.request("POST", base + "/video", path.read_bytes())[0], 200
        )
        self.assertEqual(
            self.request("POST", base + "/start", b'{"mode":"invalid"}')[0], 400
        )
        self.assertEqual(
            self.request("POST", base + "/start", b'{"mode":"broadcast"}')[0], 202
        )
        result = self.wait_for_job(job_id)["result"]
        self.assertEqual(result["events"], [])
        self.assertEqual(self.request("GET", base + "/frames/12")[0], 400)
        self.assertTrue(
            self.request("GET", base + "/frames/11")[1].startswith(
                bytes.fromhex("ffd8")
            )
        )
        self.assertEqual(self.request("GET", f"/files/{job_id}/analysis.mp4")[0], 200)
        data = dict(
            frame=7,
            direction="right",
            half="opponent",
            attacker=[390, 220],
            defender=[345, 100],
            ball=[120, 210],
            reference=[100, 40, 100, 300],
        )
        for x, status in [(390, "offside_position_candidate"), (250, "ground_onside")]:
            data["attacker"][0] = x
            code, body = self.request(
                "POST", base + "/review", json.dumps(data).encode()
            )
            self.assertEqual(code, 200, body)
            self.assertEqual(json.loads(body)["reviews"][0]["status"], status)
        saved = json.loads(self.request("GET", f"/files/{job_id}/report.json")[1])
        self.assertEqual(len(saved["reviews"]), 1)
        self.assertEqual(saved["reviews"][0]["measurement"]["margin_px"], -95)
        self.assertEqual(saved["events"], [])

    def test_page_and_cross_origin_and_private_inputs(self):
        code, body = self.request("GET", "/")
        self.assertEqual(code, 200)
        self.assertIn("分析视图", body.decode())
        code, _ = self.request(
            "POST", "/api/jobs", headers={"Origin": "https://example.com"}
        )
        self.assertEqual(code, 403)
        code, _ = self.request("GET", "/files/" + "a" * 32 + "/input.video")
        self.assertEqual(code, 404)

    def test_video_only_finds_a_pass_and_generates_birdseye(self):
        source = Path(self.directory.name) / "video-only.mp4"
        background = np.full((540, 960, 3), (28, 42, 27), np.uint8)
        pitch = np.int32([(80, 480), (160, 130), (820, 130), (900, 480)])
        cv2.fillConvexPoly(background, pitch, (50, 132, 52))
        cv2.polylines(background, [pitch], True, (235, 235, 235), 4)
        cv2.line(background, (490, 130), (490, 480), (235, 235, 235), 4)
        teams = [
            (
                (210, 30, 30),
                [
                    (219, 310),
                    (385, 310),
                    (235, 395),
                    (285, 270),
                    (198, 224),
                    (301, 186),
                ],
            ),
            (
                (222, 224, 226),
                [
                    (775, 240),
                    (705, 295),
                    (640, 265),
                    (753, 357),
                    (660, 388),
                    (690, 176),
                ],
            ),
        ]
        writer = cv2.VideoWriter(
            str(source), cv2.VideoWriter_fourcc(*"mp4v"), 12, (960, 540)
        )
        self.assertTrue(writer.isOpened())
        try:
            for index in range(72):
                frame = background.copy()
                offset = int(index * 0.8)
                for color, players in teams:
                    for x, y in players:
                        cv2.rectangle(
                            frame,
                            (x - 4, y + offset - 23),
                            (x + 4, y + offset),
                            color,
                            -1,
                        )
                if 20 <= index <= 40:
                    cv2.circle(
                        frame,
                        (226 + round((index - 20) * 7.6), 309 + offset),
                        2,
                        (248, 248, 248),
                        -1,
                    )
                writer.write(frame)
        finally:
            writer.release()

        _, body = self.request("POST", "/api/jobs")
        job_id = json.loads(body)["id"]
        status, body = self.request(
            "POST", f"/api/jobs/{job_id}/video", source.read_bytes()
        )
        self.assertEqual(status, 200, body)
        status, body = self.request("POST", f"/api/jobs/{job_id}/start", b"{}")
        self.assertEqual(status, 202, body)
        result = self.wait_for_job(job_id)["result"]
        self.assertEqual(result["mode"], "automatic")
        self.assertEqual(result["output_view"], "birdseye")
        self.assertEqual(result["frames_read"], 72)
        self.assertEqual(result["status"], "pass_candidates")
        self.assertEqual(len(result["events"]), 1)
        event = result["events"][0]
        self.assertLessEqual(abs(event["frame"] - 20), 2)
        self.assertLessEqual(abs(event["arrival_frame"] - 40), 2)
        self.assertEqual(event["status"], "ground_onside")
        for name in (
            "overview.jpg",
            "analysis.mp4",
            "report.json",
            event["preview"],
            event["source"],
        ):
            status, data = self.request("GET", f"/files/{job_id}/{name}")
            self.assertEqual(status, 200)
            self.assertGreater(len(data), 100)


if __name__ == "__main__":
    unittest.main()
