"""V012 controlled position regression on generated clips with known foot points."""

import json
from pathlib import Path
import sys
import tempfile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from offside_detect.broadcast import analyze  # noqa: E402


def clip(path, seed, ahead, mirror):
    rng = np.random.default_rng(seed)
    fps, count, contact = 24, 48, 12
    zoom = [1, 1.5, 2][seed % 3]
    size = (int(640 * zoom), int(360 * zoom))
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        raise RuntimeError("MP4 encoder unavailable")
    slope = rng.uniform(-0.35, 0.35)
    turf = np.array([55, 137, 64]) + rng.integers(-20, 21, 3)
    colors = [
        ((30, 40, 220), (235, 236, 237)),
        ((210, 68, 36), (30, 190, 235)),
        ((202, 55, 52), (245, 237, 233)),
        ((235, 235, 230), (35, 38, 48)),
    ][seed % 4]
    pan = rng.uniform(-1.4, 1.4)
    receiver = 440 + (1 if ahead else -1) * int(rng.integers(24, 56))
    target_y = int(rng.integers(125, 201))
    people = [
        [(170, 210), (receiver, target_y), (230, 90), (300, 295)],
        [(440, 250), (385, 87), (348, 192), (395, 320), (564, 180)],
    ]
    try:
        for t in range(count):
            image = np.empty((360, 640, 3), np.uint8)
            image[:] = turf

            def pt(x, y):
                return (round(x + slope * (y - 180) + (t - contact) * pan), round(y))

            for x in (100, 540):
                cv2.line(image, pt(x, 30), pt(x, 335), (221, 228, 222), 2)
            for side, team in enumerate(people):
                for x, y in team:
                    a, b = pt(x, y)
                    cv2.circle(image, (a, b - 28), 4, (78, 124, 164), -1)
                    cv2.rectangle(
                        image, (a - 5, b - 24), (a + 5, b - 10), colors[side], -1
                    )
                    for foot in (-3, 3):
                        cv2.line(
                            image, (a + foot, b - 10), (a + foot, b), (30, 30, 45), 3
                        )
            ratio = np.clip((t - contact) / 23, 0, 1)
            ball = pt(177 + (receiver - 177) * ratio, 210 + (target_y - 210) * ratio)
            cv2.circle(image, ball, 3, (251, 251, 251), -1)
            if mirror:
                image = cv2.flip(image, 1)
            writer.write(cv2.resize(image, size))
    finally:
        writer.release()
    return fps, count, contact


def main():
    cv2.setNumThreads(2)
    cases = []
    with tempfile.TemporaryDirectory() as directory:
        for seed in range(16):
            for mirror in (False, True):
                for ahead in (False, True):
                    path = Path(directory) / "input.mp4"
                    fps, n, t = clip(path, seed, ahead, mirror)
                    events = analyze(path, None, fps, n)["events"]
                    hit = min(events, key=lambda e: abs(e["frame"] - t), default=None)
                    found = bool(hit and abs(hit["frame"] - t) <= 0.25 * fps)
                    observed = hit["status"] if found else "miss"
                    expected = "estimate_ahead" if ahead else "estimate_behind"
                    cases.append(
                        dict(
                            seed=seed,
                            mirror=mirror,
                            expected=expected,
                            observed=observed,
                            frame=hit["frame"] if hit else None,
                            correct=expected == observed,
                        )
                    )
    print(
        json.dumps(
            {
                "version": "V012",
                "visible_last_opponent": True,
                "synthetic_only": True,
                "cases": len(cases),
                "correct": sum(c["correct"] for c in cases),
                "rows": cases,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
