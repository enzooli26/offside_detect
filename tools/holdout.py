"""Recheck V008 holdout clips with selectable detection modules. References are approximate replay cues."""

import argparse
import json
from pathlib import Path
import sys
from hashlib import sha256

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from offside_detect.broadcast import analyze  # noqa: E402

REFERENCES = [None, 56, 108, 50, 43]


def measure(path, reference, modules=None):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    declared = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if fps <= 0 or declared <= 0:
        raise ValueError(f"Cannot open {path.name}")
    report = analyze(path, None, fps, declared, modules=modules)
    events = report["events"]
    actual = report["frames_read"]
    return {
        "file": path.name,
        "sha256": sha256(path.read_bytes()).hexdigest(),
        "declared_frames": declared,
        "decoded_frames": actual,
        "fps": fps,
        "detection_s": report["detection_seconds"],
        "replay_reference": reference,
        "candidate_within_250ms": None
        if reference is None
        else any(abs(e["frame"] - reference) <= fps * 0.25 for e in events),
        "events": [[e["frame"], e["event_type"], e["status"]] for e in events],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--enhanced", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    modules = (
        {
            "ball": "fusion",
            "players": "yolo",
            "timing": "refine",
            "tracking": "bytetrack",
            "body": "pose",
        }
        if args.enhanced
        else {"ball": "classic", "players": "classic", "timing": "classic"}
    )
    cv2.setNumThreads(2)
    rows = [
        measure(ROOT / f".local/holdout/ext{i}-full.mp4", ref, modules)
        for i, ref in enumerate(REFERENCES)
    ]
    result = json.dumps(
        {
            "version": "V012",
            "modules": modules,
            "opencv": cv2.__version__,
            "threads": 2,
            "rendered": False,
            "rows": rows,
        },
        indent=2,
    )
    if args.out:
        args.out.write_text(result + "\n", encoding="utf8")
    print(result)


if __name__ == "__main__":
    main()
