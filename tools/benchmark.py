"""V012 video benchmark. Labels and filenames are never passed as model features."""

import argparse
from hashlib import sha256
from math import hypot, ceil
from pathlib import Path
import json
import platform
import sys
import tempfile

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from offside_detect.broadcast import analyze  # noqa: E402


def measure(path, labels, render, modules=None):
    cap = cv2.VideoCapture(str(path))
    count, fps = int(cap.get(7)), cap.get(5)
    cap.release()
    if fps <= 0 or count <= 0:
        raise ValueError(f"Unreadable file: {path.name}")
    with tempfile.TemporaryDirectory() as work:
        output = Path(work) / "review.mp4" if render else None
        report = analyze(path, output, fps, count, modules=modules)
        if report["frames_read"] != count:
            raise ValueError(f"Incomplete input: {path.name}")
        events = report["events"]
        if render:
            cap = cv2.VideoCapture(str(output))
            decoded = 0
            while cap.read()[0]:
                decoded += 1
            cap.release()
            if decoded != count + len(events) * ceil(0.7 * fps):
                raise ValueError(f"Incomplete render: {path.name}")
    checks = []
    used = set()
    for frame, x, y in labels.get(path.name, []):
        eligible = [
            e
            for e in events
            if e["frame"] not in used
            and e["event_type"] == "flight"
            and abs(e["frame"] - frame) <= 0.25 * fps
        ]
        match = min(eligible, key=lambda e: abs(e["frame"] - frame), default=None)
        distance = None
        if match:
            used.add(match["frame"])
            bx, by = match["evidence"]["ball"]
            distance = round(hypot(x - bx, y - by), 1)
        checks.append(
            {
                "frame": frame,
                "nearest": match["frame"] if match else None,
                "offset_px": distance,
                "within_32px": distance is not None and distance <= 32,
            }
        )
    return {
        "file": path.name,
        "sha256": sha256(path.read_bytes()).hexdigest(),
        "frames": count,
        "duration_s": round(count / fps, 3),
        "detect_s": report["detection_seconds"],
        "total_s": report["total_seconds"],
        "rendered": render,
        "candidates": [[e["frame"], e["status"]] for e in events],
        "contacts": checks,
        "model": report["model"],
        "geometry": [
            [
                e["frame"],
                e["evidence"]["geometry_status"],
                e["evidence"].get("geometry", {}).get("inliers", 0),
                e["evidence"].get("geometry", {}).get("source"),
            ]
            for e in events
        ],
        "posed_players": sum(
            e["evidence"].get("pose", {}).get("located", 0) for e in events
        ),
        "tracking": {
            k: v for k, v in (report["tracking"] or {}).items() if k != "frames"
        },
        "tracked_frames": sum(bool(row) for row in report["tracking"]["frames"])
        if report["tracking"]
        else 0,
        "timing": [
            [e["timing"]["coarse_frame"], e["frame"], e["timing"]["status"]]
            for e in events
            if "timing" in e
        ],
    }


def summarize(rows):
    frames = sum(r["frames"] for r in rows)
    duration = sum(r["duration_s"] for r in rows)
    detect = sum(r["detect_s"] for r in rows)
    total = sum(r["total_s"] for r in rows)
    checks = [c for r in rows for c in r["contacts"]]
    return dict(
        videos=len(rows),
        frames=frames,
        video_s=round(duration, 3),
        detect_s=round(detect, 3),
        total_s=round(total, 3),
        input_fps=round(frames / detect, 1),
        speedup=round(duration / total, 2),
        candidates=sum(len(r["candidates"]) for r in rows),
        references=len(checks),
        within_250ms=sum(c["nearest"] is not None for c in checks),
        within_250ms_and_32px=sum(c["within_32px"] for c in checks),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT / ".local/kaggle")
    parser.add_argument("--external", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / ".local/metrics.json")
    parser.add_argument(
        "--render",
        action="store_true",
        help="Include MP4 encoding and verify output frames",
    )
    parser.add_argument(
        "--offside-only",
        action="store_true",
        help="Run only the 8 Kaggle offside clips",
    )
    parser.add_argument(
        "--min-speedup",
        type=float,
        default=0,
        help="Minimum video seconds per wall second in each group",
    )
    for field, choice in (
        ("ball", "fusion"),
        ("players", "yolo"),
        ("timing", "refine"),
        ("body", "pose"),
    ):
        parser.add_argument(
            "--" + field, choices=["classic", choice], default="classic"
        )
    parser.add_argument(
        "--tracking", choices=["classic", "kalman", "bytetrack"], default="classic"
    )
    args = parser.parse_args()
    modules = dict(
        ball=args.ball,
        players=args.players,
        timing=args.timing,
        body=args.body,
        tracking=args.tracking,
    )
    labels = json.loads(
        (ROOT / "benchmarks/contacts_v008.json").read_text(encoding="utf8")
    )
    cv2.setNumThreads(2)
    groups = {
        "offside": sorted(args.root.glob("Offside_clips/*.mp4")),
        "other": sorted(
            p for p in args.root.glob("*/*.mp4") if p.parent.name != "Offside_clips"
        ),
    }
    if args.offside_only:
        del groups["other"]
    if args.external:
        groups["external"] = sorted(args.external.glob("*-full.mp4"))
    result = {
        "version": "V012",
        "modules": modules,
        "python": platform.python_version(),
        "opencv": cv2.__version__,
        "threads": 2,
    }
    failed = []
    for name, paths in groups.items():
        if not paths:
            raise ValueError(f"No videos for {name}")
        rows = []
        for path in paths:
            row = measure(path, labels, args.render, modules)
            rows.append(row)
            print(path.name, row["total_s"], row["contacts"], flush=True)
        result[name] = {"summary": summarize(rows), "rows": rows}
        if sum(r["duration_s"] for r in rows) < args.min_speedup * sum(
            r["total_s"] for r in rows
        ):
            failed.append(name)
        print(name, result[name]["summary"], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    if failed:
        raise SystemExit(f"Below {args.min_speedup}x real-time: {', '.join(failed)}")


if __name__ == "__main__":
    main()
