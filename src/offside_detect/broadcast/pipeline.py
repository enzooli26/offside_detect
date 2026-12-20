"""Scan, rank, refine contact, project positions and assemble the report."""

from time import perf_counter

import cv2

from .config import Modules
from .contact import refine
from .flight import proposals
from .football import Detector
from .players import inspect_frame
from .position import position_evidence
from .renderer import render
from .sampling import scan


def read_frame(path, index, size=None):
    cap = cv2.VideoCapture(str(path))
    try:
        if index:
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = cap.read()
        if not ok:
            raise ValueError("无法读取指定帧。")
        if size:
            return cv2.resize(frame, size)
        return frame
    finally:
        cap.release()


def rank(path, samples, size, fps, stride, detector=None):
    """Spatial validation is limited to a shortlist per 20 s time window."""
    fusion = detector and detector.modules.ball == "fusion"
    windows = {}
    for p in proposals(samples, fps, stride):
        if fusion:
            # Independent network observations support faint short flights.
            hits = detector.support(p)
            if hits >= 2:
                p.score += hits * 16
        windows.setdefault(int(p.frame / (20 * fps)), []).append(p)
    selected = []
    cap = cv2.VideoCapture(str(path))
    try:
        index = -1
        for items in windows.values():
            best = []
            shortlist = sorted(items, key=lambda p: -p.score)[: 64 if fusion else 40]
            for item in sorted(shortlist, key=lambda p: p.frame):
                # Decode shortlisted frames sequentially, including multiple
                # ball hypotheses sharing one frame, to avoid repeated GOP seeks.
                if item.frame - index > fps * 3:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, item.frame)
                    index = item.frame - 1
                while index < item.frame:
                    if not cap.grab():
                        raise ValueError("候选帧解码失败。")
                    index += 1
                ok, frame = cap.retrieve()
                if not ok:
                    continue
                evidence = inspect_frame(cv2.resize(frame, size), item, detector)
                if fusion:
                    evidence["yolo_support"] = detector.support(item)
                if len(evidence["players"]) < 4:
                    continue
                distance = evidence.get("contact_distance_px", 1000)
                if item.ball and (not evidence["ball"] or distance > 49):
                    continue
                weight = (
                    1 if item.reason == "freeze" else 1 / (1 + (distance / 36) ** 2)
                )
                best.append((item.score * weight, item, evidence))
            chosen = []
            for score, item, evidence in sorted(best, key=lambda row: -row[0]):
                if score < 16 or any(
                    abs(item.frame - p.frame) < 0.54 * fps for p in chosen
                ):
                    continue
                chosen.append(item)
                selected.append((score, item, evidence))
                if len(chosen) >= (8 if fusion else 6):
                    break
    finally:
        cap.release()
    return sorted(selected, key=lambda row: row[1].frame)


def describe(score, item, evidence, timing, size, fps):
    status = "review_required"
    message = "检测到运动轨迹，请确认出球时刻与场线。"
    if item.reason == "freeze":
        message = "画面长时间静止，请核对是否为触球回放。"
    if estimate := evidence.get("estimate"):
        status = "estimate_" + estimate["relation"]
        message = "取可见对手中最靠近球门的一人作为防守参考点。请核对门将、接球人、半场与方向。"
        if "pose" in evidence:
            message += " 身体部位按脚点行近似投影。"
    elif evidence.get("geometry_status") == "insufficient_lines":
        message = "缺少两条可靠的同向场线，已暂停自动划线。请手动标记。"
    elif evidence.get("geometry_status") == "ambiguous_direction":
        message = "可能是横传，无法确认场线朝向。请手动选择进攻方向和参考线。"
    elif "geometry" in evidence:
        message = "场线已定位，球队或防线证据不足。请核对人选。"
    return {
        "frame": item.frame,
        "time_seconds": round(item.frame / fps, 3),
        "track_end_frame": item.end,
        "status": status,
        "message": message,
        "rank_score": round(score, 2),
        "event_type": item.reason,
        "size": list(size),
        "evidence": evidence,
        **({"timing": timing} if timing else {}),
    }


def add_geometry(path, rows, config, fps, count, samples, stride, progress):
    if not rows:
        return
    cap = cv2.VideoCapture(str(path))

    def grab(i):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, image = cap.read()
        if ok:
            return image
        return None

    def neighbors(center):
        for delta in dict.fromkeys(
            (max(1, round(fps * 0.16)), max(2, round(fps * 0.4)))
        ):
            for i in (center - delta, center + delta):
                if not 0 <= i < count:
                    continue
                lo, hi = sorted((center // stride, i // stride))
                if any(sample.cut for sample in samples[lo + 1 : hi + 1]):
                    continue
                image = grab(i)
                if image is not None:
                    yield i, image

    try:
        for j, (_, item, evidence, _) in enumerate(rows):
            progress(
                0.84 + 0.15 * j / len(rows),
                "正在估计人体姿态与场线透视"
                if config.body == "pose"
                else "正在校验多条场线与透视方向",
            )
            raw = grab(item.frame)
            if raw is None:
                raise ValueError("复核画面解码失败。")
            position_evidence(raw, evidence, config, neighbors(item.frame))
    finally:
        cap.release()


def analyze(
    path,
    output,
    fps,
    count,
    progress=lambda *_: None,
    save_preview=None,
    *,
    modules=None,
):
    start = perf_counter()
    config = Modules.parse(modules)
    config.validate()
    detector = Detector(config)

    def scan_progress(ratio, message):
        progress(
            ratio * 0.68,
            "正在融合 YOLO 与白顶帽球点" if config.ball == "fusion" else message,
        )

    samples, size, stride, actual = scan(path, fps, count, scan_progress, detector)
    progress(0.69, "正在核对球员与出球位置")
    selected = rank(path, samples, size, fps, stride, detector)
    if config.timing == "refine":
        rows = refine(path, selected, detector, size, fps, actual, progress)
    else:
        rows = [(*row, None) for row in selected]
    add_geometry(path, rows, config, fps, actual, samples, stride, progress)
    events = [describe(*row, size, fps) for row in rows]
    tracks = [
        [[p["track_id"], *p["box"]] for p in people]
        for people in detector.tracks.values()
    ]
    progress(1, "已完成候选验证")
    elapsed = perf_counter() - start
    if output is not None:
        render(path, output, fps, actual, events, progress, save_preview, tracks, size)
    message = f"找到 {len(events)} 个候选。可逐帧检查或补标遗漏传球。"
    if count != actual:
        message += f" 容器标称 {count} 帧，实际读取 {actual} 帧。结果仅覆盖已解码画面。"
    return {
        "version": "V012",
        "tracking": {
            "method": config.tracking,
            "identities": detector.tracker.counter,
            "low_score_matches": detector.tracker.recovered,
            "frames": tracks,
        }
        if detector.tracker
        else None,
        "modules": config.report(),
        "model": detector.summary() if config.neural else None,
        "declared_frames": count,
        "mode": "broadcast_review",
        "status": "review_required",
        "output_view": "source_review",
        "fps": fps,
        "frames_read": actual,
        "events": events,
        "review_size": list(size),
        "message": message,
        "detection_seconds": round(elapsed, 3),
        "total_seconds": round(perf_counter() - start, 3),
        "evidence": {
            "sample_stride": stride,
            "geometry": "multi_line_perspective",
            "assumptions": "前场、球在地面、沿球运动方向进攻、最前同色队员接球、可见异色队员包含完整防线和门将。未经确认。",
        },
    }
