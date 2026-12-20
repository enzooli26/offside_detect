"""Offline video-only baseline and evidence-based pass classification."""

from pathlib import Path

import cv2
import numpy as np

from .field import estimate_pitch, grass_mask
from .passes import field_observations, infer_directions, judge_pass, pass_candidates
from .renderer import write_review_video
from .tracking import Detection, Tracker, assign_teams, detect


def sampled_background(path, count, size):
    capture = cv2.VideoCapture(str(path))
    samples = []
    try:
        for index in np.unique(
            np.linspace(0, max(0, count - 1), min(count, 9), dtype=int)
        ):
            if index:
                capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = capture.read()
            if ok:
                samples.append(cv2.resize(frame, size, interpolation=cv2.INTER_AREA))
    finally:
        capture.release()
    if not samples:
        raise ValueError("视频没有可解码的帧。")
    return np.median(samples, axis=0).astype(np.uint8)


def analyze_video(path: Path, output: Path, fps, count, progress, save_preview):
    capture = cv2.VideoCapture(str(path))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    capture.release()
    if width < 2 or height < 2:
        raise ValueError("视频画面尺寸无效。")
    scale = min(1.0, 2600 / max(width, 1), 780 / max(height, 1))
    size = (max(2, int(width * scale) // 2 * 2), max(2, int(height * scale) // 2 * 2))
    background = sampled_background(path, count, size)
    pitch = estimate_pitch(background)
    if pitch is not None:
        region = np.zeros(background.shape[:2], np.uint8)
        cv2.fillConvexPoly(region, pitch.polygon.round().astype(np.int32), 1)
    else:
        region = cv2.morphologyEx(
            grass_mask(background), cv2.MORPH_CLOSE, np.ones((21, 21), np.uint8)
        )
        region = (cv2.erode(region, np.ones((5, 5), np.uint8)) > 0).astype(np.uint8)
    # Use every decoded frame for motion candidates, capped at roughly 30 observations per second.
    stride = max(1, round(fps / 30))
    player_tracker = Tracker(max(5.0, size[0] / 170), max(3, round(fps * 0.16)))
    ball_tracker = Tracker(max(9.0, size[0] / 44), max(2, round(fps * 0.09)))
    snapshots = {}
    camera_unstable = False
    last_foreground = None
    motion_size = (min(320, size[0]), min(180, size[1]))
    reference = cv2.resize(background, motion_size).astype(np.float32)
    capture = cv2.VideoCapture(str(path))
    index = 0
    try:
        while (read := capture.read())[0]:
            if index % stride == 0:
                frame = cv2.resize(read[1], size, interpolation=cv2.INTER_AREA)
                if index % max(1, round(fps)) < stride:
                    difference = np.abs(
                        cv2.resize(frame, motion_size).astype(np.float32) - reference
                    )
                    camera_unstable |= bool(np.mean(difference.max(axis=2) > 32) > 0.19)
                players, balls, last_foreground = detect(
                    frame, background, region, last_foreground
                )
                snapshots[index] = player_tracker.update(index, players)
                ball_tracker.update(index, balls)
            index += 1
            if index % max(1, round(fps)) == 0:
                progress(index / max(count, 1), "正在识别球员和足球轨迹")
    finally:
        capture.release()
    if not index:
        raise ValueError("视频没有可解码的帧。")
    frames_read = index
    teams_found = assign_teams(
        player_tracker.tracks, max(4, round(0.18 * fps / stride))
    )
    mapped = {}
    candidates = []
    directions = {}
    birdseye = pitch is not None and not camera_unstable
    if birdseye:
        calibration = pitch.calibration
        mapped = field_observations(snapshots, player_tracker.tracks, calibration)
        directions = infer_directions(
            mapped, player_tracker.tracks, calibration.length_m
        )
        for track in ball_tracker.tracks.values():
            track.samples = {
                i: Detection(calibration.image_to_field(d.point))
                for i, d in track.samples.items()
            }
        # The ball may emerge from a player's image mask after contact.
        candidates = pass_candidates(ball_tracker.tracks, mapped, fps, 3.0, 4.0, stride)
    elif not camera_unstable:
        # Pixel-only associations are useful for review, even when field geometry fails.
        radius = max(5.0, size[1] * 0.025)
        stable_players = {
            number
            for number, track in player_tracker.tracks.items()
            if len(track.samples) >= max(5, round(0.3 * fps / stride))
        }
        visible = {
            index: {
                number: obs
                for number, obs in observations.items()
                if number in stable_players
            }
            for index, observations in snapshots.items()
        }
        candidates = pass_candidates(
            ball_tracker.tracks, visible, fps, radius, radius * 2.5, stride
        )

    events, decisions = {}, {}
    for candidate in candidates:
        frame, arrival, passer, receiver, ball = candidate
        if birdseye:
            status, message, decision = judge_pass(
                candidate, mapped, player_tracker.tracks, pitch, directions
            )
        else:
            status, message, decision = (
                "calibration_uncertain",
                "检测到图像中的疑似传球，场线标定不足以比较越位位置。",
                None,
            )
        events[frame] = {
            "frame": frame,
            "arrival_frame": arrival,
            "time_seconds": round(frame / fps, 3),
            "status": status,
            "message": message,
            "passer_candidate": f"P{passer + 1}",
            "receiver_candidate": f"P{receiver + 1}",
            "offside_players": decision.offside_players if decision else [],
            "ball_at_departure": [float(value) for value in ball],
            "ball_coordinates": "nominal_pitch_m" if birdseye else "analysis_image_px",
            "offside_line_y_m": decision.offside_line_y if decision else None,
        }
        decisions[frame] = decision

    if camera_unstable:
        status, reason = "camera_unstable", "画面几何发生变化，固定机位标定待复核。"
    elif pitch is None:
        status, reason = (
            "calibration_uncertain",
            "未能从可见场线确认球场边界和中线，无法建立可靠的鸟瞰坐标。",
        )
    elif not candidates:
        status, reason = (
            "no_reliable_pass",
            "未找到可持续跟踪并关联两次触球的足球轨迹。",
        )
    else:
        determinate = {"offside_receiver", "ground_onside"}
        status = (
            "pass_candidates"
            if any(e["status"] in determinate for e in events.values())
            else "review_required"
        )
        reason = (
            "已生成传球候选的地面位置分析，请对照触球画面。"
            if status == "pass_candidates"
            else "已找到传球候选，球队、方向、防线或位置证据需要复核。"
        )
    write_review_video(
        path,
        output,
        fps,
        frames_read,
        size,
        stride,
        snapshots,
        mapped,
        player_tracker.tracks,
        pitch if birdseye else None,
        events,
        decisions,
        directions,
        progress,
        save_preview,
    )
    report = {
        "mode": "automatic",
        "status": status,
        "message": reason,
        "output_view": "birdseye" if birdseye else "source_review",
        "fps": fps,
        "frames_read": frames_read,
        "events": list(events.values()),
        "evidence": {
            "analysis_stride_frames": stride,
            "nominal_pitch_m": [105, 68],
            "analysis_image_size_px": list(size),
            "midfield_fit_error_m": None
            if pitch is None
            else round(pitch.midfield_error, 3),
            "camera_change_detected": camera_unstable,
            "shirt_colors_clustered": teams_found,
            "player_track_fragments": len(player_tracker.tracks),
            "ball_track_fragments": len(ball_tracker.tracks),
            "attack_directions": directions,
            "position_model": "ground_foot_approximation",
        },
    }
    return report
