"""Offline video-only baseline and evidence-based pass classification."""

from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from .auto_field import estimate_pitch, grass_mask
from .auto_tracking import Detection, Tracker, assign_teams, detect
from .models import DecisionEvent, PlayerObservation
from .renderer import draw_decision, draw_field, draw_track_observation
from .rules import evaluate


def sampled_background(path, count, size):
    capture = cv2.VideoCapture(str(path))
    samples = []
    try:
        for index in np.unique(np.linspace(0, max(0, count-1), min(count, 9), dtype=int)):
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


def nearest_player(players, ball, radius):
    distances = sorted((float(np.linalg.norm(np.subtract(d.point, ball))), number)
                       for number, d in players.items())
    if not distances:
        return None
    distance, number = distances[0]
    if distance > radius or len(distances) > 1 and distances[1][0] - distance < radius / 3:
        return None
    return number


def pass_candidates(balls, players, fps, radius, min_travel, stride):
    """Find approaches and departures of a moving ball between two players."""
    candidates = []
    for track in balls.values():
        frames = sorted(track.samples)
        if len(frames) < max(5, round(fps * .23 / stride)):
            continue
        points = [track.samples[i].point for i in frames]
        if np.linalg.norm(np.subtract(points[-1], points[0])) < min_travel * .75:
            continue
        touches = []
        for index, point in zip(frames, points):
            owner = nearest_player(players.get(index, {}), point, radius)
            if owner is None:
                continue
            if touches and touches[-1][1] == owner:
                start, who, _ = touches[-1]
                touches[-1] = (start, who, index)
            else:
                touches.append((index, owner, index))
        for (_, passer, departure), (arrival, receiver, _) in zip(touches, touches[1:]):
            if not .2 * fps <= arrival-departure <= 3 * fps:
                continue
            start, end = track.samples[departure].point, track.samples[arrival].point
            if np.linalg.norm(np.subtract(end, start)) < min_travel:
                continue
            flight = [i for i in frames if departure <= i <= arrival]
            if len(flight) < .6 * (arrival-departure+stride) / stride:
                continue
            candidates.append((departure, arrival, passer, receiver, start))
    candidates.sort(key=lambda item: (item[0], item[1]))
    unique = []
    for candidate in candidates:
        if not unique or candidate[0] - unique[-1][0] > .24 * fps:
            unique.append(candidate)
    return unique


def field_observations(snapshots, tracks, calibration):
    mapped = {}
    for index, observations in snapshots.items():
        ids = list(observations)
        if not ids:
            continue
        image = np.float32([[observations[number].point for number in ids]])
        points = cv2.perspectiveTransform(image, calibration.homography)[0]
        mapped[index] = {
            number: Detection(tuple(point))
            for number, point in zip(ids, points)
            if tracks[number].team in ("A", "D") and np.isfinite(point).all()
            and 0 <= point[0] <= calibration.width_m and 0 <= point[1] <= calibration.length_m
        }
    return mapped


def infer_directions(players, tracks, length):
    """Require sustained separation and both teams near opposite goal areas."""
    votes = Counter()
    for observations in players.values():
        sides = [[d.point[1] for number, d in observations.items() if tracks[number].team == side]
                 for side in ("A", "D")]
        if min(map(len, sides)) < 5:
            continue
        a, d = sides
        if min(a) < .18*length and max(d) > .82*length and np.median(d)-np.median(a) > .19*length:
            votes[1] += 1
        elif min(d) < .18*length and max(a) > .82*length and np.median(a)-np.median(d) > .19*length:
            votes[-1] += 1
    if votes:
        direction, count = votes.most_common(1)[0]
        if count >= max(5, len(players) * .45) and count >= .9 * votes.total():
            return {"A": direction, "D": -direction}
    return {}


def judge_pass(candidate, mapped, tracks, pitch, directions):
    frame, arrival, passer, receiver, ball = candidate
    attack = tracks[passer].team
    defense = "D" if attack == "A" else "A"
    current = mapped.get(frame, {})
    if attack not in ("A", "D") or tracks[receiver].team != attack:
        return "contact_uncertain", "相邻触球球员的球队关系无法确认。", None
    direction = directions.get(attack)
    if direction is None:
        return "direction_uncertain", "未能从持续站位确认双方进攻方向。", None
    # The margin is a heuristic based on the halfway-line fit, not a measured error bound.
    error = max(1.5, pitch.midfield_error + 1)
    players = [PlayerObservation(
        f"P{number+1}", tracks[number].team, receives_pass=number == receiver,
        effective_part="foot", effective_field_point=tuple(map(float, obs.point)),
        uncertainty_m=error,
    ) for number, obs in current.items()]
    receiver_point = current.get(receiver)
    if receiver_point is None:
        return "position_uncertain", "接球候选在传球时刻缺少连续位置观测。", None
    defense_count = sum(p.team == defense for p in players)
    if defense_count < 2:
        return "insufficient_defensive_visibility", "该帧缺少两名可定位的对手，防线排序待复核。", None
    event = DecisionEvent(frame, players, ball_field_point=ball, attacking_team=attack,
                          defending_team=defense, attack_direction=direction)
    decision = evaluate(event, pitch.calibration)
    receiver_y = receiver_point.point[1]
    halfway = pitch.calibration.length_m / 2
    if decision.offside_line_y is not None:
        cutoff = max(halfway * direction, decision.offside_line_y * direction)
        margin = receiver_y * direction - cutoff
        # Another defender can move the line toward the target goal only.
        if margin < -2 * error:
            decision.status = "ground_onside"
            if defense_count != 11:
                decision.offside_line_y = None
            return "ground_onside", "该接球候选的脚点在已观测的位置界限后方。", decision
        if defense_count != 11:
            return "insufficient_defensive_visibility", "可见对手可能遗漏，当前排序无法确认越位位置。", None
        if margin <= 2 * error:
            decision.status = "position_uncertain"
            return decision.status, "接球候选靠近位置界限，脚点与标定误差可能影响判断。", decision
    if decision.status == "offside_receiver":
        return "offside_receiver", "接球候选的脚点越过位置线，触球与身体端点待复核。", decision
    return decision.status, decision.message, decision


def analyze_video(path: Path, output: Path, fps, count, progress, save_preview):
    capture = cv2.VideoCapture(str(path))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    capture.release()
    if width < 2 or height < 2:
        raise ValueError("视频画面尺寸无效。")
    scale = min(1., 2600/max(width, 1), 780/max(height, 1))
    size = (max(2, int(width*scale)//2*2), max(2, int(height*scale)//2*2))
    background = sampled_background(path, count, size)
    pitch = estimate_pitch(background)
    if pitch is not None:
        region = np.zeros(background.shape[:2], np.uint8)
        cv2.fillConvexPoly(region, pitch.polygon.round().astype(np.int32), 1)
    else:
        region = cv2.morphologyEx(grass_mask(background), cv2.MORPH_CLOSE, np.ones((21, 21), np.uint8))
        region = (cv2.erode(region, np.ones((5, 5), np.uint8)) > 0).astype(np.uint8)
    # Use every decoded frame for motion candidates, capped at roughly 30 observations per second.
    stride = max(1, round(fps/30))
    player_tracker = Tracker(max(5., size[0]/170), max(3, round(fps*.16)))
    ball_tracker = Tracker(max(9., size[0]/44), max(2, round(fps*.09)))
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
                    difference = np.abs(cv2.resize(frame, motion_size).astype(np.float32) - reference)
                    camera_unstable |= bool(np.mean(difference.max(axis=2) > 32) > .19)
                players, balls, last_foreground = detect(frame, background, region, last_foreground)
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
    teams_found = assign_teams(player_tracker.tracks, max(4, round(.18*fps/stride)))
    mapped = {}
    candidates = []
    directions = {}
    birdseye = pitch is not None and not camera_unstable
    if birdseye:
        calibration = pitch.calibration
        mapped = field_observations(snapshots, player_tracker.tracks, calibration)
        directions = infer_directions(mapped, player_tracker.tracks, calibration.length_m)
        for track in ball_tracker.tracks.values():
            track.samples = {i: Detection(calibration.image_to_field(d.point))
                             for i, d in track.samples.items()}
        # The ball may emerge from a player's image mask after contact.
        candidates = pass_candidates(ball_tracker.tracks, mapped, fps, 3., 4., stride)
    elif not camera_unstable:
        # Pixel-only associations are useful for review, even when field geometry fails.
        radius = max(5., size[1] * .025)
        stable_players = {number for number, track in player_tracker.tracks.items()
                          if len(track.samples) >= max(5, round(.3*fps/stride))}
        visible = {index: {number: obs for number, obs in observations.items() if number in stable_players}
                   for index, observations in snapshots.items()}
        candidates = pass_candidates(ball_tracker.tracks, visible, fps, radius, radius * 2.5, stride)

    events, decisions = {}, {}
    for candidate in candidates:
        frame, arrival, passer, receiver, ball = candidate
        if birdseye:
            status, message, decision = judge_pass(candidate, mapped, player_tracker.tracks, pitch, directions)
        else:
            status, message, decision = "calibration_uncertain", "检测到图像中的疑似传球，场线标定不足以比较越位位置。", None
        events[frame] = {
            "frame": frame, "arrival_frame": arrival, "time_seconds": round(frame/fps, 3),
            "status": status, "message": message,
            "passer_candidate": f"P{passer+1}", "receiver_candidate": f"P{receiver+1}",
            "offside_players": decision.offside_players if decision else [],
            "ball_at_departure": [float(value) for value in ball],
            "ball_coordinates": "nominal_pitch_m" if birdseye else "analysis_image_px",
            "offside_line_y_m": decision.offside_line_y if decision else None,
        }
        decisions[frame] = decision

    if camera_unstable:
        status, reason = "camera_unstable", "画面几何发生变化，固定机位标定待复核。"
    elif pitch is None:
        status, reason = "calibration_uncertain", "未能从可见场线确认球场边界和中线，无法建立可靠的鸟瞰坐标。"
    elif not candidates:
        status, reason = "no_reliable_pass", "未找到可持续跟踪并关联两次触球的足球轨迹。"
    else:
        determinate = {"offside_receiver", "ground_onside"}
        status = "pass_candidates" if any(e["status"] in determinate for e in events.values()) else "review_required"
        reason = ("已生成传球候选的地面位置分析，请对照触球画面。"
                  if status == "pass_candidates" else "已找到传球候选，球队、方向、防线或位置证据需要复核。")
    write_review_video(path, output, fps, frames_read, size, stride, snapshots, mapped,
                       player_tracker.tracks, pitch if birdseye else None, events,
                       decisions, directions, progress, save_preview)
    report = {
        "mode": "automatic", "status": status, "message": reason,
        "output_view": "birdseye" if birdseye else "source_review",
        "fps": fps, "frames_read": frames_read, "events": list(events.values()),
        "evidence": {
            "analysis_stride_frames": stride, "nominal_pitch_m": [105, 68],
            "analysis_image_size_px": list(size),
            "midfield_fit_error_m": None if pitch is None else round(pitch.midfield_error, 3),
            "camera_change_detected": camera_unstable, "shirt_colors_clustered": teams_found,
            "player_track_fragments": len(player_tracker.tracks),
            "ball_track_fragments": len(ball_tracker.tracks),
            "attack_directions": directions, "position_model": "ground_foot_approximation",
        },
    }
    return report


def write_review_video(path, output, fps, count, size, stride, snapshots, mapped,
                       tracks, pitch, events, decisions, directions, progress, save_preview):
    if pitch is not None:
        out_size = pitch.calibration.output_size
    else:
        factor = min(1., 1920/size[0], 1080/size[1])
        out_size = tuple(max(2, int(value*factor)//2*2) for value in size)
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, out_size)
    capture = cv2.VideoCapture(str(path))
    index = 0
    try:
        if not writer.isOpened():
            raise ValueError("无法创建结果视频。")
        while (read := capture.read())[0]:
            source = read[1]
            nearby = index - index % stride
            decision = decisions.get(index)
            if pitch is None:
                canvas = cv2.resize(source, out_size, interpolation=cv2.INTER_AREA)
                for number, observation in snapshots.get(nearby, {}).items():
                    if len(tracks[number].samples) < max(5, round(.3*fps/stride)):
                        continue
                    x, y = observation.point
                    center = (round(x*out_size[0]/size[0]), round(y*out_size[1]/size[1]))
                    cv2.circle(canvas, center, 3, (100, 235, 255), 1)
                cv2.putText(canvas, "SOURCE REVIEW / PITCH UNVERIFIED", (12, 24),
                            cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 2)
            else:
                calibration = pitch.calibration
                canvas = np.zeros((out_size[1], out_size[0], 3), np.uint8)
                draw_field(canvas, calibration)
                players = [PlayerObservation(
                    f"P{number+1}", tracks[number].team, effective_part="foot",
                    effective_field_point=observation.point,
                ) for number, observation in mapped.get(nearby, {}).items()]
                draw_track_observation(canvas, calibration, players, directions.get("A", 1), "A", "D", None)
                if decision:
                    draw_decision(canvas, calibration, decision)
            writer.write(canvas)
            if index in events or index == 0:
                shown_source = cv2.resize(source, size, interpolation=cv2.INTER_AREA)
                save_preview(index, canvas, shown_source, events.get(index))
            index += 1
            if index % max(1, round(fps)) == 0:
                progress(index/max(count, 1), "正在生成结果视频")
    finally:
        capture.release()
        writer.release()
    if index != count:
        raise ValueError("生成结果时读取到的帧数与分析阶段不一致。")
