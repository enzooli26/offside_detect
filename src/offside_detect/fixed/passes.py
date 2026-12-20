"""Build fixed-camera pass events from tracked observations."""

from collections import Counter

import cv2
import numpy as np

from .models import DecisionEvent, PlayerObservation
from .rules import evaluate
from .tracking import Detection


def nearest_player(players, ball, radius):
    distances = sorted(
        (float(np.linalg.norm(np.subtract(d.point, ball))), number)
        for number, d in players.items()
    )
    if not distances:
        return None
    distance, number = distances[0]
    if (
        distance > radius
        or len(distances) > 1
        and distances[1][0] - distance < radius / 3
    ):
        return None
    return number


def pass_candidates(balls, players, fps, radius, min_travel, stride):
    """Find approaches and departures of a moving ball between two players."""
    candidates = []
    for track in balls.values():
        frames = sorted(track.samples)
        if len(frames) < max(5, round(fps * 0.23 / stride)):
            continue
        points = [track.samples[i].point for i in frames]
        if np.linalg.norm(np.subtract(points[-1], points[0])) < min_travel * 0.75:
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
            if not 0.2 * fps <= arrival - departure <= 3 * fps:
                continue
            start, end = track.samples[departure].point, track.samples[arrival].point
            if np.linalg.norm(np.subtract(end, start)) < min_travel:
                continue
            flight = [i for i in frames if departure <= i <= arrival]
            if len(flight) < 0.6 * (arrival - departure + stride) / stride:
                continue
            candidates.append((departure, arrival, passer, receiver, start))
    candidates.sort(key=lambda item: (item[0], item[1]))
    unique = []
    for candidate in candidates:
        if not unique or candidate[0] - unique[-1][0] > 0.24 * fps:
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
            if tracks[number].team in ("A", "D")
            and np.isfinite(point).all()
            and 0 <= point[0] <= calibration.width_m
            and 0 <= point[1] <= calibration.length_m
        }
    return mapped


def infer_directions(players, tracks, length):
    """Require sustained separation and both teams near opposite goal areas."""
    votes = Counter()
    for observations in players.values():
        sides = [
            [
                d.point[1]
                for number, d in observations.items()
                if tracks[number].team == side
            ]
            for side in ("A", "D")
        ]
        if min(map(len, sides)) < 5:
            continue
        a, d = sides
        if (
            min(a) < 0.18 * length
            and max(d) > 0.82 * length
            and np.median(d) - np.median(a) > 0.19 * length
        ):
            votes[1] += 1
        elif (
            min(d) < 0.18 * length
            and max(a) > 0.82 * length
            and np.median(a) - np.median(d) > 0.19 * length
        ):
            votes[-1] += 1
    if votes:
        direction, count = votes.most_common(1)[0]
        if count >= max(5, len(players) * 0.45) and count >= 0.9 * votes.total():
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
    players = [
        PlayerObservation(
            f"P{number + 1}",
            tracks[number].team,
            receives_pass=number == receiver,
            effective_part="foot",
            effective_field_point=tuple(map(float, obs.point)),
            uncertainty_m=error,
        )
        for number, obs in current.items()
    ]
    receiver_point = current.get(receiver)
    if receiver_point is None:
        return "position_uncertain", "接球候选在传球时刻缺少连续位置观测。", None
    defense_count = sum(p.team == defense for p in players)
    if defense_count < 2:
        return (
            "insufficient_defensive_visibility",
            "该帧缺少两名可定位的对手，防线排序待复核。",
            None,
        )
    event = DecisionEvent(
        frame,
        players,
        ball_field_point=ball,
        attacking_team=attack,
        defending_team=defense,
        attack_direction=direction,
    )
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
            return (
                "insufficient_defensive_visibility",
                "可见对手可能遗漏，当前排序无法确认越位位置。",
                None,
            )
        if margin <= 2 * error:
            decision.status = "position_uncertain"
            return (
                decision.status,
                "接球候选靠近位置界限，脚点与标定误差可能影响判断。",
                decision,
            )
    if decision.status == "offside_receiver":
        return (
            "offside_receiver",
            "接球候选的脚点越过位置线，触球与身体端点待复核。",
            decision,
        )
    return decision.status, decision.message, decision
