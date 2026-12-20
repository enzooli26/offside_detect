"""Refine a flight's onset using local, full-frame-rate foot and ball tracks."""

from dataclasses import dataclass, replace
from math import hypot

import cv2

from .broadcast_detector import ball_spots, motion, turf
from .position import inspect_frame, players


@dataclass
class Observation:
    frame: object
    offset: tuple
    balls: list
    people: list


def associate(tracks, people, i, offset):
    """Greedy constant-velocity association. Weak detections may only extend tracks."""
    ox, oy = offset
    edges = []
    for j, p in enumerate(people):
        x, y = p["foot"]
        for key, (t, u, v, dx, dy, h) in tracks.items():
            gap = i - t
            if gap > 3 or abs(h - p["height"]) > 0.5 * h:
                continue
            d = hypot(x - ox - u - gap * dx, y - oy - v - gap * dy)
            if d < max(7, 0.42 * h) + 2 * gap:
                edges.append(
                    (
                        p.get("confidence", 1) < 0.30,
                        d + 0.2 * abs(h - p["height"]),
                        key,
                        j,
                    )
                )
    used = set()
    for _, _, key, j in sorted(edges):
        if key not in used and "track_id" not in people[j]:
            people[j]["track_id"] = key
            used.add(key)
    for p in people:
        x, y = p["foot"]
        x, y = x - ox, y - oy
        dx = dy = 0
        if "track_id" in p:
            t, u, v, vx, vy, _ = tracks[p["track_id"]]
            dx, dy = 0.5 * (vx + (x - u) / (i - t)), 0.5 * (vy + (y - v) / (i - t))
        elif p.get("confidence", 1) >= 0.30:
            p["track_id"] = len(tracks) + 1
        else:
            continue
        tracks[p["track_id"]] = (i, x, y, dx, dy, p["height"])
    return [p for p in people if "track_id" in p]


def window(cap, center, radius, count, size, detector):
    start = max(0, center - radius)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    frames, tracks = {}, {}
    prev = None
    ox = oy = 0
    for i in range(start, min(count, center + radius + 1)):
        ok, raw = cap.read()
        if not ok:
            break
        image = cv2.resize(raw, size)
        gray = cv2.cvtColor(cv2.resize(image, None, fx=0.5, fy=0.5), cv2.COLOR_BGR2GRAY)
        dx, dy, cut, _ = motion(prev, gray)
        prev = gray
        mask = turf(image)
        visible = cv2.countNonZero(mask) > 0.32 * mask.size
        if cut or not visible:
            if i > center:
                break
            frames.clear()
            tracks.clear()
            ox = oy = 0
            if not visible:
                continue
        ox, oy = ox + dx, oy + dy
        spots = detector.spots(i, image, ball_spots(image, mask))
        people = detector.players(i, image, mask)
        if people is None:
            people = players(image, mask)
        tracked = people if detector.tracker else associate(tracks, people, i, (ox, oy))
        frames[i] = Observation(
            image, (ox, oy), [(x - ox, y - oy) for x, y in spots], tracked
        )
    return frames


def nearest(points, x, y, limit):
    return min(
        (p for p in points if hypot(p[0] - x, p[1] - y) <= limit),
        key=lambda p: hypot(p[0] - x, p[1] - y),
        default=None,
    )


def best_contact(item, frames, fps, lo, hi):
    # Extrapolate only within this shot, using early observations before the ball curves.
    trace = [
        (t, x - frames[t].offset[0], y - frames[t].offset[1])
        for t, x, y in item.trace[:4]
        if t in frames
    ]
    if len(trace) < 2 or item.frame not in frames:
        return None
    t, x, y = trace[0]
    end, u, v = trace[-1]
    vx, vy = (u - x) / (end - t), (v - y) / (end - t)
    speed = hypot(vx, vy)
    if speed * fps < 38:
        return None
    step = max(1, round(0.12 * fps))
    best = None
    for i, obs in frames.items():
        if (
            i > item.end
            or not lo <= i <= hi
            or abs(i - item.frame) > 0.25 * fps
            or i > t + step
        ):
            continue
        px, py = x + vx * (i - t), y + vy * (i - t)
        observed = nearest(obs.balls, px, py, min(16, 6 + 0.8 * speed))
        bx, by = observed or (px, py)
        ox, oy = obs.offset
        if not (
            0 <= bx + ox < obs.frame.shape[1] and 0 <= by + oy < obs.frame.shape[0]
        ):
            continue
        # A later observation must move away from the same tracked player.
        for gap in range(step, 2 * step + 1):
            later = frames.get(i + gap)
            if later is None:
                break
            after = nearest(later.balls, px + gap * vx, py + gap * vy, 10)
            if after is None or (
                (after[0] - bx) * vx + (after[1] - by) * vy
            ) / speed < max(4, 0.45 * speed * gap):
                continue
            if len(obs.people) < 4:
                continue
            player = min(
                obs.people,
                key=lambda p: hypot(p["foot"][0] - ox - bx, p["foot"][1] - oy - by),
            )
            key = player["track_id"]
            future = next((p for p in later.people if p["track_id"] == key), None)
            if not future:
                continue
            d = hypot(player["foot"][0] - ox - bx, player["foot"][1] - oy - by)
            separation = hypot(
                future["foot"][0] - later.offset[0] - after[0],
                future["foot"][1] - later.offset[1] - after[1],
            )
            if d > min(26, max(9, 0.65 * player["height"])) or separation - d < max(
                4, 0.28 * gap * speed
            ):
                continue
            before = frames.get(i - step)
            prev = (
                nearest(before.balls, bx, by, min(18, step * speed)) if before else None
            )
            change = 0
            if prev and observed:
                change = min(
                    1,
                    hypot((bx - prev[0]) / step - vx, (by - prev[1]) / step - vy)
                    / speed,
                )
            # Contacts late in an established flight tend to be other players.
            late = max(0, i - t + step / 2) * 120 / fps
            score = (
                d
                + abs(i - item.frame) * 22 / fps
                + late
                - (3 if observed else 0)
                - 4 * change
            )
            if best is None or score < best[0]:
                best = (
                    score,
                    i,
                    (bx + ox, by + oy),
                    {
                        "track_id": key,
                        "ball_source": "observed" if observed else "projected",
                        "separation_gain_px": round(separation - d, 1),
                        "later_frame": i + gap,
                    },
                )
            break
    return best


def refine(path, selected, detector, size, fps, count, progress):
    cap = cv2.VideoCapture(str(path))
    output = []
    try:
        for j, (score, item, evidence) in enumerate(selected):
            progress(
                0.7 + 0.13 * j / len(selected),
                f"正在逐帧复核出球 {j + 1} / {len(selected)}",
            )
            center = item.frame
            timing = {"coarse_frame": center, "status": "skipped"}
            if item.reason == "flight":
                frames = window(
                    cap, center, max(2, round(fps * 0.5)), count, size, detector
                )
                lo = (center + selected[j - 1][1].frame) // 2 + 1 if j else 0
                hi = (
                    (center + selected[j + 1][1].frame) // 2
                    if j + 1 < len(selected)
                    else count - 1
                )
                contact = best_contact(item, frames, fps, lo, hi)
                timing.update(status="fallback", frames_checked=len(frames))
                if contact:
                    _, index, ball, details = contact
                    obs = frames[index]
                    candidate = replace(item, frame=index, ball=ball)
                    updated = inspect_frame(obs.frame, candidate, people=obs.people)
                    if updated.get("passer") and updated["ball"]:
                        if "yolo_support" in evidence:
                            updated["yolo_support"] = evidence["yolo_support"]
                        evidence, item = updated, candidate
                        timing.update(status="refined", **details)
                del frames
            output.append((score, item, evidence, timing))
    finally:
        cap.release()
    return output
