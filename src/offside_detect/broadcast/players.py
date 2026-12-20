"""Player segmentation, kit assignment and passer identification."""

from math import hypot

import cv2
import numpy as np

from .sampling import turf


def players(frame, grass):
    """Segment upright components and compare robust upper-body kit colours."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    field = cv2.inRange(cv2.blur(grass, (35, 35)), 102, 255)
    dark = cv2.inRange(cv2.subtract(cv2.blur(gray, (31, 31)), gray), 35, 255)
    mask = (~grass | dark) & field
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 2), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((6, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    found, colors = [], []
    for i in range(1, n):
        x, y, w, h, area = map(int, stats[i])
        if not (
            9 <= h <= 90 and 0.14 * h <= w <= h and area >= 0.25 * w * h and area >= 22
        ):
            continue
        if y < frame.shape[0] * 0.13 or y + h >= frame.shape[0] - 1:
            continue
        # Paint can break into upright fragments under compression. Require
        # a torso wider than a thin line over several rows.
        widths = (labels[y : y + h, x : x + w] == i).sum(axis=1)
        if np.count_nonzero(widths >= 5) < min(5, max(2, h // 4)):
            continue
        # Ignore crowd, billboards and touchline occupants.
        if (
            cv2.mean(grass[max(0, y + h - 4) : y + h + 9, max(0, x - 10) : x + w + 10])[
                0
            ]
            < 115
        ):
            continue
        region = np.s_[y + int(h * 0.15) : y + max(4, int(h * 0.56)), x : x + w]
        pixels = frame[region][labels[region] == i]
        if len(pixels) < 5:
            continue
        colors.append(np.median(pixels.astype(float), axis=0))
        found.append(
            {
                "foot": [x + w // 2, y + h - 1],
                "height": h,
                "team": None,
                "box": [x, y, x + w, y + h],
                "quality": round(area / (w * h), 3),
            }
        )
    return assign_colors(found, colors)


def assign_colors(found, colors):
    if len(found) < 4:
        return found
    data = np.array(colors)
    # Select two dense, distinct colour modes, avoiding isolated referee kits.
    distances = np.linalg.norm(data[:, None] - data, axis=2)
    density = np.exp(-((distances / 55) ** 2)).sum(axis=0)
    a = int(density.argmax())
    b = int((density * np.minimum(1, distances[a] / 100) ** 2).argmax())
    separation = distances[a, b]
    if separation < 57:
        return found
    for i, player in enumerate(found):
        da, db = distances[i, a], distances[i, b]
        if min(da, db) < min(106, separation * 0.6) and abs(da - db) > 22:
            player["team"] = int(db < da)
    return found


def inspect_frame(frame, proposal, detector=None, people=None):
    grass = turf(frame)
    if people is None and detector:
        people = detector.players(proposal.frame, frame, grass)
    if people is None:
        people = players(frame, grass)
    else:
        people = [p for p in people if "track_id" in p or p.get("confidence", 1) >= 0.3]
    size = list(frame.shape[1::-1])
    ball = list(map(round, proposal.ball)) if proposal.ball else None
    info = {"size": size, "players": people, "lines": [], "ball": ball}
    if not ball or not people or not all(0 <= p < dim for p, dim in zip(ball, size)):
        info["ball"] = None
        return info

    def distance(p):
        x, y = p["foot"]
        return hypot(x - ball[0], y - ball[1])

    passer = min(people, key=distance)
    info["contact_distance_px"] = round(distance(passer), 1)
    if distance(passer) > max(27, passer["height"] * 1.2):
        return info
    info["passer"] = passer["foot"]
    dx, dy = proposal.vector
    vertical = abs(dy) > abs(dx) * 1.6
    direction = (
        ("down" if dy > 0 else "up") if vertical else ("right" if dx > 0 else "left")
    )
    info["direction"] = direction
    info["flight_vector"] = [dx, dy]
    return info


def shirt_color(frame, grass, box):
    """Median BGR of the upper torso, falling back to all pixels for sparse crops."""
    x, y, u, v = box
    dx = (u - x) // 5
    area = np.s_[y + (v - y) // 5 : y + (v - y) * 3 // 5, x + dx : u - dx]
    patch = frame[area]
    pixels = patch[grass[area] == 0]
    return np.median(pixels if len(pixels) >= 4 else patch.reshape(-1, 3), axis=0)


def check_kit(frame, people):
    """Abstain on chromatic outliers such as touchline officials in bright kits."""
    grass = turf(frame)
    for team in (0, 1):
        squad = [p for p in people if p["team"] == team and "box" in p]
        if len(squad) < 4:
            continue
        colors = []
        for p in squad:
            color = shirt_color(frame, grass, p["box"])
            colors.append(color - color.mean())
        center = np.median(colors, axis=0)
        for p, color in zip(squad, colors):
            if np.linalg.norm(color - center) > 76:
                p.update(team=None, kit_outlier=True)
