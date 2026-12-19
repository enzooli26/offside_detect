"""Single-frame pitch evidence and projective foot-point comparisons."""

from math import hypot, isfinite

import cv2
import numpy as np

from .broadcast_detector import turf


def markings(frame, grass):
    b, g, r = cv2.split(frame)
    white = cv2.min(b, cv2.min(r, g))
    contrast = cv2.morphologyEx(white, cv2.MORPH_TOPHAT, np.ones((11, 11), np.uint8))
    candidates = cv2.inRange(contrast, 22, 255) & cv2.inRange(white, 65, 255)
    candidates &= cv2.inRange(cv2.blur(grass, (17, 17)), 155, 255)
    segments = cv2.HoughLinesP(
        candidates, 1, np.pi / 360, 44, minLineLength=68, maxLineGap=12
    )
    if segments is None:
        return []
    return sorted(
        segments[:, 0].tolist(), key=lambda p: -hypot(p[2] - p[0], p[3] - p[1])
    )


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
        found.append({"foot": [x + w // 2, y + h - 1], "height": h, "team": None})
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


def axis_point(point, vertical):
    return point[::-1] if vertical else point


def line_slope(line, vertical=False):
    if len(line) != 4 or hypot(line[2] - line[0], line[3] - line[1]) < 12:
        raise ValueError("请在同一条场线上选择相距较远的两个点。")
    x, y = axis_point(line[:2], vertical)
    u, v = axis_point(line[2:], vertical)
    if abs(v - y) < 1:
        raise ValueError("参考线与进攻方向平行，请沿球门线或禁区前沿标记。")
    return (u - x) / (v - y)


def choose_line(lines, vertical=False):
    for line in lines:
        _, y = axis_point(line[:2], vertical)
        _, v = axis_point(line[2:], vertical)
        if abs(v - y) >= 40 and abs(line_slope(line, vertical)) <= 3.5:
            return line
    return None


def compare(size, direction, attacker, defender, ball, reference, second=None):
    """Project all three points to the receiver's depth, using a pencil of lines."""
    if direction not in ("left", "right", "up", "down"):
        raise ValueError("请选择进攻方向。")
    vertical = direction in ("up", "down")
    sign = 1 if direction in ("right", "down") else -1
    for point in (
        attacker,
        defender,
        ball,
        reference[:2],
        reference[2:],
        *((second[:2], second[2:]) if second else ()),
    ):
        if len(point) != 2 or not all(
            isfinite(v) and 0 <= v < dim for v, dim in zip(point, size)
        ):
            raise ValueError("标记点须位于画面内。")
    slope = line_slope(reference, vertical)
    ax, ay = axis_point(attacker, vertical)
    limit = size[0] if vertical else size[1]
    vanishing = None
    if second:
        m = line_slope(second, vertical)
        x1, y1 = axis_point(reference[:2], vertical)
        x2, y2 = axis_point(second[:2], vertical)
        if abs(m - slope) > 0.002:
            vy = (x2 - m * y2 - x1 + slope * y1) / (slope - m)
            if -10 <= vy <= limit + 10:
                raise ValueError("参考线在画面内或边缘相交，请选两条不同的平行场线。")
            vanishing = (x1 + slope * (vy - y1), vy)

    def project(point):
        x, y = axis_point(point, vertical)
        k = (vanishing[0] - x) / (vanishing[1] - y) if vanishing else slope
        value = x + k * (ay - y)
        ends = [
            axis_point([round(x + k * (v - y), 2), v], vertical) for v in (0, limit - 1)
        ]
        return sign * value, ends

    d, b = project(defender), project(ball)
    cutoff, line = max((d, b), key=lambda item: item[0])
    margin = sign * ax - cutoff
    tolerance = max(3.0, 0.009 * size[0])
    return {
        "direction": direction,
        "attacker": attacker,
        "defender": defender,
        "ball": ball,
        "reference": reference,
        "second": second,
        "line": line,
        "projection": "vanishing_point" if vanishing else "parallel",
        "margin_px": round(margin, 2),
        "threshold_px": round(tolerance, 2),
        "boundary": "ball" if b[0] > d[0] else "defender",
        "relation": "close"
        if abs(margin) <= tolerance
        else "ahead"
        if margin > 0
        else "behind",
    }


def inspect_frame(frame, proposal, detector=None, people=None):
    grass = turf(frame)
    if people is None and detector:
        people = detector.players(proposal.frame, frame, grass)
    if people is None:
        people = players(frame, grass)
    else:
        people = [p for p in people if "track_id" in p or p.get("confidence", 1) >= 0.3]
    lines = markings(frame, grass)
    size = list(frame.shape[1::-1])
    ball = list(map(round, proposal.ball)) if proposal.ball else None
    info = {"size": size, "players": people, "lines": lines[:12], "ball": ball}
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
    if passer["team"] is None:
        return info
    dx, dy = proposal.vector
    vertical = abs(dy) > abs(dx) * 1.6
    direction = (
        ("down" if dy > 0 else "up") if vertical else ("right" if dx > 0 else "left")
    )
    reference = choose_line(lines, vertical)
    info["direction"] = direction
    if reference is None:
        return info
    slope = line_slope(reference, vertical)
    sign = 1 if direction in ("right", "down") else -1

    def rank(p):
        x, y = axis_point(p["foot"], vertical)
        return sign * (x - slope * y)

    attack = [p for p in people if p["team"] == passer["team"] and p != passer]
    defense = [p for p in people if p["team"] == 1 - passer["team"]]
    if not attack or len(defense) < 2:
        return info
    # Most advanced outfield opponent, conditional on one further opponent
    # (often an unclustered goalkeeper). Never treated as confirmed identity.
    defender = max(defense, key=rank)
    receiver = max(attack, key=rank)
    info["estimate"] = compare(
        size, direction, receiver["foot"], defender["foot"], ball, reference
    )
    return info
