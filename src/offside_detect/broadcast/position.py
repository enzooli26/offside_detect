"""Single-frame pitch evidence and projective foot-point comparisons."""

from math import hypot, isfinite

import cv2

from .perspective import consensus, end_view, markings, project, recover
from .players import check_kit
from .pose import leading_point, locate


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


def compare(
    size, direction, attacker, defender, ball, reference, second=None, *, geometry=None
):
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
    if geometry is not None:
        vanishing = geometry["vanishing"]
        slope = geometry["slope"]
    elif second:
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


def position_evidence(raw, evidence, config, neighbors):
    """One geometry for player ordering, boundary selection and the rendered line."""
    people = evidence["players"]
    size = tuple(evidence["size"])
    if config.body == "pose":
        evidence["pose"] = locate(raw, size, people)
    direction = evidence.get("direction")
    if not direction or not evidence.get("passer"):
        evidence["geometry_status"] = "no_contact"
        return
    vertical = direction in ("up", "down")
    frame = cv2.resize(raw, size)
    check_kit(frame, people)
    side_lines = markings(frame, raw, False)
    dx, dy = evidence["flight_vector"]
    if end_view(side_lines, size):
        vertical = True
        direction = "down" if dy > 0 else "up"
        evidence["direction"] = direction
        evidence["end_view"] = True
    lines = markings(frame, raw, True) if vertical else side_lines
    if vertical:
        lines = [
            line
            for line in lines
            if abs(line[3] - line[1]) < 0.32 * abs(line[2] - line[0])
        ]
    evidence["lines"] = lines
    geometry = consensus(lines, size, vertical)
    if not geometry and lines:
        geometry = recover(frame, lines, neighbors, vertical)
    if not geometry:
        evidence["geometry_status"] = "insufficient_lines"
        return
    if vertical and (not evidence.get("end_view") or abs(dy) < 0.25 * abs(dx)):
        evidence["geometry_status"] = "ambiguous_direction"
        return
    evidence["geometry"] = geometry
    evidence["geometry_status"] = "ready"
    passer = next(p for p in people if p["foot"] == evidence["passer"])
    if passer["team"] is None:
        evidence["geometry_status"] = "unknown_team"
        return
    attack = [p for p in people if p["team"] == passer["team"] and p is not passer]
    defense = [p for p in people if p["team"] == 1 - passer["team"]]
    if not attack or len(defense) < 2:
        evidence["geometry_status"] = "incomplete_teams"
        return

    sign = 1 if direction in ("right", "down") else -1
    depth = axis_point(size, vertical)[1] / 2

    def rank(point):
        return sign * project(point, depth, geometry, vertical)

    for p in people:
        if config.body == "pose":
            leading_point(p, rank)
        else:
            p["position_point"] = p["foot"]

    def order(p):
        return rank(p["position_point"])

    defender = max(defense, key=order)
    receiver = max(attack, key=order)
    reference, second = geometry["references"]
    measurement = compare(
        size,
        direction,
        receiver["position_point"],
        defender["position_point"],
        evidence["ball"],
        reference,
        second,
        geometry=geometry,
    )
    measurement.update(
        attacker_part=receiver.get("part", "foot"),
        defender_part=defender.get("part", "foot"),
        attacker_foot=receiver["foot"],
        defender_foot=defender["foot"],
        defender_order="last_visible_opponent",
    )
    evidence["estimate"] = measurement
