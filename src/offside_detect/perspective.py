"""Pitch-line consensus, including vanishing points at infinity."""

from itertools import combinations
from math import hypot

import cv2
import numpy as np

from .broadcast_detector import turf


def axis(point, vertical):
    return point[::-1] if vertical else point


def coefficients(line, vertical):
    x, y = axis(line[:2], vertical)
    u, v = axis(line[2:], vertical)
    if abs(v - y) < 1:
        return None
    slope = (u - x) / (v - y)
    return x - slope * y, slope, hypot(u - x, v - y)


def merged(lines, vertical):
    """Collapse painted-line edges and collinear fragments before voting."""
    groups = []
    for line in sorted(lines, key=lambda a: -hypot(a[2] - a[0], a[3] - a[1])):
        values = coefficients(line, vertical)
        if not values:
            continue
        b, k, length = values
        if abs(k) > 3.5 or length < 34:
            continue
        pts = np.array([axis(line[:2], vertical), axis(line[2:], vertical)])
        for offset, slope, points in groups:
            d = abs(pts[:, 0] - offset - slope * pts[:, 1]) / hypot(1, slope)
            if abs(k - slope) / hypot(1, k) / hypot(1, slope) < 0.05 and max(d) < 5.5:
                points.extend(pts)
                break
        else:
            groups.append((b, k, list(pts)))
    result = []
    for _, _, points in groups:
        data = np.float32(points)
        y, v = float(data[:, 1].min()), float(data[:, 1].max())
        dx, dy, cx, cy = (
            cv2.fitLine(data, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel().tolist()
        )
        if abs(dy) < 0.01 or v - y < 30:
            continue
        x = cx + (y - cy) * dx / dy
        u = cx + (v - cy) * dx / dy
        if hypot(x - u, y - v) >= 55:
            result.append(axis([x, y], vertical) + axis([u, v], vertical))
    return result


def paint(image, grass):
    light = cv2.min(cv2.min(image[:, :, 0], image[:, :, 1]), image[:, :, 2])
    radius = max(5, round(image.shape[1] / 115))
    contrast = cv2.morphologyEx(
        light, cv2.MORPH_TOPHAT, np.ones((2 * radius + 1,) * 2, np.uint8)
    )
    field = cv2.blur(grass, (3 * radius + 2,) * 2)
    return (
        cv2.inRange(contrast, 19, 255)
        & cv2.inRange(light, 65, 255)
        & cv2.inRange(field, 132, 255)
    )


def markings(image, raw, vertical):
    """Find at analysis scale, then refit to stripe pixels at source resolution."""
    grass = turf(image)
    mask = paint(image, grass)
    edges = cv2.Canny(mask, 60, 140)
    segments = cv2.HoughLinesP(
        edges, 1, np.pi / 720, 32, minLineLength=38, maxLineGap=15
    )
    if segments is None:
        return []
    seeds = merged(segments[:, 0].tolist(), vertical)
    if not seeds:
        return []
    raw_mask = paint(raw, turf(raw)) if image.shape != raw.shape else mask
    h, w = image.shape[:2]
    sy, sx = raw.shape[0] / h, raw.shape[1] / w
    fitted = []
    for line in seeds[:24]:
        a, b = np.array(line[:2]), np.array(line[2:])
        unit = (b - a) / np.linalg.norm(b - a)
        x, y = np.maximum(0, (np.minimum(a, b) - 6) * [sx, sy]).astype(int)
        u, v = np.ceil((np.maximum(a, b) + 6) * [sx, sy]).astype(int)
        yy, xx = np.nonzero(raw_mask[y:v, x:u])
        pts = np.column_stack(((xx + x + 0.5) / sx - 0.5, (yy + y + 0.5) / sy - 0.5))
        d = pts - a
        pts = pts[abs(d[:, 0] * unit[1] - d[:, 1] * unit[0]) < 4]
        if len(pts) < 30:
            continue
        dx, dy, cx, cy = cv2.fitLine(
            np.float32(pts), cv2.DIST_HUBER, 0, 0.01, 0.01
        ).ravel()
        direction = np.array([dx, dy])
        if abs(unit @ direction) < 0.996:
            continue
        origin = np.array([cx, cy])
        t = (pts - origin) @ direction
        lo, hi = np.percentile(t, [1, 99])
        # Require paint along the line, not just white patches at the two ends.
        bins = np.histogram(t, bins=16, range=(lo, hi))[0]
        if hi - lo < 54 or np.count_nonzero(bins) < 14:
            continue
        near = abs((pts - origin) @ np.array([-dy, dx])) < 1.75
        coverage = np.histogram(
            t[near], bins=max(10, int((hi - lo) / 2)), range=(lo, hi)
        )[0]
        if np.count_nonzero(coverage) < 0.65 * len(coverage):
            continue
        ends = np.array([origin + direction * lo, origin + direction * hi])
        samples = np.linspace(*ends, 80)
        grass_both = np.ones(len(samples), bool)
        for offset in (-6, 6):
            xx, yy = np.rint(samples + offset * np.array([-dy, dx])).astype(int).T
            grass_both &= grass[yy.clip(0, h - 1), xx.clip(0, w - 1)] > 0
        if grass_both.mean() < 0.72:
            continue
        if any(
            ends[:, i].max() < 5 or ends[:, i].min() > limit - 6
            for i, limit in enumerate((w, h))
        ):
            continue
        fitted.append(ends.clip([0, 0], [w - 1, h - 1]).ravel().tolist())
    return merged(fitted, vertical)


def end_view(lines, size):
    # Converging long touchlines bracketing both sides of the image indicate
    # an end-on camera. Their vanishing point is NOT the goal-line direction.
    width, height = size
    left = right = False
    for line in lines:
        x, y, u, v = line
        if abs(v - y) < 0.48 * height:
            continue
        tilt = (u - x) / (v - y)
        left |= max(x, u) < 0.32 * width and tilt < -0.20
        right |= min(x, u) > 0.68 * width and tilt > 0.20
    return left and right


def project(point, depth, geometry, vertical):
    """Project a point onto the same image row (or column) as all competitors."""
    x, y = axis(point, vertical)
    vp = geometry["vanishing"]
    slope = (vp[0] - x) / (vp[1] - y) if vp else geometry["slope"]
    return x + slope * (depth - y)


def consensus(lines, size, vertical=False):
    # In x = b + k*y coordinates all inliers satisfy k = a*b + c.
    # Exhaustively score every minimal pair (deterministic small-set RANSAC).
    width, height = axis(size, vertical)
    values = []
    for line in merged(lines, vertical):
        coeff = coefficients(line, vertical)
        if coeff and abs(coeff[1]) <= 3.5:
            values.append((*coeff, line))
    if len(values) < 2:
        return None
    array = np.array([v[:3] for v in values])
    b, k, length = array.T
    best = None
    for i, j in combinations(range(len(values)), 2):
        sep = abs(b[i] - b[j] + (k[i] - k[j]) * height / 2)
        if (
            sep < max(width * 0.105, 34) * max(1, hypot(1, k[i]) * 0.65)
            or abs(b[i] - b[j]) < 10
        ):
            continue
        a = (k[i] - k[j]) / (b[i] - b[j])
        c = k[i] - a * b[i]
        if abs(a) > 1e-8 and -max(12, height * 0.05) <= -1 / a <= 1.18 * height:
            continue
        if not vertical and a < -0.00018:
            continue
        residual = abs(k - a * b - c) / (1 + k * k)
        inliers = np.where(residual < 0.024)[0]
        # A second edge/fragment on the same stripe must never add a vote.
        ids = []
        for m in sorted(inliers, key=lambda m: -length[m]):
            if all(abs(b[m] - b[n] + (k[m] - k[n]) * height / 2) > 22 for n in ids):
                ids.append(m)
        if len(ids) < 2 or min(length[ids[:2]]) < 64:
            continue
        score = (len(ids), sum(length[ids]), -sum(residual[ids]))
        if best is None or score > best[0]:
            best = (score, ids)
    if best is None:
        return None
    ids = best[1]
    a, c = np.polyfit(b[ids], k[ids], 1, w=length[ids]).tolist()
    if abs(a) > 1e-8 and -max(12, height * 0.05) <= -1 / a <= 1.18 * height:
        return None
    if not vertical and a < -0.00018:
        return None
    vp = None if abs(a) * width < 0.012 else [-c / a, -1 / a]
    order = sorted(ids, key=lambda m: b[m] + k[m] * height / 2)
    if abs((b[order[-1]] - b[order[0]]) * (1 + a * height / 2)) < max(width * 0.1, 34):
        return None
    references = []
    for m in (order[0], order[-1]):
        line = values[m][3]
        x, y = axis(line[:2], vertical)
        u, v = axis(line[2:], vertical)
        mid = (x + u) / 2
        depth = (y + v) / 2
        slope = (vp[0] - mid) / (vp[1] - depth) if vp else c
        if abs(slope) > 3.65:
            return None
        # Clip while preserving sub-pixel precision and the common intersection.
        t0, t1 = sorted((y, v))
        if abs(slope) > 1e-8:
            lo, hi = sorted((depth - mid / slope, depth + (width - 1 - mid) / slope))
            t0, t1 = max(t0, lo), min(t1, hi)
        t0, t1 = max(0, t0), min(height - 1, t1)
        if t1 - t0 < 15:
            return None
        points = [
            axis([min(width - 1, max(0, mid + (t - depth) * slope)), t], vertical)
            for t in (t0, t1)
        ]
        references.append(points[0] + points[1])
    return {
        "method": "multi_line" if len(ids) >= 3 else "two_line",
        "inliers": len(ids),
        "references": references,
        "vanishing": vp,
        "slope": c,
        "source": "current",
    }


def align(neighbor, current):
    """Map adjacent pitch pixels into the candidate frame. Reject cuts and local fits."""
    first = cv2.cvtColor(neighbor, cv2.COLOR_BGR2GRAY)
    last = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
    grass = turf(neighbor)
    mask = cv2.inRange(cv2.blur(grass, (19, 19)), 172, 255)
    pts = cv2.goodFeaturesToTrack(first, 400, 0.003, 7, mask=mask)
    if pts is None or len(pts) < 16:
        return None
    end, ok, err = cv2.calcOpticalFlowPyrLK(
        first, last, pts, None, winSize=(21, 21), maxLevel=3
    )
    valid = ((ok > 0) & (err < 15)).ravel()
    if valid.sum() < 16:
        return None
    m, keep = cv2.findHomography(pts[valid], end[valid], cv2.RANSAC, 2.0)
    if m is None or not np.isfinite(m).all() or keep.sum() < 14 or keep.mean() < 0.55:
        return None
    support = pts[valid][keep.ravel() > 0]
    if cv2.contourArea(cv2.convexHull(support)) < 0.10 * first.size:
        return None
    h, w = first.shape
    corners = np.float32([[[0, 0], [w, 0], [w, h], [0, h]]])
    mapped = cv2.perspectiveTransform(corners, m)
    if (
        np.max(abs(mapped - corners)) > 0.24 * w
        or not 0.70 < cv2.contourArea(mapped) / first.size < 1.4
    ):
        return None
    return m


def recover(current, lines, neighbors, vertical):
    """Transfer only a second marking after matching a common physical stripe."""
    size = current.shape[1::-1]
    if not lines:
        return None
    for index, raw in neighbors:
        image = cv2.resize(raw, size)
        matrix = align(image, current)
        if matrix is None:
            continue
        other = markings(image, raw, vertical)
        if vertical:
            other = [
                line
                for line in other
                if abs(line[3] - line[1]) < 0.32 * abs(line[2] - line[0])
            ]
        if len(other) < 2:
            continue
        mapped = (
            cv2.perspectiveTransform(np.float32(other).reshape(-1, 2, 2), matrix)
            .reshape(-1, 4)
            .tolist()
        )
        for existing in lines:
            b, k, _ = coefficients(existing, vertical)

            def shared(line):
                return (
                    max(
                        abs(x - b - k * y) / hypot(1, k)
                        for x, y in (axis(line[:2], vertical), axis(line[2:], vertical))
                    )
                    < 4
                )

            if not any(shared(line) for line in mapped):
                continue
            fit = consensus(
                [existing] + [line for line in mapped if not shared(line)],
                size,
                vertical,
            )
            if fit and any(shared(line) for line in fit["references"]):
                fit.update(source="neighbor", neighbor_frame=index)
                return fit
    return None
