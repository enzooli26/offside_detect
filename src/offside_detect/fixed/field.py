"""Estimate a pitch-plane mapping from visible pitch markings."""

from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np

from .geometry import FieldCalibration


@dataclass
class Pitch:
    calibration: FieldCalibration
    polygon: np.ndarray
    midfield_error: float


def grass_mask(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, (25, 34, 30), (100, 255, 255))


def intersection(first, second):
    point = np.cross(first, second)
    return point[:2] / point[2] if abs(point[2]) > 1e-6 else None


def estimate_pitch(background):
    """Consider marked quadrilaterals that also agree with the halfway line."""
    height, width = background.shape[:2]
    scale = min(1, 1250 / width)
    frame = cv2.resize(
        background, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
    )
    h, w = frame.shape[:2]
    grass = grass_mask(frame)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    contrast = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, np.ones((9, 9), np.uint8))
    neutral = np.ptp(frame, axis=2) < 65
    markings = ((contrast > 14) & neutral & (gray > 75)).astype(np.uint8) * 255
    vicinity = cv2.dilate(grass, np.ones((9, 9), np.uint8))
    markings &= vicinity
    detected = cv2.HoughLinesP(
        markings,
        1,
        np.pi / 360,
        max(25, h // 13),
        minLineLength=max(18, h // 7),
        maxLineGap=max(6, h // 18),
    )
    if detected is None:
        return None
    lines = []
    for segment in sorted(detected[:, 0], key=lambda p: -np.linalg.norm(p[:2] - p[2:])):
        start, end = segment[:2], segment[2:]
        line = np.cross([*start, 1.0], [*end, 1.0])
        line /= np.linalg.norm(line[:2])
        if any(
            max(abs(known @ np.r_[start, 1]), abs(known @ np.r_[end, 1])) < 3
            for known, _, _ in lines
        ):
            continue
        lines.append((line, start, end))
        if len(lines) >= 50:
            break

    def y_at(line, x):
        return -(line[0] * x + line[2]) / line[1]

    horizontal = [
        item
        for item in lines
        if abs(item[0][1]) > 0.9 and abs(item[1][0] - item[2][0]) > w * 0.095
    ]
    crosses = [item for item in lines if abs(item[1][1] - item[2][1]) > h * 0.065]
    if len(horizontal) < 2 or len(crosses) < 3:
        return None
    white_near = cv2.dilate(markings, np.ones((5, 5), np.uint8))

    def coverage(a, b, mask):
        coords = np.rint(np.linspace(a, b, 61)[2:-2]).astype(int)
        return np.mean(
            mask[np.clip(coords[:, 1], 0, h - 1), np.clip(coords[:, 0], 0, w - 1)] > 0
        )

    # x in field coordinates follows the pitch width; y follows its length.
    field = np.float32([[0, 0], [68, 0], [68, 105], [0, 105]])
    best = None
    for top, bottom in combinations(horizontal[:14], 2):
        far, near = sorted((top[0], bottom[0]), key=lambda line: y_at(line, w / 2))
        if y_at(near, w / 2) - y_at(far, w / 2) < h * 0.19:
            continue
        sides = []
        for line, start, end in crosses:
            a, b = intersection(near, line), intersection(far, line)
            if a is None or b is None:
                continue
            if not all(-3 <= x < w + 3 and -3 <= y < h + 3 for x, y in (a, b)):
                continue
            distance = np.linalg.norm(a - b)
            if distance < h * 0.15 or np.linalg.norm(end - start) < 0.27 * distance:
                continue
            support = coverage(a, b, white_near)
            if support >= 0.31:
                sides.append((a, b, support))
        for left, right in combinations(sorted(sides, key=lambda item: item[0][0]), 2):
            a, b, left_support = left
            d, c, right_support = right
            if d[0] - a[0] < 0.49 * w or c[0] - b[0] < 0.19 * w:
                continue
            polygon = np.float32([a, b, c, d])
            if (
                not cv2.isContourConvex(polygon)
                or cv2.contourArea(polygon) < 0.11 * w * h
            ):
                continue
            near_support = coverage(a, d, white_near)
            far_support = coverage(b, c, white_near)
            if min(near_support, far_support) < 0.4:
                continue
            matrix = cv2.getPerspectiveTransform(polygon, field)
            if abs(np.linalg.det(matrix)) < 1e-10:
                continue
            error = float("inf")
            for middle_a, middle_b, _ in sides:
                middle = np.float32([[middle_a, middle_b]])
                mapped = cv2.perspectiveTransform(middle, matrix)[0, :, 1]
                error = min(error, float(np.max(np.abs(mapped - 52.5))))
            if error > 4:
                continue
            sample = (
                cv2.perspectiveTransform(
                    np.float32(
                        [[[x, y] for x in (12, 34, 56) for y in range(10, 100, 10)]]
                    ),
                    np.linalg.inv(matrix),
                )[0]
                .round()
                .astype(int)
            )
            if (
                np.mean(
                    grass[
                        np.clip(sample[:, 1], 0, h - 1), np.clip(sample[:, 0], 0, w - 1)
                    ]
                    > 0
                )
                < 0.8
            ):
                continue
            score = (
                near_support + far_support + left_support + right_support - error / 10
            )
            if best is None or score > best[0]:
                best = (score, polygon / scale, error)
    if best is None:
        return None
    _, polygon, error = best
    matrix = cv2.getPerspectiveTransform(polygon.astype(np.float32), field)
    calibration = FieldCalibration(105, 68, polygon, field, matrix, (544, 840))
    return Pitch(calibration, polygon, error)
