"""Shot-local player tracking with camera compensation and two-stage association."""

import cv2
import numpy as np


def assignment(cost, limit):
    """Rectangular Hungarian assignment with one unmatched slot per row."""
    n, m = cost.shape
    if not n or not m:
        return []
    matrix = np.hstack(
        [np.where(cost <= limit, cost, 1e4), np.full((n, n), limit + 0.001)]
    )
    size = m + n + 1
    u = np.zeros(n + 1)
    v = np.zeros(size)
    row = np.zeros(size, dtype=int)
    previous = np.zeros(size, dtype=int)
    for i in range(1, n + 1):
        row[0] = i
        column = 0
        seen = np.zeros(size, dtype=bool)
        slack = np.full(size, np.inf)
        while row[column]:
            seen[column] = True
            r = row[column]
            free = np.flatnonzero(~seen)
            reduced = matrix[r - 1, free - 1] - u[r] - v[free]
            update = free[reduced < slack[free]]
            previous[update] = column
            slack[free] = np.minimum(slack[free], reduced)
            column = free[slack[free].argmin()]
            delta = slack[column]
            u[row[seen]] += delta
            v[seen] -= delta
            slack[free] -= delta
        while column:
            old = previous[column]
            row[column] = row[old]
            column = old
    return [(int(row[j] - 1), j - 1) for j in range(1, m + 1) if row[j]]


def measurement(p):
    x, y, u, v = p["box"]
    return np.float32([(x + u) / 2, (y + v) / 2, u - x, v - y])


class Track:
    def __init__(self, identity, p):
        self.identity = identity
        self.age = 0
        self.hits = 1
        self.filter = k = cv2.KalmanFilter(8, 4)
        k.transitionMatrix = np.eye(8, dtype=np.float32)
        k.transitionMatrix[:4, 4:] = np.eye(4)
        k.measurementMatrix = np.eye(4, 8, dtype=np.float32)
        state = np.zeros((8, 1), np.float32)
        state[:4, 0] = measurement(p)
        k.statePost = state
        k.errorCovPost = np.diag(np.float32([4, 4, 4, 4, 25, 25, 4, 4]))
        k.processNoiseCov = np.diag(
            np.float32([1, 1, 0.25, 0.25, 0.5, 0.5, 0.05, 0.05])
        )
        k.measurementNoiseCov = np.eye(4, dtype=np.float32) * 3

    def predict(self, dx, dy):
        state = self.filter.statePost
        state[:2, 0] += (dx, dy)
        self.filter.statePost = state
        self.age += 1
        return self.filter.predict()[:4, 0].copy()

    def correct(self, p):
        self.age = 0
        self.hits += 1
        self.filter.correct(measurement(p))

    def label(self, p):
        x, y, _, h = self.filter.statePost[:4, 0].tolist()
        p.update(
            track_id=self.identity,
            track_hits=self.hits,
            filtered_foot=[round(x, 2), round(y + h / 2 - 1, 2)],
        )


def costs(predicted, observed, byte):
    diff = abs(predicted[:, None, :2] - observed[None, :, :2])
    wh = np.maximum(1, predicted[:, None, 2:])
    other = observed[None, :, 2:]
    if byte:
        overlap = np.minimum(
            np.minimum(wh, other), np.maximum(0, (wh + other) / 2 - diff)
        ).prod(axis=2)
        return 1 - overlap / (wh.prod(axis=2) + other.prod(axis=2) - overlap)
    return (
        np.linalg.norm(diff, axis=2) + 0.3 * np.linalg.norm(wh - other, axis=2)
    ) / np.maximum(12, wh[:, :, 1])


class Tracker:
    """ByteTrack-style high/low IoU stages or Kalman centroid assignment alone."""

    def __init__(self, method, fps):
        self.byte = method == "bytetrack"
        self.max_age = max(2, round(0.45 * fps))
        self.active = []
        self.counter = 0
        self.recovered = 0

    def update(self, people, dx=0, dy=0, cut=False):
        if cut:
            self.active.clear()
        predicted = np.array([track.predict(dx, dy) for track in self.active])
        # Classical components already passed shape and turf filters. Their
        # quality score is a foreground fill heuristic, not YOLO confidence.
        strong = [p for p in people if p.get("confidence", p.get("quality", 1)) >= 0.3]
        weak = [
            p for p in people if 0.14 <= p.get("confidence", p.get("quality", 1)) < 0.3
        ]
        matched = []

        def stage(group, low):
            indices = [
                i
                for i, t in enumerate(self.active)
                if t.age > 0 and (not low or t.age == 1)
            ]
            if not indices or not group:
                return
            observed = np.array([measurement(p) for p in group])
            scores = costs(predicted[indices], observed, self.byte)
            for i, j in assignment(
                scores, (0.60 if low else 0.84) if self.byte else 0.62
            ):
                t = self.active[indices[i]]
                p = group[j]
                t.correct(p)
                t.label(p)
                matched.append(p)
                if low:
                    self.recovered += 1

        stage(strong, False)
        if self.byte:
            stage(weak, True)
        self.active = [
            t
            for t in self.active
            if t.age <= self.max_age and (t.hits > 1 or t.age == 0)
        ]
        for p in strong:
            if "track_id" in p:
                continue
            self.counter += 1
            track = Track(self.counter, p)
            self.active.append(track)
            track.label(p)
            matched.append(p)
        # Never promote an unobserved Kalman prediction into the offside line.
        return matched
