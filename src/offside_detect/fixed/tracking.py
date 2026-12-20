"""Image observations and short track association for stationary cameras."""

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Detection:
    point: tuple[float, float]
    color: np.ndarray | None = None


@dataclass
class Track:
    number: int
    samples: dict[int, Detection] = field(default_factory=dict)
    team: str = "unknown"


class Tracker:
    def __init__(self, max_step, max_gap):
        self.max_step = max_step
        self.max_gap = max_gap
        self.active = {}
        self.tracks = {}

    def update(self, frame, observations):
        options = []
        for number, (last_frame, last, velocity) in list(self.active.items()):
            gap = frame - last_frame
            if gap > self.max_gap:
                del self.active[number]
                continue
            predicted = np.asarray(last.point) + gap * velocity
            for index, observation in enumerate(observations):
                distance = np.linalg.norm(predicted - observation.point)
                if distance > self.max_step * gap:
                    continue
                if last.color is not None:
                    color_distance = np.linalg.norm(last.color - observation.color)
                    if color_distance > 65:
                        continue
                    distance += color_distance * 0.25
                options.append((distance / gap, number, index))
        assigned_tracks, assigned_observations = set(), set()
        visible = {}
        for _, number, index in sorted(options):
            if number in assigned_tracks or index in assigned_observations:
                continue
            last_frame, last, _ = self.active[number]
            observation = observations[index]
            velocity = (np.asarray(observation.point) - last.point) / (
                frame - last_frame
            )
            self.active[number] = (frame, observation, velocity)
            self.tracks[number].samples[frame] = observation
            assigned_tracks.add(number)
            assigned_observations.add(index)
            visible[number] = observation
        for index, observation in enumerate(observations):
            if index in assigned_observations:
                continue
            number = len(self.tracks)
            self.active[number] = (frame, observation, np.zeros(2))
            self.tracks[number] = Track(number, {frame: observation})
            visible[number] = observation
        return visible


def detect(frame, background, region, last_foreground):
    blue, green, red = cv2.split(cv2.absdiff(frame, background))
    difference = cv2.max(cv2.max(blue, green), red)
    foreground = (difference > 23).astype(np.uint8) & region
    joined = cv2.morphologyEx(foreground, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(joined)
    height = frame.shape[0]
    players = []
    excluded_ball = np.zeros_like(foreground)
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    for index in range(1, count):
        x, y, w, h, area = stats[index]
        if h < max(5, height * 0.015) or h > height * 0.22 or w > h * 1.4 or area < 12:
            continue
        mask = labels[y : y + h, x : x + w] == index
        shirt_end = max(2, round(0.55 * h))
        shirt = lab[y : y + shirt_end, x : x + w][mask[:shirt_end]]
        if len(shirt) < 4:
            continue
        players.append(Detection((x + w / 2, y + h - 1), np.median(shirt, axis=0)))
        excluded_ball[max(0, y - 2) : y + h + 1, max(0, x - 2) : x + w + 2] = 1

    blue, green, red = cv2.split(frame)
    gray = cv2.min(cv2.min(blue, green), red)
    chroma = cv2.subtract(cv2.max(cv2.max(blue, green), red), gray)
    ball_mask = (
        foreground & (excluded_ball == 0) & (gray > 115) & (chroma < 55)
    ).astype(np.uint8)
    count, _, stats, centroids = cv2.connectedComponentsWithStats(ball_mask)
    balls = []
    for index in range(1, count):
        x, y, w, h, area = stats[index]
        if not (2 <= area <= 55 and w <= 11 and h <= 11 and 0.35 <= w / h <= 2.8):
            continue
        if last_foreground is not None and last_foreground[y : y + h, x : x + w].all():
            continue
        balls.append(Detection(tuple(centroids[index])))
    return players, balls, foreground


def assign_teams(tracks, min_samples):
    """Cluster dominant shirt colors and leave ambiguous/outlying tracks unknown."""
    long_tracks = [
        track for track in tracks.values() if len(track.samples) >= min_samples
    ]
    if len(long_tracks) < 8:
        return False
    features = np.float32(
        [
            np.median([d.color for d in track.samples.values()], axis=0)
            for track in long_tracks
        ]
    )
    # Classify by luminance and color, with deterministic initial centers.
    order = np.argsort(features[:, 0])
    centers = np.array(
        [features[order[len(order) // 5]], features[order[-1 - len(order) // 5]]]
    )
    for _ in range(8):
        distances = np.linalg.norm(features[:, None] - centers, axis=2)
        sides = distances.argmin(axis=1)
        if min(np.bincount(sides, minlength=2)) < 3:
            return False
        centers = np.array([np.median(features[sides == i], axis=0) for i in range(2)])
    separation = np.linalg.norm(centers[0] - centers[1])
    if separation < 32:
        return False
    for track, feature in zip(long_tracks, features):
        distances = np.linalg.norm(feature - centers, axis=1)
        side = int(distances.argmin())
        if (
            distances[side] < min(32, 0.38 * separation)
            and abs(distances[0] - distances[1]) > 12
        ):
            track.team = ("A", "D")[side]
    return True
