"""Classical, shot-local flight proposals for broadcast football video."""

from dataclasses import dataclass
from math import hypot


@dataclass
class Proposal:
    frame: int
    ball: tuple | None
    vector: tuple
    score: float
    reason: str
    end: int
    trace: tuple = ()


def flights(samples, fps, stride):
    """Grow competing constant velocity hypotheses in pan-compensated coordinates."""
    frames = [[(x - s.offset[0], y - s.offset[1]) for x, y in s.spots] for s in samples]
    # Remove pitch texture and static paint after compensating camera pan.
    moving = []
    for i, points in enumerate(frames):
        prev = frames[i - 1] if i and not samples[i].cut else []
        after = frames[i + 1] if i + 1 < len(frames) and not samples[i + 1].cut else []
        moving.append(
            [
                (x, y)
                for x, y in points
                if not (
                    any(hypot(x - a, y - b) < 2.1 for a, b in prev)
                    and any(hypot(x - a, y - b) < 2.1 for a, b in after)
                )
            ]
        )
    frames = moving
    for i, s in enumerate(samples[:-3]):
        if samples[i + 1].cut:
            continue
        for x, y in frames[i]:
            for gap, u, v in [
                (g, a, b)
                for g in (1, 2)
                for a, b in frames[i + g]
                if not samples[i + g].cut
            ]:
                speed = hypot(u - x, v - y) / gap
                if not 45 * stride / fps <= speed <= 48:
                    continue
                track = [(i, x, y), (i + gap, u, v)]
                error = 0.0
                for k in range(i + gap + 1, min(i + 22, len(samples))):
                    j, a, b = track[-1]
                    if k - j > 3 or samples[k].cut:
                        break
                    m, c, d = track[max(0, len(track) - 4)]
                    vx, vy = (a - c) / (j - m), (b - d) / (j - m)
                    px, py = a + vx * (k - j), b + vy * (k - j)
                    match = min(
                        ((hypot(xx - px, yy - py), xx, yy) for xx, yy in frames[k]),
                        default=None,
                    )
                    if match and match[0] < min(11, 4 + 0.22 * speed) * (k - j):
                        error += match[0] / (k - j)
                        track.append((k, match[1], match[2]))
                if len(track) < 4:
                    continue
                j, ex, ey = track[-1]
                travel = hypot(ex - x, ey - y)
                if travel < 21 or travel * fps < 52 * (j - i) * stride:
                    continue
                # Reject screen-fixed graphics.
                distance = hypot(
                    ex + samples[j].offset[0] - x - s.offset[0],
                    ey + samples[j].offset[1] - y - s.offset[1],
                )
                if distance < 14:
                    continue
                residual = error / (len(track) - 2)
                score = travel * (len(track) / (j - i + 1)) / (1 + residual * 0.28)
                # Isolated strong peaks maintain a high rank through the flight.
                ranks = [frames[idx].index((tx, ty)) for idx, tx, ty in track]
                score *= 1.35 - 0.16 * sum(ranks) / len(ranks)
                score *= min(1.0, 0.35 + distance / travel)
                if score < 10:
                    continue
                # Rewind to likely contact occluded by the player.
                rewind = min(s.index, round(fps * 0.12))
                while rewind and any(
                    t.cut for t in samples[(s.index - rewind) // stride + 1 : i + 1]
                ):
                    rewind -= 1
                begin = s.index - rewind
                ox, oy = samples[begin // stride].offset
                end, fx, fy = track[min(3, len(track) - 1)]
                ball = (
                    x + ox - (fx - x) * rewind / ((end - i) * stride),
                    y + oy - (fy - y) * rewind / ((end - i) * stride),
                )
                if 0 <= ball[0] < 640 and ball[1] > 0:
                    yield Proposal(
                        begin,
                        ball,
                        (ex - x, ey - y),
                        score,
                        "flight",
                        samples[j].index,
                        tuple(
                            (
                                samples[k].index,
                                a + samples[k].offset[0],
                                b + samples[k].offset[1],
                            )
                            for k, a, b in track[:5]
                        ),
                    )


def proposals(samples, fps, stride):
    candidates = list(flights(samples, fps, stride))
    still = None
    for s in samples:
        if s.frozen and not s.cut:
            if still is None:
                still = s.index - stride
            if fps * 0.8 <= s.index - still < fps * 0.8 + stride and still > 0:
                candidates.append(Proposal(still, None, (0, 0), 100, "freeze", s.index))
        else:
            still = None
    # Local suppression keeps the search linear in video duration.
    buckets = {}
    for p in sorted(candidates, key=lambda item: -item.score):
        bucket = int(p.frame / fps)
        if all(
            abs(other.frame - p.frame) > 0.06 * fps
            or (
                other.ball
                and p.ball
                and hypot(other.ball[0] - p.ball[0], other.ball[1] - p.ball[1]) > 85
            )
            for b in (bucket - 1, bucket, bucket + 1)
            for other in buckets.get(b, ())
        ):
            buckets.setdefault(bucket, []).append(p)
    return sorted([p for rows in buckets.values() for p in rows], key=lambda p: p.frame)
