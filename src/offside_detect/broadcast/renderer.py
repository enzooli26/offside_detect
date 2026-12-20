"""Draw automatic evidence and encode the review video."""

from math import ceil

import cv2

from .pose import BONES


def overlay(frame, event):
    image = frame.copy()
    info = event["evidence"]
    sx, sy = image.shape[1] / event["size"][0], image.shape[0] / event["size"][1]

    def pt(p):
        return (round(p[0] * sx), round(p[1] * sy))

    for player in info["players"]:
        color = [(248, 204, 74), (108, 225, 255), (230, 230, 230)][
            player["team"] if player["team"] is not None else 2
        ]
        if "keypoints" in player:
            joints = player["keypoints"]
            for a, b in BONES:
                if joints[a] and joints[b]:
                    cv2.line(image, pt(joints[a]), pt(joints[b]), color, 1, cv2.LINE_AA)
        if "part_pixel" in player and player["part"] != "foot":
            cv2.line(
                image,
                pt(player["part_pixel"]),
                pt(player["position_point"]),
                (100, 240, 190),
                1,
            )
        if "box" in player:
            box = player["box"]
            cv2.rectangle(image, pt(box[:2]), pt(box[2:]), color, 1, cv2.LINE_AA)
            if "track_id" in player:
                cv2.putText(
                    image,
                    str(player["track_id"]),
                    pt(box[:2]),
                    0,
                    0.35,
                    color,
                    1,
                    cv2.LINE_AA,
                )
        cv2.circle(image, pt(player["foot"]), 4, color, 2, cv2.LINE_AA)
    for stripe in info.get("geometry", {}).get("references", []):
        cv2.line(image, pt(stripe[:2]), pt(stripe[2:]), (220, 224, 180), 1, cv2.LINE_AA)
    if info["ball"]:
        cv2.circle(image, pt(info["ball"]), 10, (240, 250, 255), 2, cv2.LINE_AA)
    estimate = info.get("estimate")
    if estimate:
        cv2.line(image, *map(pt, estimate["line"]), (100, 255, 181), 2, cv2.LINE_AA)
        for key, color in (("attacker", (58, 162, 255)), ("defender", (255, 191, 56))):
            cv2.circle(image, pt(estimate[key]), 10, color, 3, cv2.LINE_AA)
    cv2.putText(
        image,
        f"REVIEW   /   FRAME {event['frame']}   /   {event['status'].upper()}",
        (12, 25),
        0,
        0.53,
        (250, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return image


def render(
    path,
    output,
    fps,
    actual,
    events,
    progress,
    save_preview,
    tracks=None,
    review_size=None,
):
    cap = cv2.VideoCapture(str(path))
    w, h = (int(cap.get(k)) for k in (3, 4))
    scale = min(1280 / w, 720 / h, 1.0)
    size = tuple(max(2, round(v * scale / 2) * 2) for v in (w, h))
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    lookup = {e["frame"]: e for e in events}
    try:
        if not writer.isOpened():
            raise ValueError("无法创建复核视频。")
        for i in range(actual):
            ok, source = cap.read()
            if not ok:
                raise ValueError("复核视频帧数不一致。")
            source = cv2.resize(source, size)
            event = lookup.get(i)
            canvas = overlay(source, event) if event else source
            if tracks and not event:
                for key, x, y, u, v in tracks[i]:
                    a, b = (
                        round(x * size[0] / review_size[0]),
                        round(y * size[1] / review_size[1]),
                    )
                    cv2.putText(
                        canvas,
                        str(key),
                        (a, b),
                        0,
                        0.36,
                        (163, 255, 209),
                        1,
                        cv2.LINE_AA,
                    )
            if event or i == 0:
                if save_preview:
                    save_preview(i, canvas, source, event)
            # Briefly hold the actual contact candidate without moving its line to another frame.
            if event:
                for _ in range(ceil(0.7 * fps)):
                    writer.write(canvas)
            writer.write(canvas)
            if i % max(1, round(fps)) == 0:
                progress(i / actual, "正在生成结果视频")
    finally:
        writer.release()
        cap.release()
