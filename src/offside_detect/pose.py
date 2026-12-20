"""YOLOv8n Pose on a mosaic of native-resolution player crops."""

from pathlib import Path
import cv2
import numpy as np

from .football import Weights

REVISION = "da4224085e2f6ce4c9ff9b670e28765194619db2"
WEIGHTS = Weights(
    Path(".local/models/yolov8n-pose.onnx"),
    f"https://huggingface.co/Xenova/yolov8n-pose/resolve/{REVISION}/onnx/model.onnx",
    13484153,
    "04f6d2416266f2aba6c5ba8b26de33ed9eba3279f972ac02e33f9f1366547586",
    "YOLOv8n Pose",
)
BONES = (
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (12, 14),
    (13, 15),
    (14, 16),
)
# COCO elbows and wrists are displayed but excluded from position comparisons.
PARTS = (
    ("head",) * 5
    + ("shoulder",) * 2
    + (None,) * 4
    + ("hip", "hip", "knee", "knee", "ankle", "ankle")
)


def availability():
    return WEIGHTS.status()


def infer(image):
    net = WEIGHTS.session()
    tensor = cv2.dnn.blobFromImage(image, 1 / 255, swapRB=True)
    return net.run(None, {net.get_inputs()[0].name: tensor})[0][0].T


def locate(raw, size, people):
    sx, sy = raw.shape[1] / size[0], raw.shape[0] / size[1]
    found = 0
    for start in range(0, len(people), 12):
        mosaic = np.full((640, 640, 3), 114, np.uint8)
        tiles = []
        for i, p in enumerate(people[start : start + 12]):
            x, y, u, v = p["box"]
            h = v - y
            # Keep other players out of the same tile where possible.
            scale = min(148 / (u - x + 0.38 * h), 198 / (1.32 * h))
            cx, cy = 80 + i % 4 * 160, 106 + i // 4 * 213
            mx, my = (x + u) * 0.5, (y + v) * 0.5
            transform = np.float32(
                [[scale / sx, 0, 74 - mx * scale], [0, scale / sy, 99 - my * scale]]
            )
            mosaic[cy - 99 : cy + 99, cx - 74 : cx + 74] = cv2.warpAffine(
                raw, transform, (148, 198), borderValue=(114, 114, 114)
            )
            tiles.append((p, cx, cy, mx, my, scale))
        rows = infer(mosaic)
        rows = rows[rows[:, 4] > 0.22]
        for p, cx, cy, mx, my, scale in tiles:
            h = p["height"] * scale
            candidates = [
                r
                for r in rows
                if abs(r[0] - cx) < min(50, h * 0.26)
                and abs(r[1] - cy) < h * 0.28
                and 0.55 * h < r[3] < 1.35 * h
            ]
            if not candidates:
                continue
            row = max(
                candidates,
                key=lambda r: r[4]
                - 0.6 * abs(r[0] - cx) / h
                - 0.45 * abs(r[1] - cy) / h,
            )
            joints = []
            for x, y, q in row[5:].reshape(17, 3).tolist():
                a, b = mx + (x - cx) / scale, my + (y - cy) / scale
                if (
                    q < 0.4
                    or abs(x - cx) > 74
                    or abs(y - cy) > 99
                    or not (0 <= a < size[0] and 0 <= b < size[1])
                ):
                    joints.append(None)
                else:
                    joints.append([round(a, 2), round(b, 2), round(q, 3)])
            if sum(j is not None for j in joints) < 4:
                continue
            p["keypoints"] = joints
            p["pose_confidence"] = round(float(row[4]), 3)
            found += 1
    return {
        "model": "YOLOv8n Pose",
        "revision": REVISION,
        "sha256": WEIGHTS.checksum,
        "located": found,
        "players": len(people),
        "layout": "COCO-17",
    }


def leading_point(player, rank):
    """Approximate a vertical drop onto the foot row, never compare raw head heights."""
    foot = player["foot"]
    options = [(foot, "foot", foot)]
    for part, joint in zip(PARTS, player.get("keypoints", ())):
        if not part or not joint or joint[2] < 0.55:
            continue
        if abs(joint[0] - foot[0]) > player["height"] * 0.48:
            continue
        ground = [joint[0], foot[1]]
        options.append((ground, part, joint[:2]))
    point, part, source = max(options, key=lambda row: rank(row[0]))
    player["position_point"] = point
    player["part"] = part
    player["part_pixel"] = source
    return point


if __name__ == "__main__":
    WEIGHTS.install()
    print("Verified", WEIGHTS.path)
