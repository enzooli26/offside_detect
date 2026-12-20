"""Manual review of points and reference lines on a chosen frame."""

from .position import compare


def adjudicate(result, payload):
    """Image-plane measurement. No claim of 3-D body recovery or involvement."""
    frame = payload["frame"]
    if type(frame) is not int or not 0 <= frame < result["frames_read"]:
        raise ValueError("复核帧超出视频范围。")
    half = payload.get("half")
    if half not in ("opponent", "own", "unknown"):
        raise ValueError("请选择接球人所在半场。")
    measurement = compare(
        result["review_size"],
        payload["direction"],
        payload["attacker"],
        payload["defender"],
        payload["ball"],
        payload["reference"],
        payload.get("second"),
    )
    status = {
        "close": "position_uncertain",
        "behind": "ground_onside",
        "ahead": "offside_position_candidate",
    }[measurement["relation"]]
    if half == "own":
        status = "ground_onside"
    elif half == "unknown" and status == "offside_position_candidate":
        status = "half_uncertain"
    return {
        "frame": frame,
        "time_seconds": round(frame / result["fps"], 3),
        "half": half,
        "status": status,
        "measurement": measurement,
        "method": "manual_foot_points",
    }
