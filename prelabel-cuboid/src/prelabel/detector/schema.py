"""Hợp đồng file preds_*.json giao cho bước export CVAT và đánh giá.

{
  "meta":   {"framework", "model", "model_cfg", "checkpoint", "score_thresh", "frame": "LIDAR_TOP", ...},
  "frames": [{"sample_token", "scene", "half", "lidar_path", "infer_ms", "load_ms",
              "boxes": [{"label", "score", "center": [x,y,z], "size": [l,w,h], "yaw", "velocity": [vx,vy]}]}]
}
Hệ toạ độ: LiDAR (LIDAR_TOP) của chính keyframe. size = (length, width, height) theo m,
yaw = góc quay quanh trục z (rad, chuẩn hoá về [-pi, pi)), 0 khi length song song trục x.
"""
import json
import math
from pathlib import Path

CLASS_NAMES = [
    "car", "truck", "construction_vehicle", "bus", "trailer",
    "barrier", "motorcycle", "bicycle", "pedestrian", "traffic_cone",
]


def wrap_angle(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def box_from_pcdet(box9, score: float, label_idx: int, class_names=CLASS_NAMES) -> dict:
    """box9 của OpenPCDet nuScenes: [x, y, z, dx, dy, dz, heading, vx, vy]; label_idx bắt đầu từ 1."""
    b = [float(v) for v in box9]
    return {
        "label": class_names[int(label_idx) - 1],
        "score": round(float(score), 4),
        "center": b[0:3],
        "size": b[3:6],
        "yaw": wrap_angle(b[6]),
        "velocity": b[7:9] if len(b) >= 9 else [0.0, 0.0],
    }


def write_json(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)


def read_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)
