"""Test phần không cần GPU của model CenterPoint."""
import math

from prelabel.detector.filter import filter_preds
from prelabel.detector.schema import box_from_pcdet
from prelabel.detector.sensitivity import gt_from_info, match_frame, sensitivity_table


def _box(label, score, x, y):
    return {"label": label, "score": score, "center": [x, y, 0.0], "size": [4, 2, 1.5], "yaw": 0.0}


def test_box_from_pcdet_label_is_one_indexed():
    b = box_from_pcdet([1, 2, 3, 4.5, 1.9, 1.6, math.pi / 2, 0.1, 0.2], 0.87654, 1)
    assert b["label"] == "car"
    assert b["size"] == [4.5, 1.9, 1.6]
    assert b["velocity"] == [0.1, 0.2]
    assert b["score"] == 0.8765


def test_filter_keeps_boxes_at_threshold():
    raw = {"meta": {}, "frames": [{"boxes": [_box("car", 0.3, 0, 0), _box("car", 0.29, 5, 5)]}]}
    out = filter_preds(raw, 0.3)
    assert [b["score"] for b in out["frames"][0]["boxes"]] == [0.3]
    assert len(raw["frames"][0]["boxes"]) == 2  # không sửa bản gốc


def test_match_same_class_within_2m():
    gts = [{"label": "car", "center": [0, 0, 0]}, {"label": "pedestrian", "center": [10, 0, 0]}]
    preds = [_box("car", 0.9, 1.5, 0), _box("car", 0.8, 10, 0), _box("car", 0.7, 0.5, 0)]
    # car 0.9 khớp GT car; car ở (10,0) sai lớp; car 0.7 trùng GT đã dùng -> FP
    assert match_frame(preds, gts) == (1, 2, 1)


def test_gt_as_pred_gives_perfect_scores():
    gts = [{"label": "car", "center": [3, 4, 0]}, {"label": "bus", "center": [-20, 1, 0]}]
    raw = {"frames": [{"sample_token": "t", "boxes": [_box(g["label"], 1.0, *g["center"][:2]) for g in gts]}]}
    row = sensitivity_table(raw, {"t": gts}, [0.5])[0]
    assert (row["precision"], row["recall"]) == (1.0, 1.0)


def test_gt_filter_drops_empty_far_and_ignored():
    info = {
        "gt_boxes": [[1, 1, 0], [60, 0, 0], [2, 2, 0], [3, 3, 0]],
        "gt_names": ["car", "car", "ignore", "pedestrian"],
        "num_lidar_pts": [5, 5, 5, 0],
    }
    assert [g["label"] for g in gt_from_info(info)] == ["car"]
