"""Bảng nhạy cảm ngưỡng: với mỗi ngưỡng -> số cuboid, precision, recall so với GT nuScenes.

Chỉ để MÔ TẢ trong báo cáo. Không dùng để chọn lại score_thresh (đã chốt trước khi xem GT).
So khớp: cùng lớp, khoảng cách tâm BEV <= 2 m, tham lam theo điểm giảm dần (kiểu nuScenes).
Lọc GT (chốt trước): có ít nhất 1 điểm LiDAR, trong tầm 50 m, thuộc 10 lớp detection.
"""
import csv
import math
from pathlib import Path

from prelabel.config import RunCfg
from prelabel.detector.runinfo import check_threshold_locked, now, write_status
from prelabel.detector.schema import CLASS_NAMES, read_json

MATCH_DIST = 2.0
MAX_RANGE = 50.0


def match_frame(preds: list, gts: list, dist: float = MATCH_DIST):
    """preds: [{"label","score","center"}], gts: [{"label","center"}] -> (tp, fp, fn)."""
    used = set()
    tp = 0
    for p in sorted(preds, key=lambda b: -b["score"]):
        best, best_d = None, dist
        for j, g in enumerate(gts):
            if j in used or g["label"] != p["label"]:
                continue
            dd = math.hypot(p["center"][0] - g["center"][0], p["center"][1] - g["center"][1])
            if dd <= best_d:
                best, best_d = j, dd
        if best is not None:
            used.add(best)
            tp += 1
    return tp, len(preds) - tp, len(gts) - tp


def gt_from_info(info: dict) -> list:
    """GT trong infos OpenPCDet đã ở hệ LiDAR: gt_boxes (N,9), gt_names, num_lidar_pts."""
    out = []
    for box, name, npts in zip(info["gt_boxes"], info["gt_names"], info["num_lidar_pts"]):
        if name not in CLASS_NAMES or npts < 1 or math.hypot(box[0], box[1]) > MAX_RANGE:
            continue
        out.append({"label": str(name), "center": [float(v) for v in box[:3]]})
    return out


def sensitivity_table(raw: dict, gt_by_token: dict, thresholds) -> list:
    rows = []
    for t in thresholds:
        tp = fp = fn = n = 0
        for fr in raw["frames"]:
            preds = [b for b in fr["boxes"]
                     if b["score"] >= t and math.hypot(b["center"][0], b["center"][1]) <= MAX_RANGE]
            a, b, c = match_frame(preds, gt_by_token[fr["sample_token"]])
            tp, fp, fn, n = tp + a, fp + b, fn + c, n + len(preds)
        rows.append({
            "thresh": t, "n_boxes": n, "tp": tp, "fp": fp, "fn": fn,
            "precision": round(tp / (tp + fp), 4) if tp + fp else None,
            "recall": round(tp / (tp + fn), 4) if tp + fn else None,
        })
    return rows


def check_thresholds(thresholds, head_thresh: float) -> list:
    """Ngưỡng thấp hơn SCORE_THRESH của head thì vô nghĩa: preds_raw đã bỏ các hộp đó."""
    bad = [t for t in thresholds if t < head_thresh]
    if bad:
        raise ValueError(f"Ngưỡng {bad} thấp hơn SCORE_THRESH gốc {head_thresh} đã áp trong preds_raw")
    return sorted(thresholds)


def run_sensitivity(cfg: RunCfg, run_id: str) -> Path:
    from prelabel.detector.infer import load_infos

    # Bảng này đọc GT: chỉ cho chạy khi ngưỡng đã chốt, để không ai chỉnh ngưỡng theo GT.
    check_threshold_locked(cfg.detector.score_thresh_decision)
    run_dir = cfg.runs_dir / run_id
    raw = read_json(run_dir / "preds_raw.json")
    thresholds = check_thresholds(cfg.detector.sensitivity_thresholds, raw["meta"]["score_thresh"])
    infos = load_infos(cfg.data.nusc_root / cfg.data.version, raw["meta"]["max_sweeps"])
    gt_by_token = {i["token"]: gt_from_info(i) for i in infos}
    rows = sensitivity_table(raw, gt_by_token, thresholds)
    out = run_dir / "threshold_sensitivity.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    write_status(run_dir, "detect-sensitivity", "done", finished=now(), thresholds=len(rows))
    return out
