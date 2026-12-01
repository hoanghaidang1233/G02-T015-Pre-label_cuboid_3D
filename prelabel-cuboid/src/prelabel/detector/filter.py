"""Lọc preds_raw theo một ngưỡng điểm chung."""
import copy


def filter_preds(raw: dict, thresh: float) -> dict:
    out = copy.deepcopy(raw)
    out["meta"]["score_thresh"] = thresh
    for fr in out["frames"]:
        fr["boxes"] = [b for b in fr["boxes"] if b["score"] >= thresh]
    return out
