"""Test các chốt chặn và tiện ích khi chạy detect (không cần GPU)."""
import json

import pytest

from prelabel.config import load_config
from prelabel.detector.runinfo import check_threshold_locked, check_val_scenes, timing_stats, write_status


def test_val_scenes_accepted():
    check_val_scenes({"a": "scene-0103", "b": "scene-0916", "c": "scene-0553", "d": "scene-0796"})


def test_train_scene_rejected():
    with pytest.raises(ValueError, match="scene-0061"):
        check_val_scenes({"a": "scene-0103", "b": "scene-0061"})


@pytest.mark.parametrize("decision", [None, "", "   "])
def test_threshold_must_be_locked(decision):
    with pytest.raises(ValueError):
        check_threshold_locked(decision)


def test_threshold_locked_ok():
    check_threshold_locked("QĐ-012")


def test_timing_stats():
    s = timing_stats([10, 20, 30, 40, 100])
    assert s["n"] == 5 and s["median"] == 30 and s["max"] == 100 and s["mean"] == 40
    assert timing_stats([]) == {}


def test_status_json_keeps_other_steps(tmp_path):
    write_status(tmp_path, "detect", "running")
    write_status(tmp_path, "detect", "done", n_frames=3)
    write_status(tmp_path, "detect-sensitivity", "done")
    data = json.loads((tmp_path / "status.json").read_text(encoding="utf-8"))
    assert data["detect"]["state"] == "done" and data["detect"]["n_frames"] == 3
    assert data["detect-sensitivity"]["state"] == "done"


def test_repo_config_is_valid():
    cfg = load_config("configs/config.yaml")
    assert 0 <= cfg.detector.score_thresh <= 1
    assert str(cfg.detector.model_cfg).endswith("cbgs_voxel0075_res3d_centerpoint.yaml")
