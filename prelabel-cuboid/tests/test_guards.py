"""Các chốt chặn bổ sung: seed theo frame, yaw, ngưỡng nhạy cảm, commit đã ghim, config Colab."""
import math
import re
from pathlib import Path

import pytest

from prelabel.config import load_config
from prelabel.detector.runinfo import PCDET_COMMIT, frame_seed
from prelabel.detector.schema import box_from_pcdet, wrap_angle
from prelabel.detector.sensitivity import check_thresholds, run_sensitivity

ROOT = Path(__file__).resolve().parents[1]


def test_frame_seed_depends_only_on_seed_and_token():
    assert frame_seed(0, "abc") == frame_seed(0, "abc")
    assert frame_seed(0, "abc") != frame_seed(0, "abd")
    assert frame_seed(0, "abc") != frame_seed(1, "abc")
    assert 0 <= frame_seed(7, "x" * 32) < 2**32


@pytest.mark.parametrize("a", [0.0, 3.5, -3.5, 7.0, -10.0, math.pi])
def test_wrap_angle_range_and_equivalence(a):
    w = wrap_angle(a)
    assert -math.pi <= w < math.pi
    assert math.isclose(math.cos(w), math.cos(a), abs_tol=1e-9)
    assert math.isclose(math.sin(w), math.sin(a), abs_tol=1e-9)


def test_box_uses_given_class_names():
    b = box_from_pcdet([0, 0, 0, 1, 1, 1, 4.0, 0, 0], 0.5, 2, class_names=["a", "b"])
    assert b["label"] == "b" and -math.pi <= b["yaw"] < math.pi


def test_thresholds_below_head_thresh_rejected():
    assert check_thresholds([0.3, 0.1, 0.2], 0.1) == [0.1, 0.2, 0.3]
    with pytest.raises(ValueError):
        check_thresholds([0.05, 0.2], 0.1)


def test_sensitivity_refuses_before_threshold_locked(tmp_path):
    cfg = load_config(ROOT / "configs/config.yaml")
    cfg.runs_dir = tmp_path
    cfg.detector.score_thresh_decision = None
    with pytest.raises(ValueError, match="Chưa chốt ngưỡng"):
        run_sensitivity(cfg, "x")


def test_pinned_commit_matches_setup_script():
    sh = (ROOT / "scripts/setup_colab.sh").read_text(encoding="utf-8")
    assert re.search(r"^PCDET_COMMIT=(\w+)", sh, re.M).group(1) == PCDET_COMMIT


@pytest.mark.parametrize("name", ["config.yaml", "config.colab.yaml"])
def test_configs_valid_and_consistent(name):
    cfg = load_config(ROOT / "configs" / name)
    assert str(cfg.detector.model_cfg).endswith("cbgs_voxel0075_res3d_centerpoint.yaml")
    assert all(t >= 0.1 for t in cfg.detector.sensitivity_thresholds)  # SCORE_THRESH gốc của head
    assert cfg.data.version == "v1.0-mini"
