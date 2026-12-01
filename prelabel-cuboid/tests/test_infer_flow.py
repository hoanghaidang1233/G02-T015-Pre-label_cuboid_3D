"""Chạy toàn bộ luồng run_detect với pcdet / nuscenes giả lập (không cần GPU, OpenPCDet hay dữ liệu thật).

Kiểm: chọn keyframe theo pilot_split, chặn scene train, chặn khi chưa chốt ngưỡng, seed theo frame,
nạp checkpoint thiếu trọng số bị chặn, file ra và status.json.
"""
import json
import pickle
import sys
import types
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from prelabel.config import RunCfg  # noqa: E402
from prelabel.detector.infer import run_detect  # noqa: E402

SCENES = {"t_val1": "scene-0103", "t_val2": "scene-0916", "t_train": "scene-0061"}


class ED(dict):
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__


class FakeDataset:
    def __init__(self, data_cfg, class_names, training, logger):
        self.infos = []

    def __len__(self):
        return len(self.infos)

    def __getitem__(self, i):
        return {"rand": float(np.random.rand())}  # như shuffle_points: phụ thuộc np.random

    @staticmethod
    def collate_batch(items):
        return {"rand": items[0]["rand"]}


class FakeModel:
    keys = ["w"]

    def load_params_from_file(self, filename, logger, to_cpu):
        torch.load(filename)

    def state_dict(self):
        return {k: torch.zeros(1) for k in self.keys}

    def cuda(self):
        return self

    def eval(self):
        return self

    def __call__(self, batch):
        s = batch["rand"]
        return [{
            "pred_boxes": torch.tensor([[1.0, 2.0, 0.0, 4.0, 2.0, 1.5, 4.0, 0.1, 0.2],
                                        [5.0, 5.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0]]),
            "pred_scores": torch.tensor([s, 0.15]),
            "pred_labels": torch.tensor([1, 9]),
        }], {}


@pytest.fixture
def env(tmp_path, monkeypatch):
    # pcdet giả
    def cfg_from_yaml_file(path, cfg):
        cfg.update(ED(
            CLASS_NAMES=["car", "truck", "construction_vehicle", "bus", "trailer", "barrier",
                         "motorcycle", "bicycle", "pedestrian", "traffic_cone"],
            DATA_CONFIG=ED(MAX_SWEEPS=10, POINT_CLOUD_RANGE=[-54, -54, -5, 54, 54, 3],
                           DATA_PROCESSOR=[ED(NAME="transform_points_to_voxels", VOXEL_SIZE=[0.075, 0.075, 0.2])]),
            MODEL=ED(DENSE_HEAD=ED(POST_PROCESSING=ED(SCORE_THRESH=0.1, NMS_CONFIG=ED(NMS_THRESH=0.2))),
                     POST_PROCESSING=ED()),
        ))

    mods = {
        "pcdet": types.ModuleType("pcdet"),
        "pcdet.config": types.SimpleNamespace(cfg=ED(), cfg_from_yaml_file=cfg_from_yaml_file),
        "pcdet.datasets": types.ModuleType("pcdet.datasets"),
        "pcdet.datasets.nuscenes": types.ModuleType("pcdet.datasets.nuscenes"),
        "pcdet.datasets.nuscenes.nuscenes_dataset": types.SimpleNamespace(NuScenesDataset=FakeDataset),
        "pcdet.models": types.SimpleNamespace(build_network=lambda **kw: FakeModel(), load_data_to_gpu=lambda b: None),
        "pcdet.utils": types.SimpleNamespace(common_utils=types.SimpleNamespace(
            create_logger=lambda p: types.SimpleNamespace(info=print, warning=print))),
    }
    for k, v in mods.items():
        monkeypatch.setitem(sys.modules, k, v)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i=0: "FakeGPU")

    # Dữ liệu giả
    mini = tmp_path / "nuscenes" / "v1.0-mini"
    (mini / "v1.0-mini").mkdir(parents=True)
    (mini / "v1.0-mini" / "sample.json").write_text(json.dumps(
        [{"token": t, "scene_token": "sc_" + t} for t in SCENES]))
    (mini / "v1.0-mini" / "scene.json").write_text(json.dumps(
        [{"token": "sc_" + t, "name": n} for t, n in SCENES.items()]))
    infos = [{"token": t, "lidar_path": f"samples/LIDAR_TOP/{t}.bin"} for t in SCENES]
    with open(mini / "nuscenes_infos_10sweeps_train.pkl", "wb") as f:
        pickle.dump(infos[2:], f)
    with open(mini / "nuscenes_infos_10sweeps_val.pkl", "wb") as f:
        pickle.dump(infos[:2], f)
    (tmp_path / "pcdet" / "tools").mkdir(parents=True)
    ckpt = tmp_path / "ck.pth"
    torch.save({"model_state": {"w": torch.zeros(1)}}, ckpt)
    split = tmp_path / "pilot_split.json"
    split.write_text(json.dumps({"frames": [{"sample_token": "t_val1", "scene": "scene-0103", "half": "A"},
                                            {"sample_token": "t_val2", "scene": "scene-0916", "half": "B"}]}))
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text("x: 1\n")

    def make_cfg(**det):
        return RunCfg(
            runs_dir=tmp_path / "runs",
            data={"nusc_root": tmp_path / "nuscenes", "pilot_split": split},
            detector={"pcdet_root": tmp_path / "pcdet", "model_cfg": "m.yaml", "checkpoint": ckpt,
                      "score_thresh": 0.3, "score_thresh_decision": "QĐ-001", **det},
        )

    return types.SimpleNamespace(make_cfg=make_cfg, cfg_file=cfg_file, split=split, tmp=tmp_path)


def _read(run_dir, name):
    return json.loads((run_dir / name).read_text(encoding="utf-8"))


def test_pilot_run_outputs(env):
    run = run_detect(env.make_cfg(), env.cfg_file, "p1")
    raw, flt, st = _read(run, "preds_raw.json"), _read(run, "preds_filtered.json"), _read(run, "status.json")
    assert [f["sample_token"] for f in raw["frames"]] == ["t_val1", "t_val2"]
    assert {f["half"] for f in raw["frames"]} == {"A", "B"}
    assert all(b["score"] >= 0.3 for f in flt["frames"] for b in f["boxes"])
    assert flt["meta"]["score_thresh"] == 0.3 and flt["meta"]["score_thresh_decision"] == "QĐ-001"
    assert raw["meta"]["score_thresh"] == 0.1 and raw["meta"]["original_cfg"]["voxel_size"] == [0.075, 0.075, 0.2]
    assert raw["frames"][0]["boxes"][1]["label"] == "pedestrian"
    assert st["detect"]["state"] == "done" and st["detect"]["n_frames"] == 2
    assert (run / "run_config.yaml").exists()


def test_results_per_frame_do_not_depend_on_limit_or_order(env):
    full = _read(run_detect(env.make_cfg(), env.cfg_file, "a"), "preds_raw.json")
    one = _read(run_detect(env.make_cfg(), env.cfg_file, "b", limit=1), "preds_raw.json")
    assert one["frames"][0]["boxes"] == full["frames"][0]["boxes"]


def test_train_scene_rejected(env):
    env.split.write_text(json.dumps({"frames": [{"sample_token": "t_train", "scene": "scene-0103"}]}))
    with pytest.raises(ValueError, match="scene-0061"):
        run_detect(env.make_cfg(), env.cfg_file, "bad")
    assert _read(env.tmp / "runs" / "bad", "status.json")["detect"]["state"] == "failed"


def test_unlocked_threshold_blocks_pilot_but_not_smoke(env):
    with pytest.raises(ValueError, match="Chưa chốt ngưỡng"):
        run_detect(env.make_cfg(score_thresh_decision=None), env.cfg_file, "u")
    run = run_detect(env.make_cfg(score_thresh_decision=None), env.cfg_file, "smoke", all_mini=True, limit=1)
    assert _read(run, "status.json")["detect"]["state"] == "done"


def test_checkpoint_hash_and_missing_weights_blocked(env):
    with pytest.raises(RuntimeError, match="khác bản đã thống nhất"):
        run_detect(env.make_cfg(checkpoint_sha256="0" * 64), env.cfg_file, "h")
    FakeModel.keys = ["w", "head.extra"]
    try:
        with pytest.raises(RuntimeError, match="thiếu 1 trọng số"):
            run_detect(env.make_cfg(), env.cfg_file, "m")
    finally:
        FakeModel.keys = ["w"]
