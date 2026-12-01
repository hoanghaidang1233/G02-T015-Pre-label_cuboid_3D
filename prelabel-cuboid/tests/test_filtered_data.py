"""Bộ data đã lọc chỉ Singapore: metadata đủ 10 scene, thiếu file scene Boston, không có maps/,
có thể kèm file infos tự tạo sai định dạng OpenPCDet."""
import json
import pickle
import sys
import types

import numpy as np
import pytest

from prelabel.compat import allow_missing_maps
from prelabel.detector.infer import load_infos, scenes_of
from prelabel.detector.infos import infos_problem
from prelabel.detector.runinfo import available_scenes


def _info(width, sweep_keys=("lidar_path", "transform_matrix", "time_lag")):
    return {"token": "t", "gt_boxes": np.zeros((3, width)), "sweeps": [{k: 0 for k in sweep_keys}]}


def test_infos_problem_detects_non_openpcdet_format():
    assert infos_problem([_info(9)]) is None
    assert "(N, 9)" in infos_problem([_info(7)])
    assert "transform_matrix" in infos_problem([_info(9, ("lidar_path",))])
    assert infos_problem([]) == "rỗng"


def test_load_infos_refuses_wrong_format(tmp_path):
    with open(tmp_path / "nuscenes_infos_10sweeps_train.pkl", "wb") as f:
        pickle.dump([_info(7)], f)
    with pytest.raises(ValueError, match="make-infos --force"):
        load_infos(tmp_path, 10)


def _write_meta(root):
    meta = root / "v1.0-mini"
    meta.mkdir(parents=True)
    scenes = {"scene-0796": "sg", "scene-0103": "bos"}
    (meta / "scene.json").write_text(json.dumps(
        [{"token": n, "name": n, "first_sample_token": "s_" + n} for n in scenes]))
    (meta / "sample.json").write_text(json.dumps([{"token": "s_" + n, "scene_token": n} for n in scenes]))
    (meta / "sample_data.json").write_text(json.dumps(
        [{"sample_token": "s_" + n, "is_key_frame": True, "filename": f"samples/LIDAR_TOP/{n}.bin"} for n in scenes]
        + [{"sample_token": "s_" + n, "is_key_frame": True, "filename": f"samples/CAM_FRONT/{n}.jpg"} for n in scenes]))
    (root / "samples" / "LIDAR_TOP").mkdir(parents=True)
    (root / "samples" / "LIDAR_TOP" / "scene-0796.bin").write_bytes(b"")  # chỉ scene Singapore có file


def test_available_scenes_and_scene_lookup_without_devkit(tmp_path):
    root = tmp_path / "v1.0-mini"
    _write_meta(root)
    assert available_scenes(root, "v1.0-mini") == {"scene-0796": True, "scene-0103": False}
    assert scenes_of(tmp_path, "v1.0-mini", ["s_scene-0796"]) == {"s_scene-0796": "scene-0796"}
    with pytest.raises(ValueError, match="không có trong"):
        scenes_of(tmp_path, "v1.0-mini", ["khong-co"])


def test_allow_missing_maps_defers_map_loading(monkeypatch):
    calls = []

    class StrictMapMask:  # như devkit 1.0.5: assert file tồn tại ngay trong __init__
        def __init__(self, img_file, resolution=0.1):
            calls.append(img_file)
            raise AssertionError(f"map mask {img_file} does not exist")

    mod = types.SimpleNamespace(MapMask=StrictMapMask)
    monkeypatch.setitem(sys.modules, "nuscenes", types.ModuleType("nuscenes"))
    monkeypatch.setitem(sys.modules, "nuscenes.nuscenes", mod)
    allow_missing_maps()
    m = mod.MapMask("maps/x.png", resolution=0.1)  # NuScenes() khởi tạo: không lỗi
    assert calls == []
    with pytest.raises(AssertionError):  # chỉ lỗi khi code thật sự dùng bản đồ
        m.mask()
    allow_missing_maps()  # gọi lại không bọc hai lần
    assert getattr(mod.MapMask, "_prelabel_lazy", False)
