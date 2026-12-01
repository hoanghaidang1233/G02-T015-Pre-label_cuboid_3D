"""`prelabel make-infos`: tạo nuscenes_infos_10sweeps_{train,val}.pkl cho v1.0-mini.

Gọi thẳng create_nuscenes_info của OpenPCDet thay cho `python -m pcdet.datasets.nuscenes.nuscenes_dataset`:
không cần link data/ vào trong OpenPCDet, và bỏ bước tạo gt_database (chỉ dùng khi train).

Bộ data đã lọc (chỉ Singapore) thiếu file của các scene Boston: OpenPCDet tự bỏ scene không có file LiDAR
(get_available_scenes). File infos có sẵn mà sai định dạng OpenPCDet thì tạo lại, không dùng.
"""
import pickle
from pathlib import Path

import numpy as np

from prelabel.config import RunCfg


def info_paths(cfg: RunCfg, max_sweeps: int = 10) -> list:
    root = Path(cfg.data.nusc_root) / cfg.data.version
    return [root / f"nuscenes_infos_{max_sweeps}sweeps_{s}.pkl" for s in ("train", "val")]


def infos_problem(infos: list):
    """None nếu infos đúng định dạng OpenPCDet; ngược lại trả về mô tả lỗi.

    OpenPCDet ghi gt_boxes (N, 9) = [x, y, z, dx, dy, dz, heading, vx, vy] ở hệ LiDAR, dx = length.
    Infos tự tạo bằng script khác hay có (N, 7) và thứ tự (w, l, h): dùng nhầm sẽ sai GT và hướng hộp.
    """
    if not infos:
        return "rỗng"
    for info in infos:
        if "gt_boxes" in info:
            gb = np.asarray(info["gt_boxes"])
            if gb.size and (gb.ndim != 2 or gb.shape[1] != 9):
                return f"gt_boxes có dạng {gb.shape}, OpenPCDet cần (N, 9)"
            if "sweeps" in info and info["sweeps"] and "transform_matrix" not in info["sweeps"][0]:
                return "sweep thiếu transform_matrix"
            break
    return None


def _file_ok(p: Path) -> bool:
    try:
        with open(p, "rb") as f:
            return infos_problem(pickle.load(f)) is None
    except Exception:
        return False


def make_infos(cfg: RunCfg, max_sweeps: int = 10, force: bool = False) -> list:
    paths = info_paths(cfg, max_sweeps)
    if not force and all(p.exists() and _file_ok(p) for p in paths):
        return paths
    if not force and any(p.exists() for p in paths):
        print("File infos có sẵn không đúng định dạng OpenPCDet: tạo lại.")

    meta = Path(cfg.data.nusc_root) / cfg.data.version / cfg.data.version / "sample.json"
    if not meta.exists():
        raise FileNotFoundError(f"Không thấy {meta}: chưa giải nén {cfg.data.version} vào {cfg.data.nusc_root}")

    from prelabel.compat import allow_missing_maps, apply

    apply()
    allow_missing_maps()
    from pcdet.datasets.nuscenes.nuscenes_dataset import create_nuscenes_info

    root = Path(cfg.data.nusc_root).resolve()
    create_nuscenes_info(version=cfg.data.version, data_path=root, save_path=root, max_sweeps=max_sweeps)
    return paths
