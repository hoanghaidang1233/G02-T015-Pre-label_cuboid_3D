"""`prelabel make-infos`: tạo nuscenes_infos_10sweeps_{train,val}.pkl cho v1.0-mini.

Gọi thẳng create_nuscenes_info của OpenPCDet thay cho `python -m pcdet.datasets.nuscenes.nuscenes_dataset`:
không cần link data/ vào trong OpenPCDet, và bỏ bước tạo gt_database (chỉ dùng khi train).
"""
from pathlib import Path

from prelabel.config import RunCfg


def info_paths(cfg: RunCfg, max_sweeps: int = 10) -> list:
    root = Path(cfg.data.nusc_root) / cfg.data.version
    return [root / f"nuscenes_infos_{max_sweeps}sweeps_{s}.pkl" for s in ("train", "val")]


def make_infos(cfg: RunCfg, max_sweeps: int = 10, force: bool = False) -> list:
    paths = info_paths(cfg, max_sweeps)
    if not force and all(p.exists() for p in paths):
        return paths

    meta = Path(cfg.data.nusc_root) / cfg.data.version / cfg.data.version / "sample.json"
    if not meta.exists():
        raise FileNotFoundError(f"Không thấy {meta}: chưa giải nén {cfg.data.version} vào {cfg.data.nusc_root}")

    from prelabel.compat import apply

    apply()
    from pcdet.datasets.nuscenes.nuscenes_dataset import create_nuscenes_info

    root = Path(cfg.data.nusc_root).resolve()
    create_nuscenes_info(version=cfg.data.version, data_path=root, save_path=root, max_sweeps=max_sweeps)
    return paths
