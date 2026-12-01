"""Chạy OpenPCDet CenterPoint trên các keyframe pilot -> runs/<id>/preds_raw.json, preds_filtered.json.

Cần cài OpenPCDet trước (scripts/setup_colab.sh) và tạo infos mini (`prelabel make-infos`).
torch/pcdet được import trong hàm để phần còn lại của gói (và test) chạy được không cần GPU.
"""
import inspect
import os
import pickle
import random
import shutil
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

from prelabel.config import RunCfg
from prelabel.detector.filter import filter_preds
from prelabel.detector.runinfo import (
    PCDET_COMMIT, check_threshold_locked, check_val_scenes, frame_seed, git_commit, now, sha256_of,
    timing_stats, write_status,
)
from prelabel.detector.schema import box_from_pcdet, read_json, write_json


def load_infos(info_dir: Path, max_sweeps: int) -> list:
    """Gộp infos train + val của mini.

    OpenPCDet chia mini thành mini_train/mini_val (val chỉ có scene-0103, 0916), không khớp 4 scene val
    chính thức (0103, 0553, 0796, 0916), nên gộp cả hai rồi lọc theo pilot_split.json. Với bộ data đã lọc chỉ
    Singapore, OpenPCDet bỏ các scene Boston không có file, còn val chính thức: 0796, 0916.
    """
    from prelabel.detector.infos import infos_problem

    infos = []
    for split in ("train", "val"):
        p = info_dir / f"nuscenes_infos_{max_sweeps}sweeps_{split}.pkl"
        if p.exists():
            with open(p, "rb") as f:
                part = pickle.load(f)
            problem = infos_problem(part)
            if part and problem:
                raise ValueError(f"{p.name} không đúng định dạng OpenPCDet ({problem}). "
                                 "Chạy `prelabel make-infos --force` để tạo lại.")
            infos += part
    if not infos:
        raise FileNotFoundError(f"Không thấy infos trong {info_dir}. Chạy `prelabel make-infos` trước.")
    return infos


def scenes_of(nusc_root: Path, version: str, tokens) -> dict:
    """sample_token -> tên scene, tra trong metadata gốc sample.json / scene.json của nuScenes
    (không tin trường scene trong pilot_split). Đọc thẳng JSON thay vì NuScenes() của devkit: nhanh hơn,
    và không cần maps/ (bộ data đã lọc có thể không kèm bản đồ)."""
    import json

    meta = nusc_root / version / version
    with open(meta / "sample.json", encoding="utf-8") as f:
        sample_scene = {s["token"]: s["scene_token"] for s in json.load(f)}
    with open(meta / "scene.json", encoding="utf-8") as f:
        scene_name = {s["token"]: s["name"] for s in json.load(f)}
    unknown = [t for t in tokens if t not in sample_scene]
    if unknown:
        raise ValueError(f"{len(unknown)} sample_token không có trong {meta / 'sample.json'} (vd {unknown[:2]})")
    return {t: scene_name[sample_scene[t]] for t in tokens}


def _load_pcdet_cfg(cfg: RunCfg):
    from pcdet.config import cfg as pcfg, cfg_from_yaml_file

    d = cfg.detector
    # Config OpenPCDet dùng _BASE_CONFIG_ tương đối với tools/, nên đọc từ đó.
    cwd = os.getcwd()
    os.chdir(d.pcdet_root / "tools")
    try:
        cfg_from_yaml_file(str(d.model_cfg), pcfg)
    finally:
        os.chdir(cwd)
    # Chỉ ghi đè đường dẫn và version; mọi thứ khác (sweep, voxel, NMS) giữ nguyên config gốc.
    pcfg.DATA_CONFIG.DATA_PATH = str(cfg.data.nusc_root.resolve())
    pcfg.DATA_CONFIG.VERSION = cfg.data.version
    return pcfg


def _original_cfg_summary(pcfg) -> dict:
    """Các tham số gốc ghi vào meta, để người duyệt kiểm 'dùng đúng config gốc'."""
    voxel = next((p for p in pcfg.DATA_CONFIG.DATA_PROCESSOR if p.NAME == "transform_points_to_voxels"), {})
    post = pcfg.MODEL.DENSE_HEAD.get("POST_PROCESSING", {})
    return {
        "max_sweeps": int(pcfg.DATA_CONFIG.MAX_SWEEPS),
        "point_cloud_range": list(pcfg.DATA_CONFIG.POINT_CLOUD_RANGE),
        "voxel_size": list(voxel.get("VOXEL_SIZE", [])),
        "head_score_thresh": float(post.get("SCORE_THRESH", pcfg.MODEL.POST_PROCESSING.get("SCORE_THRESH", 0.0))),
        "nms_thresh": float(post.get("NMS_CONFIG", {}).get("NMS_THRESH", -1)),
    }


def _seed_all(seed: int):
    import numpy as np
    import torch

    # Dataset dùng np.random (chọn sweep, shuffle_points): cố định để chạy lại ra cùng kết quả.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@contextmanager
def _trusted_torch_load():
    """torch >= 2.6 mặc định weights_only=True, checkpoint OpenPCDet có thể không đọc được.

    Chỉ dùng cho checkpoint đã kiểm sha256 / tải từ Model Zoo chính thức.
    """
    import torch

    orig = torch.load
    if "weights_only" not in inspect.signature(orig).parameters:
        yield
        return

    def load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return orig(*args, **kwargs)

    torch.load = load
    try:
        yield
    finally:
        torch.load = orig


def _load_weights(model, ckpt: Path, logger) -> None:
    """Nạp checkpoint và chặn nếu thiếu trọng số (OpenPCDet chỉ ghi log 'Not updated weight' rồi chạy tiếp)."""
    import torch

    with _trusted_torch_load():
        model.load_params_from_file(filename=str(ckpt), logger=logger, to_cpu=True)
        disk = torch.load(str(ckpt), map_location="cpu")["model_state"]
    missing = [k for k in model.state_dict() if k not in disk and not k.endswith("num_batches_tracked")]
    if missing:
        raise RuntimeError(
            f"Checkpoint không khớp model_cfg: thiếu {len(missing)} trọng số (vd {missing[:3]}). "
            "Kiểm lại cặp model_cfg / checkpoint."
        )


def run_detect(cfg: RunCfg, cfg_path: Path, run_id: str, limit=None, all_mini=False) -> Path:
    run_dir = cfg.runs_dir / run_id
    write_status(run_dir, "detect", "running", started=now(), all_mini=all_mini)
    try:
        return _run_detect(cfg, cfg_path, run_dir, limit, all_mini)
    except Exception as e:
        write_status(run_dir, "detect", "failed", error=f"{type(e).__name__}: {e}",
                     traceback=traceback.format_exc(limit=5))
        raise


def _run_detect(cfg: RunCfg, cfg_path: Path, run_dir: Path, limit, all_mini) -> Path:
    from prelabel.compat import apply

    apply()
    import numpy as np
    import torch
    from pcdet.datasets.nuscenes.nuscenes_dataset import NuScenesDataset
    from pcdet.models import build_network, load_data_to_gpu
    from pcdet.utils import common_utils

    d = cfg.detector
    if not torch.cuda.is_available():
        raise RuntimeError("Không có GPU CUDA: CUDA ops của OpenPCDet (NMS, voxel) chỉ chạy trên GPU.")
    logger = common_utils.create_logger(run_dir / "detect.log")
    _seed_all(d.seed)
    pcfg = _load_pcdet_cfg(cfg)

    # Chọn keyframe
    infos = load_infos(cfg.data.nusc_root / cfg.data.version, pcfg.DATA_CONFIG.MAX_SWEEPS)
    split_meta = {}
    if not all_mini:
        check_threshold_locked(d.score_thresh_decision)
        split = read_json(cfg.data.pilot_split)
        split_meta = {fr["sample_token"]: fr for fr in split["frames"]}
        infos = [i for i in infos if i["token"] in split_meta]
        missing = set(split_meta) - {i["token"] for i in infos}
        if missing:
            raise RuntimeError(
                f"{len(missing)} sample_token trong pilot_split không có trong infos mini: keyframe không thuộc "
                "v1.0-mini, hoặc thuộc scene đã bị lọc khỏi bộ data (bộ chỉ Singapore không có scene Boston)")
    if limit:
        infos = infos[:limit]
    token_scene = scenes_of(cfg.data.nusc_root, cfg.data.version, [i["token"] for i in infos])
    if not all_mini:
        check_val_scenes(token_scene)

    # Checkpoint
    if not d.checkpoint.is_file():
        raise FileNotFoundError(f"Không thấy checkpoint {d.checkpoint} (xem checkpoints/README.md)")
    ck_hash = sha256_of(d.checkpoint)
    if d.checkpoint_sha256 and ck_hash != d.checkpoint_sha256:
        raise RuntimeError(f"Checkpoint khác bản đã thống nhất: {ck_hash} != {d.checkpoint_sha256}")

    if not infos:
        raise RuntimeError("Không có keyframe nào để chạy")
    dataset = NuScenesDataset(pcfg.DATA_CONFIG, pcfg.CLASS_NAMES, training=False, logger=logger)
    dataset.infos = infos  # thay danh sách mặc định (mini_val) bằng tập đã chọn
    class_names = list(pcfg.CLASS_NAMES)

    model = build_network(model_cfg=pcfg.MODEL, num_class=len(class_names), dataset=dataset)
    _load_weights(model, d.checkpoint, logger)
    model.cuda().eval()

    def load_frame(i):
        np.random.seed(frame_seed(d.seed, dataset.infos[i]["token"]))
        batch = dataset.collate_batch([dataset[i]])
        load_data_to_gpu(batch)
        return batch

    frames, times, load_times = [], [], []
    with torch.no_grad():
        model(load_frame(0))  # khởi động CUDA trên một batch riêng (model ghi đè vào batch_dict), không tính giờ
        for idx in range(len(dataset)):
            info = dataset.infos[idx]
            t_load = time.perf_counter()
            batch = load_frame(idx)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            pred_dicts, _ = model(batch)
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000
            load_ms = (t0 - t_load) * 1000
            times.append(ms)
            load_times.append(load_ms)
            p = pred_dicts[0]
            boxes = [
                box_from_pcdet(b, s, l, class_names)
                for b, s, l in zip(p["pred_boxes"].cpu().numpy(),
                                   p["pred_scores"].cpu().numpy(),
                                   p["pred_labels"].cpu().numpy())
            ]
            frames.append({
                "sample_token": info["token"],
                "scene": token_scene[info["token"]],
                "half": split_meta.get(info["token"], {}).get("half"),
                "lidar_path": info["lidar_path"],
                "infer_ms": round(ms, 1),
                "load_ms": round(load_ms, 1),
                "boxes": boxes,
            })
            logger.info("[%d/%d] %s %d box %.0f ms", idx + 1, len(dataset), info["token"], len(boxes), ms)

    orig = _original_cfg_summary(pcfg)
    pcdet_commit = git_commit(d.pcdet_root)
    if pcdet_commit != PCDET_COMMIT:
        logger.warning("OpenPCDet ở commit %s, khác commit đã ghim %s", pcdet_commit, PCDET_COMMIT)
    raw = {
        "meta": {
            "framework": d.framework,
            "model": d.model,
            "model_cfg": str(d.model_cfg),
            "checkpoint": d.checkpoint.name,
            "checkpoint_sha256": ck_hash,
            "frame": "LIDAR_TOP",
            # preds_raw đã qua SCORE_THRESH hậu xử lý gốc của config (0.1 với CenterPoint)
            "score_thresh": orig["head_score_thresh"],
            "original_cfg": orig,
            "max_sweeps": orig["max_sweeps"],
            "seed": d.seed,
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "repo_commit": git_commit(),
            "openpcdet_commit": pcdet_commit,
            "openpcdet_pinned": pcdet_commit == PCDET_COMMIT,
            "all_mini": all_mini,
            "created": now(),
        },
        "frames": frames,
    }
    filtered = filter_preds(raw, d.score_thresh)
    filtered["meta"]["score_thresh_decision"] = d.score_thresh_decision
    write_json(raw, run_dir / "preds_raw.json")
    write_json(filtered, run_dir / "preds_filtered.json")
    shutil.copy(cfg_path, run_dir / "run_config.yaml")

    write_status(
        run_dir, "detect", "done", finished=now(), n_frames=len(frames),
        n_boxes_raw=sum(len(f["boxes"]) for f in raw["frames"]),
        n_boxes_filtered=sum(len(f["boxes"]) for f in filtered["frames"]),
        score_thresh=d.score_thresh, gpu=raw["meta"]["gpu"],
        infer_ms=timing_stats(times), load_ms=timing_stats(load_times),
    )
    return run_dir
