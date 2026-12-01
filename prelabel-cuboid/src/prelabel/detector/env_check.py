"""`prelabel detect-check`: kiểm môi trường trước khi chạy detect (việc ngày 1–2 của workflow).

Mỗi mục in OK / FAIL / WARN. Thoát mã 1 nếu có FAIL.
"""
import importlib
from importlib import metadata

from prelabel.config import RunCfg
from prelabel.detector.runinfo import OFFICIAL_VAL_SCENES, PCDET_COMMIT, available_scenes, git_commit, sha256_of

NUSC_DEVKIT_EXPECTED = "1.0.5"  # docs/GETTING_STARTED.md của OpenPCDet


def _ver(dist: str):
    try:
        return metadata.version(dist)
    except metadata.PackageNotFoundError:
        return None


def run_checks(cfg: RunCfg, with_checksum: bool = True) -> list:
    """Trả về [(trạng thái, mục, chi tiết)]."""
    d, data = cfg.detector, cfg.data
    out = []

    def add(ok, name, detail="", warn=False):
        out.append(("OK" if ok else ("WARN" if warn else "FAIL"), name, detail))

    # Thư viện
    try:
        torch = importlib.import_module("torch")
        cuda = torch.cuda.is_available()
        gpu = f"{torch.cuda.get_device_name(0)}, {torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GB" if cuda else "không có GPU"
        add(True, "torch", f"{torch.__version__} (CUDA {torch.version.cuda})")
        add(cuda, "GPU CUDA", gpu)
    except ImportError:
        add(False, "torch", "chưa cài")
    spconv = _spconv_version()
    add(spconv is not None, "spconv", spconv or "chưa cài (pip install spconv-cuXXX)")
    try:
        from prelabel.compat import apply

        apply()
        pcdet = importlib.import_module("pcdet")
        add(True, "pcdet", getattr(pcdet, "__version__", "?"))
        try:
            importlib.import_module("pcdet.ops.iou3d_nms.iou3d_nms_cuda")
            add(True, "pcdet CUDA ops", "đã build")
        except ImportError as e:
            add(False, "pcdet CUDA ops", f"chưa build hoặc lệch phiên bản torch: {e}")
    except ImportError as e:
        add(False, "pcdet", f"import lỗi: {e} (chạy scripts/setup_colab.sh)")
    dk = _ver("nuscenes-devkit")
    add(dk == NUSC_DEVKIT_EXPECTED, "nuscenes-devkit", f"{dk} (cần {NUSC_DEVKIT_EXPECTED})", warn=dk is not None)

    # OpenPCDet và config gốc
    if (d.pcdet_root / "setup.py").exists():
        c = git_commit(d.pcdet_root)
        add(c == PCDET_COMMIT, "OpenPCDet commit", c[:10] + ("" if c == PCDET_COMMIT else f" (đã ghim {PCDET_COMMIT[:10]})"),
            warn=True)
    else:
        add(False, "OpenPCDet", f"chưa có {d.pcdet_root}: chạy scripts/setup_colab.sh")
    add((d.pcdet_root / "tools" / d.model_cfg).exists(), "model_cfg", str(d.model_cfg))

    # Checkpoint
    if d.checkpoint.exists():
        if with_checksum:
            h = sha256_of(d.checkpoint)
            if d.checkpoint_sha256:
                add(h == d.checkpoint_sha256, "checkpoint sha256", h[:16] + ("" if h == d.checkpoint_sha256 else " KHÁC giá trị đã thống nhất"))
            else:
                add(False, "checkpoint sha256", f"{h} (chưa điền checkpoint_sha256)", warn=True)
        else:
            add(True, "checkpoint", str(d.checkpoint))
    else:
        add(False, "checkpoint", f"không thấy {d.checkpoint} (xem checkpoints/README.md)")

    # Dữ liệu
    root = data.nusc_root / data.version
    add((root / data.version / "sample.json").exists(), "nuScenes mini", str(root))
    if (root / data.version / "scene.json").exists():
        avail = available_scenes(root, data.version)
        val_ok = sorted(n for n in OFFICIAL_VAL_SCENES if avail.get(n))
        add(bool(val_ok), "scene val có dữ liệu", f"{', '.join(val_ok) or 'không có'} "
            f"({sum(avail.values())}/{len(avail)} scene có file LiDAR); tập pilot chỉ lấy từ các scene val này")
    infos = [root / f"nuscenes_infos_10sweeps_{s}.pkl" for s in ("train", "val")]
    if not all(p.exists() for p in infos):
        add(False, "infos .pkl", "chạy `prelabel make-infos`")
    else:
        problem = next((f"{p.name}: {pr}" for p in infos for pr in [_infos_problem_of(p)] if pr), None)
        add(problem is None, "infos .pkl", "đúng định dạng OpenPCDet" if problem is None
            else f"{problem}: chạy `prelabel make-infos --force`")
    add(data.pilot_split.exists(), "pilot_split.json", str(data.pilot_split), warn=True)

    # Ngưỡng
    add(bool(d.score_thresh_decision), "ngưỡng đã chốt",
        f"{d.score_thresh} theo {d.score_thresh_decision}" if d.score_thresh_decision else
        f"{d.score_thresh} chưa có mã QĐ (chỉ chạy được --all-mini)", warn=True)
    return out


def _infos_problem_of(p):
    import pickle

    from prelabel.detector.infos import infos_problem

    try:
        with open(p, "rb") as f:
            return infos_problem(pickle.load(f))
    except Exception as e:
        return f"không đọc được ({type(e).__name__})"


def _spconv_version():
    """spconv cài dưới tên spconv hoặc spconv-cuXXX tuỳ bản CUDA."""
    for dist in metadata.distributions():
        name = (dist.metadata["Name"] or "").lower()
        if name == "spconv" or name.startswith("spconv-cu"):
            return f"{name} {dist.version}"
    return None
