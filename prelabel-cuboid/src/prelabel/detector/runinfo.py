"""Các hàm thuần (không cần GPU) dùng khi chạy detect: kiểm tra đầu vào, thống kê, status.json."""
import hashlib
import json
import statistics
import subprocess
from datetime import datetime, timezone
from pathlib import Path

# 4 scene trong v1.0-mini thuộc split val chính thức của nuScenes. 6 scene còn lại nằm trong
# tập train của checkpoint: model đã thấy khi huấn luyện, nhãn nháp sẽ tốt giả tạo.
OFFICIAL_VAL_SCENES = {"scene-0103", "scene-0553", "scene-0796", "scene-0916"}

# Commit OpenPCDet đã ghim (đồng bộ với scripts/setup_colab.sh; test kiểm hai chỗ khớp nhau).
PCDET_COMMIT = "233f849829b6ac19afb8af8837a0246890908755"


def frame_seed(seed: int, token: str) -> int:
    """Seed riêng cho từng keyframe.

    Config gốc bật shuffle_points cả khi test và giới hạn 10 điểm/voxel, nên thứ tự xáo trộn quyết định
    điểm nào được giữ. Seed theo token để kết quả một frame không phụ thuộc thứ tự chạy hay --limit.
    """
    return (seed * 1_000_003 + int(hashlib.md5(token.encode()).hexdigest()[:8], 16)) % 2**32


def check_val_scenes(token_to_scene: dict) -> None:
    bad = sorted({s for s in token_to_scene.values() if s not in OFFICIAL_VAL_SCENES})
    if bad:
        raise ValueError(f"Scene không thuộc split val (checkpoint đã train trên chúng): {bad}")


def available_scenes(data_root: Path, version: str) -> dict:
    """Tên scene -> có file LiDAR keyframe đầu tiên trên đĩa không (đọc metadata JSON, không cần devkit).

    Bộ data đã lọc (chỉ Singapore) giữ nguyên metadata của cả 10 scene mini nhưng bỏ file của scene Boston.
    """
    meta = data_root / version
    load = lambda n: json.load(open(meta / f"{n}.json", encoding="utf-8"))  # noqa: E731
    lidar_of = {sd["sample_token"]: sd["filename"] for sd in load("sample_data")
                if sd["is_key_frame"] and "/LIDAR_TOP/" in sd["filename"]}
    return {s["name"]: (data_root / lidar_of[s["first_sample_token"]]).exists() for s in load("scene")}


def check_threshold_locked(decision) -> None:
    if not decision or not str(decision).strip():
        raise ValueError(
            "Chưa chốt ngưỡng: điền detector.score_thresh_decision (mã QĐ trong so-quyet-dinh.md, repo A-015) "
            "trước khi chạy trên tập pilot. Thử cài đặt thì dùng --all-mini."
        )


def timing_stats(ms: list) -> dict:
    if not ms:
        return {}
    s = sorted(ms)
    p95 = s[min(len(s) - 1, int(round(0.95 * (len(s) - 1))))]
    return {"n": len(s), "mean": round(statistics.fmean(s), 1), "median": round(statistics.median(s), 1),
            "p95": round(p95, 1), "max": round(s[-1], 1)}


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def git_commit(cwd: Path = None) -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=cwd, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def write_status(run_dir: Path, step: str, state: str, **extra) -> None:
    """runs/<id>/status.json: mỗi bước ghi trạng thái để người sau biết đã chạy tới đâu."""
    p = run_dir / "status.json"
    data = {}
    if p.exists():
        with open(p, encoding="utf-8") as f:
            data = json.load(f)
    entry = data.get(step, {})
    entry.update({"state": state, "updated": now(), **extra})
    data[step] = entry
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
