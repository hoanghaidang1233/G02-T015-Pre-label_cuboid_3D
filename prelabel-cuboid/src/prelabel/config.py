"""Đọc và kiểm tra config.yaml bằng pydantic."""
from pathlib import Path
from typing import List, Optional

from typing_extensions import Annotated

import yaml
from pydantic import BaseModel, Field


class DataCfg(BaseModel):
    nusc_root: Path
    version: str = "v1.0-mini"
    pilot_split: Path


class DetectorCfg(BaseModel):
    framework: str = "openpcdet"
    model: str = "centerpoint"
    pcdet_root: Path
    model_cfg: Path
    checkpoint: Path
    # sha256 của checkpoint đã thống nhất; để trống thì chỉ ghi lại, không so
    checkpoint_sha256: Optional[str] = None
    score_thresh: float = Field(ge=0.0, le=1.0)
    # Mã quyết định trong so-quyet-dinh.md (repo A-015) đã chốt score_thresh (vd "QĐ-012").
    # Bắt buộc khi chạy trên tập pilot: chứng minh ngưỡng chốt trước khi xem GT.
    score_thresh_decision: Optional[str] = None
    sensitivity_thresholds: List[Annotated[float, Field(ge=0.0, le=1.0)]] = [0.1, 0.2, 0.3, 0.4, 0.5]
    seed: int = Field(0, ge=0)


class RunCfg(BaseModel):
    runs_dir: Path = Path("runs")
    data: DataCfg
    detector: DetectorCfg


def load_config(path: Path) -> RunCfg:
    with open(path, encoding="utf-8") as f:
        return RunCfg(**yaml.safe_load(f))
