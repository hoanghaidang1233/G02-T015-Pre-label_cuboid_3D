"""Điểm vào dòng lệnh: `prelabel <lệnh>`. Chỉ gồm các lệnh của model CenterPoint."""
from pathlib import Path
from typing import Optional

import typer

app = typer.Typer(add_completion=False, help="Model CenterPoint (OpenPCDet) trên nuScenes v1.0-mini")
CFG = typer.Option(Path("configs/config.yaml"), help="File config.yaml")


@app.command("detect-check")
def detect_check(
    config: Path = CFG,
    no_checksum: bool = typer.Option(False, help="Bỏ qua tính sha256 checkpoint (nhanh hơn)"),
):
    """Kiểm môi trường: torch/CUDA, spconv, pcdet, devkit, checkpoint, dữ liệu, ngưỡng."""
    from prelabel.config import load_config
    from prelabel.detector.env_check import run_checks

    rows = run_checks(load_config(config), with_checksum=not no_checksum)
    for state, name, detail in rows:
        typer.echo(f"[{state:4}] {name:20} {detail}")
    if any(r[0] == "FAIL" for r in rows):
        raise typer.Exit(1)


@app.command("make-infos")
def make_infos_cmd(
    config: Path = CFG,
    force: bool = typer.Option(False, help="Tạo lại kể cả khi đã có"),
):
    """Tạo nuscenes_infos_10sweeps_{train,val}.pkl cho v1.0-mini (cần trước detect)."""
    from prelabel.config import load_config
    from prelabel.detector.infos import make_infos

    for p in make_infos(load_config(config), force=force):
        typer.echo(f"Có: {p}")


@app.command()
def detect(
    config: Path = CFG,
    run_id: str = typer.Option(..., help="Tên thư mục trong runs/"),
    limit: Optional[int] = typer.Option(None, help="Chỉ chạy N keyframe đầu (thử nhanh)"),
    all_mini: bool = typer.Option(False, help="Bỏ qua pilot_split.json, chạy mọi keyframe mini (chỉ để thử cài đặt)"),
):
    """Inference CenterPoint -> preds_raw.json, preds_filtered.json, run_config.yaml, status.json."""
    from prelabel.config import load_config
    from prelabel.detector.infer import run_detect

    out = run_detect(load_config(config), config, run_id, limit=limit, all_mini=all_mini)
    typer.echo(f"Xong: {out}")


@app.command("detect-sensitivity")
def detect_sensitivity(config: Path = CFG, run_id: str = typer.Option(...)):
    """Bảng nhạy cảm ngưỡng (số cuboid, precision, recall). Chỉ mô tả, không chỉnh ngưỡng."""
    from prelabel.config import load_config
    from prelabel.detector.sensitivity import run_sensitivity

    out = run_sensitivity(load_config(config), run_id)
    typer.echo(f"Xong: {out}")


if __name__ == "__main__":
    app()
