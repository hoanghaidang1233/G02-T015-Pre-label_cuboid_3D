# Quy ước đầu ra của model CenterPoint

Người nhận `preds_*.json` (export lên CVAT, đánh giá) đọc theo quy ước này. Đổi gì ở đây phải báo họ qua PR.

## Hệ toạ độ và hộp

| Mục | Quy ước |
|---|---|
| Hệ toạ độ | LiDAR `LIDAR_TOP` của chính keyframe (x tới trước, y sang trái, z lên trên), đơn vị m |
| `center` | `[x, y, z]` tâm hình học của hộp (không phải đáy) |
| `size` | `[length, width, height]`: length dọc theo hướng xe chạy |
| `yaw` | rad trong `[-π, π)`, quay quanh trục z, `0` khi length song song trục x, dương ngược chiều kim đồng hồ |
| Lớp | 10 lớp detection nuScenes: `car, truck, construction_vehicle, bus, trailer, barrier, motorcycle, bicycle, pedestrian, traffic_cone` |

OpenPCDet đã trả hộp ở đúng hệ này (`[x, y, z, dx, dy, dz, heading, vx, vy]`, dx = length).
Lưu ý cho người nhận: GT nuScenes gốc ở hệ **global**, kích thước theo thứ tự `(width, length, height)`,
khác với đầu ra ở đây.

## File model ghi ra (`runs/<id>/`)

| File | Nội dung |
|---|---|
| `preds_raw.json` | Toàn bộ dự đoán sau hậu xử lý gốc của config (SCORE_THRESH của OpenPCDet) |
| `preds_filtered.json` | Như trên, chỉ giữ `score >= detector.score_thresh` (ngưỡng chung đã chốt) |
| `run_config.yaml` | Bản sao config.yaml của lần chạy |
| `detect.log` | Log OpenPCDet và thời gian từng frame |
| `status.json` | Trạng thái từng lệnh (`running/done/failed`, lỗi), số hộp, thời gian inference và nạp dữ liệu (mean/median/p95), GPU |
| `threshold_sensitivity.csv` | `thresh, n_boxes, tp, fp, fn, precision, recall` (chỉ mô tả) |

Mỗi frame có `infer_ms` (chỉ forward model, có `cuda.synchronize`) và `load_ms` (đọc + voxel hoá + chép lên GPU).
`meta` ghi checkpoint sha256, commit repo và OpenPCDet, GPU, các tham số gốc (`original_cfg`).

Cấu trúc JSON: xem docstring trong [`src/prelabel/detector/schema.py`](../src/prelabel/detector/schema.py).

## pilot_split.json (đầu vào, người khác giao)

```json
{"frames": [{"sample_token": "…", "scene": "scene-0103", "half": "A"}]}
```
