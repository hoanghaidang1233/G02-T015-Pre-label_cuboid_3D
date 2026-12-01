# checkpoints/ (không commit)

Checkpoint lấy từ Model Zoo trong README của OpenPCDet (mục *NuScenes 3D Object Detection Baselines*).
Không train lại.

| Dùng khi | Config (`tools/cfgs/nuscenes_models/`) | mAP / NDS | Lưu thành |
|---|---|---|---|
| **Mặc định** | `cbgs_voxel0075_res3d_centerpoint.yaml` | 59.22 / 66.48 | `centerpoint_voxel0075_nusc.pth` |
| GPU yếu, thiếu VRAM | `cbgs_dyn_pp_centerpoint.yaml` (CenterPoint-PointPillar) | 50.03 / 60.70 | `centerpoint_pillar_nusc.pth` |

Đổi sang phương án dự phòng: sửa cả `model_cfg` và `checkpoint` trong `configs/config.yaml`,
ghi lý do vào `so-quyet-dinh.md`. Phương án dự phòng vẫn là CenterPoint (head giống), chỉ đổi backbone.

Sau khi tải (trên Colab: đặt ở `MyDrive/A015/checkpoints/`):

```bash
sha256sum checkpoints/centerpoint_voxel0075_nusc.pth   # PowerShell: Get-FileHash <file>
```

Dán giá trị vào `detector.checkpoint_sha256` trong config và bảng dưới, để cả đội dùng đúng một file:

| File | sha256 |
|---|---|
| centerpoint_voxel0075_nusc.pth | *(điền)* |
