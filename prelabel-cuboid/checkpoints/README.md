# checkpoints/ (không commit)

Checkpoint lấy từ Model Zoo trong README của OpenPCDet (mục *NuScenes 3D Object Detection Baselines*).
Không train lại.

| Dùng khi | Config (`tools/cfgs/nuscenes_models/`) | mAP / NDS | Lưu thành |
|---|---|---|---|
| **Mặc định** | `cbgs_voxel0075_res3d_centerpoint.yaml` | 59.22 / 66.48 | `centerpoint_voxel0075_nusc.pth` |
| GPU yếu, thiếu VRAM | `cbgs_dyn_pp_centerpoint.yaml` (CenterPoint-PointPillar) | 50.03 / 60.70 | `centerpoint_pillar_nusc.pth` |

Đổi sang phương án dự phòng: sửa cả `model_cfg` và `checkpoint` trong `configs/config.colab.yaml`,
ghi lý do vào sổ quyết định của đội (`so-quyet-dinh.md`, repo A-015). Phương án dự phòng vẫn là CenterPoint (head giống), chỉ đổi backbone.

Trên Colab không cần tải thủ công: ô 4 của notebook tự tải checkpoint mặc định từ link Model Zoo
(Google Drive, dùng `gdown`) vào `MyDrive/A015/checkpoints/centerpoint_voxel0075_nusc.pth` nếu chưa có.
Tải thủ công thì vào README OpenPCDet → *Model Zoo* → *CenterPoint (voxel_size=0.075)* → *model-34M*,
đổi tên như trên rồi đặt vào `MyDrive/A015/checkpoints/`.

Ô 5 (`prelabel detect-check`) in sha256 của checkpoint. Dán giá trị đó vào `detector.checkpoint_sha256`
trong `configs/config.colab.yaml` và bảng dưới, để cả đội dùng đúng một file:

| File | sha256 |
|---|---|
| centerpoint_voxel0075_nusc.pth | *(điền)* |
