# checkpoints/ (không commit)

**Checkpoint** là file trọng số của model đã train xong. File config (`model_cfg`) là bản thiết kế
(các lớp, voxel size, số sweep); checkpoint là các con số model đã học, điền vào bản thiết kế đó.
Không có checkpoint thì model chỉ có trọng số ngẫu nhiên.

Đội dùng checkpoint CenterPoint mà OpenPCDet đã train trên nuScenes và công bố ở Model Zoo,
**chỉ để inference, không train lại**. File nặng và suy ra từ dữ liệu nuScenes (chỉ dùng phi thương mại),
nên thư mục này nằm trong `.gitignore`; trên Colab, checkpoint để ở `MyDrive/A015/checkpoints/`.

| Dùng khi | Config (`tools/cfgs/nuscenes_models/`) | mAP / NDS | Lưu thành |
|---|---|---|---|
| **Mặc định** | `cbgs_voxel0075_res3d_centerpoint.yaml` | 59.22 / 66.48 | `centerpoint_voxel0075_nusc.pth` |
| GPU yếu, thiếu VRAM | `cbgs_dyn_pp_centerpoint.yaml` (CenterPoint-PointPillar) | 50.03 / 60.70 | `centerpoint_pillar_nusc.pth` |

> Checkpoint được train trên tập *train* của nuScenes, gồm 6/10 scene mini. Model đã thấy 6 scene đó,
> nên tập pilot chỉ lấy từ scene val. Bộ data của đội (chỉ Singapore) còn 2 scene val: scene-0796, scene-0916.

## Bước 1. Tải checkpoint (tự động)

Chạy notebook [`colab_detect.ipynb`](../notebooks/colab_detect.ipynb) từ ô 1 đến ô 4. Ô 4 kiểm
`MyDrive/A015/checkpoints/centerpoint_voxel0075_nusc.pth`:

- chưa có thì tải bằng `gdown` từ link Model Zoo (Google Drive, khoảng 34 MB);
- có rồi thì bỏ qua. File nằm trên Drive nên các phiên Colab sau không tải lại.

Đạt khi ô 4 in:

```
checkpoint: /content/drive/MyDrive/A015/checkpoints/centerpoint_voxel0075_nusc.pth OK
```

Nếu in `CHƯA CÓ: tải tay...` thì làm bước 2.

## Bước 2. Tải tay (khi bước 1 lỗi)

Bước 1 hay lỗi vì Google Drive giới hạn số lượt tải mỗi ngày của file công khai.

1. Mở [OpenPCDet](https://github.com/open-mmlab/OpenPCDet) → mục **Model Zoo** →
   bảng **NuScenes 3D Object Detection Baselines**.
2. Tìm đúng dòng **CenterPoint (voxel_size=0.075)** (mAP 59.22, NDS 66.48) → bấm **model-34M**.
   Không chọn nhầm dòng *voxel_size=0.1* hay *CenterPoint-PointPillar*.
3. Đổi tên file vừa tải thành `centerpoint_voxel0075_nusc.pth`.
4. Đưa lên Google Drive, vào thư mục `MyDrive/A015/checkpoints/` (chưa có thì tạo).
5. Chạy lại ô 4, phải in `OK`.

## Bước 3. Ghim checkpoint cho cả đội (sha256)

sha256 là "vân tay" của file. Ghim nó để cả đội dùng đúng một file; một người làm (người phụ trách Detector).

1. Chạy ô 5 (`prelabel detect-check`). Khi chưa ghim sẽ có dòng cảnh báo:
   ```
   [WARN] checkpoint sha256: <64 ký tự> (chưa điền checkpoint_sha256)
   ```
2. Ở máy, dán đủ 64 ký tự đó vào `detector.checkpoint_sha256` trong
   [`configs/config.colab.yaml`](../configs/config.colab.yaml) (và `configs/config.yaml` nếu dùng):
   ```yaml
   checkpoint_sha256: <64 ký tự>
   ```
3. Điền vào bảng [cuối file này](#checkpoint-đã-ghim).
4. Commit, push:
   ```powershell
   git add configs/config.colab.yaml configs/config.yaml checkpoints/README.md
   git commit -m "Ghim sha256 checkpoint CenterPoint voxel 0.075"
   git push
   ```
5. Trên Colab chạy lại ô 2 (lấy code mới) rồi ô 5: phải thấy `[OK] checkpoint sha256`.
6. Ghi vào sổ quyết định của đội (`so-quyet-dinh.md`, repo A-015): đã chốt checkpoint này, kèm sha256.

Người khác trong đội không cần làm gì: ô 4 tự tải, code tự so sha256. Khác giá trị đã ghim thì
`detect` dừng với lỗi `Checkpoint khác bản đã thống nhất`, nên không ai vô tình chạy bằng file khác.

## Bước 4. Chạy thử 1 keyframe (mốc hết 1/12)

Chạy ô 6 (`prelabel detect --run-id smoke --all-mini --limit 1`). Đạt khi `status.json` có
`"state": "done"` và in ra các hộp (`car`, `pedestrian`, ...) với số lượng hợp lý.

## Lỗi thường gặp

| Thông báo | Nguyên nhân | Cách sửa |
|---|---|---|
| `[FAIL] checkpoint: không thấy ...` | Ô 4 tải lỗi, hoặc sai tên / sai thư mục | Làm bước 2; kiểm tên file và thư mục `MyDrive/A015/checkpoints/` |
| `Checkpoint khác bản đã thống nhất` | File trên Drive khác file đã ghim (tải nhầm, hỏng) | Xoá file trên Drive, chạy lại ô 4 hoặc làm bước 2 |
| `Checkpoint không khớp model_cfg: thiếu ... trọng số` | Tải nhầm bản voxel 0.1 hoặc PointPillar | Tải lại đúng dòng *voxel_size=0.075* |
| `CUDA out of memory` | Thiếu VRAM (hiếm trên T4) | Dùng phương án dự phòng bên dưới |

## Phương án dự phòng (GPU yếu)

Chỉ dùng khi bản voxel 0.075 không chạy được. Vẫn là CenterPoint (head giống), chỉ đổi backbone.
Sửa **cả hai** dòng trong `configs/config.colab.yaml`:

```yaml
model_cfg: cfgs/nuscenes_models/cbgs_dyn_pp_centerpoint.yaml
checkpoint: /content/drive/MyDrive/A015/checkpoints/centerpoint_pillar_nusc.pth
checkpoint_sha256:            # xoá giá trị cũ, ghim lại theo bước 3
```

Ô 4 chỉ tự tải bản mặc định, nên bản này tải tay như bước 2 (dòng **CenterPoint-PointPillar** → *model-23M*,
đổi tên thành `centerpoint_pillar_nusc.pth`). Ghi lý do đổi vào sổ quyết định của đội.

## Checkpoint đã ghim

| File | sha256 |
|---|---|
| centerpoint_voxel0075_nusc.pth | *(điền)* |
