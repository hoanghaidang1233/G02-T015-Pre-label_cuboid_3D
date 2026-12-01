# G02-T015 · Pre-label cuboid 3D

Nhãn nháp cuboid 3D cho CVAT: nuScenes v1.0-mini → CenterPoint (OpenPCDet, checkpoint có sẵn, chỉ inference,
không train) → CVAT 3D.
Annotator sửa nhãn nháp thay vì vẽ từ đầu; pilot đo xem có nhanh hơn mà không kém hơn không.

## Có gì trong repo

| Thư mục | Nội dung | Người viết | Trạng thái |
|---|---|---|---|
| [prelabel-cuboid/](prelabel-cuboid/) | Model CenterPoint: chạy detector trên tập pilot, xuất `preds_filtered.json` | Model CenterPoint: @ | ✅ Code xong · ⏳ chờ chạy thử trên Colab |

- Chạy trên Google Colab từng bước: [prelabel-cuboid/HUONG-DAN-COLAB.md](prelabel-cuboid/HUONG-DAN-COLAB.md)
- Phạm vi, workflow theo ngày, cấu trúc code: [prelabel-cuboid/README.md](prelabel-cuboid/README.md)
- Định dạng file đầu ra giao cho bước export CVAT: [prelabel-cuboid/docs/CONVENTIONS.md](prelabel-cuboid/docs/CONVENTIONS.md)

## Quy ước

- Mỗi thay đổi qua nhánh `feature/<module>-<tên>` và PR có ít nhất 1 người duyệt; CI chạy pytest
  ([.github/workflows/prelabel-tests.yml](.github/workflows/prelabel-tests.yml)).
- Không commit dữ liệu nuScenes, checkpoint hay kết quả chạy: nuScenes chỉ dùng phi thương mại.
  Các thư mục này đã nằm trong `.gitignore`.
