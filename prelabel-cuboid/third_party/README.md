# third_party/

`OpenPCDet/` **không nằm trong repo**. [`scripts/setup_colab.sh`](../scripts/setup_colab.sh) clone
https://github.com/open-mmlab/OpenPCDet vào đây và checkout đúng commit đã ghim
`233f849829b6ac19afb8af8837a0246890908755` (master, đã đối chiếu API với code trong `src/`).
OpenPCDet không có tag nào mới hơn `v0.5.2`, bản đó chưa có CenterPoint cho nuScenes, nên ghim theo commit.

Commit ghim nằm ở hai chỗ và test kiểm hai chỗ khớp nhau:
`PCDET_COMMIT` trong `scripts/setup_colab.sh` và trong `src/prelabel/detector/runinfo.py`.

Quy tắc:
- Không sửa code OpenPCDet. Mọi ghi đè (đường dẫn dữ liệu, version mini) làm trong `src/prelabel/detector/infer.py`.
- `setup_colab.sh` vá API C++ cũ của PyTorch trong `pcdet/ops` lúc build (chỉ bản trên Colab).
- Đổi commit OpenPCDet thì sửa cả hai chỗ, ghi vào sổ quyết định của đội (`so-quyet-dinh.md`, repo A-015) và báo cả đội.
