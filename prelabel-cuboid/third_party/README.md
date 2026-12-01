# third_party/

`OpenPCDet/` là **git submodule** trỏ tới https://github.com/open-mmlab/OpenPCDet, ghim ở commit
`233f849829b6ac19afb8af8837a0246890908755` (master, đã đối chiếu API với code trong `src/`).
OpenPCDet không có tag nào mới hơn `v0.5.2`, bản đó chưa có CenterPoint cho nuScenes, nên ghim theo commit.

```bash
# Sau khi clone repo đội, lấy code OpenPCDet
git submodule update --init

# Cài trên Colab (build CUDA ops) — notebook gọi script này
bash scripts/setup_colab.sh
```

Quy tắc:
- Không commit thay đổi trong `OpenPCDet/`. `setup_colab.sh` vá API C++ cũ của PyTorch lúc build trên Colab (bản tạm).
- Không sửa code trong `OpenPCDet/`. Mọi ghi đè (đường dẫn dữ liệu, version mini) làm trong
  `src/prelabel/detector/infer.py`.
- File build (`build/`, `*.so`) và link `data/nuscenes` sinh ra bên trong submodule là bình thường;
  `.gitmodules` đặt `ignore = dirty` để git không báo thay đổi.
- Đổi commit OpenPCDet thì ghi vào `so-quyet-dinh.md` và báo cả đội.
