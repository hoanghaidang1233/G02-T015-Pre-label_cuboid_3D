"""Vá tương thích để import OpenPCDet (commit 233f849) trên môi trường mới như Colab.

- numpy >= 1.24 đã bỏ np.int / np.float / np.bool mà một số file OpenPCDet còn dùng.
- pcdet/utils/common_utils.py import SharedArray ở đầu file, gói này hay build lỗi trên Python mới;
  inference không dùng shared memory nên thay bằng module rỗng khi không có.
Gọi apply() trước mọi lệnh import pcdet.

allow_missing_maps(): bộ data đã lọc (chỉ Singapore) có thể không kèm maps/*.png; NuScenes() của devkit 1.0.5
assert file bản đồ tồn tại ngay lúc khởi tạo. OpenPCDet và prelabel không dùng bản đồ, nên hoãn việc nạp ảnh
tới lúc thật sự cần (lúc đó mới báo thiếu file).
"""
import sys
import types


def apply() -> None:
    import numpy as np

    for name, typ in (("int", int), ("float", float), ("bool", bool), ("object", object)):
        if name not in np.__dict__:
            setattr(np, name, typ)
    try:
        import SharedArray  # noqa: F401
    except ImportError:
        sys.modules["SharedArray"] = types.ModuleType("SharedArray")


def allow_missing_maps() -> None:
    import nuscenes.nuscenes as nusc_mod

    orig = nusc_mod.MapMask
    if getattr(orig, "_prelabel_lazy", False):
        return

    class LazyMapMask:
        _prelabel_lazy = True

        def __init__(self, img_file, resolution=0.1):
            self._args = (img_file, resolution)
            self._real = None

        def __getattr__(self, name):
            # Chỉ chạy khi thuộc tính không có sẵn, tức là có code thật sự dùng bản đồ
            if self.__dict__.get("_real") is None:
                self.__dict__["_real"] = orig(*self.__dict__["_args"])
            return getattr(self.__dict__["_real"], name)

    nusc_mod.MapMask = LazyMapMask
