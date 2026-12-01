"""Vá tương thích để import OpenPCDet (commit 233f849) trên môi trường mới như Colab.

- numpy >= 1.24 đã bỏ np.int / np.float / np.bool mà một số file OpenPCDet còn dùng.
- pcdet/utils/common_utils.py import SharedArray ở đầu file, gói này hay build lỗi trên Python mới;
  inference không dùng shared memory nên thay bằng module rỗng khi không có.
Gọi apply() trước mọi lệnh import pcdet.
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
