"""prelabel.compat phải cho phép import code cũ dùng np.int và SharedArray."""
import sys

import numpy as np

from prelabel.compat import apply


def test_numpy_aliases_and_sharedarray_stub():
    apply()
    assert np.int is int or np.dtype(np.int).kind == "i"
    assert np.zeros(2, dtype=np.bool).dtype == bool
    import SharedArray  # noqa: F401  (có thật hoặc module rỗng)
    assert "SharedArray" in sys.modules
