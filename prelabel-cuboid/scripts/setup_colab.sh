#!/usr/bin/env bash
# Cài OpenPCDet + spconv + nuscenes-devkit trên Google Colab (runtime GPU). Mất khoảng 5–10 phút do build CUDA ops.
# Chạy từ notebook: !bash scripts/setup_colab.sh   (chạy lại trong cùng phiên cũng an toàn)
set -euo pipefail
cd "$(dirname "$0")/.."

PCDET=third_party/OpenPCDet
PCDET_COMMIT=233f849829b6ac19afb8af8837a0246890908755   # giữ khớp với PCDET_COMMIT trong src/prelabel/detector/runinfo.py

python -c "import torch; assert torch.cuda.is_available(), 'Chưa bật GPU: Runtime > Change runtime type > GPU'"
command -v nvcc >/dev/null || { echo "Không thấy nvcc (CUDA toolkit) để build CUDA ops"; exit 1; }

# 1. Code OpenPCDet: lấy từ submodule; nếu repo chưa có submodule thì clone. Luôn về đúng commit đã ghim.
if [ ! -f "$PCDET/setup.py" ]; then
  git submodule update --init "$PCDET" 2>/dev/null || true
fi
if [ ! -f "$PCDET/setup.py" ]; then
  rm -rf "$PCDET"
  git clone -q https://github.com/open-mmlab/OpenPCDet.git "$PCDET"
fi
git -C "$PCDET" checkout -q -f "$PCDET_COMMIT"

# 2. Vá lúc build (không commit): API C++ cũ của PyTorch trong pcdet/ops, thay bằng API tương đương còn hỗ trợ
#    tensor.data<T>() -> tensor.data_ptr<T>(),  x.type().is_cuda() -> x.is_cuda()
find "$PCDET/pcdet/ops" \( -name '*.cpp' -o -name '*.cu' \) -print0 | xargs -0 sed -i \
  -e 's/\.data<\([A-Za-z_][A-Za-z0-9_:]*\)>()/.data_ptr<\1>()/g' \
  -e 's/\.type()\.is_cuda()/.is_cuda()/g'

# 3. spconv khớp CUDA của torch (vd 12.6 -> spconv-cu126); thử bản gần nhất nếu không có
CU=$(python -c "import torch; print(torch.version.cuda.replace('.', ''))")
python -c "import spconv" 2>/dev/null || pip install -q "spconv-cu${CU}" || pip install -q spconv-cu126 || pip install -q spconv-cu120

# 4. Phụ thuộc còn thiếu. Không cài lại numpy/numba/opencv có sẵn của Colab (tránh lệch phiên bản);
#    không cài SharedArray (chỉ dùng khi train/Waymo, prelabel.compat thay bằng module rỗng).
pip install -q easydict tensorboardX pyquaternion cachetools
python -c "import numba, skimage, cv2, sklearn, matplotlib" 2>/dev/null || pip install -q numba scikit-image opencv-python scikit-learn matplotlib

# 5. nuscenes-devkit đúng bản tài liệu OpenPCDet yêu cầu; --no-deps để không kéo jupyter/motmetrics
pip install -q --no-deps nuscenes-devkit==1.0.5

# 6. Build CUDA ops tại chỗ, chỉ cho kiến trúc GPU đang có (nhanh hơn), rồi thêm vào sys.path bằng file .pth
export TORCH_CUDA_ARCH_LIST=$(python -c "import torch; m, n = torch.cuda.get_device_capability(); print(f'{m}.{n}')")
echo "Build CUDA ops cho sm_${TORCH_CUDA_ARCH_LIST} (log: $PCDET/build.log) ..."
(cd "$PCDET" && python setup.py build_ext --inplace > build.log 2>&1) || { tail -40 "$PCDET/build.log"; exit 1; }
SITE=$(python -c "import site; print(site.getsitepackages()[0])")
echo "$(cd "$PCDET" && pwd)" > "$SITE/openpcdet.pth"

# 7. Gói prelabel
pip install -q -e ".[dev]"

python - <<'PY'
from prelabel.compat import apply; apply()
import torch, spconv, pcdet
from pcdet.ops.iou3d_nms import iou3d_nms_cuda  # noqa: F401
import nuscenes
print("OK | pcdet", pcdet.__version__, "| spconv", spconv.__version__, "| torch", torch.__version__,
      "| GPU", torch.cuda.get_device_name(0))
PY
