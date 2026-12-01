# Prelabel-cuboid-3D

**Phạm vi thư mục này:** chỉ phần model — chạy CenterPoint (OpenPCDet) **đã train sẵn** trên nuScenes v1.0-mini
(đầy đủ hoặc đã lọc; bộ của đội là `nuscenes_vn_filtered.zip`, chỉ Singapore: 6 scene, 241 keyframe) để sinh
nhãn nháp cuboid 3D. **Chỉ inference, không train** (lý do: [HUONG-DAN-COLAB.md, mục H](HUONG-DAN-COLAB.md#h-vì-sao-không-train)).
Chia tập pilot, đưa lên CVAT, round-trip, đánh giá là việc của người khác;
thư mục này chỉ nhận `pilot_split.json` vào và giao `preds_filtered.json` ra.

**Chạy trên Google Colab từng bước: xem [HUONG-DAN-COLAB.md](HUONG-DAN-COLAB.md).**

## Cấu trúc

```
prelabel-cuboid/
├── README.md
├── pyproject.toml              ← gói `prelabel`, lệnh `prelabel ...`
├── configs/
│   ├── config.colab.yaml       ← config dùng trên Colab (đường dẫn Drive + /content)
│   ├── config.yaml             ← như trên, cho máy Linux có GPU tự cài
│   └── pilot_split.json        ← đầu vào, người khác giao (danh sách keyframe pilot)
├── docs/CONVENTIONS.md         ← hệ toạ độ và định dạng file đầu ra của model
├── src/prelabel/
│   ├── cli.py                  ← lệnh detect-check, make-infos, detect, detect-sensitivity
│   ├── config.py               ← pydantic kiểm config.yaml
│   ├── compat.py               ← vá numpy mới / SharedArray để import OpenPCDet trên Colab
│   └── detector/
│       ├── env_check.py        ← kiểm môi trường, dữ liệu, checkpoint
│       ├── infos.py            ← tạo infos .pkl cho v1.0-mini
│       ├── infer.py            ← chạy CenterPoint → preds_raw.json, preds_filtered.json
│       ├── runinfo.py          ← chốt chặn (scene val, ngưỡng đã chốt), status.json, thống kê thời gian
│       ├── filter.py           ← lọc theo ngưỡng chung
│       ├── sensitivity.py      ← bảng nhạy cảm ngưỡng (mô tả)
│       └── schema.py           ← định dạng hộp xuất ra
├── notebooks/colab_detect.ipynb ← chạy trên Colab: kéo code, cài, tạo infos, detect
├── scripts/setup_colab.sh      ← cài OpenPCDet + spconv + nuscenes-devkit trên Colab
├── tests/                      ← pytest, không cần GPU (luồng detect chạy với pcdet giả lập); CI: .github/workflows/prelabel-tests.yml
├── data/          (gitignore)  ← nuScenes v1.0-mini
├── checkpoints/   (gitignore)  ← checkpoint CenterPoint
├── third_party/OpenPCDet/ (gitignore) ← setup_colab.sh clone về, ghim commit 233f849
└── runs/          (gitignore)  ← runs/<id>/ kết quả mỗi lần chạy
```

## Workflow phần model (theo canvas, node `detect`)

| Khi | Việc | Lệnh / file | Xong khi |
|---|---|---|---|
| 30/11–1/12 | Cài OpenPCDet, spconv, devkit trên Colab | notebook ô 1–3 | `detect-check` hết FAIL phần thư viện |
| 30/11–1/12 | Đưa bộ data lên Drive (`DATA` ở ô 1); giải nén, tải checkpoint, tạo infos | notebook ô 4 | `detect-check` hết FAIL |
| **hết 1/12** | Chạy thử 1 keyframe mini | `prelabel detect --run-id smoke --all-mini --limit 1` | có `runs/smoke/preds_raw.json`, số hộp hợp lý |
| 2/12 | Chốt `score_thresh` **trước khi xem GT**, ghi QĐ | `so-quyet-dinh.md` (repo A-015) → `score_thresh_decision` | config có mã QĐ |
| 2/12 | Ghim checkpoint cho cả đội | `checkpoint_sha256` trong config | `detect-check` OK sha256 |
| 2/12 | File mẫu cho người làm export CVAT (scene-0061, không phải pilot) | notebook ô 6b: `prelabel detect --run-id sample-0061 --all-mini --limit 39` | đã gửi `runs/sample-0061/preds_filtered.json` + `docs/CONVENTIONS.md` |
| 2–6/12 | Chạy trên tập pilot (khi có `pilot_split.json`) | `prelabel detect --run-id pilot-01` | `status.json` → `detect: done`; giao `preds_filtered.json` |
| 2–6/12 | Bảng nhạy cảm ngưỡng (mô tả) | `prelabel detect-sensitivity --run-id pilot-01` | `threshold_sensitivity.csv` |
| **mốc 6/12** | Inference chạy xong trên tập pilot | | |

`detect` tự chặn khi: scene không thuộc val chính thức, ngưỡng chưa có mã QĐ (trừ `--all-mini`),
checkpoint khác `checkpoint_sha256`, checkpoint thiếu trọng số so với `model_cfg`, không có GPU CUDA.
`detect-sensitivity` đọc GT nên chỉ chạy khi ngưỡng đã có mã QĐ.

Kết quả lặp lại được: config gốc bật `shuffle_points` khi test (giữ tối đa 10 điểm/voxel), nên mỗi keyframe
được seed theo `seed` + `sample_token`; chạy lại, đổi `--limit` hay thứ tự đều ra cùng kết quả cho frame đó.

## Chạy trên Google Colab

Code viết và commit ở repo; chạy bằng [notebooks/colab_detect.ipynb](notebooks/colab_detect.ipynb)
(trên Colab: File → Open notebook → tab GitHub; từng bước cho người mới: [HUONG-DAN-COLAB.md](HUONG-DAN-COLAB.md)). Vòng làm việc: sửa code → push → chạy lại ô 2 (lấy code mới) → chạy lại lệnh.

| Ở đâu | Có gì | Ghi chú |
|---|---|---|
| Google Drive `MyDrive/A015/` | bộ data (`DATA`: `.zip` / `.tgz` / thư mục), `checkpoints/`, `runs/` | còn lại giữa các phiên Colab |
| `/content/data/nuscenes/v1.0-mini` | dữ liệu giải nén + infos .pkl | mất khi hết phiên, notebook tạo lại (2–4 phút) |
| `/content/G02-T015-Pre-label_cuboid_3D` | code clone từ GitHub; OpenPCDet clone vào `third_party/` | mất khi hết phiên |

`scripts/setup_colab.sh` (5–10 phút mỗi phiên): chọn `spconv-cu<CUDA của torch>`, cài `nuscenes-devkit==1.0.5`
(`--no-deps`), không cài lại numpy/numba có sẵn của Colab, build CUDA ops của OpenPCDet cho đúng GPU đang có.
Lúc build, script thay `tensor.data<T>()` → `data_ptr<T>()` và `x.type().is_cuda()` → `x.is_cuda()` trong `pcdet/ops`
(API C++ cũ của PyTorch); chỉ sửa bản trên Colab, không commit. Không cài `SharedArray` (chỉ dùng khi train);
`prelabel.compat` thay bằng module rỗng và vá `np.int/np.float/np.bool` mà numpy mới đã bỏ.
Torch ≥ 2.6 mặc định `torch.load(weights_only=True)`; code nạp checkpoint với `weights_only=False` chỉ cho file checkpoint
đã cấu hình (kiểm sha256 nếu đã điền).

GPU T4 của Colab có 15 GB VRAM, đủ cho CenterPoint voxel 0.075, 10 sweep, batch 1.
Thời gian inference đo trên T4 phải ghi rõ là T4 khi báo cáo.

## Đầu vào / đầu ra

- Vào: nuScenes v1.0-mini (`data.nusc_root` trong config), `configs/pilot_split.json`, checkpoint.
- Ra (`runs/<id>/`): `preds_raw.json`, `preds_filtered.json`, `run_config.yaml`, `detect.log`,
  `status.json` (trạng thái, số hộp, thời gian inference mean/median/p95), `threshold_sensitivity.csv`.
  Định dạng: [docs/CONVENTIONS.md](docs/CONVENTIONS.md).

## Nguyên tắc

- Chỉ inference với checkpoint có sẵn, giữ nguyên config gốc (số sweep, voxel size, NMS); các giá trị này
  được ghi vào `meta.original_cfg` để người duyệt kiểm. Không train lại, không fine-tune: mini quá ít
  (10 scene, bộ của đội 6), và mọi scene ngoài 0103, 0553, 0796, 0916 đã nằm trong tập train của checkpoint.
- `score_thresh` chốt **trước khi xem GT**. Bảng nhạy cảm chỉ để mô tả, không dùng để chỉnh lại ngưỡng.
- Mọi scene pilot phải thuộc split val chính thức: scene-0103, 0553, 0796, 0916 (tra trong metadata gốc
  `sample.json`/`scene.json`, không tin trường `scene` trong `pilot_split.json`). Bộ data chỉ Singapore
  còn 2 scene val: **scene-0796, scene-0916** (81 keyframe); 0103, 0553 ở Boston đã bị lọc.
- Thời gian inference: bỏ frame khởi động CUDA, đo có `torch.cuda.synchronize()`; ghi kèm tên GPU (`meta.gpu`).

## Đã thử trên

| Máy | GPU | torch / CUDA | spconv | OpenPCDet | ms/frame (median) |
|---|---|---|---|---|---|
| Colab | T4 | *(điền)* | *(điền)* | 233f849 | |

## Giới hạn

- Checkpoint huấn luyện trên nuScenes train; kết quả trên các scene val mini (bộ của đội: chỉ 0796, 0916,
  đều ở Singapore) không đại diện cho dữ liệu khác.
- GT nuScenes có vật thể gần như không có điểm LiDAR; đã lọc `num_lidar_pts >= 1`, tầm 50 m.

## Người viết

Model CenterPoint: @
