# Hướng dẫn chạy model CenterPoint trên Google Colab

Code viết ở máy và commit lên GitHub. Colab chỉ dùng để **kéo code về và chạy** bằng notebook
[`notebooks/colab_detect.ipynb`](notebooks/colab_detect.ipynb).

```
Máy của bạn ──push──▶ GitHub ──clone/pull──▶ Colab (GPU T4) ──ghi kết quả──▶ Google Drive
                                               ▲
                     Google Drive: dữ liệu mini + checkpoint
```

## Mục lục

1. [Chuẩn bị một lần](#1-chuẩn-bị-một-lần)
2. [Chạy notebook](#2-chạy-notebook)
3. [Đọc kết quả](#3-đọc-kết-quả)
4. [Chạy trên tập pilot](#4-chạy-trên-tập-pilot)
5. [Những lần sau](#5-những-lần-sau)
6. [Gặp lỗi](#6-gặp-lỗi)

---

## 1. Chuẩn bị một lần

### 1.1. Đẩy code lên GitHub

Notebook lấy code từ repo [G02-T015-Pre-label_cuboid_3D](https://github.com/hoanghaidang1233/G02-T015-Pre-label_cuboid_3D),
nên code phải có trên đó trước. Chạy từ thư mục gốc của repo:

```powershell
git add .
git commit -m "Model CenterPoint chạy trên Colab"
git push
```

Nếu đẩy lên nhánh khác `main`, nhớ tên nhánh để điền vào notebook (mục 2.1).

### 1.2. Đưa dữ liệu và checkpoint lên Google Drive

Tạo thư mục `MyDrive/A015/` trên Google Drive:

```
MyDrive/A015/
└── v1.0-mini.tgz      ← dữ liệu nuScenes mini (bạn tự đưa lên)
```

`checkpoints/centerpoint_voxel0075_nusc.pth` và `runs/` do notebook tự tạo.

| File | Lấy ở đâu |
|---|---|
| `v1.0-mini.tgz` (khoảng 4 GB) | Đăng nhập [nuscenes.org](https://www.nuscenes.org/nuscenes#download), đồng ý điều khoản → *Full dataset (v1.0)* → *Mini* |
| Checkpoint CenterPoint | **Không cần tải tay**: ô 4 tự tải từ Model Zoo của OpenPCDet vào `MyDrive/A015/checkpoints/`. Nếu tải tự động lỗi, xem [`checkpoints/README.md`](checkpoints/README.md) |

> Dữ liệu nuScenes chỉ được dùng phi thương mại. Không chia sẻ công khai thư mục `A015` trên Drive.

Muốn đổi vị trí trên Drive thì sửa cả `DRIVE` trong ô 1 của notebook lẫn `runs_dir` và `checkpoint`
trong [`configs/config.colab.yaml`](configs/config.colab.yaml).

### 1.3. Token GitHub (chỉ khi repo private)

Repo public thì bỏ qua bước này.

1. GitHub → *Settings* → *Developer settings* → *Personal access tokens* → *Fine-grained tokens* → *Generate new token*.
   Chọn đúng repo `G02-T015-Pre-label_cuboid_3D`, quyền *Contents: Read-only*.
2. Trên Colab, bấm biểu tượng 🔑 (*Secrets*) ở thanh bên trái → *Add new secret*:
   tên `GITHUB_TOKEN`, giá trị là token vừa tạo → bật *Notebook access*.

Notebook chỉ dùng token trong lệnh clone/pull, không lưu vào repo trên Colab.

---

## 2. Chạy notebook

### 2.1. Mở notebook

1. Vào [colab.research.google.com](https://colab.research.google.com) → *File* → *Upload notebook* →
   chọn `prelabel-cuboid/notebooks/colab_detect.ipynb`.
   Hoặc *File* → *Open notebook* → tab *GitHub* → dán link repo → chọn notebook (repo private thì tick *Include private repos*).
2. *Runtime* → *Change runtime type* → **T4 GPU** → *Save*.
3. Ở ô 1, sửa `BRANCH` nếu code không nằm ở nhánh `main`.

### 2.2. Chạy lần lượt từng ô

Bấm vào ô rồi `Shift + Enter`. Chạy xong ô trước mới chạy ô sau.

| Ô | Làm gì | Mất bao lâu | Đúng khi thấy |
|---|---|---|---|
| **1** | Gắn Google Drive, kiểm GPU | vài giây | Colab hỏi quyền Drive → cho phép; in ra `Tesla T4` |
| **2** | Clone code từ GitHub | vài giây | in ra commit mới nhất của bạn |
| **3** | Cài OpenPCDet, spconv, nuscenes-devkit; build CUDA ops | **5–10 phút** | dòng cuối: `OK \| pcdet ... \| spconv ... \| GPU Tesla T4` |
| **4** | Giải nén mini ra `/content`, tải checkpoint (lần đầu), tạo file infos | 2–4 phút | `Có: .../nuscenes_infos_10sweeps_train.pkl` và `..._val.pkl` |
| **5** | Kiểm môi trường (`prelabel detect-check`) | khoảng 10 giây | không có dòng `[FAIL]` |
| **6** | Chạy thử 1 keyframe | 1–2 phút | `"state": "done"`, in số hộp và các lớp phát hiện được |
| **7** | Chạy tập pilot | tuỳ số keyframe | xem [mục 4](#4-chạy-trên-tập-pilot) |

Ở ô 5, hai dòng `[WARN]` sau là bình thường khi mới bắt đầu:

- `checkpoint sha256 ... (chưa điền checkpoint_sha256)`: chép chuỗi sha256 này, dùng ở mục 4.
- `ngưỡng đã chốt ... chưa có mã QĐ`: chưa chốt ngưỡng, chỉ chạy được ô 6.

**Ô 6 chạy xong là đạt mốc "detector chạy được trên 1 keyframe mini" (hạn hết 1/12).**

---

## 3. Đọc kết quả

Mỗi lần chạy ghi vào `MyDrive/A015/runs/<run-id>/`. Ô 6 dùng `run-id` là `smoke`.

| File | Nội dung |
|---|---|
| `status.json` | Trạng thái (`running` / `done` / `failed`), lỗi nếu có, số hộp, thời gian inference (mean/median/p95), GPU |
| `preds_raw.json` | Mọi hộp model dự đoán (điểm ≥ 0.1, ngưỡng gốc của config) |
| `preds_filtered.json` | Chỉ hộp có điểm ≥ `score_thresh`: **file giao cho bước export CVAT** |
| `run_config.yaml` | Bản sao config của lần chạy |
| `detect.log` | Log chi tiết, kể cả thời gian từng frame |
| `threshold_sensitivity.csv` | Bảng precision/recall theo nhiều ngưỡng (chỉ có sau ô 7) |

Hộp ở hệ toạ độ LiDAR, kích thước theo thứ tự (dài, rộng, cao). Chi tiết: [`docs/CONVENTIONS.md`](docs/CONVENTIONS.md).

Ghi kết quả chạy thử vào bảng *Đã thử trên* trong [README.md](README.md): GPU, phiên bản torch và spconv
(in ở ô 3), thời gian median mỗi frame (trong `status.json`).

---

## 4. Chạy trên tập pilot

Cần đủ ba thứ trước khi chạy ô 7. Cả ba đều là sửa file trong repo, nên **sửa ở máy, push, rồi chạy lại ô 2 trên Colab**.

1. **`configs/pilot_split.json`**: người phụ trách chia tập commit vào repo. Mọi scene phải thuộc
   scene-0103, 0553, 0796, 0916; nếu có scene khác, lệnh `detect` sẽ từ chối chạy.
2. **Chốt ngưỡng `score_thresh` trước khi xem GT**: ghi quyết định vào `so-quyet-dinh.md` của repo A-015 (ví dụ `QĐ-012`),
   rồi điền vào [`configs/config.colab.yaml`](configs/config.colab.yaml):
   ```yaml
   score_thresh: 0.3
   score_thresh_decision: QĐ-012
   ```
3. **Ghim checkpoint**: chép chuỗi sha256 mà ô 5 in ra vào cùng file:
   ```yaml
   checkpoint_sha256: 3f9a...   # đủ 64 ký tự
   ```
   Điền cả vào bảng trong [`checkpoints/README.md`](checkpoints/README.md) để cả đội dùng đúng một file.

Sau đó chạy ô 7. Mỗi lần chạy nên đổi `RUN_ID` (`pilot-01`, `pilot-02`...) để không ghi đè kết quả cũ.
Gửi `preds_filtered.json` cho người làm export CVAT.

`detect-sensitivity` đọc GT, nên chỉ chạy được khi ngưỡng đã có mã QĐ. Bảng này chỉ để mô tả trong báo cáo,
**không dùng để chỉnh lại ngưỡng**.

---

## 5. Những lần sau

| Tình huống | Chạy lại |
|---|---|
| Sửa code ở máy và đã push | ô 2 (kéo code mới), rồi ô cần thử |
| Vẫn trong cùng phiên Colab | **không** cần chạy lại ô 3 và ô 4 |
| Phiên Colab mới (bị ngắt kết nối, để quá lâu, đổi runtime) | ô 1 → 5, rồi ô cần chạy |

Mỗi phiên mới, Colab xoá `/content` (code, thư viện đã cài, dữ liệu giải nén) nên phải cài lại.
Checkpoint và `runs/` nằm trên Drive nên vẫn còn.

Colab miễn phí giới hạn giờ dùng GPU mỗi ngày. Chạy xong thì *Runtime* → *Disconnect and delete runtime* để tiết kiệm.

---

## 6. Gặp lỗi

| Lỗi | Ở ô | Cách xử lý |
|---|---|---|
| `Chưa bật GPU` | 3 | *Runtime* → *Change runtime type* → T4 GPU, rồi chạy lại từ ô 1 |
| `Authentication failed` / `Repository not found` | 2 | Repo private: kiểm lại `GITHUB_TOKEN` (mục 1.3) và đã bật *Notebook access* |
| Không thấy commit mới vừa push | 2 | Kiểm `BRANCH` ở ô 1 có đúng nhánh đã push |
| Build lỗi, in ra 40 dòng log | 3 | Gửi 40 dòng đó cho người phụ trách. Log đầy đủ: `third_party/OpenPCDet/build.log` |
| `No such file ... v1.0-mini.tgz` | 4 | Kiểm tên và vị trí file trên Drive (mục 1.2) |
| `[FAIL] checkpoint` | 5 | Ô 4 không tải được checkpoint (Google Drive giới hạn lượt tải): tải tay theo [`checkpoints/README.md`](checkpoints/README.md) rồi đặt vào `MyDrive/A015/checkpoints/` |
| `Chưa chốt ngưỡng` | 7 | Làm bước 2 ở [mục 4](#4-chạy-trên-tập-pilot) |
| `Scene không thuộc split val` | 7 | `pilot_split.json` có scene của tập train. Báo người chia tập sửa |
| `sample_token ... không có trong infos mini` | 7 | `pilot_split.json` có token không thuộc v1.0-mini; nếu infos tạo dở thì chạy `!prelabel make-infos --config {CONFIG} --force` |
| `Checkpoint khác bản đã thống nhất` | 6, 7 | File checkpoint trên Drive khác file cả đội dùng: tải lại đúng file |
| `Checkpoint không khớp model_cfg: thiếu ... trọng số` | 6, 7 | Tải nhầm checkpoint (ví dụ bản voxel 0.1 hoặc PointPillar). Tải lại đúng dòng *voxel_size=0.075* |
| `CUDA out of memory` | 6, 7 | Hiếm gặp trên T4. Nếu gặp: chuyển sang CenterPoint-PointPillar (xem `checkpoints/README.md`) và ghi QĐ |
| Mất kết nối giữa chừng | bất kỳ | Chạy lại từ ô 1; kết quả đã ghi trên Drive vẫn còn |

Khi một lần chạy thất bại, lý do nằm trong `runs/<run-id>/status.json`, trường `error` và `traceback`.
Gửi kèm trường đó khi hỏi người khác.
