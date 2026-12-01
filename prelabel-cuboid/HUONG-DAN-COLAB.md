# Hướng dẫn chạy model CenterPoint trên Google Colab

Hướng dẫn này dành cho người **chưa từng dùng Colab hay OpenPCDet**. Làm đúng thứ tự từ trên xuống là chạy được.

**Bạn sẽ làm gì:** mở một notebook trên Google Colab, bấm chạy từng ô. Notebook tự cài thư viện, chép
bộ data từ Drive của bạn, tải model CenterPoint đã train sẵn, rồi cho model tìm các vật thể (xe, người, cọc giao thông...)
trong đám mây điểm LiDAR và vẽ hộp 3D (cuboid) quanh chúng.

**Kết quả:** file `preds_filtered.json` chứa các hộp 3D (nhãn nháp), giao cho bước đưa lên CVAT.

**Thời gian:** lần đầu khoảng 25–35 phút (phần lớn là chờ cài và giải nén). Những lần sau khoảng 15 phút.

> **Notebook này không train model.** Nó dùng model CenterPoint đã được OpenPCDet train sẵn trên nuScenes
> (file *checkpoint*) và chỉ **chạy** model (inference) để tạo nhãn nháp. Đây là phạm vi đội đã chốt với mentor.
> Lý do và những gì được phép chỉnh: [mục H](#h-vì-sao-không-train).

## Mục lục

- [0. Vài từ cần biết](#0-vài-từ-cần-biết)
- [A. Chuẩn bị (làm một lần)](#a-chuẩn-bị-làm-một-lần)
- [B. Chạy lần đầu](#b-chạy-lần-đầu)
- [C. Đọc kết quả](#c-đọc-kết-quả)
- [D. Chạy trên tập pilot](#d-chạy-trên-tập-pilot)
- [E. Những lần sau](#e-những-lần-sau)
- [F. Dành cho người sửa code](#f-dành-cho-người-sửa-code)
- [G. Gặp lỗi](#g-gặp-lỗi)
- [H. Vì sao không train](#h-vì-sao-không-train)

---

## 0. Vài từ cần biết

| Từ | Nghĩa |
|---|---|
| **Colab** | Google Colaboratory: chạy Python trên máy của Google, có GPU miễn phí, dùng qua trình duyệt |
| **Notebook, ô (cell)** | Notebook là file `.ipynb` gồm nhiều ô. Ô code có nút ▶ ở bên trái; bấm là chạy ô đó |
| **Runtime, phiên** | Máy ảo Colab cấp cho bạn. Hết phiên (đóng tab lâu, mất mạng, hết giờ) thì mọi thứ trong `/content` bị xoá |
| **GPU T4** | Card đồ hoạ Colab cho dùng miễn phí. Model này **bắt buộc** cần GPU |
| **Google Drive** | Nơi lưu lâu dài: dữ liệu, checkpoint và kết quả để trên Drive thì hết phiên vẫn còn |
| **nuScenes v1.0-mini** | Bộ dữ liệu xe tự lái thu nhỏ: 10 đoạn đường (scene), mỗi đoạn 20 giây, có LiDAR và nhãn gốc. Đội dùng bản đã lọc **chỉ Singapore** (`nuscenes_vn_filtered.zip`, 6 scene), xem [mục A0](#a0-bộ-data-của-đội) |
| **Keyframe** | Một khung hình đã có nhãn gốc, 2 khung mỗi giây (khoảng 40 khung mỗi scene) |
| **CenterPoint, OpenPCDet** | CenterPoint là model phát hiện vật thể 3D từ LiDAR; OpenPCDet là thư viện chạy model đó |
| **Checkpoint** | File trọng số của model đã train xong (`.pth`). Đội dùng bản có sẵn, không train lại. Chi tiết: [`checkpoints/README.md`](checkpoints/README.md) |
| **Ngưỡng (`score_thresh`)** | Mỗi hộp model đoán có điểm tin cậy 0–1. Chỉ giữ hộp có điểm ≥ ngưỡng |
| **GT (ground truth)** | Nhãn gốc của nuScenes, dùng làm đáp án để chấm |
| **run-id** | Tên bạn đặt cho mỗi lần chạy; kết quả nằm trong thư mục `runs/<run-id>/` trên Drive |

---

## A. Chuẩn bị (làm một lần)

### A0. Bộ data của đội

Đội **không** dùng nguyên bộ v1.0-mini mà dùng bản đã lọc `nuscenes_vn_filtered.zip`: giữ nguyên cấu trúc
v1.0-mini nhưng **chỉ còn file của 6 scene ở Singapore**, bỏ 4 scene ở Boston. Thư mục `maps/` để trống
(model không cần bản đồ).

| Scene | Nơi | Keyframe | Model đã thấy khi train? | Dùng cho |
|---|---|---|---|---|
| **scene-0796** | Singapore, Queenstown | 40 | **Chưa** (thuộc tập val) | **Tập pilot** |
| **scene-0916** | Singapore, Queenstown | 41 | **Chưa** (thuộc tập val) | **Tập pilot** |
| scene-0061 | Singapore, One North | 39 | Rồi | Chạy thử, gán tay thử để bấm giờ |
| scene-1077 | Singapore, Holland Village (đêm) | 41 | Rồi | Chạy thử |
| scene-1094 | Singapore, Holland Village (đêm, sau mưa) | 40 | Rồi | Chạy thử |
| scene-1100 | Singapore, Holland Village (đêm) | 40 | Rồi | Chạy thử |

Checkpoint được train trên tập *train* của nuScenes. Chạy trên scene model đã thấy sẽ ra nhãn nháp tốt
giả tạo, nên **tập pilot chỉ được lấy từ scene-0796 và scene-0916** (tổng 81 keyframe). Hai scene val còn lại
của mini (0103, 0553) ở Boston nên không có trong bộ data này. Lệnh chạy pilot tự từ chối scene khác.

Trong zip có sẵn hai file `nuscenes_infos_10sweeps_*.pkl`, nhưng chúng **không đúng định dạng OpenPCDet**
(hộp GT chỉ có 7 cột, thứ tự kích thước khác). Ô 4 tự phát hiện và tạo lại, bạn không cần làm gì.

#### Dùng bộ data khác (của người khác)

Notebook nhận **mọi bộ nuScenes v1.0-mini**, đầy đủ hay đã lọc bớt scene, miễn là đủ:

| Cần có | Ghi chú |
|---|---|
| `v1.0-mini/*.json` (metadata: `sample.json`, `scene.json`, `sample_data.json`, `sample_annotation.json`...) | Bắt buộc. Có thể vẫn liệt kê cả scene đã bị lọc, không sao |
| `samples/LIDAR_TOP/*.pcd.bin` của các scene muốn chạy | Bắt buộc |
| `sweeps/LIDAR_TOP/*.pcd.bin` của các scene đó | Bắt buộc: CenterPoint gộp 10 lần quét LiDAR mỗi khung |
| Ảnh camera, RADAR, `maps/` | Không bắt buộc: model chỉ dùng LiDAR |

Đóng gói thành `.zip`, `.tgz` / `.tar.gz` / `.tar`, hoặc để nguyên thư mục trên Drive đều được; bọc thêm thư mục
ngoài cũng được. Điền tên vào `DATA` ở ô 1. Ô 4 tự tìm thư mục chứa `v1.0-mini/sample.json`, chỉ dùng scene có
file LiDAR, và tạo lại file infos nếu cần.

**Không dùng được:** bản v1.0-trainval / v1.0-test (code chỉ hỗ trợ mini), hoặc dữ liệu không theo cấu trúc nuScenes.

Bộ data khác thì danh sách scene dùng làm pilot cũng khác. Chạy ô 5, đọc dòng **`scene val có dữ liệu`**: tập pilot
chỉ được lấy từ các scene in ở dòng đó (trong mini, chỉ 0103, 0553, 0796, 0916 là scene model chưa thấy khi train).

### A1. Lưu ý về dữ liệu

Đội đã tải sẵn data, bạn **không cần** tải gì từ trang nuScenes. Chỉ cần nhớ: data lấy từ nuScenes nên chỉ dùng
**phi thương mại**.

> **Không** chia sẻ công khai dữ liệu, checkpoint hay thư mục `A015` trên Drive; không đưa chúng lên GitHub.
> Chỉ chia sẻ bộ data riêng cho người làm model, chuyển đổi CVAT và đánh giá. **Annotator và reviewer không nhận
> bộ data**: trong đó có nhãn gốc (GT), mà theo thiết kế thí nghiệm họ không được thấy GT. Họ chỉ làm việc trên CVAT.

### A2. Đưa bộ data lên Google Drive (cần trống khoảng 4 GB)

**Người phụ trách data, nếu chưa có file zip:** trên máy, mở thư mục cha của thư mục `nuscenes`
(thư mục `nuscenes` chứa `v1.0-mini/`, bên trong có `samples/`, `sweeps/`, `v1.0-mini/`) → chuột phải vào
`nuscenes` → *Compress to ZIP file* (*Nén thành tệp ZIP*) → đổi tên thành `nuscenes_vn_filtered.zip`
(khoảng 3,3 GB). Zip bọc thêm thư mục ngoài cũng được: ô 4 tự tìm thư mục chứa `v1.0-mini/sample.json`.

**Người chạy notebook:**

1. Mở [drive.google.com](https://drive.google.com) → *My Drive* → *New* → *New folder* → đặt tên đúng `A015`.
2. Lấy bộ data (của đội là `nuscenes_vn_filtered.zip`) từ người phụ trách data, đặt vào thư mục `A015`:
   - Nếu được chia sẻ qua Google Drive: mở link → chuột phải vào file → *Make a copy* (*Tạo bản sao*) →
     bản sao nằm trong *My Drive*; kéo nó vào thư mục `A015` và bỏ chữ *Copy of* / *Bản sao của* trong tên.
   - Nếu có file trên máy: mở thư mục `A015` trên Drive rồi kéo thả file vào. Chờ tải lên xong (góc dưới phải báo *Upload complete*).

Sau lần chạy đầu, Drive của bạn sẽ có:

```
MyDrive/A015/
├── nuscenes_vn_filtered.zip                    ← bộ data (bạn đưa lên; tên khác thì sửa DATA ở ô 1)
├── checkpoints/centerpoint_voxel0075_nusc.pth  ← model đã train (ô 4 tự tải, khoảng 34 MB)
└── runs/                                       ← kết quả mỗi lần chạy
```

Tên thư mục hoặc tên bộ data khác đi: sửa `DRIVE` / `DATA` ở ô 1 cho khớp.

### A3. Quyền đọc repo GitHub (chỉ khi repo private)

Notebook lấy code từ repo [G02-T015-Pre-label_cuboid_3D](https://github.com/hoanghaidang1233/G02-T015-Pre-label_cuboid_3D).
Mở link đó khi **chưa đăng nhập** GitHub: xem được là repo public, **bỏ qua bước này**.

Nếu repo private:

1. Nhờ chủ repo thêm bạn vào repo (*Settings* → *Collaborators*), rồi chấp nhận lời mời trong email.
2. Trên GitHub của bạn: ảnh đại diện → *Settings* → *Developer settings* → *Personal access tokens* →
   *Fine-grained tokens* → *Generate new token*.
   - *Repository access*: *Only select repositories* → chọn `G02-T015-Pre-label_cuboid_3D`.
   - *Permissions* → *Contents*: *Read-only*.
   - Bấm *Generate token*, **chép token ngay** (chỉ hiện một lần).
3. Trên Colab (sau khi mở notebook ở bước B1): bấm biểu tượng 🔑 *Secrets* ở thanh bên trái →
   *Add new secret* → *Name*: `GITHUB_TOKEN`, *Value*: dán token → bật công tắc *Notebook access*.

Token chỉ dùng lúc tải code, không bị lưu vào repo.

---

## B. Chạy lần đầu

### B1. Mở notebook và bật GPU

1. Vào [colab.research.google.com](https://colab.research.google.com), đăng nhập Google.
2. *File* → *Open notebook* → tab **GitHub** → dán `https://github.com/hoanghaidang1233/G02-T015-Pre-label_cuboid_3D`
   → Enter → chọn `prelabel-cuboid/notebooks/colab_detect.ipynb`.
   - Repo private: tick *Include private repos* và cho Colab quyền truy cập GitHub khi được hỏi.
   - Cách khác: tải file `colab_detect.ipynb` về máy, rồi *File* → *Upload notebook*.
3. **Bật GPU:** menu *Runtime* → *Change runtime type* → *Hardware accelerator*: **T4 GPU** → *Save*.
4. *File* → *Save a copy in Drive* để lưu bản của riêng bạn (bản mở từ GitHub không lưu được thay đổi).

### B2. Chạy từng ô, theo đúng thứ tự

Cách chạy một ô: bấm vào ô rồi nhấn `Shift + Enter` (hoặc bấm nút ▶). Khi ô đang chạy, nút ▶ quay vòng;
chạy xong có dấu ✓ xanh bên trái. **Chờ ô trước xong mới chạy ô sau.**

Đừng chạy *Runtime → Run all*: ô 1 cần bạn bấm cho phép Drive, và nếu một ô lỗi thì các ô sau sẽ lỗi theo.

---

#### Ô 1 — Kết nối Google Drive, kiểm GPU (vài giây)

- Colab hiện hộp *Permit this notebook to access your Google Drive files?* → *Connect to Google Drive* →
  chọn tài khoản → *Allow* (cho phép hết các quyền được hỏi).
- **Đúng khi:** dòng cuối có `Tesla T4`.
- Nếu báo `nvidia-smi: not found` hoặc không có dòng GPU: chưa bật GPU, làm lại bước B1.3 rồi chạy lại ô 1.

Ô này có ba tham số, thường **giữ nguyên**:

| Tham số | Mặc định | Khi nào sửa |
|---|---|---|
| `BRANCH` | `"main"` | Người phụ trách bảo chạy nhánh khác |
| `DRIVE` | `"/content/drive/MyDrive/A015"` | Bạn đặt thư mục trên Drive tên khác `A015` |
| `DATA` | `"nuscenes_vn_filtered.zip"` | Bộ data của bạn tên khác (file `.zip` / `.tgz` / `.tar` hoặc tên thư mục trong `A015`) |

Sửa tham số thì chạy lại ô 1.

#### Ô 2 — Tải code từ GitHub (vài giây)

- **Đúng khi:** in ra một dòng dạng `7fd591f Model CenterPoint ...` (commit mới nhất của repo).
- Lỗi `Authentication failed` / `Repository not found`: repo private mà chưa làm bước A3.

#### Ô 3 — Cài thư viện (5–10 phút, lâu nhất)

Cài OpenPCDet, spconv, nuscenes-devkit và biên dịch phần chạy trên GPU. Trong lúc chờ, có thể thấy nhiều dòng
chữ chạy qua hoặc im lặng vài phút: **bình thường, đừng bấm dừng**.

- **Đúng khi:** dòng cuối dạng
  ```
  OK | pcdet 0.6.0+... | spconv 2.3.x | torch 2.x | GPU Tesla T4
  ```
- Nếu in ra khoảng 40 dòng log rồi dừng: biên dịch lỗi. Chụp lại 40 dòng đó gửi người phụ trách.

#### Ô 4 — Giải nén data, tải checkpoint, chuẩn bị dữ liệu (khoảng 5–8 phút mỗi phiên)

Ô này làm ba việc:

1. Chép và giải nén bộ data (`DATA`) từ Drive ra ổ `/content` của Colab (đọc nhanh hơn đọc thẳng từ Drive).
   Đổi `DATA` ở ô 1 thì ô 4 tự chép lại bộ mới.
2. Chưa có checkpoint thì tải từ OpenPCDet về `MyDrive/A015/checkpoints/` (chỉ lần đầu).
3. Tạo file *infos* (danh sách keyframe và nhãn gốc mà OpenPCDet cần). Với bộ của đội (infos có sẵn sai định
   dạng), lần đầu sẽ thấy dòng `File infos có sẵn không đúng định dạng OpenPCDet: tạo lại.` cùng nhiều dòng
   tiến độ: **bình thường**.

- **Đúng khi:** `ls` in ra các mục `maps  samples  sweeps  v1.0-mini`, có dòng `checkpoint: ... OK`, có hai dòng
  `total scene num: 10` và `exist scene num: N` (bộ của đội: N = 6 scene Singapore; mini đầy đủ: N = 10), và hai dòng cuối:
  ```
  Có: /content/data/nuscenes/v1.0-mini/nuscenes_infos_10sweeps_train.pkl
  Có: /content/data/nuscenes/v1.0-mini/nuscenes_infos_10sweeps_val.pkl
  ```
- `Không thấy .../<DATA>`: bộ data chưa nằm đúng `MyDrive/A015/` hoặc `DATA` ở ô 1 sai tên (làm lại bước A2).
- Trong cùng phiên, chạy lại ô 4 sẽ không giải nén lại (dữ liệu đã có trong `/content`).
- `checkpoint: ... CHƯA CÓ`: Google Drive chặn lượt tải. Tải tay theo [`checkpoints/README.md`](checkpoints/README.md) (bước 2), rồi chạy lại ô 4.

#### Ô 5 — Kiểm tra môi trường (khoảng 10 giây)

In một bảng, mỗi dòng bắt đầu bằng `[OK  ]`, `[WARN]` hoặc `[FAIL]`.

- **Đúng khi:** không có dòng `[FAIL]` nào, và có dòng
  ```
  [OK  ] scene val có dữ liệu scene-0796, scene-0916 (6/10 scene có file LiDAR); ...
  ```
  (Bộ của đội in 6/10 là đúng: 4 scene Boston đã bị lọc. Bộ data khác thì danh sách scene khác, xem mục A0.)
- Ba dòng `[WARN]` sau là **bình thường** khi mới bắt đầu, cứ đi tiếp:

  | Dòng `[WARN]` | Ý nghĩa | Ai xử lý, khi nào |
  |---|---|---|
  | `checkpoint sha256 ... (chưa điền checkpoint_sha256)` | Chưa ghim checkpoint cho cả đội | Người phụ trách, ở mục D |
  | `pilot_split.json` | Chưa có danh sách keyframe của tập pilot | Người chia tập, ở mục D |
  | `ngưỡng đã chốt ... chưa có mã QĐ` | Chưa chốt ngưỡng, nên chỉ chạy thử được (ô 6) | Người phụ trách, ở mục D |

#### Ô 6 — Chạy thử trên 1 keyframe (1–2 phút)

Kiểm tra toàn bộ cài đặt: nạp model, chạy trên keyframe đầu tiên của bộ data (thuộc scene-0061, scene model
đã thấy khi train, nên chỉ dùng để thử cài đặt, không dùng làm kết quả).

- **Đúng khi:** in ra `"state": "done"`, rồi hai dòng dạng
  ```
  scene-0061 ca9a282c... 120 box thô; 85.3 ms
  score >= 0.3: Counter({'car': 12, 'pedestrian': 5, 'barrier': 4, ...})
  ```
  Có vài chục hộp, nhiều nhất là `car`: model chạy đúng.
- Lỗi: ô in `Chạy lỗi: ...`. Tra lỗi đó ở [mục G](#g-gặp-lỗi).

**Chạy xong ô 6 là đạt mốc "detector chạy được trên 1 keyframe mini".**

#### Ô 6b — File mẫu cho người làm export CVAT (tuỳ chọn, 2–3 phút)

Chạy model trên 39 keyframe của **scene-0061** để người làm export CVAT có file `preds_filtered.json` thật,
dựng bộ chuyển đổi sớm mà không phải chờ tập pilot. scene-0061 là scene model đã thấy khi train, không thuộc
tập pilot, nên kết quả chỉ để thử định dạng, **không dùng làm số liệu**.

- **Đúng khi:** in ra `39 khung: {'scene-0061': 39} | tổng ... hộp`, rồi dòng
  `Gửi file này cho người làm export CVAT: .../runs/sample-0061/preds_filtered.json`.
- Tải file đó từ `MyDrive/A015/runs/sample-0061/` trên Drive, gửi kèm [`docs/CONVENTIONS.md`](docs/CONVENTIONS.md)
  (hệ toạ độ, thứ tự kích thước, góc quay).
- Nếu ô báo `Có khung ngoài scene-0061`: **không gửi file**, báo người phụ trách (nghĩa là thứ tự keyframe
  trong infos khác dự kiến, cần sửa `--limit`).
- Chỉ cần chạy một lần; người làm export đã có file thì bỏ qua ô này.

#### Ô 7 — Chạy trên tập pilot

Chưa chạy được ở lần đầu: cần làm xong [mục D](#d-chạy-trên-tập-pilot) trước.

---

## C. Đọc kết quả

Mỗi lần chạy ghi vào `MyDrive/A015/runs/<run-id>/` (ô 6 dùng run-id `smoke`). Xem bằng
[drive.google.com](https://drive.google.com), hoặc trên Colab: biểu tượng 📁 ở thanh bên trái → `drive/MyDrive/A015/runs`.

| File | Nội dung |
|---|---|
| `status.json` | Chạy xong chưa (`running` / `done` / `failed`), lỗi nếu có, số hộp, thời gian mỗi khung (mean/median/p95), tên GPU |
| `preds_raw.json` | Mọi hộp model đoán (điểm ≥ 0.1, ngưỡng mặc định của model) |
| `preds_filtered.json` | Chỉ hộp có điểm ≥ `score_thresh`. **Đây là file giao cho bước export CVAT** |
| `run_config.yaml` | Bản sao config của lần chạy |
| `detect.log` | Log chi tiết, có thời gian từng khung |
| `threshold_sensitivity.csv` | Bảng precision/recall theo nhiều ngưỡng (chỉ có sau ô 7) |

Mỗi hộp gồm `label` (lớp), `score` (điểm tin cậy), `center` (tâm x, y, z, mét), `size` (dài, rộng, cao),
`yaw` (góc quay, radian). Toạ độ theo cảm biến LiDAR trên nóc xe: x hướng trước, y sang trái, z lên trên.
Chi tiết: [`docs/CONVENTIONS.md`](docs/CONVENTIONS.md).

Sau lần chạy thử đầu tiên, báo người phụ trách điền bảng *Đã thử trên* trong [README.md](README.md):
GPU, phiên bản torch và spconv (in ở ô 3), thời gian median mỗi khung (trong `status.json`, mục `infer_ms`).

---

## D. Chạy trên tập pilot

Ô 7 chỉ chạy khi đủ **ba điều kiện** sau. Cả ba là sửa file trong repo, do người phụ trách làm
(xem [mục F](#f-dành-cho-người-sửa-code) để biết cách sửa và đưa lên GitHub).

1. **Có `configs/pilot_split.json`**: danh sách keyframe của tập pilot, do người chia tập commit.
   Với bộ data của đội, mọi keyframe phải thuộc **scene-0796 hoặc scene-0916** (hai scene model **chưa thấy**
   khi train, xem [mục A0](#a0-bộ-data-của-đội)). Có scene khác thì ô 7 từ chối chạy.
2. **Chốt ngưỡng `score_thresh` trước khi xem GT**: ghi quyết định vào sổ quyết định của đội
   (`so-quyet-dinh.md`, repo A-015, ví dụ `QĐ-012`), rồi điền vào [`configs/config.colab.yaml`](configs/config.colab.yaml):
   ```yaml
   score_thresh: 0.3
   score_thresh_decision: QĐ-012
   ```
3. **Ghim checkpoint**: làm theo bước 3 trong [`checkpoints/README.md`](checkpoints/README.md)
   (chép sha256 mà ô 5 in ra vào `checkpoint_sha256`).

Sau khi ba thứ đã lên GitHub: trên Colab chạy lại **ô 2** (lấy code mới), **ô 5** (phải hết 3 dòng `[WARN]` ở trên),
rồi **ô 7**.

- Mỗi lần chạy đổi `RUN_ID` trong ô 7 (`pilot-01`, `pilot-02`...) để không ghi đè kết quả cũ.
- Xong thì gửi `preds_filtered.json` cho người làm export CVAT.
- Ô 7 cũng tạo `threshold_sensitivity.csv`. Bảng này đọc GT nên **chỉ để mô tả trong báo cáo,
  không dùng để chỉnh lại ngưỡng** (ngưỡng đã chốt trước khi xem GT).

---

## E. Những lần sau

| Tình huống | Chạy lại |
|---|---|
| Vẫn trong cùng phiên Colab (chưa bị ngắt) | chỉ ô cần chạy; **không** cần ô 3, ô 4 |
| Phiên mới (đóng tab lâu, mất mạng, mở lại hôm sau) | ô 1 → 5, rồi ô cần chạy |
| Người phụ trách vừa sửa code hoặc config trên GitHub | ô 2 (lấy code mới), rồi ô cần chạy |

Hết phiên, Colab xoá `/content`: code, thư viện, dữ liệu đã giải nén. Vì vậy phiên mới phải chạy lại ô 3, ô 4
(bộ data và checkpoint vẫn nằm trên Drive nên không phải tải lại). Kết quả trong `runs/` vẫn còn trên Drive.

Colab miễn phí giới hạn số giờ dùng GPU mỗi ngày. Chạy xong thì *Runtime* → *Disconnect and delete runtime*.
Nếu bị báo hết quota GPU, chờ đến hôm sau hoặc dùng tài khoản Google khác.

---

## F. Dành cho người sửa code

Người chỉ chạy notebook có thể bỏ qua mục này.

Code và config sửa **ở máy**, commit và push lên GitHub; Colab chỉ kéo về để chạy. Không sửa file trực tiếp trên Colab:
hết phiên là mất.

```
Máy của bạn ──push──▶ GitHub ──ô 2──▶ Colab (GPU T4) ──ghi kết quả──▶ Google Drive
```

Theo quy ước của đội, mỗi thay đổi đi qua nhánh `feature/<module>-<tên>` và PR có người duyệt:

```powershell
git checkout -b feature/detector-chot-nguong
```

```powershell
git add configs/config.colab.yaml
```

```powershell
git commit -m "Chốt score_thresh theo QĐ-012"
```

```powershell
git push -u origin feature/detector-chot-nguong
```

Muốn chạy thử nhánh đó trên Colab trước khi merge: ở ô 1 đổi `BRANCH = "feature/detector-chot-nguong"`,
rồi chạy lại ô 1 và ô 2.

Đổi vị trí trên Drive: sửa `DRIVE` ở ô 1 **và** `runs_dir`, `checkpoint` trong [`configs/config.colab.yaml`](configs/config.colab.yaml).

Bộ data khác (ví dụ quay lại v1.0-mini đầy đủ): đặt lên Drive, sửa `DATA` ở ô 1. Code không phụ thuộc
vào việc lọc: `make-infos` tự bỏ scene không có file, `detect-check` in ra scene val nào còn dữ liệu.

Cấu trúc code, các lệnh `prelabel ...` và workflow theo ngày: xem [README.md](README.md).

---

## G. Gặp lỗi

Bảng dưới xếp theo ô bị lỗi. Không thấy lỗi của bạn ở đây thì gửi người phụ trách: ô bị lỗi, ảnh chụp
khoảng 20 dòng cuối, và nếu ô 6/7 lỗi thì kèm trường `error` trong `runs/<run-id>/status.json`.

| Lỗi | Ô | Cách xử lý |
|---|---|---|
| Không có dòng `Tesla T4`, hoặc `Chưa bật GPU` | 1, 3 | *Runtime* → *Change runtime type* → T4 GPU → *Save*, rồi chạy lại từ ô 1 |
| `Cannot connect to GPU backend` / hết quota GPU | 1 | Colab miễn phí hết giờ GPU hôm nay: chờ hôm sau hoặc dùng tài khoản Google khác |
| `NameError: name 'CONFIG' is not defined` (hoặc `DRIVE`, `REPO`) | bất kỳ | Bỏ qua ô 1 hoặc phiên vừa khởi động lại: chạy lại từ ô 1 |
| `Authentication failed` / `Repository not found` | 2 | Repo private: làm bước A3; kiểm đã bật *Notebook access* cho `GITHUB_TOKEN` |
| `Remote branch ... not found` / không thấy commit mới | 2 | `BRANCH` ở ô 1 sai tên nhánh. Không chắc thì để `main` |
| Build lỗi, in ra 40 dòng log | 3 | Gửi 40 dòng đó cho người phụ trách. Log đầy đủ: `third_party/OpenPCDet/build.log` |
| `No such file or directory: 'configs/config.colab.yaml'` | 4–7 | Ô 2 chưa chạy (chưa vào đúng thư mục code): chạy lại từ ô 1 |
| `Không thấy /content/drive/MyDrive/A015/...` | 4 | Bộ data chưa nằm trong `MyDrive/A015/`, hoặc `DATA` ở ô 1 sai tên (còn chữ *Copy of*?). Làm lại bước A2 |
| `End-of-central-directory signature not found` / `unzip: cannot find zipfile directory` | 4 | Zip trên Drive bị hỏng hoặc tải lên chưa xong. Xoá file trên Drive, đưa lên lại (bước A2), rồi chạy lại ô 4 |
| `Bộ data không có v1.0-mini/sample.json` | 4 | Không phải nuScenes v1.0-mini, hoặc thiếu thư mục metadata. Xem yêu cầu ở mục A0, *Dùng bộ data khác* |
| `chỉ nhận .zip, .tgz, .tar.gz, .tar hoặc thư mục` | 4 | Bộ data nén kiểu khác (`.rar`, `.7z`...): nén lại thành `.zip` |
| `exist scene num: 0` / `Không có keyframe nào để chạy` | 4, 6 | Bộ data thiếu `samples/LIDAR_TOP` hoặc `sweeps/LIDAR_TOP`. Xem mục A0 |
| `No space left on device` | 4 | Ổ `/content` đầy: *Runtime* → *Disconnect and delete runtime*, rồi chạy lại từ ô 1 |
| `... không đúng định dạng OpenPCDet ... make-infos --force` | 5, 6, 7 | Ô 4 chưa chạy xong lệnh tạo infos: chạy lại ô 4 |
| `checkpoint: ... CHƯA CÓ` | 4 | Tải tay checkpoint theo [`checkpoints/README.md`](checkpoints/README.md), bước 2 |
| `[FAIL] checkpoint` | 5 | Như dòng trên |
| `[FAIL] pcdet` / `pcdet CUDA ops` | 5 | Ô 3 chưa chạy xong hoặc lỗi: chạy lại ô 3 |
| `[FAIL] nuScenes mini` / `infos .pkl` | 5 | Ô 4 chưa chạy xong: chạy lại ô 4 |
| `Checkpoint khác bản đã thống nhất` | 6, 7 | File checkpoint trên Drive khác file cả đội đã ghim: xoá nó trên Drive, chạy lại ô 4 |
| `Checkpoint không khớp model_cfg: thiếu ... trọng số` | 6, 7 | Tải nhầm checkpoint (bản voxel 0.1 hoặc PointPillar): tải lại đúng dòng *voxel_size=0.075* |
| `CUDA out of memory` | 6, 7 | Hiếm gặp trên T4. *Runtime* → *Restart session*, chạy lại từ ô 1. Vẫn lỗi: báo người phụ trách (phương án dự phòng trong `checkpoints/README.md`) |
| `Chưa chốt ngưỡng` | 7 | Chưa xong điều kiện 2 ở [mục D](#d-chạy-trên-tập-pilot) |
| `Scene không thuộc split val` | 7 | `pilot_split.json` có scene model đã thấy khi train. Báo người chia tập sửa |
| `sample_token ... không có trong infos mini` | 7 | `pilot_split.json` có keyframe không thuộc v1.0-mini, hoặc thuộc scene Boston đã bị lọc. Báo người chia tập. Nếu nghi file infos tạo dở, thêm một ô chạy `!prelabel make-infos --config {CONFIG} --force` |
| Mất kết nối giữa chừng | bất kỳ | Phiên mới: chạy lại từ ô 1. Kết quả đã ghi trên Drive vẫn còn |

---

## H. Vì sao không train

Trong dự án này, **"chạy model" không phải "train model"**. Notebook chỉ chạy model đã train sẵn.

- **Model đã học xong:** OpenPCDet đã train CenterPoint trên khoảng 28.000 khung có nhãn của nuScenes; checkpoint
  là kết quả của lần train đó. Mentor và workflow chốt: dùng checkpoint có sẵn, chỉ inference, không train lại.
- **Data quá ít:** v1.0-mini có 10 scene (bộ của đội 6 scene, 241 khung). Train trên ngần đó chỉ làm model tệ đi
  hoặc học thuộc.
- **Giữ GT sạch:** tập pilot dùng nhãn gốc làm đáp án để so người gán tay với người sửa nhãn nháp. Train (hay chỉnh)
  model trên các scene đó là cho model xem đáp án, nhãn nháp sẽ tốt giả tạo, phép so mất giá trị.
- **Model không học được từ data không nhãn:** CenterPoint học có giám sát; LiDAR hay ảnh không kèm nhãn không
  dùng để train được. Model này cũng chỉ đọc LiDAR, không dùng ảnh camera.

**Được phép chỉnh** (đều ghi vào sổ quyết định của đội, và chốt **trước khi xem GT** của tập pilot):

| Chỉnh gì | Ở đâu | Khi nào |
|---|---|---|
| Ngưỡng `score_thresh` | `configs/config.colab.yaml` | Một lần, trước khi chạy pilot (mục D) |
| Đổi sang CenterPoint-PointPillar | `model_cfg` + `checkpoint` trong config | Chỉ khi GPU thiếu VRAM ([`checkpoints/README.md`](checkpoints/README.md)) |

**Không được chỉnh:** số sweep, voxel size, NMS và các tham số khác của config gốc (code ghi chúng vào
`meta.original_cfg` để người duyệt kiểm); không train hay fine-tune trên data của đội.

Nếu đội muốn thử train thật, đó là thay đổi phạm vi: cần mentor đồng ý, ghi QĐ, và không được dùng các scene
pilot để train.
