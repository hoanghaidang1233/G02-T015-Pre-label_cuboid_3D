# data/ (không commit)

Dữ liệu nuScenes chỉ dùng phi thương mại theo điều khoản nuScenes; không đưa lên repo.

```
data/nuscenes/v1.0-mini/
├── maps/  samples/  sweeps/
├── v1.0-mini/                     ← *.json metadata
└── nuscenes_infos_10sweeps_{train,val}.pkl   ← do `prelabel make-infos` tạo
```

Đội dùng bản đã lọc `nuscenes_vn_filtered.zip`: cấu trúc v1.0-mini như trên nhưng chỉ còn file của 6 scene
Singapore (0061, 0796, 0916, 1077, 1094, 1100); metadata JSON vẫn đủ 10 scene, `maps/` trống. Scene val còn lại
cho tập pilot: scene-0796, scene-0916. File infos `.pkl` có sẵn trong zip sai định dạng OpenPCDet,
`prelabel make-infos` tự phát hiện và tạo lại.

Chạy trên Colab: để bộ data (file `.zip` / `.tgz` / `.tar` hoặc thư mục) ở `MyDrive/A015/`, điền tên vào `DATA`
ở ô 1; ô 4 của notebook chép và giải nén vào `/content/data/nuscenes/v1.0-mini/`. Bộ data của người khác cũng
dùng được nếu là v1.0-mini (đầy đủ hoặc lọc) có đủ `v1.0-mini/*.json`, `samples/LIDAR_TOP`, `sweeps/LIDAR_TOP`. Chạy local thì giải nén sao cho có `data/nuscenes/v1.0-mini/v1.0-mini/sample.json`.
