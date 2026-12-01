# data/ (không commit)

Dữ liệu nuScenes chỉ dùng phi thương mại theo điều khoản nuScenes; không đưa lên repo.

```
data/nuscenes/v1.0-mini/
├── maps/  samples/  sweeps/
├── v1.0-mini/                     ← *.json metadata
└── nuscenes_infos_10sweeps_{train,val}.pkl   ← do `prelabel make-infos` tạo
```

Chạy trên Colab: để `v1.0-mini.tgz` (khoảng 4 GB, tải từ trang nuScenes sau khi đăng nhập) ở `MyDrive/A015/`; notebook giải nén vào `/content/data/nuscenes/v1.0-mini/`. Chạy local thì giải nén vào `data/nuscenes/v1.0-mini/`.
