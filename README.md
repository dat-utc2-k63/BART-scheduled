# BART-scheduled

Tối ưu hóa lịch tàu **BART San Francisco** theo khung **Predict-then-Optimize**:
*Dự báo lưu lượng đoạn ray (ST-GNN Graph WaveNet, phân vị P50/P90) → Tối ưu lịch tàu tuyến Yellow (Robust MILP) → Kiểm chứng động học (SimPy).*

## Cấu trúc thư mục

```text
BART/
├── src/                         # Pipeline Bước 1 (module hóa)
│   ├── config.py                # Đường dẫn, nguồn dữ liệu, tham số đồ thị & chia tập
│   ├── download_data.py         # Tải O-D (ridership.bart.gov), GTFS Static, Open-Meteo
│   ├── clean_and_map.py         # Chuẩn hóa giờ service-day, gom 109 sân ga → 50 ga cha
│   ├── build_graph_and_flows.py # Đồ thị 50 ga, MNL vs SP, cắt lát 47 ga heavy-rail & NPZ
│   ├── generate_evidence.py     # Xuất bảng số liệu & biểu đồ 300 DPI
│   └── run_step1.py             # Chạy trọn vẹn Bước 1
├── tests/
│   └── verify_step1.py          # Kiểm chứng tự động 12 tiêu chí toàn vẹn dữ liệu
├── docs/
│   └── step1_research_and_design.md # Hồ sơ nghiên cứu, bằng chứng & Q&A phản biện
├── reports/step1_evidence/
│   ├── figures/                 # 5 biểu đồ PNG (300 DPI)
│   ├── tables/                  # 8 bảng CSV / MD
│   ├── metrics_digest.json      # Tổng hợp chỉ số chuẩn cho báo cáo
│   └── verification_report.txt  # Kết quả kiểm chứng tự động
├── data/                        # (gitignored — tái tạo bằng src/run_step1.py)
│   ├── raw/
│   │   ├── gtfs/                # 18 file GTFS .txt (đã giải nén, không giữ .zip)
│   │   └── weather/             # weather_bay_area_2023_2026.csv
│   └── processed/
│       ├── tensors/             # gwn_dataset.npz (sẵn sàng cho Graph WaveNet)
│       ├── parquet/             # od_hourly, edge_flow, exogenous_hourly, ...
│       └── metadata/            # station/edge metadata, yellow_line_baseline.json, audit JSON
├── requirements.txt
└── .gitignore
```

## Chạy nhanh Bước 1

```powershell
# Cài đặt thư viện
pip install -r requirements.txt

# Tải dữ liệu gốc & chạy lại toàn bộ Bước 1
python -m src.run_step1

# Kiểm chứng toàn vẹn dữ liệu (không sinh __pycache__)
python -B tests/verify_step1.py
```

Xem chi tiết cơ sở học thuật, số liệu thực nghiệm và câu hỏi phản biện tại [docs/step1_research_and_design.md](docs/step1_research_and_design.md).
