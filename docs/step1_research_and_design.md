# Bước 1 — Hồ sơ Nghiên cứu, Quyết định Kỹ thuật & Dẫn chứng Số liệu
**Đề tài:** *Tối ưu hóa lịch tàu BART San Francisco theo khung Predict-then-Optimize: Dự báo lưu lượng đoạn ray bằng ST-GNN (Graph WaveNet, phân vị P50/P90) → Tối ưu lịch tàu tuyến Yellow bằng Robust MILP → Kiểm chứng bằng SimPy*

> Tài liệu này được biên soạn trực tiếp để phục vụ **viết báo cáo khóa luận/đồ án** và **thuyết trình bảo vệ**. Mọi con số, kiểm định thống kê, hình ảnh và kết luận đều trích xuất trực tiếp từ lần chạy pipeline thật trên dữ liệu BART (`2019–2026`), đối chiếu với [metrics_digest.json](file:///d:/BART/reports/step1_evidence/metrics_digest.json) và [verification_report.txt](file:///d:/BART/reports/step1_evidence/verification_report.txt).
>
> **Quy chuẩn trình bày:** Với mỗi quyết định kỹ thuật đều nêu đủ 3 ý: **(1) Chọn cái gì**, **(2) Lý do / cơ sở học thuật**, và **(3) Bằng chứng số liệu thực tế**.

---

## 1. Tổng quan khung Predict-then-Optimize & vai trò Bước 1

Trong bài toán tối ưu lịch tàu đường sắt đô thị dưới nhu cầu bất định (*stochastic passenger demand*), khung **Predict-then-Optimize** gồm 3 giai đoạn nối tiếp:

1. **Bước 1 (Tài liệu này — Dữ liệu & Đồ thị):** Thu thập dữ liệu kiểm đếm vé thực tế (`Hourly O-D`), hạ tầng lịch trình (`GTFS Static`), yếu tố ngoại sinh (`Open-Meteo`, ngày lễ California), chuẩn hóa và ánh xạ nhu cầu O-D thành **lưu lượng hành khách theo đoạn ray có hướng** (*edge-level flow* $F_{e,t}$), đồng thời trích xuất tham số **Baseline tuyến Yellow** cho MILP.
2. **Bước 2 (Dự báo):** Mô hình **Graph WaveNet** trên đồ thị đoạn ray (*line graph*) dự báo đồng thời phân vị **P50** (kịch bản trung vị) và **P90** (kịch bản cao điểm an toàn).
3. **Bước 3 (Tối ưu & Kiểm chứng):** Mô hình **Robust MILP** sử dụng biên nhu cầu $(P50, P90)$ để tối ưu tần suất/số toa tàu tuyến Yellow, sau đó kiểm chứng động học hàng đợi & hành khách bị bỏ lại bằng **SimPy**.

Chất lượng của Bước 1 quyết định trực tiếp tính hợp lệ của cả Bước 2 và Bước 3: nếu gán tuyến sai, rò rỉ dữ liệu tương lai (*data leakage*) hoặc làm mất hành khách trung chuyển tại các ga đầu mối, toàn bộ mô hình dự báo và lịch tàu tối ưu sẽ bị lệch.

---

## 2. Mô tả dữ liệu thực tế & Xử lý bất thường

### 2.1. Schema thực tế & Phát hiện thay đổi định dạng của BART (2019–2026)

- **(1) Chọn nguồn & định dạng nạp dữ liệu:** Sử dụng cổng dữ liệu chính thức mới của BART tại `https://ridership.bart.gov/data/hourly-od/` (Amazon S3/CloudFront, truy cập trực tiếp HTTP 200), kết hợp **GTFS Static** (`https://www.bart.gov/dev/schedules/google_transit.zip`, hiệu lực lịch 2027), **Open-Meteo Historical Archive API** (SF `37.7749, -122.4194` và Oakland `37.8044, -122.2712`, múi giờ `America/Los_Angeles`) và thư viện `holidays` (`US(subdiv="CA")`). Pipeline tự động hợp nhất 2 định dạng O-D thực tế mà BART đang phát hành.
- **(2) Lý do / cơ sở:** Endpoint cũ `afcweb.bart.gov` đã ngừng phản hồi (TCP Connect Timeout từ ngoài mạng Mỹ), và trang `bart.gov/about/reports/ridership` đã chuyển liên kết **Hourly Origin Destination Data** sang `ridership.bart.gov/data/hourly-od/index.html`. Đồng thời từ năm **2025**, BART thay đổi hoàn toàn định dạng lưu trữ, header và quy ước giờ từ **giờ lịch `0–23`** sang **giờ ngày vận hành (*service-day*) kiểu GTFS `03–26`**.
- **(3) Bằng chứng thực tế:**

| Nguồn dữ liệu | Giai đoạn | Định dạng & Quy ước cột thực tế | Kích thước / Phạm vi |
| :--- | :--- | :--- | :--- |
| **BART Hourly O-D (cũ)** | 2019–2024 | 6 file `.csv.gz`/năm, **không có header**, 5 cột: `date`, `hour` (**lịch `0–23`, giờ ra cổng — Exit Hour**), `origin` (4 ký tự), `dest` (4 ký tự), `exits` | 2019–2022 đối chứng COVID; 2023–2024 huấn luyện (`17.629.970` dòng thô) |
| **BART Hourly O-D (mới)** | 2025–2026 | 23 file `.zip`/tháng (`YYYYMM_FlatODbyHour.zip`, riêng T9–T11/2026 gắn nhãn `_provisional.zip`), **UTF-8 BOM + có header**: `Date`, `60 min - Exit` (**service-day `03–26`**), `Entry Station Four-Letter Code`, `Exit Station Four-Letter Code`, `# of Total Exits` | 2025 (12 tháng): `9.162.678` dòng; 2026 (11 tháng): `8.776.044` dòng |
| **BART GTFS Static** | Phiên bản 2026-12 | 18 bảng chuẩn GTFS (749,1 KB), dùng `stops.txt`, `routes.txt`, `trips.txt`, `stop_times.txt`, `calendar.txt`, `transfers.txt` | `291` dòng `stops.txt` (`50` ga cha, `109` sân ga, `132` lối vào); `12` tuyến ray (`route_type=1`); loại bỏ `2` tuyến xe buýt thay thế (`BridgeA`, `BridgeB`) |
| **Open-Meteo Weather** | 2023-01 → 2026-11 | JSON → CSV theo giờ cho SF & Oakland: `temperature_2m`, `precipitation`, `rain`, `wind_speed_10m`, `weather_code` | `34.320` giờ liên tục mỗi trạm, `0` giá trị khuyết sau nội suy DST |
| **Ngày lễ California** | 2023–2026 | Thư viện `holidays.US(subdiv="CA")` | `49` ngày lễ rơi vào Thứ 2–Thứ 6 trong giai đoạn mô hình hóa |

### 2.2. Bảng tổng quan dữ liệu & Bằng chứng định lượng loại bỏ giai đoạn COVID (2020–2022)

- **(1) Chọn cửa sổ mô hình hóa:** Chỉ sử dụng giai đoạn **hậu COVID từ `2023-01-01` đến `2026-11-30`** (`34.320` giờ liên tục) cho huấn luyện, thẩm định và kiểm thử. Toàn bộ dữ liệu `2019–2022` chỉ dùng để đối chứng chuyển dịch chế độ (*regime shift*).
- **(2) Lý do / cơ sở học thuật:** Các mô hình chuỗi thời gian và đồ thị học sâu (như Graph WaveNet) giả định tính dừng cục bộ (*local stationarity*) của cấu trúc không-thời gian giữa tập Train và Val/Test. Đại dịch COVID-19 và chính sách làm việc từ xa (WFH) tại vùng Vịnh San Francisco tạo ra cú sốc phân phối mang tính cấu trúc (*covariate & structural shift*) làm méo mó trọng số dự báo nếu đưa `2020–2022` vào tập huấn luyện.
- **(3) Bằng chứng số liệu thực tế** (trích từ [dataset_overview.csv](file:///d:/BART/reports/step1_evidence/tables/dataset_overview.csv) và hình [fig5_covid_regime_shift_2019_2026.png](file:///d:/BART/reports/step1_evidence/figures/fig5_covid_regime_shift_2019_2026.png)):

| Năm | Giai đoạn | Số dòng thô | Dòng `exits=0` | Self-trip (`O=D`) | Tổng lượt khách | Số ngày | TB ngày thường | % so với 2019 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **2019** | Tiền COVID (đối chứng) | 10.114.285 | 0 | 751.091 (0,63%) | 118.609.605 | 365 | 409.985 | **100,0%** |
| **2020** | COVID (loại bỏ) | 5.811.863 | 0 | 293.346 (0,93%) | 31.426.279 | 362 | 108.188 | **26,4%** |
| **2021** | COVID (loại bỏ) | 6.598.064 | 0 | 344.760 (1,38%) | 24.964.402 | 365 | 80.399 | **19,6%** |
| **2022** | Phục hồi sớm (loại bỏ) | 8.245.370 | 0 | 549.755 (1,31%) | 41.986.747 | 365 | 135.433 | **33,0%** |
| **2023** | Hậu COVID (**Train**) | 8.690.367 | 0 | 596.971 (1,21%) | 49.148.692 | 365 | 160.865 | **39,2%** |
| **2024** | Hậu COVID (**Train**) | 8.939.603 | 0 | 605.855 (1,17%) | 51.841.276 | 366 | 168.532 | **41,1%** |
| **2025** | Hậu COVID (**Val + Test**) | 9.162.678 | 2.498 (0,027%) | 577.841 (1,04%) | 55.520.576 | 365 | 179.365 | **43,7%** |
| **2026** | Hậu COVID (**Test**, gồm T9–T11 prov) | 8.776.044 | 9.917 (0,113%) | 1.535.257 (2,62%) | 58.623.840 | 334 | 205.607 | **50,1%** |

**Nhận xét số liệu:** Năm 2021 lưu lượng sụt xuống chỉ còn **19,6%** mức 2019 (`80.399` vs `409.985` lượt/ngày thường), trong khi giai đoạn `2023–2026` tăng trưởng ổn định, đơn điệu từ **39,2% → 50,1%**. Ngoài ra, cần ghi nhận **3 bất thường thực tế** đã được phát hiện và xử lý minh bạch:
- **Dòng `exits = 0`:** Không xuất hiện trong 2019–2024, nhưng bắt đầu xuất hiện từ `2025-06` (`2.498` dòng năm 2025; `9.917` dòng năm 2026). Các dòng này được thống kê và lọc khỏi bảng O-D liên ga nhưng không làm thay đổi tổng lượt khách.
- **Tăng đột biến chuyến tự hoàn (`self-trip`, `origin == dest`):** Giữ mức `1,04%–1,21%` giai đoạn 2023–2025 nhưng tăng lên **2,62%** năm 2026 (`1.535.257` lượt). Các chuyến này được tách riêng để giữ nguyên bảo toàn tổng thể `raw == interstation + self` (`diff = 0`) mà không đưa vòng lặp vô nghĩa vào đồ thị đoạn ray.
- **Giờ `service-day` (`24, 25, 26`) từ 2025:** Trong file `.zip` 2025–2026, các chuyến kết thúc sau nửa đêm được gán giờ `24, 25, 26` của ngày hôm trước (ví dụ tháng `2025-01` có `28.720` lượt ở giờ `24`, `5.456` lượt ở giờ `25`, `150` lượt ở giờ `26`). Pipeline đã chuẩn hóa toàn bộ sang giờ lịch `(date + 1 ngày, hour % 24)` và cắt gọn `1.406` lượt lăn qua biên ngày `2026-12-01` (`1.307` lượt liên ga, `674` dòng) để giữ trục thời gian đóng tại `2026-11-30 23:00`.

### 2.3. Gom sân ga về ga cha & Tái lập trục thời gian liên tục

- **(1) Chọn cách làm:** Ánh xạ toàn bộ **109 sân ga (`location_type=0`)** về **50 ga cha (`location_type=1`)** dùng mã 4 ký tự viết hoa; reindex trục thời gian liên tục `2023-01-01 00:00 → 2026-11-30 23:00` (`34.320` bước 1 giờ), điền `0` cho các giờ đóng cửa/không có lượt khách.
- **(2) Lý do / cơ sở:** Dữ liệu O-D ghi nhận theo cấp ga (quầy vé cổng ra/vào), không phân biệt sân ga riêng lẻ. Trong `stops.txt` của BART GTFS, cả 109 sân ga đều có `parent_station` hợp lệ trỏ về đúng 50 ga cha (0 bản ghi thiếu), cho phép ánh xạ 1-1 với dữ liệu O-D. Reindex liên tục là điều kiện bắt buộc để Graph WaveNet trích xuất đúng cửa sổ lịch sử $L$ bước và dự báo $H$ bước mà không nhảy giờ qua đêm đóng cửa.
- **(3) Bằng chứng thực tế:**
  - Khớp **50/50 (100%)** mã ga giữa O-D (`2019–2026`) và `parent_station` GTFS (`unmatched = 0`).
  - Xem bảng đối chiếu đầy đủ 50 ga tại [station_mapping.csv](file:///d:/BART/reports/step1_evidence/tables/station_mapping.csv).
  - Trong `34.320` giờ liên tục có **1.409 giờ có lưu lượng bằng `0` (4,11%)** — tương ứng khung giờ đóng cửa bảo trì ban đêm (khoảng 01:00–04:00) và một số ngày bảo trì đặc biệt. Mọi cạnh trên đồ thị đều được kiểm chứng mang tải trọng đúng `0.0` tại các giờ này.

### 2.4. Kiểm định chất lượng 3 tháng Provisional (T9–T11/2026) & Chia tập chống Data Leakage

- **(1) Chọn quy tắc chia tập theo thời gian (Chronological Split):**
  - **Train:** `2023-01-01` → `2024-12-31` (`17.544` giờ, `51,12%`)
  - **Validation:** `2025-01-01` → `2025-06-30` (`4.344` giờ, `12,66%`)
  - **Test:** `2025-07-01` → `2026-11-30` (`12.432` giờ, `36,22%`)
  - Các tham số chuẩn hóa (`train_y_mean`, `train_y_std`, `train_x_mean`, `train_x_std`) chỉ tính **duy nhất trên `train_idx`**.
- **(2) Lý do / cơ sở:** Dữ liệu chuỗi thời gian tuyệt đối không được chia ngẫu nhiên (*random split*) để tránh rò rỉ thông tin tương lai (*data leakage*). Riêng 3 tháng gắn nhãn `_provisional` (`2026-09..11`) được đưa qua cổng kiểm định định lượng (độ phủ ngày ≥ 90% và mức sụt giảm không vượt quá 30% so với trung bình ngày thường `2026-01..08`).
- **(3) Bằng chứng thực tế:** Cả 3 tháng provisional đều **ĐẠT cổng kiểm định chất lượng** (`settled_2026_avg_weekday_exits = 199.736,8`):
  - `2026-09`: đủ `30/30` ngày dương lịch (*ghi chú: trong log audit gộp theo cờ `provisional` hiển thị `31` dòng ngày do 3 giờ rollover đầu `2026-09-01` mang cờ `False` từ `2026-08-31`*), TB ngày thường `212.644,5` (`+6,46%`).
  - `2026-10`: đủ `31/31` ngày (`100%`), TB ngày thường `224.272,4` (`+12,28%`).
  - `2026-11`: đủ `30/30` ngày (`100%`), TB ngày thường `205.876,4` (`+3,07%`).
  - Lưu ý bảo vệ: kết quả trên tập Test có thể báo cáo cả toàn bộ `2025-07..2026-11` lẫn tập con *settled-only* (`2025-07..2026-08`) ở Bước 2 để đảm bảo minh bạch tuyệt đối.

---

## 3. Lý do chuyển O-D → Lưu lượng đoạn ray (Edge-level Flow)

- **(1) Chọn biểu diễn đầu ra:** Chuyển ma trận O-D `(T, 50×50)` thành tensor lưu lượng **đoạn ray có hướng** $Y \in \mathbb{R}^{T \times E}$ với $E = 95$ cạnh heavy-rail, kèm ma trận kề **Line Graph có hướng** (`adj_line_graph`, `P_fwd`, `P_bwd` kích thước `95×95`).
- **(2) Lý do / cơ sở học thuật:**
  - Kế thừa hướng tiếp cận dự báo luồng hành khách trên mạng lưới giao thông đường sắt theo cấu trúc đồ thị (tham khảo luận văn Thạc sĩ tại Đại học Twente — **Jeffrey Bakker**, *Short-Term Passenger Flow Forecasting in Public Transportation Networks Under Event Conditions*, [`jeffreybakker/passenger-flow-forecasting`](https://github.com/jeffreybakker/passenger-flow-forecasting), `essay.utwente.nl/97536/`), cùng các công trình gán tuyến lưu lượng đoạn ray BART (như *bartanalysis.com/stationmap* và *jlperona BART heatmap*).
  - **Cốt lõi toán học cho MILP lịch tàu (Bước 3):** Ràng buộc sức chứa (*capacity constraint*) của lịch tàu vận hành tại đoạn ray $e = (u,v)$ trong khung giờ $t$ bắt buộc viết theo **tải trọng thực tế trên tàu đang đi qua đoạn ray đó**:
    $$F_{e,t} \le \sum_{k \in \text{chuyến tàu qua } e \text{ tại } t} C_{\text{train}}(k)$$
    Nếu chỉ dự báo lượt **check-in tại ga $u$**, ta hoàn toàn bỏ qua lượng khách đã lên tàu từ các ga phía trước $u-1, u-2,\dots$ và đang ngồi trên tàu đi xuyên qua ga $u$. Ví dụ thực tế trên tuyến Yellow: tại đoạn `ORIN→ROCK` (Caldecott Tunnel), phần lớn hành khách lên từ `ANTC/PCTR/PITT/CONC/WCRK/LAFY` chứ không phải tại `ORIN`.
- **(3) Bằng chứng thực tế:** Tổng tải trọng tích lũy trên các cạnh đạt `1.555.891.484` lượt-đoạn trong giai đoạn 2023–2026 trên `211.817.153` lượt khách liên ga (trung bình mỗi hành khách đi qua **10,65 cạnh**, xác minh tuyệt đối qua độ dài đường đi kỳ vọng `rel_err = 1,532e-16`). Nếu chỉ dùng đếm check-in tại ga, mỗi lượt khách chỉ xuất hiện 1 lần và làm sai lệch nghiêm trọng điểm nghẽn thực tế (như Transbay Tube đạt **`7.320,8` khách/giờ** AM Peak và `P90 = 10.746,5`).

---

## 4. Thuật toán gán tuyến, Xử lý nhánh phụ & Tham số cố định

### 4.1. So sánh thực nghiệm Shortest Path (SP) vs Multinomial Logit (MNL) & Độ nhạy phạt chuyển tuyến

- **(1) Chọn thuật toán:** Dùng **Multinomial Logit (MNL)** trên tối đa $K = 3$ đường đi vật lý đơn phân biệt (*loop-free physical simple paths*) trên đồ thị mở rộng theo tuyến (*route-expanded graph*), mức phạt chuyển tuyến **$P = 300\text{s}$ (5 phút)**, hệ số phân tán **$\theta = 0,005\text{/s}$ ($0,30\text{/phút}$)**, loại bỏ các phương án chậm hơn đường tốt nhất trên `900s` (15 phút).
- **(2) Lý do / cơ sở học thuật:** Trong mạng lưới có nhiều tuyến dùng chung/chồng lấn (như nút tam giác **Oakland Wye** `MCAR–19TH–12TH–LAKE–WOAK`), thuật toán gán *all-or-nothing* (Shortest Path) tạo ra bước nhảy gián đoạn 100%/0% phi thực tế chỉ vì chênh lệch vài giây chạy tàu hoặc chuyển tuyến. MNL phân bổ mượt theo xác suất Logit:
  $$p_r = \frac{\exp(-\theta \cdot c_r)}{\sum_{j=1}^{K} \exp(-\theta \cdot c_j)}$$
  đồng thời **tự động suy biến chính xác về Shortest Path** trên mọi nhánh hình cây (nơi chỉ có 1 đường vật lý khả thi).
- **(3) Bằng chứng số liệu thực tế** (toàn bộ 2.450 cặp O-D và trung bình ngày thường 2024, trích từ [assignment_comparison.csv](file:///d:/BART/reports/step1_evidence/tables/assignment_comparison.csv) và [assignment_summary.json](file:///d:/BART/data/processed/metadata/assignment_summary.json)):

| Phương pháp | Phạt chuyển tuyến $P$ | Cặp O-D có $\ge 2$ đường cạnh tranh | Tỷ lệ | Số hop TB kỳ vọng | Tương quan vs SP | MAE toàn mạng |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `SP_P300s` | 300s (5 phút) | 0 / 2.450 | 0,00% | 10,620 | 1,000000 | — |
| `MNL_K3_P180s` | 180s (3 phút) | 145 / 2.450 | 5,92% | 10,637 | — | — |
| **`MNL_K3_P300s` (Chọn)** | **300s (5 phút)** | **334 / 2.450** | **13,63%** | **10,653** | **0,999922** | **1,94 người/giờ** |
| `MNL_K3_P480s` | 480s (8 phút) | 705 / 2.450 | 28,78% | 10,670 | — | — |

Trên thực tế dữ liệu 2023–2026, **334 cặp O-D cạnh tranh** ảnh hưởng tới **`27.728.207` hành khách (13,09% tổng lượng khách liên ga)**. Khi xét riêng các hành lang tiêu biểu (TB khách/giờ ngày thường 2024):
- Các hành lang độc đạo (`WOAK→EMBR`: `1.827,52`; `MCAR→19TH`: `1.188,59`; `LAKE→FTVL`: `810,85`; `BAYF→SANL`: `599,88`): **sai khác đúng `0,0%`** giữa SP và MNL ở cả 3 mức phạt `180/300/480s` — chứng minh tính ổn định cấu trúc cao.
- Hành lang cạnh tranh trực tiếp tại Oakland Wye (`12TH→LAKE` và `LAKE→12TH`): MNL phân bổ mượt **`+8,91%`** (`233,90 → 254,73` người/giờ) và **`+15,97%`** (`230,17 → 266,94` người/giờ) so với SP *all-or-nothing*.
- Mức phạt `P = 300s` (5 phút) phản ánh sát thời gian chờ trung bình khoảng nửa tần suất chuyển tuyến giờ cao điểm và nằm cân bằng giữa `180s` (quá thấp, chỉ `5,92%` cạnh tranh) và `480s` (quá cao, đẩy `28,78%` cặp O-D phải đi vòng để tránh chuyển tuyến).

### 4.2. Kỹ thuật tách nhánh phụ eBART & OAK (bảo toàn 100% khách trung chuyển)

- **(1) Chọn cách làm:** Định tuyến O-D trước trên **đồ thị đầy đủ 50 ga (101 cạnh)**, **sau đó mới cắt lát** giữ lại **47 ga heavy-rail (95 cạnh)** cho `gwn_dataset.npz` và bài toán tối ưu lịch tàu tuyến Yellow (`PITT ↔ SFIA`). Tách 4 cạnh eBART (`ANTC↔PCTR↔PITT`) và 2 cạnh OAK APM (`COLS↔OAKL`) khỏi tensor heavy-rail.
- **(2) Lý do / cơ sở:** eBART là tàu diesel khổ tiêu chuẩn (*DMU*), còn OAK Airport Connector là tàu kéo cáp tự động (*APM*); cả hai **không chia sẻ đoàn tàu, sức chứa hay lịch trình quay đầu** với đoàn tàu điện heavy-rail của BART. Tuy nhiên, nếu xóa thẳng ga `ANTC`, `PCTR`, `OAKL` ngay từ dữ liệu O-D, ta sẽ làm mất toàn bộ hành khách từ Antioch/Pittsburg Center và sân bay OAK đi xuyên vào lõi heavy-rail!
- **(3) Bằng chứng số liệu thực tế** (giai đoạn 2023–2026):
  - Khách đi **thuần nội bộ eBART** (`ANTC ↔ PCTR`): chỉ **`57.700` lượt (0,0272%)** — bị loại an toàn.
  - Khách **eBART đổ vào heavy-rail tại `PITT`**: **`5.274.961` lượt (2,4903%)** — **được bảo toàn 100%** trên đoạn `PITT↔NCON` trở đi!
  - Khách **OAK APM đổ vào heavy-rail tại `COLS`**: **`1.546.833` lượt (0,7303%)** — **được bảo toàn 100%** trên mạng heavy-rail!

### 4.3. Giả định thời gian dừng ga cố định (*fixed dwell time*) & Cạnh bất đối xứng GTFS

- **(1) Chọn giả định:** Giữ cố định thời gian chạy giữa các ga (`run_time_sec`) và thời gian dừng ga (`dwell_time_sec`) theo trung vị ngày thường GTFS (tổng **86,5 phút/chiều** gồm `81,0` phút chạy + `5,5` phút dừng; chu kỳ khứ hồi ước tính **`189,0` phút** nếu tính `8` phút quay đầu mỗi đầu bến). Giữ nguyên **95 cạnh heavy-rail** có hướng từ GTFS thực tế.
- **(2) Lý do / cơ sở:** Trong khung *Predict-then-Optimize* tuyến tính hóa (Robust MILP), nếu đưa thời gian dừng ga phụ thuộc phi tuyến vào lượng khách lên/xuống tại ga $u$, bài toán tối ưu lịch tàu sẽ biến thành MINLP phi lồi rất khó giải nghiệm tối ưu toàn cục. Giữ dwell time cố định ở Bước 1 & 3 giúp giữ nguyên tính khả giải MILP, còn hiệu ứng trễ động do lên/xuống tàu đông sẽ được kiểm chứng lại độc lập bằng mô phỏng **SimPy** ở bước cuối.
- **(3) Bằng chứng thực tế:** Phát hiện **1 cạnh bất đối xứng duy nhất** trong GTFS chính thức là `SBRN→MLBR` (chỉ có **1 chuyến Yellow-S/ngày thường**, `240s`), không có chuyến chạy ngược trực tiếp `MLBR→SBRN` (các chuyến Millbrae hầu hết đi qua `MLBR↔SFIA` với `61–63` chuyến/ngày). Do đó đồ thị heavy-rail có đúng `47 × 2 + 1 = 95` cạnh có hướng.

---

## 5. Bằng chứng chọn tuyến Yellow làm tuyến tối ưu

- **(1) Chọn tuyến mục tiêu cho Bước 3 (Robust MILP):** **Tuyến Yellow heavy-rail (`PITT ↔ SFIA`)**, gồm **25 ga, 24 đoạn ray/chiều** (phần mở rộng `MLBR` có `35` chuyến/ngày thường, eBART `ANTC` có `117` chuyến/ngày thường được ghi chú tách biệt trong [yellow_line_baseline.json](file:///d:/BART/data/processed/metadata/yellow_line_baseline.json)).
- **(2) Lý do / cơ sở:** Một tuyến lý tưởng cho bài toán tái phân bổ lịch tàu theo khung giờ và hướng (*tidal/asymmetric scheduling*) cần đồng thời: (a) **quy mô lưu lượng lớn nhất** để tác động thực tiễn rõ rệt, (b) **nhiều đoạn độc quyền nhất** để thay đổi lịch tàu của tuyến không bị nhiễu mạnh bởi các tuyến chồng lấn, và (c) **hiệu ứng luồng thủy triều 2 chiều rõ nhất**.
- **(3) Bằng chứng số liệu thực tế** (trích từ [line_comparison.csv](file:///d:/BART/reports/step1_evidence/tables/line_comparison.csv), [yellow_line_bidirectional_stats.csv](file:///d:/BART/reports/step1_evidence/tables/yellow_line_bidirectional_stats.csv), hình [fig1_bart_network_map.png](file:///d:/BART/reports/step1_evidence/figures/fig1_bart_network_map.png) và [fig2_yellow_tidal_flow_24h.png](file:///d:/BART/reports/step1_evidence/figures/fig2_yellow_tidal_flow_24h.png)):

| Tuyến | Ga heavy-rail | Cạnh độc quyền | Hành khách-km / ngày thường (toàn hành lang) | Hành khách-km / ngày thường (**độc quyền**) | Tỷ lệ thủy triều AM / PM mạnh nhất |
| :--- | :---: | :---: | ---: | ---: | :---: |
| **Yellow** | **26** | **17** | **2.579.709 (#1)** | **749.614 (#1 — gấp 4,2× Blue)** | **6,50× / 3,73×** (Transbay) |
| Blue | 18 | 6 | 2.206.635 | 177.187 | 6,50× / 3,73× |
| Green | 22 | 0 | 2.437.523 | 0 | 6,50× / 3,73× |
| Red | 24 | 0 | 2.093.135 | 0 | 6,50× / 3,73× |
| Orange | 21 | 2 | 1.448.088 | 11.509 | 4,24× / 2,83× |

**Bằng chứng hiệu ứng luồng khách "thủy triều" 2 chiều cực mạnh trên tuyến Yellow (ngày thường 2023–2026):**

| Hành lang | Khung giờ | Hướng vào SF (`Yellow-S`) TB / P90 | Hướng ra East Bay (`Yellow-N`) TB / P90 | Tỷ lệ mất cân bằng (`S : N`) |
| :--- | :--- | :---: | :---: | :---: |
| **Transbay Tube (`WOAK↔EMBR`, lõi chung)** | AM Peak (07–09h) | **7.320,8** / 10.746,5 | 1.125,6 / 1.621,0 | **6,50 : 1** |
| | Midday (10–14h) | 1.990,6 / 3.243,2 | 1.247,4 / 2.072,0 | 1,60 : 1 |
| | PM Peak (16–18h) | 1.974,1 / 2.711,0 | **7.363,6** / 10.214,5 | **0,27 : 1 (đảo chiều 3,73×)** |
| **Caldecott Tunnel (`ORIN↔ROCK`, độc quyền Yellow)** | Early (05–06h) | 917,5 / 1.655,0 | 57,8 / 113,0 | **15,88 : 1** |
| | AM Peak (07–09h) | **2.298,9** / 3.408,5 | 267,4 / 364,0 | **8,60 : 1** |
| | Midday (10–14h) | 502,4 / 840,0 | 342,3 / 620,0 | 1,47 : 1 |
| | PM Peak (16–18h) | 450,7 / 608,5 | **2.328,0** / 3.252,0 | **0,19 : 1 (đảo chiều 5,17×)** |
| **Rockridge–MacArthur (`ROCK↔MCAR`, độc quyền Yellow)** | AM Peak (07–09h) | **2.605,3** / 3.917,5 | 306,2 / 414,5 | **8,51 : 1** |
| | PM Peak (16–18h) | 541,7 / 742,0 | **2.634,8** / 3.701,5 | **0,21 : 1 (đảo chiều 4,86×)** |

Con số **8,60 : 1** (buổi sáng) đảo chiều hoàn toàn thành **5,17 : 1** (buổi chiều) trên chính đoạn độc quyền `ORIN↔ROCK` khẳng định tiềm năng lớn khi tối ưu tần suất & số toa tàu theo từng chiều/khung giờ (và tận dụng năng lực quay đầu).

---

## 6. Bằng chứng lịch GTFS hiện tại chưa tối ưu & vai trò biến ngoại sinh

- **(1) Chọn đưa biến ngoại sinh vào Graph WaveNet:** Sử dụng 13 đặc trưng động (`hour_sin/cos`, `dow_sin/cos`, `month_sin/cos`, `is_weekend`, `is_holiday`, `is_operating_hour`, `temp_c`, `precip_mm_mean`, `wind_kmh_mean`, `is_rainy`).
- **(2) Lý do / cơ sở:** Lịch GTFS tĩnh của BART chỉ phân biệt đúng 3 nhóm ngày: **Thứ 2–Thứ 6 (Weekday)**, **Thứ 7 (Saturday)** và **Chủ nhật (Sunday)** — hoàn toàn mù trước mô hình làm việc hybrid hậu COVID (đi làm đông Thứ 3–Thứ 5, làm việc tại nhà Thứ 2 & Thứ 6) và mù trước yếu tố thời tiết mưa cực đoan.
- **(3) Bằng chứng số liệu thực tế** (trích từ [weekday_and_exogenous_stats.csv](file:///d:/BART/reports/step1_evidence/tables/weekday_and_exogenous_stats.csv), hình [fig3_weekday_variation_vs_gtfs.png](file:///d:/BART/reports/step1_evidence/figures/fig3_weekday_variation_vs_gtfs.png) và [fig4_weather_holiday_impact.png](file:///d:/BART/reports/step1_evidence/figures/fig4_weather_holiday_impact.png)):

| Yếu tố so sánh | Số ngày | Lượt khách TB/ngày | Chênh lệch (%) | Kiểm định thống kê | Số chuyến Yellow GTFS/ngày |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Thứ 3 – Thứ 5** (nền) | 595 | **190.591,6** | — | — | **206 chuyến** (103 S + 103 N) |
| **Thứ 2** (trừ lễ) | 182 | 160.624,9 | **-15,72%** | — | **206 chuyến (giống hệt T3–T5!)** |
| **Thứ 6** (trừ lễ) | 195 | 155.881,7 | **-18,21%** | — | **206 chuyến (giống hệt T3–T5!)** |
| **Thứ 7** (trừ lễ) | 201 | 105.011,2 | -44,90% | — | 114 chuyến (57 S + 57 N) |
| **Chủ nhật** (trừ lễ) | 201 | 78.696,9 | -58,71% | — | 102 chuyến (51 S + 51 N) |
| **Ngày thường khô (`<0,5 mm`)** | 770 | 180.822,0 | — | — | 206 chuyến |
| **Ngày thường mưa (`≥0,5 mm`)** | 202 | 167.325,3 | **-7,46%** | Welch $t=-5,347$, **$p=1,89\times 10^{-7}$** | 206 chuyến |
| **Ngày thường mưa vừa/lớn (`>5 mm`)** | 109 | 158.301,4 | **-12,45%** | Welch **$p=3,24\times 10^{-10}$** | 206 chuyến |
| **Ngày lễ California (T2–T6)** | 49 | 92.215,9 | **-48,20%** | Welch $t=-14,504$, **$p=1,26\times 10^{-19}$** | Chuyển lịch T7/CN (cứng) |

**Hàm ý bảo vệ:** Mức lãng phí công suất rõ ràng vào Thứ 2 (**-15,72%**) và Thứ 6 (**-18,21%**) chứng minh lịch cứng GTFS (`206` chuyến/ngày cho cả tuần làm việc) đang **dư thừa chuyến hoặc toa vào đầu/cuối tuần** trong khi giờ cao điểm Thứ 3–Thứ 5 (đặc biệt khi kết hợp ngày khô ráo) lại dễ quá tải — tạo dư địa tối ưu thực chất cho mô hình Robust MILP ở Bước 3.

---

## 7. Nhật ký tự tối ưu & Thay đổi so với thiết kế ban đầu (Before / After)

| Hạng mục | Thiết kế ban đầu (Before) | Tối ưu thực tế (After) | Lý do & Bằng chứng |
| :--- | :--- | :--- | :--- |
| **Nguồn & định dạng O-D** | Giả định tải `.csv.gz` không header từ `afcweb.bart.gov` | Chuyển sang `ridership.bart.gov` (S3/CloudFront), hỗ trợ đồng thời `.csv.gz` (2019–2024) và `.zip` có BOM + header (2025–2026) | `afcweb.bart.gov` bị timeout; `2025–2026` chỉ tồn tại dưới dạng `.zip` theo tháng |
| **Chuẩn hóa mốc giờ** | Giả định mọi file dùng giờ lịch `0–23` | Tự động phát hiện và chuyển đổi giờ **service-day `24, 25, 26`** sang `(date + 1 ngày, hour % 24)` và cắt biên `2026-12-01` | Phát hiện lỗi `hours [24, 25, 26]` trong `2025–2026` (`28.720` lượt giờ `24` riêng T1/2025); cắt gọn `1.406` lượt lăn biên ngày |
| **Xử lý tháng `_provisional`** | Chưa có cổng kiểm định tự động | Áp dụng cổng kiểm định độ phủ & chênh lệch so với T1–T8/2026 trước khi quyết định giữ | T9–T11/2026 đạt 100% ngày và tăng trưởng ổn định (`+3,07%` đến `+12,28%`) → giữ đến `2026-11-30` |
| **Thuật toán gán tuyến** | Shortest Path thuần (*all-or-nothing*) | **Multinomial Logit (`K=3`, `P=300s`, `θ=0,005/s`)** | Phân bổ mượt `334` cặp O-D cạnh tranh (`13,09%` khách), khắc phục bước nhảy 100/0 ở Oakland Wye (`+8,91%` / `+15,97%`), vẫn bảo toàn Kirchhoff `7,28e-12` |
| **Tách eBART & OAK** | Xóa thẳng khỏi mạng lưới | **Định tuyến 50 ga → cắt lát 47 ga heavy-rail** | Bảo toàn `5.274.961` lượt khách eBART và `1.546.833` lượt OAK đi xuyên vào heavy-rail |
| **Định dạng lưu trữ & đồ thị** | CSV đơn lẻ | **Parquet** (nén cột nhanh) + **`gwn_dataset.npz`** (chứa `Y`, `X_dynamic`, `X_edge_static`, `P_fwd`, `P_bwd`, `train_idx/val_idx/test_idx` và scaler train-only) | Phù hợp chuẩn nạp trực tiếp vào PyTorch/Graph WaveNet và chống *data leakage* ngay từ file dữ liệu |
| **Kiểm tra số cạnh heavy-rail** | Dự kiến 96 cạnh chẵn | Xác nhận thực tế **95 cạnh** có hướng | GTFS chính thức có 1 chuyến `SBRN→MLBR` 1 chiều duy nhất trên tuyến Yellow |

---

## 8. Kết quả kiểm chứng tự động & Đầu ra sẵn sàng cho Bước 2–3

Toàn bộ **12/12 kiểm tra tự động** trong [verify_step1.py](file:///d:/BART/tests/verify_step1.py) đều đạt **PASS** (xem log đầy đủ tại [verification_report.txt](file:///d:/BART/reports/step1_evidence/verification_report.txt)):
- **Khớp mã ga:** `GTFS_parents = 50`, `OD_unique = 50`, `unmatched = 0`.
- **Bảo toàn hành khách O-D:** `raw = 215.134.384 == inter (211.818.460) + self (3.315.924)`; `parquet_inter = 211.817.153 == inter - rollover (1.307)`, **`diff = 0`**.
- **Bảo toàn dòng nút Kirchhoff (MNL 50 ga):** `max_abs_err = 7,276e-12`, `mean_abs_err = 2,644e-14`.
- **Bảo toàn tổng lượt-đoạn theo độ dài đường đi:** `expected = 1.555.891.484,0`, `actual = 1.555.891.484,0`, **`rel_err = 1,532e-16`**.
- **Trục thời gian liên tục:** `34.320` giờ liên tục (bước đúng `1h`), `1.409` giờ đóng cửa có lưu lượng cạnh đúng `0.0`.
- **Chất lượng tensor:** Không `NaN`/`Inf`/âm; `P_fwd_err = 5,96e-08`, `P_bwd_err = 1,19e-07`; chuẩn hóa chỉ trên `train_idx` (`mean_err = 5,89e-05`).
- **Tạo sẵn đầu ra Bước 2:** [gwn_dataset.npz](file:///d:/BART/data/processed/tensors/gwn_dataset.npz) (`Y: [34320, 95]`, `X_dynamic: [34320, 13]`, `X_edge_static: [95, 5]`, `P_fwd/P_bwd: [95, 95]`, splits `17544 / 4344 / 12432`).
- **Tạo sẵn đầu ra Bước 3:** [yellow_line_baseline.json](file:///d:/BART/data/processed/metadata/yellow_line_baseline.json) và [yellow_line_gtfs_schedule.csv](file:///d:/BART/data/processed/metadata/yellow_line_gtfs_schedule.csv).

---

## 9. Giới hạn hiện tại & Câu hỏi phản biện dự kiến (Defense Q&A)

### Câu hỏi 1: *Tại sao dữ liệu O-D lại ghi nhận theo giờ **ra khỏi cổng (Exit Hour)** mà không phải giờ vào cổng? Điều đó làm lệch tải trọng đoạn ray bao nhiêu?*
> **Trả lời:** Dữ liệu công khai của BART chỉ công bố giờ quẹt thẻ ra (*exit hour*). Với các chuyến ngắn nội vùng (15–30 phút), sai lệch gần như không đáng kể; với các chuyến dài từ cuối East Bay sang SF/SFO (~45–80 phút), đỉnh tải trọng thực tế trên tàu ở đầu tuyến có thể sớm hơn khung giờ hiển thị khoảng 0,5–1 giờ. Trong đồ án này, chúng tôi ghi nhận rõ giới hạn này và giải thích ở Bước 3 rằng biên dự phòng P90 (và khoảng đệm trong SimPy) giúp hấp thụ phần sai lệch pha thời gian đó; hướng mở rộng tương lai là áp dụng *time-shift deconvolution* theo `run_time_sec` từng cặp O-D.

### Câu hỏi 2: *Vì sao nhóm lại loại bỏ dữ liệu trước năm 2023 (mất 4 năm dữ liệu)?*
> **Trả lời:** Số liệu thực tế cho thấy 2020–2022 là giai đoạn cú sốc cấu trúc do COVID-19: lượng khách ngày thường rơi xuống **26,4%** (2020), **19,6%** (2021) và **33,0%** (2022) so với mức **409.985 lượt/ngày** năm 2019 (hình `fig5`). Đưa giai đoạn này vào tập Train làm mô hình học sai biên độ lẫn phân phối không gian (đặc biệt hành vi WFH). Trong khi đó giai đoạn 2023–2026 vẫn cung cấp tới **34.320 bước thời gian** và hơn **211,8 triệu lượt khách liên ga**, hoàn toàn đủ để huấn luyện Graph WaveNet.

### Câu hỏi 3: *Nhóm có thể đảm bảo không có sai số hoặc mất mát hành khách khi chuyển đổi từ O-D sang cạnh không?*
> **Trả lời:** Có. Nhóm đã kiểm chứng tự động 3 tầng trong `tests/verify_step1.py`: (1) bảo toàn số lượng `raw == interstation + self` (`diff = 0`), (2) định luật nút Kirchhoff trên đồ thị 50 ga với sai số tối đa **`7,276e-12`** ở mọi giờ và mọi ga, và (3) bảo toàn tổng tải trọng theo độ dài đường đi kỳ vọng (`rel_err = 1,532e-16`).

### Câu hỏi 4: *Tại sao dùng Multinomial Logit (`P=300s`, `K=3`) thay vì Shortest Path thông thường, và liệu tham số `P=300s` có mang tính chủ quan?*
> **Trả lời:** Nhóm đã chạy thực nghiệm đối chứng tại `P ∈ {180s, 300s, 480s}` so với SP thuần. MNL chỉ tác động lên **334/2.450 cặp O-D (13,63%)** có nhiều đường cạnh tranh (tương ứng **13,09%** lượng khách) và tự suy biến về SP tại các nhánh độc đạo (`sai khác 0,0%` trên Transbay Tube). `P=300s` đại diện sát thời gian chờ chuyển tuyến trung bình (5 phút), tránh hiện tượng dồn 100% phi thực tế tại Oakland Wye (`12TH↔LAKE` chênh `+8,91%` và `+15,97%` so với SP).

### Câu hỏi 5: *Việc dùng dữ liệu lịch trình GTFS phiên bản 2026–2027 để gán tuyến cho O-D 2023–2026 có gây sai lệch cấu trúc mạng hay data leakage không?*
> **Trả lời:** Không gây rò rỉ dữ liệu hành khách (*target leakage*) vì GTFS chỉ cung cấp cấu trúc hình học cố định của đường ray và tuyến tàu (mạng lưới BART 47 ga heavy-rail không thay đổi cấu trúc vật lý trong giai đoạn 2023–2026). Tuy nhiên, có một giới hạn nhỏ là lịch tần suất cứng (206 chuyến/ngày thường) phản ánh lịch hiện hành mới nhất chứ không tái lập từng lần điều chỉnh tạm thời của các năm 2023–2024; điều này được nêu minh bạch trong giả định nghiên cứu.

### Câu hỏi 6: *Tại sao điền `0` cho 1.409 giờ đóng cửa thay vì xóa các giờ đó khỏi chuỗi thời gian?*
> **Trả lời:** Graph WaveNet sử dụng tích chập nhân quả giãn nở (*dilated causal convolution*) trên trục thời gian đều `Δt = 1 giờ`. Xóa 1.409 giờ đóng cửa sẽ làm đứt gãy chu kỳ 24 giờ (`lag-24`) và khiến giờ mở cửa 05:00 bị ghép liền kề với giờ đóng cửa 00:00. Điền `0` đồng thời truyền cờ nhị phân `is_operating_hour` vào `X_dynamic` giúp mô hình nhận diện chính xác nhịp đóng/mở cửa hàng ngày.

### Câu hỏi 7: *Ba tháng cuối năm 2026 (`T9–T11/2026`) mang nhãn `_provisional` của BART — nhóm đảm bảo kết quả kiểm thử đáng tin cậy bằng cách nào?*
> **Trả lời:** Trước khi đưa vào tập Test, pipeline tự động kiểm tra độ phủ ngày và độ lệch lưu lượng so với 8 tháng settled `2026-01..08`: cả 3 tháng đều đủ 100% số ngày và không sụt giảm bất thường (`+6,46%`, `+12,28%`, `+3,07%`). Quan trọng hơn, ở Bước 2 mô hình sẽ báo cáo song song chỉ số đánh giá trên cả tập Test đầy đủ và tập con *settled-only* (`2025-07..2026-08`) để loại trừ mọi nghi ngờ về sai số số liệu tạm tính.

---

## Phụ lục: Danh mục bảng số liệu & biểu đồ sinh tự động

- **Bảng số liệu (`reports/step1_evidence/`):**
  - [dataset_overview.csv](file:///d:/BART/reports/step1_evidence/tables/dataset_overview.csv) / [dataset_overview.md](file:///d:/BART/reports/step1_evidence/tables/dataset_overview.md)
  - [station_mapping.csv](file:///d:/BART/reports/step1_evidence/tables/station_mapping.csv)
  - [line_comparison.csv](file:///d:/BART/reports/step1_evidence/tables/line_comparison.csv)
  - [yellow_line_bidirectional_stats.csv](file:///d:/BART/reports/step1_evidence/tables/yellow_line_bidirectional_stats.csv)
  - [assignment_comparison.csv](file:///d:/BART/reports/step1_evidence/tables/assignment_comparison.csv)
  - [weekday_and_exogenous_stats.csv](file:///d:/BART/reports/step1_evidence/tables/weekday_and_exogenous_stats.csv)
  - [conservation_verification.csv](file:///d:/BART/reports/step1_evidence/tables/conservation_verification.csv)
  - [verification_report.txt](file:///d:/BART/reports/step1_evidence/verification_report.txt)
- **Biểu đồ 300 DPI sẵn sàng chèn slide (`reports/step1_evidence/`):**
  - [fig1_bart_network_map.png](file:///d:/BART/reports/step1_evidence/figures/fig1_bart_network_map.png)
  - [fig2_yellow_tidal_flow_24h.png](file:///d:/BART/reports/step1_evidence/figures/fig2_yellow_tidal_flow_24h.png)
  - [fig3_weekday_variation_vs_gtfs.png](file:///d:/BART/reports/step1_evidence/figures/fig3_weekday_variation_vs_gtfs.png)
  - [fig4_weather_holiday_impact.png](file:///d:/BART/reports/step1_evidence/figures/fig4_weather_holiday_impact.png)
  - [fig5_covid_regime_shift_2019_2026.png](file:///d:/BART/reports/step1_evidence/figures/fig5_covid_regime_shift_2019_2026.png)
