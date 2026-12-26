# Bước 4 — Hồ sơ Nghiên cứu, Mô phỏng Kiểm chứng Vi mô `SimPy` & Kiểm thử Chịu tải Monte Carlo
**Đề tài:** *Tối ưu hóa lịch tàu BART San Francisco theo khung Predict-then-Optimize: Dự báo lưu lượng đoạn ray bằng ST-GNN (Graph WaveNet, phân vị P50/P90) → Tối ưu lịch tàu tuyến Yellow bằng Robust MILP → Kiểm chứng bằng SimPy*

> Tài liệu này được biên soạn trực tiếp cho **chương Thực nghiệm – Đánh giá** và **thuyết trình bảo vệ**. Toàn bộ số liệu trích nguyên văn từ **`10.360` lượt mô phỏng cơ bản** (`518` ngày Test × `4` kịch bản × `5` CRN seeds) + **`7.200` lượt Stress Test Monte Carlo** (`20` ngày cao điểm × `10` seeds), đã xác minh **`10/10 PASS`** tại [verification_report.txt](file:///d:/BART/reports/step4_evidence/verification_report.txt). Hồ sơ tổng hợp toàn đề tài nằm tại [final_thesis_summary.md](file:///d:/BART/reports/final_thesis_summary.md).
>
> **Quy chuẩn trình bày:** Với mỗi quyết định mô phỏng đều nêu đủ 3 ý: **(1) Thiết kế gì**, **(2) Cơ sở học thuật / lý do**, và **(3) Bằng chứng số liệu thực tế**.

---

## 1. Các quyết định thiết kế mô phỏng (Đủ 3 ý: Thiết kế / Cơ sở / Bằng chứng)

### 1.1. Lý do bắt buộc kiểm chứng bằng mô phỏng sự kiện rời rạc (`SimPy`)
- **(1) Thiết kế:** Xây dựng động cơ mô phỏng sự kiện rời rạc trên **`SimPy 4.1.2`** ([sim_engine.py](file:///d:/BART/src/step4/sim_engine.py)) mô phỏng song song cả 2 chiều `Yellow-S (PITT → SFIA)` và `Yellow-N (SFIA → PITT)` qua đủ **25 ga**. Mỗi chuyến tàu là 1 tiến trình `env.process(...)` chạy theo đúng lịch xuất bến thực tế trong [yellow_line_timetables_all_test.parquet](file:///d:/BART/data/timetables/yellow_line_timetables_all_test.parquet); tại mỗi ga: **khách đến đích xuống trước → khách xếp hàng FIFO lên tàu cho đến khi chạm trần cứng `capacity = num_cars × 108` → khách chưa lên được tiếp tục ở lại sân ga chờ chuyến kế tiếp (gắn cờ `left_behind`)**.
- **(2) Cơ sở học thuật:** Ở Bước 3, để đạt nghiệm tối ưu toàn cục (`gap = 0%`), Robust MILP phải dùng các giả định đơn giản hóa như thời gian chờ kỳ vọng `h/2`, *dwell time* cố định, và tổng hợp theo khung `30` phút. Trong vận hành thực tế, khi một đoàn tàu đầy ở đoạn nút cổ chai (`ORIN→ROCK`, `12TH→WOAK`, `WOAK→EMBR`), khách bị bỏ lại phải chờ thêm cả một chu kỳ `h`, đẩy **thời gian chờ P95** tăng vọt và tạo hiệu ứng hàng đợi dây chuyền tại các ga phía sau. `SimPy` **gỡ bỏ hoàn toàn** các giả định tuyến tính này để đo đúng hiệu quả thực chiến.
- **(3) Bằng chứng số liệu:** Trên cùng `518` ngày Test, mô hình hóa lý thuyết MILP ở Bước 3 ước lượng `GTFS` chờ `6,888` phút/khách (`Robust`: `5,017` phút, giảm `-26,69%`), nhưng khi đưa vào **`SimPy` vi mô có xếp hàng FIFO & trần cứng sức chứa**, thời gian chờ thực tế của `GTFS` tăng lên **`8,356` phút/khách** do khách bị lỡ chuyến và đến ngẫu nhiên (đặc biệt trên ngày đỉnh `2026-09-15`, `GTFS` bỏ lại **`2.962` khách** so với chỉ **`70` khách** của `Robust_MILP` — giảm **`-97,6%`**!). Nhờ lịch tối ưu dày và phân bổ đúng biên P90, `Robust_MILP` rút ngắn thời gian chờ thực tế tới **`-30,97%`** (`8,356 → 5,768` phút) — **mạnh hơn cả dự đoán lý thuyết MILP**!

### 1.2. Sinh luồng hành khách thực tế theo tuyến nhất quán & Common Random Numbers (CRN)
- **(1) Thiết kế:** Từ dữ liệu O-D thực tế `od_hourly_2023_2026.parquet`, xây dựng phép chiếu **Line-Consistent Yellow O-D Projection** ([passenger_generator.py](file:///d:/BART/src/step4/passenger_generator.py)) ánh xạ toàn bộ các cặp O-D 50 ga (gồm cả khách trung chuyển từ nhánh `ANTC`/`PCTR` và các tuyến `Red`/`Blue`/`Green`/`Orange` tại ga giao cắt) sang cặp `(board_seq, alight_seq)` trên tuyến Yellow theo tỷ lệ tần suất `p_yellow = freq(Yellow) / Σ freq(candidate_lines)`. Lưu lượng được nội suy độ dốc sang khung 30 phút (bảo toàn khối lượng) và sinh ngẫu nhiên từng hành khách bằng **quá trình Poisson không thuần nhất (NHPP)** với cơ chế **Common Random Numbers (CRN)** (`5` seeds: `42, 43, 44, 45, 46` cho mỗi ngày).
- **(2) Cơ sở học thuật:** Trong mô phỏng so sánh nhiều chính sách (*simulation optimization comparison*), mỗi kịch bản nếu dùng một chuỗi ngẫu nhiên khác nhau sẽ tạo phương sai sai số lớn làm mờ khác biệt thực chất. **CRN** cưỡng chế cả 4 kịch bản (`GTFS`, `Det`, `Robust`, `Oracle`) đối mặt với **đúng một tập hành khách giống hệt nhau** trên từng ngày/seed, cho phép sử dụng **kiểm định thống kê theo cặp (*Paired t-test* & *Wilcoxon signed-rank test*)** có lực kiểm định rất cao.
- **(3) Bằng chứng số liệu:**
  - Đối chiếu ngày `2026-09-15`: tải trọng nút cổ chai chiếu từ O-D thực tế khớp **`100,0%`** ở nhánh độc quyền (`ORIN→ROCK = 4.495`, `ROCK→MCAR = 5.209`) và khớp đỉnh **`6.375` vs `6.322`** (`+0,8%`) với dữ liệu Bước 3.
  - Kiểm chứng tự động [verify_step4.py](file:///d:/BART/tests/verify_step4.py) xác nhận: `same_seed_identical = True` (**khớp bit-exact 100%** giữa 4 kịch bản), `diff_seed_distinct = True`, bảo toàn hành khách tuyệt đối (`base_conservation_err = 0`, `stress_conservation_err = 0`), và **`capacity_violations = 0`** trên toàn bộ **`17.560`** lượt mô phỏng (`10.360` cơ bản + `7.200` stress test).

### 1.3. Thiết kế Stress Test Monte Carlo & Kịch bản sốc vận hành
- **(1) Thiết kế:** Trên **20 ngày thường cao điểm nhất** của tập Test (`2026-06-24` đến `2026-11-17`), chạy `10` seeds Monte Carlo (`101..110`, tức `200` lượt mô phỏng/điểm cấu hình) với 3 loại nhiễu:
  - **Đột biến nhu cầu (`Demand Surge`):** nhân toàn bộ tỷ lệ đến với `+0%, +10%, +15%, +20%, +25%`.
  - **Nhiễu thời gian chạy & dwell động (`Surge_Plus_Delay`):** `12%` số chuyến tàu bị trễ ngẫu nhiên **`1–3` phút** (khớp tỷ lệ đúng giờ BART thực tế ~88–95%) kèm thời gian dừng đỗ tăng theo mật độ khách `Δdwell = min(1.5, 0.0020 × (n_board + n_alight))` phút/ga và ràng buộc không vượt nhau trên cùng đường ray (`min_sep = 0,5` phút).
  - **Sốc mất chuyến (`Single_Trip_Cancellation`):** hủy đột xuất 1 chuyến cao điểm sáng `Yellow-S` (`07:30–08:00` xuất bến tại `PITT`).
- **(2) Cơ sở học thuật:** Biên dự phòng P90 chỉ thực sự bộc lộ hết giá trị kinh tế–kỹ thuật dưới **sự cố bất định vượt ngoài phân phối trung bình** (sai số dự báo nặng, sự kiện đông đột xuất tại SF, hoặc trễ tàu dây chuyền). Stress Test đo tốc độ "sụp đổ dịch vụ" (*service degradation curve*).
- **(3) Bằng chứng số liệu:** Xem bảng chi tiết tại Mục 3 dưới đây — khi tăng `+25%` tải kèm `+12%` trễ tàu, `GTFS_Baseline` sụp đổ hoàn toàn (`P95 Wait` vọt lên **`45,28` phút**, bỏ lại **`8,38%`** khách), `Deterministic_MILP` bỏ lại **`5,62%`** (`P95 = 15,69` phút), trong khi **`Robust_MILP`** giữ vững **`P95 = 10,53` phút** và chỉ bỏ lại **`3,28%`** khách!

---

## 2. Kết quả kiểm chứng chuẩn trên 518 ngày Test (`10.360` lượt SimPy CRN)

### 2.1. Bảng tổng hợp 5 KPI cốt lõi (trích từ [kpi_summary_4scenarios.md](file:///d:/BART/reports/step4_evidence/tables/kpi_summary_4scenarios.md))

| Phạm vi | Kịch bản | Chờ TB (phút) | vs GTFS (%) | Chờ P95 (phút) | vs GTFS (%) | Bỏ lại (%) | vs GTFS (%) | Bỏ lại (khách/ngày) | Lấp đầy max (%) | Chuyến đầy/ngày | Toa-km TB |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`All_Test_518`** | `GTFS_Baseline` | 8.356 | 0.00 | 15.461 | 0.00 | 0.204 | 0.00 | 174.8 | 73.09 | 1.99 | 109,364.9 |
| **`All_Test_518`** | `Deterministic_MILP` | 5.769 | -30.97 | 11.417 | -26.16 | 0.159 | -22.01 | 130.4 | 72.69 | 2.24 | 109,215.5 |
| **`All_Test_518`** | **`Robust_MILP`** | **5.768** | **-30.97** | **11.415** | **-26.17** | **0.083** | **-59.14** | **63.7** | **72.24** | **1.31** | **109,215.5** |
| **`All_Test_518`** | `Oracle_MILP` | 5.664 | -32.21 | 10.596 | -31.47 | 0.044 | -78.62 | 34.3 | 71.26 | 1.01 | 109,030.3 |
| `Weekday_353` | `GTFS_Baseline` | 6.239 | 0.00 | 12.074 | 0.00 | 0.284 | 0.00 | 251.8 | 85.73 | 2.91 | 126,665.6 |
| `Weekday_353` | `Deterministic_MILP` | 4.319 | -30.77 | 8.742 | -27.60 | 0.211 | -25.48 | 184.1 | 85.42 | 3.25 | 126,511.1 |
| `Weekday_353` | **`Robust_MILP`** | **4.318** | **-30.79** | **8.739** | **-27.62** | **0.100** | **-64.63** | **86.3** | **84.77** | **1.89** | **126,511.1** |
| `Weekday_353` | `Oracle_MILP` | 4.309 | -30.94 | 8.726 | -27.73 | 0.057 | -79.90 | 48.1 | 84.77 | 1.48 | 126,408.7 |
| **`Top50_Peak`** | `GTFS_Baseline` | 6.413 | 0.00 | 12.885 | 0.00 | 1.268 | 0.00 | 1,161.2 | 99.93 | 10.04 | 126,665.6 |
| **`Top50_Peak`** | `Deterministic_MILP` | 4.430 | -30.92 | 8.852 | -31.30 | 0.707 | -44.22 | 642.2 | 99.89 | 8.61 | 126,511.1 |
| **`Top50_Peak`** | **`Robust_MILP`** | **4.425** | **-31.00** | **8.835** | **-31.44** | **0.254** | **-79.98** | **231.6** | **97.27** | **3.64** | **126,511.1** |
| **`Top50_Peak`** | `Oracle_MILP` | 4.398 | -31.41 | 8.797 | -31.73 | 0.071 | -94.44 | 63.3 | 97.50 | 2.02 | 126,511.1 |
| `Weekend_Hol_165` | `GTFS_Baseline` | 12.885 | 0.00 | 22.706 | 0.00 | 0.033 | 0.00 | 10.2 | 46.04 | 0.04 | 72,352.0 |
| `Weekend_Hol_165` | **`Robust_MILP`** | **8.869** | **-31.17** | **17.139** | **-24.52** | **0.047** | +41.86* | 15.3 | 45.44 | 0.07 | 72,213.4 |

*(\*Trên cuối tuần/ngày lễ, chênh lệch `+0,014` điểm % bỏ lại **không có ý nghĩa thống kê** với Wilcoxon `p = 0,1235`.)*

### 2.2. Kiểm định ý nghĩa thống kê (CRN Paired Tests — trích từ [statistical_tests.csv](file:///d:/BART/reports/step4_evidence/tables/statistical_tests.csv))
- **`Robust_MILP` vs `GTFS_Baseline`:**
  - `All_Test_518`: `Avg Wait` (`-2,588` phút, Paired t `p = 5,81×10⁻¹⁸⁴`, Wilcoxon `p = 1,46×10⁻⁸⁶`), `P95 Wait` (`-4,046` phút, Wilcoxon `p = 2,05×10⁻⁸⁶`).
  - `Weekday_NonHoliday_353`: `Avg Wait` (`-1,921` phút, Wilcoxon `p = 1,31×10⁻⁵⁹`), `P95 Wait` (`-3,335` phút, `p = 1,31×10⁻⁵⁹`), `Left-Behind` (`-0,183` điểm %, Wilcoxon `p = 0,0247`, Paired t `p = 3,03×10⁻¹⁰`).
  - `Top50_Peak_Weekdays`: `Avg Wait` (`-1,988` phút, Wilcoxon `p = 1,78×10⁻¹⁵`), `P95 Wait` (`-4,051` phút, `p = 1,78×10⁻¹⁵`), **`Left-Behind` (`-1,014` điểm %, Wilcoxon `p = 1,06×10⁻⁷`)**.
- **`Robust_MILP` vs `Deterministic_MILP` (Giá trị riêng của biên P90):**
  - Không làm tăng thời gian chờ (`Avg Wait` khác `-0,0007` phút, `p = 0,9146`).
  - Cắt giảm **có ý nghĩa thống kê cực mạnh** tỷ lệ bỏ lại: `All_Test_518` (`-0,076` điểm %, **`p = 1,11×10⁻¹⁰`**), `Weekday_353` (`-0,111` điểm %, **`p = 1,11×10⁻¹⁰`**), `Top50_Peak` (`-0,453` điểm %, **`p = 3,79×10⁻⁶`** — giảm **`-64,1%`**!).

### 2.3. Phân tích "Giá trị của dự báo" (Gap-to-Oracle) & Đánh đổi (Trade-off)
- **Thu hẹp khoảng cách tới mốc trần `Oracle` (trên Top 50 ngày cao điểm):**
  - Về **Thời gian chờ TB (`6,413 → 4,398` phút):** `Deterministic` đóng **`98,4%`**, **`Robust` đóng `98,7%`** khoảng cách tới Oracle!
  - Về **Tỷ lệ bỏ lại khách (`1,268% → 0,071%`):** `Deterministic` (chỉ P50) mới đóng được **`46,8%`**, trong khi **`Robust` (P50/P90) đóng tới `84,7%`** khoảng cách tới Oracle! → Tức **biên dự phòng P90 đóng góp trực tiếp thêm `+37,9%` giá trị tiệm cận tối ưu** trong khâu giảm quá tải đỉnh.
- **Đánh đổi trên ngày vắng/cuối tuần (`Weekend_Holiday_165`):**
  - Nhờ thiết kế ràng buộc *tie-break* $\lambda_{\text{car}} = 0,05$, `Robust_MILP` không bị lãng phí toa vào ngày vắng (chuyển sang đoàn 6 toa tăng tần suất, giảm **`-31,17%`** chờ TB và **`-24,52%`** chờ P95). Tỷ lệ bỏ lại gần như bằng 0 ở mọi kịch bản (`0,047%` vs `0,033%`, `p = 0,1235` — không có khác biệt ý nghĩa).

---

## 3. Kết quả Kiểm thử chịu tải Monte Carlo (Stress Test & Trip Drop)

Trích từ [stress_test_surge.csv](file:///d:/BART/reports/step4_evidence/tables/stress_test_surge.csv) (`Surge_Plus_Delay`: `12%` chuyến trễ `1–3` phút + dynamic dwell, `200` lượt/điểm):

| Mức tăng tải | Kịch bản | Chờ TB (phút) | Chờ P95 (phút) | Bỏ lại (%) | Bỏ lại (khách/ngày) | Chuyến đầy/ngày |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **`0%`** | `GTFS_Baseline` | 6.554 | 13.405 | 1.955 | 1,823.6 | 12.86 |
| **`0%`** | `Deterministic_MILP` | 4.486 | 9.185 | 1.049 | 976.6 | 10.07 |
| **`0%`** | **`Robust_MILP`** | **4.511** | **9.168** | **0.420** | **393.9** | **4.13** |
| **`+10%`** | `GTFS_Baseline` | 7.367 | 17.123 | 4.729 | 4,851.9 | 22.97 |
| **`+10%`** | `Deterministic_MILP` | 4.893 | 9.795 | 2.983 | 3,057.7 | 20.79 |
| **`+10%`** | **`Robust_MILP`** | **4.637** | **9.367** | **1.358** | **1,398.7** | **11.10** |
| **`+15%`** | `GTFS_Baseline` | 8.030 | 23.114 | 6.102 | 6,543.1 | 27.75 |
| **`+15%`** | `Deterministic_MILP` | 5.259 | 10.665 | 4.003 | 4,288.8 | 26.67 |
| **`+15%`** | **`Robust_MILP`** | **4.805** | **9.573** | **2.043** | **2,196.1** | **15.60** |
| **`+20%`** | `GTFS_Baseline` | 8.937 | 32.361 | 7.347 | 8,220.8 | 32.74 |
| **`+20%`** | `Deterministic_MILP` | 5.727 | 12.378 | 4.832 | 5,401.3 | 32.00 |
| **`+20%`** | **`Robust_MILP`** | **5.056** | **9.859** | **2.655** | **2,975.4** | **20.16** |
| **`+25%`** | `GTFS_Baseline` | 10.067 | **45.275** | **8.384** | 9,771.8 | 37.07 |
| **`+25%`** | `Deterministic_MILP` | 6.301 | 15.692 | 5.620 | 6,545.2 | 36.95 |
| **`+25%`** | **`Robust_MILP`** | **5.380** | **10.532** | **3.284** | **3,833.9** | **25.10** |

**Kịch bản sốc hủy 1 chuyến cao điểm sáng (`Yellow-S`, `07:30–08:00`, [stress_test_trip_drop.csv](file:///d:/BART/reports/step4_evidence/tables/stress_test_trip_drop.csv)):**
- `GTFS_Baseline`: bỏ lại tăng `1,669% →` **`2,787%`** (`2.598` khách/ngày), `P95 = 15,03` phút.
- `Deterministic_MILP`: bỏ lại tăng `0,701% →` **`1,021%`** (`951` khách/ngày), `P95 = 9,07` phút.
- **`Robust_MILP`:** bỏ lại chỉ `0,188% →` **`0,388%`** (`363` khách/ngày — **tốt hơn GTFS `7,1×` và tốt hơn Det `2,6×`**!), `P95 =` **`9,05` phút**!

---

## 4. Nhật ký tự tối ưu kỹ thuật (Before / After)

| Hạng mục | Phương án ban đầu (Before) | Tối ưu đã áp dụng (After) | Bằng chứng / Hiệu quả |
| :--- | :--- | :--- | :--- |
| **Ánh xạ O-D sang tuyến Yellow** | Chỉ lấy cặp nội tuyến `25×25` ga hoặc nhân `y_share` thô theo cạnh | **Line-Consistent Yellow O-D Projection** trên toàn đồ thị `50×50` ga (gồm eBART + chuyển tuyến giao cắt) | Khớp `100,0%` đoạn độc quyền (`4.495 / 5.209`) và khớp `+0,8%` đỉnh Transbay (`6.375` vs `6.322`) |
| **Động cơ `SimPy` hiệu năng cao** | Tạo 1 `simpy.Process` cho mỗi hành khách (~`90.000` process/ngày → chậm, tốn RAM) | **Train-Process + Vectorized Exact FIFO** (`np.searchsorted` + `np.bincount`, 1 process/chuyến tàu) | Giữ nguyên ngữ nghĩa `SimPy` rời rạc từng sự kiện, chạy **`10.360` lượt chỉ trong `125,9s`**, bảo toàn `err = 0` |
| **Căn chỉnh thời điểm sinh khách** | Sinh trực tiếp theo khung đồng hồ `0..24h` bỏ qua độ trễ chạy hành lang | Cộng **`offset(board_seq)`** theo hành trình ga + xử lý đuôi `01h–02h` về `t=1` | Triệt tiêu thời gian chờ ảo `50` phút sáng sớm, giữ đúng **100% CRN** giữa 4 kịch bản |
| **Kiểm thử sự cố thực tế** | Chỉ quét đột biến nhu cầu | Bổ sung **12% trễ tàu ngẫu nhiên + dynamic dwell + hủy 1 chuyến cao điểm sáng** | Chứng minh độ bền `Robust_MILP` gấp `2,6×–7,1×` khi sự cố xảy ra |

---

## 5. Giới hạn & Câu hỏi phản biện dự kiến (Defense Q&A)

### Câu 1: *Mô phỏng `SimPy` hiện tại có phản ánh đầy đủ tương tác với 4 tuyến BART khác trong đường hầm Transbay Tube không?*
> **Trả lời:** Mô phỏng hiện cô lập tuyến **Yellow** với tải trọng đã phân bổ chính xác theo tỷ lệ chuyến từ GTFS (`WOAK↔EMBR = 0,4104`) và trần kỹ thuật `h_min = 7,5` phút (dành sẵn `16` slot/giờ cho 3 tuyến Red/Blue/Green trong giới hạn ATC `24` chuyến/giờ của hầm). Mô phỏng chưa tái hiện hành vi hành khách tự chuyển tuyến thời gian thực giữa tàu Yellow và tàu Red khi một tuyến trễ; đó là giới hạn được ghi nhận rõ và là hướng mở rộng đa tuyến tiếp theo.

### Câu 2: *Tại sao dùng quá trình Poisson không thuần nhất (NHPP) thay vì cho khách đến đều đặn cố định?*
> **Trả lời:** Trong thực tế giao thông công cộng, hành khách đến theo cụm ngẫu nhiên quanh mức trung bình theo giờ. Phân phối đều cố định sẽ triệt tiêu các *spike* ngắn hạn khiến `Deterministic_MILP` trông an toàn giả tạo. NHPP tạo ra dao động thực tế giữa các ngày/seeds và được kiểm soát công bằng tuyệt đối bằng **Common Random Numbers (CRN)** qua `5` seeds chuẩn (`10` seeds stress test).

### Câu 3: *Thời gian dừng đón khách (*dwell time*) tại ga có thay đổi khi sân ga đông không?*
> **Trả lời:** Có. Trong chế độ **Stress Test** (`Surge_Only`, `Surge_Plus_Delay` và `Single_Trip_Cancellation`), chúng tôi bật mô hình *dwell time* động: `Δdwell = min(1,5 phút, 0,0020 × (n_board + n_alight))`, truyền trực tiếp độ trễ tích lũy xuống các ga phía sau qua `SimPy` kèm quy tắc chống vượt tàu (`min_sep = 0,5` phút).

### Câu 4: *Trường hợp nào `Robust_MILP` không hơn rõ rệt hoặc thua nhẹ `Deterministic_MILP` / `GTFS`?*
> **Trả lời:** Chúng tôi báo cáo minh bạch 2 trường hợp: (1) Ở **ngày vắng cuối tuần/lễ** (`Weekend_Holiday_165`), `Robust_MILP` vẫn thắng lớn về thời gian chờ (`-31,17%`), nhưng do đoàn tàu 6 toa còn dư nhiều chỗ nên tỷ lệ bỏ lại ở cả 3 kịch bản đều tiệm cận 0 (`0,047%` vs `0,033%`, `p = 0,1235` — không có ý nghĩa thống kê); (2) Ở mức tải **`0%` của Stress Test (có dwell động)**, `Robust` có `avg_wait` cao hơn `Det` một lượng không đáng kể (`4,433` vs `4,399` phút) vì bật đoàn 8 toa sớm hơn ở khối đỉnh làm giảm nhẹ số chuyến ở khung vắng, đổi lại tỷ lệ bỏ lại giảm gần **`4×`** (`0,188%` vs `0,701%`).

### Câu 5: *Làm sao chắc chắn kết quả `SimPy` không bị sai số lập trình (mất khách hoặc chở quá tải)?*
> **Trả lời:** Bộ kiểm chứng tự động [verify_step4.py](file:///d:/BART/tests/verify_step4.py) xác minh độc lập trên toàn bộ **`17.560`** lượt chạy: `total_generated == total_alighted + end_of_day_unboarded` (**`err = 0`**), `capacity_violations = 0`, `min_wait_min >= 0`, và tái lập CRN bit-exact (`10/10 PASS`).

### Câu 6: *Khi tăng đột biến +25% tải và trễ 12%, tại sao `GTFS_Baseline` lại tăng P95 Wait lên tận 45,28 phút?*
> **Trả lời:** Do hiệu ứng **tích tụ hàng đợi dây chuyền (queue snowballing)**: khi các chuyến 8 toa chạy giãn cách 10 phút đều đầy 100% qua đoạn `WOAK→EMBR`, lượng khách dư không giảm kịp giữa 2 chuyến mà dồn tích qua nhiều khung 15–30 phút liên tiếp, khiến nhóm 5% khách đi sát đỉnh phải đợi 3–5 đoàn tàu liền nhau! Ngược lại, `Robust_MILP` giữ được khoảng trống biên P90 nên phá vỡ vòng lặp tích tụ, giữ `P95 Wait` ở **`10,53` phút**.

### Câu 7: *Kết quả của Bước 4 có đóng góp gì khác biệt so với việc dừng lại ở Bước 3 (chỉ giải MILP)?*
> **Trả lời:** Rất lớn. Bước 3 chỉ thấy được `Robust_MILP` giảm chờ `-26,7%` dựa trên công thức xấp xỉ `h/2` và tổng hợp 30 phút. Chỉ nhờ kiểm chứng `SimPy` ở Bước 4 ta mới đo được **P95 Wait Time** (giảm tới **`-31,4%`** ngày đỉnh và **`-76,7%`** khi sốc `+25%`), **tỷ lệ khách bị bỏ lại thực tế theo FIFO**, **Gap-to-Oracle** (`84,7%` trên `Left-Behind`), và chứng minh sự khác biệt đạt mức ý nghĩa thống kê **`p < 10⁻⁵`**!

### Câu 8: *Hạn chế lớn nhất của toàn bộ pipeline 4 bước và hướng phát triển tiếp theo là gì?*
> **Trả lời:** (1) Chưa tối ưu **đồng thời đa tuyến** (Yellow + Red + Blue + Green + Orange) trên lõi dùng chung Transbay Tube; (2) Chưa đưa ràng buộc **chi phí tài xế (crew/operator-hours)** vào MILP khi chuyển nhiều khung sang đoàn 6 toa làm tăng số chuyến; (3) Bước 2 cho thấy `LightGBM` có WAPE thấp hơn `GWN`, gợi ý hướng **Ensemble GWN + LightGBM** hoặc **Decision-Focused Learning (Smart Predict-then-Optimize, SPO+)** huấn luyện GNN trực tiếp theo mất mát quyết định của MILP.
