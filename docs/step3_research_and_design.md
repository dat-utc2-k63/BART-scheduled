# Bước 3 — Hồ sơ Nghiên cứu, Mô hình hóa Robust MILP & Sinh Bảng Giờ Tuyến Yellow
**Đề tài:** *Tối ưu hóa lịch tàu BART San Francisco theo khung Predict-then-Optimize: Dự báo lưu lượng đoạn ray bằng ST-GNN (Graph WaveNet, phân vị P50/P90) → Tối ưu lịch tàu tuyến Yellow bằng Robust MILP → Kiểm chứng bằng SimPy*

> Tài liệu này được biên soạn trực tiếp để phục vụ **viết báo cáo khóa luận/đồ án** và **thuyết trình bảo vệ**. Mọi thông số, ràng buộc và kết quả thực nghiệm khớp 100% với đầu ra đã kiểm chứng của **Bước 1** ([step1_research_and_design.md](file:///d:/BART/docs/step1_research_and_design.md)), **Bước 2** ([step2_research_and_design.md](file:///d:/BART/docs/step2_research_and_design.md)) và báo cáo kiểm chứng tự động [verification_report.txt](file:///d:/BART/reports/step3_evidence/verification_report.txt) (**`17/17 PASS`**).
>
> **Quy chuẩn trình bày:** Với mỗi quyết định mô hình hóa đều nêu đủ 3 ý: **(1) Chọn cái gì**, **(2) Cơ sở toán học / học thuật**, và **(3) Bằng chứng số liệu thực tế** trích nguyên văn từ [step3_metrics_digest.json](file:///d:/BART/reports/step3_evidence/step3_metrics_digest.json).

---

## 1. Công thức toán học đầy đủ của Robust MILP

### 1.1. Tập chỉ số & Tham số đầu vào
- **Khung thời gian lập lịch $t \in \mathcal{T}$:** Các khung $\Delta = 30$ phút hoạt động khớp đúng lịch GTFS gốc của từng loại ngày:
  - `Weekday`: `00:00–01:00` (`t=0,1`) + `05:00–24:00` (`t=10..47`) → **`40` khung**.
  - `Saturday`: `00:00–01:00` (`t=0,1`) + `06:00–24:00` (`t=12..47`) → **`38` khung**.
  - `Sunday`: `00:00–01:00` (`t=0,1`) + `08:00–24:00` (`t=16..47`) → **`34` khung**.
- **Chiều chạy $d \in \mathcal{D} = \{0\ (\text{Yellow-S: PITT}\to\text{SFIA}),\ 1\ (\text{Yellow-N: SFIA}\to\text{PITT})\}$** (25 ga, 24 đoạn ray/chiều).
- **Khối độ dài toa $p \in \mathcal{P}$ (yard-feasible macro-periods):** `Late_Night (00–01h)`, `Early_AM (05–07h)`, `AM_Peak (07–10h)`, `Midday (10–16h)`, `PM_Peak (16–19h)`, `Evening (19–24h)`. Ký hiệu $p(t)$ là khối chứa khung $t$.
- **Tập giãn cách ứng viên $k \in \mathcal{K}$:** $\mathcal{H} = \{7.5,\ 10,\ 12,\ 15,\ 20,\ 30\}$ phút → số chuyến/30 phút $n_k = \Delta / h_k \in \{4,\ 3,\ 2.5,\ 2,\ 1.5,\ 1\}$. Mốc $h_{\min} = 7.5$ phút (`8` chuyến/giờ tối đa cho tuyến Yellow) phù hợp trần tín hiệu ATC `24` chuyến/giờ dùng chung 4 tuyến trong đường hầm Transbay Tube.
- **Tập độ dài đoàn tàu $m \in \mathcal{M}$:** $\mathcal{C} = \{6,\ 8,\ 10\}$ toa (theo `yellow_line_baseline.json`, dòng toa BART Fleet of the Future D/E: `54` ghế/toa, sức chứa danh định `120` khách/toa, crush `190`). Áp hệ số phân bố đều trên tàu chuẩn TCQSM `0,90` → **sức chứa hiệu dụng $C_{\text{eff}} = 108$ khách/toa** (khớp chính xác chuẩn `2,0 × 54` ghế). Sức chứa cung ứng của tổ hợp $(k, m)$ là $Q_{k,m} = n_k \cdot c_m \cdot C_{\text{eff}}$.
- **Chiều dài hành lang & thời gian quay vòng:** $L_0 = L_1 = 77,2351\text{ km}$ (`PITT ↔ SFIA`); thời gian chạy 1 chiều `Yellow-S = 86,5` phút, `Yellow-N = 85,0` phút (không tính dwell ga cuối `PITT`), cộng `8,0` phút quay đầu ga cuối → $T_{\text{half}} = 94,5$ phút.
- **Phân bổ tải trọng đoạn dùng chung (`yellow_trip_share`):** Trên đoạn độc quyền Yellow (`PITT..MCAR`) lấy `share = 1.0`. Trên các đoạn dùng chung 2–4 tuyến (`MCAR..SFIA`), nhân tỷ trọng chuyến Yellow trích trực tiếp từ GTFS theo `service_type` (ví dụ Weekday: `WOAK↔EMBR = 0,4104`, `12TH↔WOAK = 0,6959`, `MCAR↔19TH = 0,4952`, `DALY↔COLM = 0,6959`).
- **Dữ liệu nhu cầu đầu vào (từ Bước 2, đã phân rã sang 30 phút):**
  - $D_{t,d}$: tổng lượt hành khách lên tàu kỳ vọng (lấy từ **`P50`**).
  - $L^{\max}_{t,d}$: tải trọng đoạn nút cổ chai lớn nhất trên 24 chặng (lấy từ **`P90 Calibrated`** đối với `Robust_MILP`, **`P50`** đối với `Deterministic_MILP`, **`Ground Truth`** đối với `Oracle_MILP`).
- **Ngân sách & trần đội xe:**
  - $B^{\text{GTFS}}_{\text{car-km}}$: `Weekday = 126.665,56` toa-km (`205` chuyến × `8` toa), `Saturday = 69.820,53` (`113` chuyến), `Sunday = 62.405,96` (`101` chuyến).
  - Trần đoàn tàu đồng thời $N_{\text{train}}^{\max} = 24$, trần toa đồng thời $N_{\text{car}}^{\max} = 192$, bước nhảy giãn cách tối đa $\Delta k^{\max} = 2$, độ lệch chuyến cuối ngày giữa 2 chiều $\Delta_{\text{dir}}^{\max} = 4$.
  - Trọng số hàm mục tiêu: $\beta = 30,0$ (phút-khách phạt trên mỗi khách quá tải dồn khung) và $\lambda_{\text{car}} = 0,05$ phút-khách/toa-km (*tie-breaker* chống lãng phí toa ở ngày vắng/lễ; riêng quét Pareto dùng $\lambda_{\text{car}} = 0,02$).

### 1.2. Biến quyết định
- $x_{t,d,k,m} \in \{0, 1\}$: bằng `1` nếu khung $t$, chiều $d$ chọn đồng thời giãn cách $h_k$ và đoàn tàu $c_m$ toa.
- $y_{p,d,m} \in \{0, 1\}$: bằng `1` nếu khối lớn $p$, chiều $d$ dùng thống nhất đoàn tàu $c_m$ toa.
- $u_{t,d} \ge 0$: lượng hành khách quá tải tại đoạn nút cổ chai bị dồn sang khung $t+1$ (reset `0` qua khoảng nghỉ đêm).

### 1.3. Hàm mục tiêu & Các nhóm ràng buộc
$$\min_{x, y, u} \quad \sum_{t \in \mathcal{T}} \sum_{d \in \mathcal{D}} \left[ D_{t,d} \sum_{k,m} \frac{h_k}{2}\, x_{t,d,k,m} + \beta\, u_{t,d} + \lambda_{\text{car}} \sum_{k,m} n_k c_m L_d\, x_{t,d,k,m} \right]$$

Chịu 6 nhóm ràng buộc tuyến tính cứng:
1. **Chọn duy nhất & cố định độ dài toa theo khối lớn (yard-feasible):**
   $$\sum_{m \in \mathcal{M}} y_{p,d,m} = 1 \quad \forall p, d; \qquad \sum_{k \in \mathcal{K}} x_{t,d,k,m} = y_{p(t),d,m} \quad \forall t, d, m$$
   *(Hệ quả tất yếu: $\sum_{k,m} x_{t,d,k,m} = 1\ \forall t, d$.)*
2. **Cân bằng sức chứa có dồn hàng đợi (theo biên bảo vệ P90):**
   $$u_{t,d} - \mathbb{I}[\text{liền kề}]\, u_{t-1,d} + \sum_{k,m} Q_{k,m}\, x_{t,d,k,m} \ge L^{\max}_{t,d} \quad \forall t, d$$
3. **Ngân sách tổng toa-km ($\varepsilon$-Constraint):**
   $$\sum_{t,d,k,m} n_k c_m L_d\, x_{t,d,k,m} \le (1 + \varepsilon)\, B^{\text{GTFS}}_{\text{car-km}}$$
4. **Giới hạn đội tàu & tổng số toa hoạt động đồng thời:**
   $$\sum_{d,k,m} \frac{T_{\text{half}}}{h_k}\, x_{t,d,k,m} \le 24, \qquad \sum_{d,k,m} \frac{T_{\text{half}}}{h_k}\, c_m\, x_{t,d,k,m} \le 192 \qquad \forall t$$
5. **Chuyển tiếp tần suất mượt giữa hai khung liên tiếp:**
   $$-2 \le \sum_{k,m} k\, x_{t+1,d,k,m} - \sum_{k,m} k\, x_{t,d,k,m} \le 2 \qquad \forall t \text{ liền kề}, d$$
6. **Cân bằng số chuyến 2 chiều cuối ngày (quay đầu ga cuối):**
   $$-4 \le \sum_{t,k,m} n_k \left(x_{t,0,k,m} - x_{t,1,k,m}\right) \le 4$$

---

## 2. Các quyết định mô hình hóa cốt lõi (Đủ 3 ý: Chọn gì / Cơ sở / Bằng chứng)

### 2.1. Kỹ thuật tuyến tính hóa bằng tổ hợp nhị phân $(h_k, c_m)$
- **(1) Chọn:** Gộp đồng thời cặp ứng viên giãn cách và độ dài tàu vào biến nhị phân 4 chỉ số $x_{t,d,k,m} \in \{0,1\}$ và giải bằng bộ giải mã nguồn mở **`HiGHS`** (`scipy.optimize.milp`, `mip_rel_gap = 0.0`).
- **(2) Cơ sở toán học:** Nếu đặt biến tần suất $f_{t,d}$ và số toa $c_{t,d}$ độc lập, tích năng lực cung ứng $f_{t,d} \cdot c_{t,d} \cdot C_{\text{eff}}$ và toa-km $f_{t,d} \cdot c_{t,d} \cdot L_d$ đều **phi tuyến song tuyến tính (*bilinear*)**, biến bài toán thành MINLP khó chứng minh tối ưu toàn cục. Liệt kê rời rạc $|\mathcal{K}| \times |\mathcal{M}| = 6 \times 3 = 18$ cấu hình hợp lệ khôi phục cấu trúc **MILP thuần tuyến tính** hoàn toàn.
- **(3) Bằng chứng số liệu:** Trên toàn bộ **`1.554` bài toán** (`518` ngày Test × `3` kịch bản MILP), `HiGHS` giải **`100% Optimal` (`non_opt = 0`)**, khoảng cách tối ưu cực đại **`max_gap = 5,966 × 10⁻¹⁶` (= 0%)**, tổng thời gian **`151,7s`** (`6` worker CPU; trung bình **`533,9–550,5 ms/ngày`**).

### 2.2. Ngân sách theo Tổng toa-km (Car-km) thay vì số chuyến
- **(1) Chọn:** Ràng buộc công bằng với lịch gốc GTFS thông qua trần **tổng toa-km/ngày** ($\le B^{\text{GTFS}}_{\text{car-km}}$), không khóa cứng số chuyến.
- **(2) Cơ sở học thuật:** Trong hệ thống tàu điện sử dụng đoàn tàu thay đổi độ dài (6/8/10 toa), **1 chuyến tàu 10 toa tiêu thụ năng lượng, mài mòn bánh/ray và chi phí bảo trì gần gấp `1,67×` chuyến 6 toa**. Nếu chỉ khóa số chuyến, bộ giải sẽ luôn chọn 10 toa ở mọi khung giờ để "ăn gian" công suất miễn phí; ngược lại khóa **toa-km** phản ánh đúng chi phí vận hành thực và cho phép trade-off kinh điển *"giảm số toa giờ vắng để tăng tần suất giảm thời gian chờ"*.
- **(3) Bằng chứng số liệu:** Ở cùng ngân sách toa-km (thực dùng **`-0,13%`** so với GTFS trên `518` ngày: `109.215,5` vs `109.364,9` toa-km/ngày), **`Robust_MILP`** chuyển sang chạy **6 toa** (`98,8%` số khung) kết hợp bật **8 toa** đúng vào các khối cao điểm có tải P90 lớn (`1,2%` toàn năm; `1,8%` ngày thường không lễ), nâng số chuyến TB từ `177,0` → **`234,4` chuyến/ngày** để cắt giảm thời gian chờ TB **`-26,69%`** (`6,888` → **`5,017` phút/khách**) mà vẫn giảm quá tải **`-82,7%`**.

### 2.3. Phân rã thời gian 1 giờ → 30 phút bảo toàn khối lượng & Sinh bảng giờ liên tục
- **(1) Chọn:** Phép chia tỷ lệ theo độ dốc 2 bên $s_0 = (3 F_h + F_{h-1})/4$, $s_1 = (3 F_h + F_{h+1})/4$ và lan truyền lịch xuất bến liên tục qua 25 ga với giãn cách chuyển khung mượt $\max(h_{\min}, 0.5(h_t + h_{t+1}))$.
- **(2) Cơ sở toán học:** Chia đều `F_h / 2` tạo bậc thang nhân tạo tại ranh giới giờ (`07:00 → 08:00`, `16:00 → 17:00`). Phương pháp trọng số độ dốc tự động dồn lưu lượng về nửa giờ sát đỉnh nhưng **bảo toàn tuyệt đối** $f_{h,0} + f_{h,1} = F_h$ và giữ giá trị không âm. Khi sinh bảng giờ thực tế, việc lấy trung bình giãn cách ở ranh giới khung 30 phút loại bỏ hoàn toàn hiện tượng **dính 2 đoàn tàu sát nhau (*train bunching*)**.
- **(3) Bằng chứng số liệu:** Sai số bảo toàn khối lượng trên `518` ngày **`max_err = 9,095 × 10⁻¹³`**; xuất [yellow_line_timetables_all_test.parquet](file:///d:/BART/data/timetables/yellow_line_timetables_all_test.parquet) gồm **`11.436.050` dòng (`457.442` chuyến × đúng `25` ga)**, **`0` NaN**, **`0` chặng không đơn điệu**, giãn cách thực tế nhỏ nhất giữa 2 chuyến kế tiếp **`min_actual_hw = 7,50 phút` (`0` vi phạm dính chuyến)**.

### 2.4. Giả định chuẩn Predict-then-Optimize ($h/2$, Dwell cố định) & Lộ trình SimPy Bước 4
- **(1) Chọn:** Xấp xỉ thời gian chờ trung bình bằng $h_k / 2$ và giữ thời gian dừng tại ga (*dwell time*) cố định theo GTFS trong công thức MILP.
- **(2) Cơ sở học thuật:** Theo lý thuyết hàng đợi với dòng khách đến ngẫu nhiên đều (*uniform Poisson arrivals*), thời gian chờ kỳ vọng khi khách lên được chuyến tàu đầu tiên đúng bằng $h/2$. Để đảm bảo tính tuyến tính và giải chính xác toàn cục (`gap = 0%`), MILP giữ *dwell time* cố định — đây là chuẩn mực của khung *Predict-then-Optimize*.
- **(3) Kiểm chứng ở Bước 4 (`SimPy`):** Các hiệu ứng phi tuyến bị đơn giản hóa (khách không lên được chuyến 1 phải chờ thêm cả chu kỳ $h$, *dwell time* kéo dài khi đông làm dây chuyền chậm tàu, tích tụ hàng đợi tại từng ga trung gian) sẽ được kiểm chứng độc lập bằng **mô phỏng sự kiện rời rạc `SimPy`** đọc trực tiếp `yellow_line_timetables_all_test.parquet`.

---

## 3. Nhật ký tự tối ưu kỹ thuật (Before / After)

| Hạng mục | Phương án ban đầu (Before) | Tối ưu đã áp dụng (After) | Bằng chứng / Hiệu quả |
| :--- | :--- | :--- | :--- |
| **Phân bổ tải đoạn dùng chung** | Gán 100% lưu lượng Transbay Tube cho riêng tuyến Yellow | Nhân tỷ trọng **`yellow_trip_share`** chính xác theo từng `service_type` từ GTFS (`WOAK↔EMBR = 0,4104`) | Tránh thổi phồng gấp `2,44×` tải trên đoạn lõi dùng chung 4 tuyến |
| **Thứ tự đoạn ray chiều `Yellow-N`** | Dùng chung `seq 0..23` cho cả 2 chiều | Đảo ngược **`seq 23..0`** cho `Yellow-N (SFIA → PITT)` | Tính chính xác tổng lượt lên tàu $D_{t,1}$ và lan truyền đúng thời gian ga |
| **Sức chứa hiệu dụng toa tàu** | Lấy thẳng `120` khách/toa danh định | Nhân hệ số TCQSM `0,90` → **`108` khách/toa** (`2,0 × 54` ghế) | Phản ánh đúng phân bố đứng không đều, lộ rõ chênh lệch quá tải `GTFS` vs `Det` vs `Robust` |
| **Tần suất đổi độ dài đoàn tàu** | Cho phép đổi `6/8/10` toa mỗi `30` phút | Khóa biến $y_{p,d,m}$ cố định trong **6 khối lớn (macro-periods)** | Khả thi ngoài bãi tàu (`0` vi phạm), tránh ghép/tách toa liên tục |
| **Giãn cách tối thiểu $h_{\min}$** | `5` phút (`12` chuyến/giờ riêng Yellow) | **`7,5` phút (`8` chuyến/giờ)** | Phù hợp trần ATC `24` chuyến/giờ trong Transbay Tube dùng chung 4 tuyến |
| **Cân bằng quay đầu & Tie-break** | Chỉ tối thiểu chờ + quá tải | Thêm cân bằng 2 chiều (`≤ 4` chuyến) + $\lambda_{\text{car}} = 0,05$ | Chống lãng phí toa ở ngày lễ/vắng mà không tăng thời gian chờ |

---

## 4. Kết quả thực nghiệm chính thức trên toàn bộ 518 ngày Test

### 4.1. So sánh 4 kịch bản (đánh giá công bằng trên Ground Truth thực tế)
Trích nguyên văn từ [scenario_comparison.md](file:///d:/BART/reports/step3_evidence/tables/scenario_comparison.md) (`100% Optimal`, `gap = 0%`):

| Phạm vi | Kịch bản | Chuyến TB/ngày | Toa-km TB/ngày | vs GTFS (%) | Chờ TB (phút/khách) | vs GTFS (%) | Tổng quá tải (lượt-khung) | Số ngày quá tải | % 6 / 8 / 10 toa |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`All_Test_518`** | `GTFS_Baseline` | 177.00 | 109,364.9 | 0.00 | 6.888 | 0.00 | 62,037.8 | 94 | 0.0 / 100.0 / 0.0 |
| **`All_Test_518`** | `Deterministic_MILP` | 235.31 | 109,215.5 | -0.13 | 5.012 | -26.81 | 29,023.7 | 89 | 99.7 / 0.3 / 0.0 |
| **`All_Test_518`** | **`Robust_MILP` (Đề xuất)** | **234.40** | **109,215.5** | **-0.13** | **5.017** | **-26.69** | **10,718.7** | **46** | **98.8 / 1.2 / 0.0** |
| **`All_Test_518`** | `Oracle_MILP` (Trần lý thuyết) | 233.90 | 109,030.3 | -0.28 | 4.995 | -26.89 | 1,237.4 | 32 | 98.7 / 1.3 / 0.0 |
| `Weekday_NonHoliday` (353) | `GTFS_Baseline` | 205.00 | 126,665.6 | 0.00 | 5.612 | 0.00 | 61,691.2 | 93 | 0.0 / 100.0 / 0.0 |
| `Weekday_NonHoliday` (353) | `Deterministic_MILP` | 272.46 | 126,511.1 | -0.12 | 4.139 | -26.18 | 28,677.2 | 88 | 99.5 / 0.5 / 0.0 |
| `Weekday_NonHoliday` (353) | **`Robust_MILP`** | **271.12** | **126,511.1** | **-0.12** | **4.147** | **-26.02** | **10,372.1** | **45** | **98.2 / 1.8 / 0.0** |
| `Weekday_NonHoliday` (353) | `Oracle_MILP` | 270.76 | 126,408.7 | -0.20 | 4.145 | -26.05 | 1,237.4 | 32 | 98.1 / 1.9 / 0.0 |
| `Holiday_Weekdays` (17) | `GTFS_Baseline` | 205.00 | 126,665.6 | 0.00 | 5.983 | 0.00 | 0.0 | 0 | 0.0 / 100.0 / 0.0 |
| `Holiday_Weekdays` (17) | **`Robust_MILP`** | **271.88** | **125,993.2** | **-0.53** | **4.244** | **-28.57** | **0.0** | **0** | **100.0 / 0.0 / 0.0** |
| `Weekend_Sat_Sun` (148) | `GTFS_Baseline` | 107.00 | 66,113.2 | 0.00 | 10.034 | 0.00 | 346.6 | 1 | 0.0 / 100.0 / 0.0 |
| `Weekend_Sat_Sun` (148) | **`Robust_MILP`** | **142.50** | **66,036.0** | **-0.12** | **7.182** | **-28.59** | **346.6** | **1** | **100.0 / 0.0 / 0.0** |

**Điểm nhấn cốt lõi:**
- So với `GTFS_Baseline`: **`Robust_MILP`** giảm **`-26,69%`** thời gian chờ TB và cắt giảm **`-82,7%`** tổng lượt quá tải (`62.037,8 → 10.718,7`), đưa số ngày quá tải từ **`94 → 46` ngày** (`-51,1%`).
- So với `Deterministic_MILP` (chỉ dùng P50): **`Robust_MILP`** chỉ hy sinh **`+0,005` phút/khách** chờ nhưng cắt giảm **`-63,1%`** quá tải (`29.023,7 → 10.718,7`), chứng minh giá trị bảo vệ thực tế của biên phân vị **P90**.
- So với `Oracle_MILP` (biết trước hoàn toàn tương lai): **`Robust_MILP`** đạt độ tiệm cận **`0,022` phút/khách** (`0,4%`) trên thời gian chờ TB!
- **Cơ chế tái phân bổ theo khung giờ ([period_allocation_summary.csv](file:///d:/BART/reports/step3_evidence/tables/period_allocation_summary.csv)):** `Robust_MILP` chuyển năng lực toa từ khung vắng sang tăng tần suất đồng loạt — `AM_Peak`: `36 → 42` chuyến, `PM_Peak`: `36 → 42` chuyến, `Midday`: `72 → 84` chuyến, `Evening`: `34 → 68,33` chuyến (bằng đoàn 6 toa), `Late_Night`: `5 → 9,23` chuyến.

### 4.2. Đường cong Pareto ($\varepsilon$-Constraint), Độ nhạy $\beta$ & Độ nhạy mô hình dự báo
- **Pareto $\varepsilon$-Constraint** ([pareto_epsilon_constraint.csv](file:///d:/BART/reports/step3_evidence/tables/pareto_epsilon_constraint.csv), `15` ngày thường đại diện gồm 5 ngày đông nhất, 5 ngày trung vị, 5 ngày T6/mưa):
  - `ε = -25%` (`94.999,2` toa-km): chờ `5,118` phút/khách, quá tải `146,21` lượt-khung/ngày.
  - `ε = -15%` (`107.511,3` toa-km): chờ `4,600` phút/khách, quá tải `146,21`.
  - `ε = -5%` (`120.255,1` toa-km): chờ `4,271` phút/khách, quá tải `87,31`.
  - **`ε = 0%` (`126.511,1` toa-km — điểm chọn):** chờ **`4,168` phút/khách**, quá tải **`54,93`** (quá tải P90 mô hình chỉ `6,9`).
  - `ε = +5%..+10%`: chờ chỉ giảm nhẹ `4,124 → 4,116` phút/khách (**lợi ích biên giảm nhanh**), chứng minh ngân sách `ε = 0%` là điểm cân bằng tối ưu.
- **Độ nhạy trọng số $\beta$** ([sensitivity_beta.csv](file:///d:/BART/reports/step3_evidence/tables/sensitivity_beta.csv), `15` ngày đại diện, `ε = 0%`):
  - `β = 10`: quá tải `146,21` (`4` ngày), chờ `4,156` phút, `8-toa = 3,0%`.
  - `β = 20`: quá tải `87,31` (`3` ngày), chờ `4,164` phút, `8-toa = 4,0%`.
  - **`β = 30` (điểm khuỷu chọn):** quá tải giảm mạnh **`-62,4%`** xuống **`54,93`** (`2` ngày), chờ chỉ tăng **`+0,012` phút** (`4,168`), `8-toa = 4,5%`.
  - `β = 50`: quá tải `50,51` (`1` ngày), chờ `4,171` phút (`8-toa = 5,0%`).
- **Đối chứng quyết định Bước 2 → Bước 3** ([sensitivity_forecast_model.csv](file:///d:/BART/reports/step3_evidence/tables/sensitivity_forecast_model.csv), `60` ngày thường rải đều toàn tập Test):
  - `GWN_Det_P50_P50`: chờ `4,147` phút/khách | quá tải **`5.641,7`** (`15` ngày quá tải).
  - **`GWN_Robust_P50_P90`:** chờ **`4,158`** phút/khách | quá tải **`1.434,9`** (`6` ngày — giảm **`-74,6%`** so với Det!).
  - **`LightGBM_Robust_P50_P90`:** chờ `4,167` phút/khách | quá tải **`337,8`** (`2` ngày — tiệm cận `Oracle = 98,6`).
  - *Nhận xét học thuật giá trị cao:* **Dùng dự báo P90** quan trọng hơn nhiều so với việc chọn kiến trúc (giảm tới `-74,6%` quá tải ngay trên GWN). Đồng thời sai số WAPE thấp hơn của `LightGBM` ở Bước 2 (`9,922%` vs `11,174%`) **chuyển hóa trực tiếp thành ít ngày quá tải hơn ở Bước 3**, trong khi `GWN` đạt thời gian chờ TB nhỉnh hơn `0,009` phút/khách!

---

## 5. Bộ biểu đồ 300 DPI & Đầu ra cho Bước 4 (`SimPy`)
- **Bảng giờ liên tục 25 ga:** [yellow_line_timetables_all_test.parquet](file:///d:/BART/data/timetables/yellow_line_timetables_all_test.parquet) (`11.436.050` dòng, `457.442` chuyến), mẫu 1 tuần CSV: [yellow_line_timetables_sample_week.csv](file:///d:/BART/data/timetables/yellow_line_timetables_sample_week.csv), tổng hợp theo ngày: [daily_optimization_summary.csv](file:///d:/BART/data/timetables/daily_optimization_summary.csv).
- **4 biểu đồ báo cáo (300 DPI, đã kiểm định Visual QA):**
  1. [fig1_peak_day_schedule_vs_demand.png](file:///d:/BART/reports/step3_evidence/figures/fig1_peak_day_schedule_vs_demand.png) — Ngày cao điểm `2026-09-15`: GTFS vs Robust MILP (màu 6/8/10 toa) trên đường tải P50/P90.
  2. [fig2_adaptive_wed_vs_fri_rain_holiday.png](file:///d:/BART/reports/step3_evidence/figures/fig2_adaptive_wed_vs_fri_rain_holiday.png) — Tính thích ứng giữa T3–T4 đông (`2026-09-15`), Thứ 6 mưa lớn (`2026-11-13`, `33,45 mm`) và Ngày lễ (`2025-12-25`).
  3. [fig3_pareto_epsilon_constraint.png](file:///d:/BART/reports/step3_evidence/figures/fig3_pareto_epsilon_constraint.png) — Đường cong Pareto ($\varepsilon$-Constraint) chấm rõ `GTFS`, `Det`, `Robust`, `Oracle`.
  4. [fig4_sensitivity_beta_and_periods.png](file:///d:/BART/reports/step3_evidence/figures/fig4_sensitivity_beta_and_periods.png) — Độ nhạy $\beta \in \{10, 20, 30, 50\}$ & tái phân bổ toa-km theo 6 khối giờ.

---

## 6. Câu hỏi phản biện dự kiến (Defense Q&A)

### Câu 1: *Tại sao dùng MILP (HiGHS) thay vì Genetic Algorithm (GA), Tabu Search hay Reinforcement Learning (RL)?*
> **Trả lời:** Các thuật toán metaheuristic (GA/Tabu) và RL không đảm bảo hội tụ tới nghiệm tối ưu toàn cục và có độ dao động ngẫu nhiên giữa các lần chạy. Nhờ tuyến tính hóa tổ hợp $(h_k, c_m)$, bài toán chỉ mất trung bình **`~0,55s/ngày`** với `HiGHS` để chứng minh **Optimality Gap = 0% (`5,97 × 10⁻¹⁶`)** trên cả `1.554` ngày — vừa nhanh hơn, vừa tái lập 100%, vừa minh bạch ràng buộc an toàn.

### Câu 2: *Đổi đoàn tàu 6/8/10 toa có khả thi ngoài thực tế BART không hay gây tốn công ghép/tách liên tục?*
> **Trả lời:** Thực tế BART vận hành sẵn đội tàu linh hoạt 6/8/10 toa (Fleet of the Future). Hơn nữa, chúng tôi **cấm đổi độ dài toa theo từng khung 30 phút** bằng biến nhị phân $y_{p,d,m}$ khóa cố định trong **6 khối lớn** (`Late_Night`, `Early_AM`, `AM_Peak`, `Midday`, `PM_Peak`, `Evening`) — trong thực nghiệm `Robust_MILP` chỉ đổi từ 6 → 8 toa ở các khối cao điểm cần thiết (`1,8%` số khung ngày thường), `0` vi phạm bãi tàu.

### Câu 3: *Vì sao dùng phân vị P50 cho thời gian chờ nhưng lại dùng P90 cho ràng buộc sức chứa?*
> **Trả lời:** Thời gian chờ là chi phí kỳ vọng tác động đều lên **toàn bộ hành khách** nên dùng trung vị **`P50`** để tránh phân bổ thừa tàu giờ thấp điểm. Ngược lại, quá tải tại nút cổ chai gây rủi ro bất đối xứng nghiêm trọng (khách bị bỏ lại sân ga, kéo dài *dwell time*, trễ dây chuyền), nên cần biên an toàn **`P90`** đã hiệu chỉnh Conformal (`89,75%` độ phủ). Thực nghiệm chứng minh cách ghép này giảm **`-63,1%`** quá tải so với `Det (P50)` mà chỉ đổi lấy `+0,005` phút chờ.

### Câu 4: *Giả định thời gian chờ $h/2$ có bị sai lệch khi tàu đầy hoặc giờ cao điểm không?*
> **Trả lời:** Đúng — $h/2$ chỉ chính xác khi **mọi hành khách đều lên được chuyến tàu đầu tiên**. Khi đoàn tàu đầy, phần khách bị bỏ lại sẽ phải đợi thêm một chu kỳ $h$ nữa. Trong MILP chúng tôi xấp xỉ phần này bằng biến quá tải $u_{t,d}$ kèm phạt $\beta = 30$ phút-khách; sang **Bước 4 (`SimPy`)**, chúng tôi bỏ hoàn toàn giả định $h/2$ để mô phỏng trực tiếp hàng đợi từng ga, sức chứa từng đoàn tàu và *dwell time* động.

### Câu 5: *Tại sao kết quả `Robust_MILP` lại tăng số chuyến từ 177 lên 234 chuyến/ngày — điều đó có gây tăng chi phí tài xế (crew cost) không?*
> **Trả lời:** Đây là một giới hạn vận hành quan trọng mà chúng tôi ghi nhận minh bạch: giữ nguyên **toa-km** (`-0,13%`) giúp trung hòa chi phí **điện năng, bảo trì và quy mô toa xe**, nhưng việc chuyển nhiều khung 8 toa sang 6 toa làm tăng số chuyến **`+32%`** (từ `205 → 271` chuyến ngày thường, tức tăng tương ứng giờ lái tàu — *operator-hours*). Hướng mở rộng trực tiếp là bổ sung trần số chuyến `≤ 1,05× GTFS` hoặc đưa thêm chi phí lái tàu $\lambda_{\text{crew}}$ vào hàm mục tiêu.

### Câu 6: *Tại sao `Oracle_MILP` vẫn còn `1.237,4` lượt-khung quá tải trên 32 ngày?*
> **Trả lời:** Vì ngay cả khi biết trước nhu cầu thực tế, trên các ngày tăng đột biến cực đại (như sự kiện lớn tại SF), trần kỹ thuật Transbay Tube (**$h_{\min} = 7,5$ phút**) kết hợp ràng buộc **ngân sách toa-km `ε = 0%`** và trần đội xe không đủ hấp thụ hết đỉnh tải. Kết quả đường cong Pareto xác nhận khi mở ngân sách lên `ε = +5%`, quá tải mô hình về đúng **`0,0`**.

### Câu 7: *So với LightGBM ở Bước 2, việc `LightGBM_Robust` đạt ít quá tải hơn `GWN_Robust` có mâu thuẫn với đề tài không?*
> **Trả lời:** Hoàn toàn không — đây là bằng chứng **trung thực và sâu sắc nhất** của khung *Predict-then-Optimize*: nó chứng minh **độ chính xác xác suất (P90 Pinball / WAPE) chuyển hóa phi tuyến thành chất lượng quyết định tối ưu** (`LightGBM`: `337,8` quá tải vs `GWN`: `1.434,9` quá tải, trong khi `GWN` nhỉnh hơn về thời gian chờ `4,158` vs `4,167` phút). Quan trọng hơn cả, cơ chế **Robust (P50/P90)** cắt giảm **`-74,6%`** quá tải so với **Deterministic (P50)** trên chính mô hình `GWN`!

### Câu 8: *Chuyển từ kế hoạch 30 phút sang bảng giờ thực tế có gây lỗi 2 tàu xuất bến sát nhau ở ranh giới khung giờ không?*
> **Trả lời:** Không. Module [timetable_generator.py](file:///d:/BART/src/step3/timetable_generator.py) sinh chuyến liên tục theo từng khối và áp giãn cách trung bình mượt $\max(7.5,\ 0.5(h_{\text{cur}} + h_{\text{next}}))$ tại mọi ranh giới khung 30 phút. Kiểm chứng tự động trên toàn bộ **`457.442` chuyến** xác nhận giãn cách thực tế nhỏ nhất tại ga đầu cuối đúng bằng **`7,50` phút (`0` vi phạm dính chuyến)**.
