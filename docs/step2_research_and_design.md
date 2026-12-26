# Bước 2 — Hồ sơ Nghiên cứu, Thiết kế Mô hình ST-GNN & Hướng dẫn Huấn luyện Kaggle GPU
**Đề tài:** *Tối ưu hóa lịch tàu BART San Francisco theo khung Predict-then-Optimize: Dự báo lưu lượng đoạn ray bằng ST-GNN (Graph WaveNet, phân vị P50/P90) → Tối ưu lịch tàu tuyến Yellow bằng Robust MILP → Kiểm chứng bằng SimPy*

> Tài liệu này được biên soạn trực tiếp để phục vụ **viết báo cáo khóa luận/đồ án** và **thuyết trình bảo vệ**. Mọi thiết kế khớp 100% với đầu ra đã kiểm chứng của **Bước 1** ([step1_research_and_design.md](file:///d:/BART/docs/step1_research_and_design.md), `gwn_dataset.npz`: `Y=[34320, 95]`, chia theo thời gian `Train: 2023–2024`, `Val: 2025 H1`, `Test: 2025 H2–2026-11`).
>
> **Quy chuẩn trình bày:** Với mỗi quyết định kỹ thuật đều nêu đủ 3 ý: **(1) Chọn cái gì**, **(2) Lý do / cơ sở học thuật**, và **(3) Bằng chứng số liệu thực tế** trích nguyên văn từ lần huấn luyện đầy đủ trên **Kaggle GPU Tesla T4 (`14,6 GB` VRAM)** và bảng [model_comparison.md](file:///d:/BART/reports/step2_evidence/tables/model_comparison.md).

---

## 1. Bài toán dự báo Day-Ahead ($H=24$h) & Thiết kế đầu vào

### 1.1. Tầm dự báo $H=24$ giờ (Day-Ahead) & Đánh giá không chồng lấn theo ngày

- **(1) Chọn:** Thiết lập bài toán dự báo đa bước trực tiếp (*direct multi-horizon*) với tầm dự báo **$H = 24$ giờ** (từ `00:00` đến `23:00` ngày hôm sau). Khi **huấn luyện** các mô hình học sâu (LSTM, Graph WaveNet) dùng cửa sổ trượt `stride = 1` giờ (`17.353` mẫu Train); khi **thẩm định và kiểm thử** dùng mốc gốc `00:00` không chồng lấn (`stride = 24`, gồm `181` ngày Val và `518` ngày Test). Riêng **LightGBM** huấn luyện trực tiếp trên mốc `00:00` (`724` ngày = `1.650.720` dòng duy nhất).
- **(2) Lý do / cơ sở học thuật:** Trong vận hành đường sắt đô thị, đơn vị điều độ cần chốt kế hoạch biên chế đoàn tàu và lịch chạy **trước ngày vận hành kế tiếp** (Day-Ahead scheduling). Nếu dùng chiến lược dự báo đệ quy (*autoregressive* từng bước $t+1$), sai số sẽ tích lũy qua 24 bước và làm phình sai lệch ở khung giờ cao điểm chiều PM Peak (`16h–18h`). Đánh giá `stride = 24` đảm bảo mỗi cặp `(timestamp, edge)` trong tập Test chỉ có **đúng 1 bộ dự báo `(P50, P90)`** duy nhất — ánh xạ 1-1 sang ràng buộc của Robust MILP ở Bước 3 (`518 × 24 × 48 = 596.736` dòng trên tuyến Yellow).
- **(3) Bằng chứng số liệu:**
  - *Kiểm chứng Local (đã xác minh):* Tập Test khớp chính xác `518` ngày (`2025-07-01` → `2026-11-30`), trong đó có `427` ngày *settled-only* (`2025-07-01` → `2026-08-31`) và `91` ngày *provisional* (`2026-09` → `2026-11`).
  - *Kết quả Kaggle (từ [settled_vs_full_test.csv](file:///d:/BART/reports/step2_evidence/tables/settled_vs_full_test.csv), phạm vi `Yellow_Line_48`):* Chênh lệch WAPE giữa Full Test (`518` ngày) và Settled-only (`427` ngày, `2025-07`→`2026-08`) rất nhỏ và nhất quán trên cả 4 mô hình — `Seasonal Naive`: `15,000%` vs `14,857%` (`+0,143` điểm %); `LightGBM`: `9,922%` vs `9,739%` (`+0,183` điểm %); `LSTM`: `12,814%` vs `12,547%` (`+0,267` điểm %); `Graph WaveNet (Cal)`: `11,174%` vs `11,010%` (`+0,164` điểm %, độ phủ P90 active `89,75%` vs `90,33%`). Điều này chứng minh 3 tháng dữ liệu provisional (`2026-09..2026-11`) không làm sai lệch đánh giá.

### 1.2. Độ dài cửa sổ lịch sử Lookback ($L=168$h), Future-Known Covariates & Neo phần dư tuần (`lag_168`)

- **(1) Chọn:** Lookback **$L = 168$ giờ (7 ngày)**, truyền thêm **đặc trưng tương lai biết trước** (`X_fut`, $H=24 \times 13$: lịch, `is_weekend`, `is_holiday`, dự báo thời tiết theo giờ) vào bộ giải mã (decoder), và dùng **tham số hóa phần dư theo neo tuần (`y_anchor = Y[t - 168]`)** cho cả LightGBM, LSTM và Graph WaveNet.
- **(2) Lý do / cơ sở học thuật:**
  - Số liệu Bước 1 chứng minh hành vi đi lại BART có tính **dị biệt thứ trong tuần** rất mạnh: Thứ 2 thấp hơn Thứ 3–Thứ 5 **`-15,72%`**, Thứ 6 thấp hơn **`-18,21%`**. Cửa sổ $L = 24$h không đủ nhìn thấy cùng ngày tuần trước, trong khi $L = 168$h bao trọn đúng 1 chu kỳ tuần hoàn chỉnh.
  - Ngoài ra, dữ liệu thực tế Bước 1 có **xu hướng tăng trưởng hậu COVID ~`+24%`** từ năm 2023–2024 Train (`160,9k–168,5k` lượt/ngày thường) lên năm 2026 Test (`205,6k` lượt/ngày thường). Mô hình cây (LightGBM) và mạng nơ-ron không dùng neo phần dư dễ bị bão hòa/hụt biên độ dưới xu hướng tăng (*distribution shift*). Khi dự báo độ lệch $\Delta \hat{y}_t = \hat{y}_t - y_{t-168}$, mô hình tự động bám sát mặt bằng nhu cầu mới nhất.
  - Đưa `X_fut` vào decoder cho phép mô hình chủ động hạ dự báo khi biết trước ngày mai là **lễ California** (Bước 1 chứng minh giảm **`-48,20%`**, $p=1,26\times 10^{-19}$) hoặc **ngày mưa vừa/lớn** (giảm **`-12,45%`**, $p=3,24\times 10^{-10}$).
- **(3) Bằng chứng số liệu:**
  - *Kiểm chứng Local (smoke test):* Không có rò rỉ tương lai (`assert train_origins[-1] + 23 <= train_idx[-1]`, `assert val_origins[-1] + 23 <= val_idx[-1]`, mọi lag trong LightGBM thỏa $t_0 + h - \text{offset} \le t_0 - 1$).
  - *Kết quả Kaggle (từ [fig4_lgbm_feature_importance.png](file:///d:/BART/reports/step2_evidence/figures/fig4_lgbm_feature_importance.png) & [step2_metrics_digest.json](file:///d:/BART/reports/step2_evidence/step2_metrics_digest.json)):* Tỷ trọng Gain trung bình P50/P90 của LightGBM xác nhận **`Lags & Trend = 83,07%`**, `Static Edge = 6,95%`, `Calendar / Time = 5,16%`, **`Weather = 4,14%`**, và **`Holiday = 0,68%`** — chứng minh cả neo trễ tuần lẫn nhóm biến ngoại sinh (lịch/mưa/lễ) đều đóng góp thực chất.

---

## 2. Kiến trúc Graph WaveNet + Pinball Loss (P50/P90) & Chống Quantile Crossing

### 2.1. Dilated Causal TCN + Diffusion GCN + Adaptive Adjacency Matrix

- **(1) Chọn:** Kiến trúc **`GraphWaveNetQuantile`** ([graph_wavenet.py](file:///d:/BART/src/step2/models/graph_wavenet.py)) gồm:
  - **2 block × 7 lớp TCN nhân quả giãn nở** (*dilated causal gated TCN*): `kernel_size=2`, `dilations=(1, 2, 4, 8, 16, 32, 32)`, `residual_channels=32`, `dilation_channels=32`, `skip_channels=64`, `end_channels=64`, `dropout=0.2`.
  - **Trường tiếp nhận (*Receptive Field*):** $RF = 1 + (2-1) \times 2 \times (1+2+4+8+16+32+32) = \mathbf{191 \ge 168}$.
  - **3 ma trận hỗ trợ khuếch tán đồ thị** (`gcn_order = 2`): `[P_fwd, P_bwd]` trích từ Line Graph GTFS Bước 1 (`95×95`) kết hợp **Adaptive Adjacency Matrix** $A_{\text{adp}} = \text{Softmax}(\text{ReLU}(E_1 E_2^T))$ với $E_1, E_2 \in \mathbb{R}^{95 \times 16}$.
  - **Tổng số tham số huấn luyện:** **`252.578` tham số** (nhẹ, chống overfit tốt trên 731 ngày Train).
- **(2) Lý do / cơ sở học thuật:**
  - *Theo chiều thời gian:* Dilated Causal Convolution mở rộng trường tiếp nhận theo cấp số nhân mà không bị biến mất gradient hay chậm tuần tự như RNN/LSTM.
  - *Theo chiều không gian:* Hai ma trận vật lý `[P_fwd, P_bwd]` mô tả luồng tàu chạy nối tiếp theo đúng hướng ray (đoạn $e_1=(u,v) \to e_2=(v,w)$), nhưng không nắm bắt được **tương quan ẩn phi vật lý** giữa các khu vực có chức năng kinh tế tương đồng (ví dụ: đoạn `ORIN→ROCK` khu dân cư ngoại ô và đoạn `LAFY→ORIN` hay nhánh `DUBL` đều tăng vọt đồng pha giờ đi làm dù cách xa nhiều ga). Adaptive Adjacency Matrix (Wu et al., IJCAI 2019 — *Graph WaveNet*) học trực tiếp các liên kết ẩn này qua lan truyền ngược (*end-to-end*).
- **(3) Bằng chứng số liệu:**
  - *Kiểm chứng Local (smoke test):* `RF = 191 >= 168`, `params = 252.578`, xuất thành công `gwn_adaptive_adj.npy` (`95×95`, hữu hạn, chuẩn hóa theo hàng) và đối chiếu heatmap vật lý vs thích nghi trong `fig3_adaptive_adjacency_heatmap.png`.
  - *Kết quả Kaggle (từ [step2_metrics_digest.json](file:///d:/BART/reports/step2_evidence/step2_metrics_digest.json) & [fig3_adaptive_adjacency_heatmap.png](file:///d:/BART/reports/step2_evidence/figures/fig3_adaptive_adjacency_heatmap.png)):* Top 3 cặp cạnh **không liền kề** có trọng số Adaptive Adjacency lớn nhất: (1) `12TH->LAKE` ↔ `HAYW->BAYF` (`0,16027`), (2) `DELN->RICH` ↔ `LAKE->WOAK` (`0,10994`), (3) `CIVC->POWL` ↔ `16TH->CIVC` (`0,10748`) — tiếp theo là `12TH->LAKE` ↔ `16TH->CIVC` (`0,10030`) và `CIVC->POWL` ↔ `HAYW->BAYF` (`0,09253`). Điều này cho thấy mô hình tự học được luồng đồng pha xuyên nhánh Oakland Wye – East Bay – trung tâm SF.

### 2.2. Pinball Loss, Đầu ra Non-Crossing (`Softplus`) & Conformal P90 Calibration

- **(1) Chọn:** Huấn luyện đồng thời 2 phân vị **$\tau \in \{0.5, 0.9\}$** bằng **Pinball Loss** (tính trên thang đơn vị hành khách thực để ưu tiên đúng các đoạn nút cổ chai tải trọng lớn như Transbay Tube & Caldecott Tunnel):
  $$\mathcal{L}_{\tau}(y, \hat{y}) = \max\big(\tau(y - \hat{y}),\ (\tau - 1)(y - \hat{y})\big), \quad \mathcal{L} = \mathcal{L}_{0.5}(y, \hat{y}_{P50}) + \mathcal{L}_{0.9}(y, \hat{y}_{P90})$$
  Đầu ra của cả LSTM và Graph WaveNet dùng cấu trúc **cộng phần bù dương**:
  $$\hat{y}_{P50} = y_{\text{anchor}} + \hat{\delta}_{50}\cdot \sigma_y, \qquad \hat{y}_{P90} = \hat{y}_{P50} + \text{Softplus}(\hat{s}_{90})\cdot \sigma_y$$
  Sau huấn luyện, áp dụng hiệu chỉnh **Conformal Quantile Scaling (Validation-only)**: tìm hệ số vô hướng $\gamma \in [0.5, 4.0]$ duy nhất trên tập **Val** sao cho độ phủ thực nghiệm trên các khung giờ mở cửa đạt đúng `90,0%`: $\hat{y}_{P90,\text{cal}} = \hat{y}_{P50} + \gamma (\hat{y}_{P90,\text{raw}} - \hat{y}_{P50})$.
- **(2) Lý do / cơ sở học thuật:** Hàm `Softplus(x) = ln(1 + e^x) > 0` đảm bảo **về mặt toán học** $\hat{y}_{P90} \ge \hat{y}_{P50}$ ở mọi mẫu, mọi giờ, mọi cạnh (`crossing_count = 0` tuyệt đối), điều mà hồi quy 2 đầu ra độc lập (như LightGBM rời rạc) không đảm bảo được. Còn hiệu chỉnh Conformal giúp chống *under-coverage* (thiếu biên an toàn khi lưu lượng năm 2026 tăng nhẹ so với 2023–2024) hoặc *over-coverage* (bề rộng quá lớn gây lãng phí toa tàu).
- **(3) Bằng chứng số liệu:**
  - *Kiểm chứng Local (smoke test):* `crossing_count = 0` trên toàn bộ 4 mô hình; `fit_conformal_p90_scale` hiệu chỉnh mượt `gamma = 0.6441` (trên slice mini 7 ngày) và giữ nguyên `y_p90_cal >= y_p50 >= 0`.
  - *Kết quả Kaggle (từ `calibration_params.json` & [model_comparison.md](file:///d:/BART/reports/step2_evidence/tables/model_comparison.md)):* Hệ số hiệu chỉnh **`conformal_gamma_val = 1,248`** (fit duy nhất trên tập Val), kéo độ phủ P90 active trên **Val** từ `86,17%` lên đúng **`90,00%`**. Áp sang tập **Test (`Yellow_Line_48`)**, độ phủ P90 active tăng từ `85,67%` → **`89,75%`** (all-hour: `86,58%` → **`90,40%`**), đồng thời `Pinball P90` giảm từ `22,307` → **`21,274`** (`-4,63%`), với bề rộng trung bình `110,864` → `138,358` hành khách/giờ và **`crossing_count = 0`**. Trên `Yellow_Peak_AM_PM`, độ phủ tăng từ `83,09%` → `87,96%` (`Pinball P90`: `40,410` → `37,455`).

---

## 3. Lý do chọn 3 Baseline đối chứng

| Mô hình | Nhóm phương pháp | Dùng thông tin đồ thị? | Cấu hình & Tham số | Vai trò phản biện trong báo cáo |
| :--- | :--- | :---: | :--- | :--- |
| **`Seasonal Naive`** | Thống kê cơ sở | Không | P50 = `Y[t - 168]`; P90 = phân vị 90% của 8 tuần trước | **Mốc sàn tối thiểu:** kiểm chứng các mô hình học máy có thực sự vượt trội quy tắc lặp lại tuần trước hay không |
| **`LightGBM Quantile`** | Tabular GBDT | Không (chỉ mã cạnh) | 2 mô hình `objective="quantile"` (`α=0.5, 0.9`), `lr=0.05`, `leaves=63`, `724` ngày Train (`1.65M` dòng) | **Baseline phi đồ thị mạnh nhất:** rất giỏi bắt biến ngoại sinh (mưa/lễ) và lag; cung cấp **Feature Importance** giải thích được |
| **`Multi-Horizon LSTM`** | Deep Learning tuần tự | Không | 2 lớp LSTM `hidden=64`, `edge_emb=16`, **`63.826` params**, Softplus head | **Baseline học sâu thuần thời gian (Ablation không gian):** tách riêng đóng góp của thành phần **Graph Convolution + Adaptive Adjacency** |
| **`Graph WaveNet`** | ST-GNN (Đề xuất) | **Có** (`P_fwd, P_bwd, A_adp`) | 2×7 Dilated TCN + Diffusion GCN, **`252.578` params**, Softplus head + Conformal Cal | **Mô hình chính:** kết hợp đồng thời phụ thuộc thời gian dài ($RF=191$), tương quan không gian có hướng và liên kết ẩn |

---

## 4. Hệ chỉ số đánh giá & Quy tắc xử lý giờ đóng cửa (Data-Driven)

### 4.1. Tại sao dùng MAE, RMSE, WAPE, Pinball Loss & P90 Coverage (không dùng MAPE)?

- **(1) Chọn hệ chỉ số:** `MAE`, `RMSE`, `WAPE (%)`, `Pinball P50`, `Pinball P90`, `P90 Empirical Coverage (%)` *(trên khung giờ mở cửa)*, `Mean P90–P50 Width`, và `Crossing Count`. Đánh giá tách riêng trên **3 góc nhìn**: (a) Toàn mạng `95` cạnh, (b) Tuyến Yellow `48` cạnh, (c) Riêng khung giờ cao điểm AM/PM (`07–09h` và `16–18h`).
- **(2) Lý do / cơ sở học thuật:** Chỉ số `MAPE` $\frac{1}{n}\sum \frac{|y - \hat{y}|}{|y|}$ bị **chia cho 0** ở giờ đóng cửa và bị phóng đại giả tạo hàng trăm phần trăm ở các giờ vắng khách (ví dụ thực tế `2` khách nhưng dự báo `10` → MAPE = `400%` dù sai lệch hoàn toàn không ảnh hưởng đến quyết định xếp tàu!). Ngược lại, **WAPE** $= \frac{\sum |y - \hat{y}|}{\sum |y|} \times 100\%$ tự động đặt trọng số đúng theo quy mô hành khách và ổn định với giá trị `0`. **P90 Coverage** đo trực tiếp xác suất thực tế nằm dưới biên an toàn cho Bước 3, phải luôn đọc kèm **Mean P90–P50 Width** để phát hiện mô hình "ăn gian độ phủ" bằng cách mở rộng dải dự báo quá mức.
- **(3) Bằng chứng số liệu thực tế:** Xem đầy đủ bảng so sánh 3 góc nhìn ở **Mục 8** (trích nguyên văn từ [model_comparison.md](file:///d:/BART/reports/step2_evidence/tables/model_comparison.md)). Điểm nổi bật: **`Graph WaveNet (Cal)`** vượt trội rõ rệt `Seasonal Naive` (`-25,5%` WAPE, `-38,6%` RMSE trên tuyến Yellow) và `LSTM` (`-12,8%` WAPE, `-17,1%` RMSE), đạt độ phủ P90 sát mục tiêu nhất (**`89,75%`** active trên `Yellow_Line_48`), và **vượt cả LightGBM về RMSE giờ cao điểm** (`Yellow_Peak_AM_PM`: **`311,378`** vs `315,479`). Ngược lại, `LightGBM` đạt WAPE/MAE thấp nhất toàn bảng (`9,922%` vs `11,174%` trên `Yellow_Line_48`; `10,446%` vs `11,789%` trên `All_Network_95`) nhờ đặc trưng lag mạnh (`83,07%` Gain) và khả năng thích nghi tốt với xu hướng tăng hậu COVID — phát hiện trung thực, có giá trị phản biện cao cho luận văn.

### 4.2. Mặt nạ giờ đóng cửa dựa trên dữ liệu thực tế Train (không ép cứng `01:00–04:00`)

- **(1) Chọn mặt nạ hậu xử lý (`strict_closed_hour_mask`):** Chỉ ép bằng `0` tại đúng các giờ thực sự đóng cửa được xác minh trên tập **Train 2023–2024**:
  - **Thứ 2 – Thứ 6:** chỉ giờ `03:00`
  - **Thứ 7:** giờ `03:00, 04:00`
  - **Chủ nhật:** giờ `03:00, 04:00, 05:00, 06:00`
- **(2) Lý do / cơ sở:** Kiểm tra dữ liệu Bước 1 cho thấy nếu ép cứng `01:00–04:00 = 0` như giả định cảm tính sẽ **làm mất hàng nghìn hành khách thật đi chuyến đêm** (vì cột `hour` trong O-D là *exit hour*!).
- **(3) Bằng chứng số liệu thực tế trên Train (2023–2024):**

| Giờ (`hour`) | Ngày thường (`% zero` / TB lượt-đoạn) | Thứ 7 (`% zero` / TB lượt-đoạn) | Chủ nhật (`% zero` / TB lượt-đoạn) | Quyết định |
| :---: | :---: | :---: | :---: | :---: |
| **`01:00`** | `0,0%` / **1.629,4** | `0,0%` / **3.012,4** | `0,0%` / **2.881,9** | **GIỮ LẠI** (có khách thật!) |
| **`02:00`** | `15,1%` / 103,9 | `4,8%` / 172,8 | `10,5%` / 315,5 | **GIỮ LẠI** |
| **`03:00`** | **`94,6%` / 1,5** | **`93,3%` / 0,5** | **`95,2%` / 33,4** | **ÉP = 0** |
| **`04:00`** | `2,9%` / 93,8 | **`91,3%` / 10,1** | **`96,2%` / 0,7** | T7 & CN ép = 0; Ngày thường giữ |
| **`05:00`** | `2,1%` / 13.527,1 | `0,0%` / 95,2 | **`92,4%` / 0,2** | Chỉ CN ép = 0 |
| **`06:00`** | `1,7%` / 49.101,8 | `0,0%` / 6.819,8 | **`84,8%` / 11,0** | Chỉ CN ép = 0 |

*(Ngoài ra, khi tính `P90 Coverage` và `Pinball Loss` huấn luyện, các giờ đóng cửa được **mask ra ngoài** để không thổi phồng độ phủ P90 giả tạo bằng các cặp `0 <= 0`!)*

---

## 5. Chiến lược chống Data Leakage & Quy trình huấn luyện trên Kaggle GPU

### 5.1. Bảo đảm chống Data Leakage
- **Scaler:** `train_y_mean`, `train_y_std`, `train_x_mean`, `train_x_std` nạp thẳng từ `gwn_dataset.npz` (fit duy nhất trên `2023-01-01..2024-12-31`).
- **Hiệu chỉnh Conformal $\gamma$:** Fit duy nhất trên tập **Validation (`2025 H1`)**, tuyệt đối không chạm vào Test.
- **Nhãn tương lai:** `train_origins` dừng ở `train_end - 23`, `val_origins` dừng ở `val_end - 23`, mọi `lag` của LightGBM thỏa `offset >= 24` để luôn nằm trong quá khứ `< t0`.
- **Tái lập kết quả:** Cố định `seed = 42` (`PYTHONHASHSEED`, `random`, `numpy`, `torch`, `cuda`, `cudnn.deterministic = True`, `LightGBM random_state = 42`).

### 5.2. Cấu hình Kaggle GPU (T4 / P100 16GB VRAM) & Hướng dẫn chạy 1 mạch
- **Tối ưu phần cứng:** `batch_size=32`, `AdamW(lr=1e-3, weight_decay=1e-4)`, `ReduceLROnPlateau(factor=0.5)`, `EarlyStopping(patience=10)`, `grad_clip=5.0`, **Mixed Precision (`AMP fp16`)** (riêng `Softmax` Adaptive Adjacency và `PinballLoss` ép `float32` để chống NaN), tự động lưu checkpoint tốt nhất (`lstm_best.pt`, `gwn_best.pt`) mỗi khi Val Loss giảm.
- **Tài nguyên & thời gian đo thực tế trên Kaggle GPU (`Tesla T4`, `14,6 GB` VRAM, PyTorch `2.11.0+cu130`):**
  - `Seasonal Naive`: `124,13s`
  - `LightGBM`: `698,28s` (`P50`: `224,9s`, `best_iter=1200`; `P90`: `223,9s`, `best_iter=1190`)
  - `LSTM`: `439,43s`, peak VRAM **`1.835,2 MB`**, early stopping tại epoch `15` (`best=5`, `val_loss=50,2493`)
  - `Graph WaveNet`: `7.619,35s` (~2h07m, `~422s/epoch`), peak VRAM **`6.693,2 MB / 14,6 GB`**, early stopping tại epoch `18` (`best=8`, `val_loss=43,3826`)
  - Tổng thời gian notebook hoàn tất (gồm đánh giá & xuất zip): **`8.950s` (~2h29m)**, **0 lỗi OOM / NaN**.

**Các bước thao tác:**
1. Upload file gói [bart_step2_bundle.zip](file:///d:/BART/kaggle_bundle/bart_step2_bundle.zip) (`5,77 MB`, đã đóng gói sẵn bởi [prepare_kaggle_bundle.py](file:///d:/BART/scripts/prepare_kaggle_bundle.py)) lên **Kaggle Datasets** (đặt tên Private Dataset).
2. Import notebook [step2_kaggle_training.ipynb](file:///d:/BART/notebooks/step2_kaggle_training.ipynb), gắn Dataset vừa tạo và chọn Accelerator **GPU T4 x2** (hoặc **P100**).
3. Bấm **Run All** — notebook tự động huấn luyện cả 4 mô hình, hiệu chỉnh Conformal P90, sinh biểu đồ inline và nén toàn bộ kết quả thành `/kaggle/working/step2_outputs.zip`.
4. Tải `step2_outputs.zip` về giải nén vào `d:\BART\data\step2_outputs\`, sau đó chạy tại máy:
   ```powershell
   python -B -m src.step2.evaluate_and_report --outputs-dir data/step2_outputs
   ```
   Lệnh này tự động xuất:
   - File đầu vào chuẩn cho Bước 3: `data/predictions/yellow_line_test_forecast.parquet` (`596.736` dòng).
   - Toàn bộ bảng `.csv/.md` và 5 biểu đồ 300 DPI tại `reports/step2_evidence/`.

---

## 6. Nhật ký tự tối ưu kỹ thuật (Before / After)

| Hạng mục | Thiết kế ban đầu (Before) | Tối ưu đã triển khai (After) | Bằng chứng / Hiệu quả |
| :--- | :--- | :--- | :--- |
| **Bộ nhớ Skip Connection của Graph WaveNet** | Tính `skip_conv(z)` trên cả `L=168` bước rồi mới cắt `[:, :, :, -1:]` | **Cắt `z[:, :, :, -1:]` TRƯỚC `skip_conv`** | Giảm **168×** bộ nhớ activation skip (từ ~`5,2 GB` RAM ngay cả ở `bs=16` CPU xuống peak **`6.693,2 MB / 14,6 GB` VRAM** khi train đầy đủ `bs=32, AMP` trên Kaggle Tesla T4, 0 OOM), **0 sai khác toán học** |
| **Kích thước kênh GWN** | `res=48, dil=48, skip=128, end=128` | `res=32, dil=32, skip=64, end=64` (chuẩn bài báo GWN) | `252.578` params: hội tụ sớm ở epoch `8` (`val_loss=43,3826`), giảm overfit trên `731` ngày Train |
| **Tập Train của LightGBM** | `stride=1` (`17.353 × 24 × 95 = 39,6M` dòng trùng lặp) | **Mốc gốc `00:00` hàng ngày (`724` ngày = `1,65M` dòng duy nhất)** | Nhỏ hơn **24×**, loại bỏ nhân bản target, khớp đúng bài toán Day-Ahead, chạy trọn gói `698,28s` và đạt WAPE tốt nhất (`9,922%` Yellow) |
| **Độ dài Lookback & Neo phần dư** | `L=24h`, dự báo trực tiếp mức tuyệt đối `Y` | **`L=168h` + Residual Anchor `Y[t-168]`** | Bắt được dị biệt T2/T6 (`-15,7% / -18,2%`) và thích nghi với xu hướng tăng `+24%` giai đoạn 2023→2026 |
| **Mặt nạ giờ đóng cửa** | Ép cứng `01:00–04:00 = 0` | **Mặt nạ theo dữ liệu thực tế Train** (chỉ T2–T6 `3h`, T7 `3–4h`, CN `3–6h`) | Bảo toàn `1.629–3.012` lượt khách thật ở khung giờ `01:00` |
| **Hiệu chỉnh biên an toàn P90** | Dùng thẳng đầu ra P90 thô | **Conformal Quantile Scaling (Validation-only)** | Kaggle thực tế: **`gamma = 1,248`**, kéo độ phủ P90 active trên `Yellow_Line_48` từ `85,67%` → **`89,75%`** (Val `86,17%` → `90,00%`), `crossing_count = 0` |

---

## 7. Câu hỏi phản biện dự kiến (Defense Q&A)

### Câu 1: *Tại sao phải huấn luyện Graph WaveNet trên toàn mạng 95 cạnh dù Bước 3 chỉ tối ưu lịch tàu tuyến Yellow (48 cạnh)?*
> **Trả lời:** Các ga và đoạn ray của tuyến Yellow nằm trên **lõi chung Transbay Tube & Oakland Wye** (`MCAR`, `19TH`, `12TH`, `WOAK`, `EMBR–DALY`, `SBRN–SFIA`), nơi dòng khách từ các tuyến **Red, Blue, Green và Orange** cùng đổ vào và chuyển tuyến sang tuyến Yellow. Nếu chỉ cắt riêng 48 cạnh tuyến Yellow để train, GNN mất thông tin luồng khách đang tiến tới từ các nhánh `DUBL`, `RICH`, `BERY` — làm mù khả năng dự báo sớm 1–2 giờ trước khi đỉnh tải chạm vào Transbay Tube.

### Câu 2: *Đã có ma trận kề vật lý từ GTFS (`P_fwd, P_bwd`) rồi, tại sao Graph WaveNet còn cần thêm Adaptive Adjacency Matrix?*
> **Trả lời:** Ma trận GTFS chỉ nối 2 đoạn ray có chung 1 ga kề nhau. Tuy nhiên trong đô thị, 2 đoạn ray cách nhau xa vẫn có thể biến thiên đồng pha mạnh (ví dụ các khu dân cư ngoại ô ở `ORIN–ROCK` trên tuyến Yellow và `CAST–DUBL` trên tuyến Blue đều tăng vọt buổi sáng đi làm về SF). Adaptive Adjacency Matrix $A_{\text{adp}} = \text{Softmax}(\text{ReLU}(E_1 E_2^T))$ tự học các tương quan tiềm ẩn đó từ dữ liệu mà không cần gán tay, và được minh chứng trực quan qua hình `fig3_adaptive_adjacency_heatmap.png`.

### Câu 3: *Làm sao đảm bảo đầu ra dự báo phân vị không bị hiện tượng phi lý $\hat{y}_{P90} < \hat{y}_{P50}$ (quantile crossing)?*
> **Trả lời:** Ở cả LSTM và Graph WaveNet, thay vì xuất 2 đầu ra độc lập, chúng tôi thiết kế đầu ra $\hat{y}_{P90} = \hat{y}_{P50} + \text{Softplus}(\hat{s}_{90})\cdot\sigma_y$ với hàm $\text{Softplus}(\cdot) > 0$. Nhờ vậy $\hat{y}_{P90} \ge \hat{y}_{P50}$ được **đảm bảo tuyệt đối bằng cấu trúc toán học** cả trong quá trình huấn luyện lẫn suy luận (`crossing_count = 0`).

### Câu 4: *Làm sao biết biên dự phòng P90 không bị quá rộng (gây tốn thừa tàu ở Bước 3) hay quá hẹp (gây quá tải bỏ lại khách)?*
> **Trả lời:** Chúng tôi đánh giá đồng thời **3 chỉ số**: (1) `Pinball Loss P90` (phạt bất đối xứng nếu lệch xuống hoặc quá rộng lên trên), (2) `P90 Empirical Coverage` trên **chỉ khung giờ mở cửa** (mục tiêu lý tưởng là sát `90%`, không bao giờ tính giờ đóng cửa để tránh thổi phồng), và (3) `Mean P90–P50 Width` (độ rộng trung bình). Sau đó chúng tôi dùng **Conformal Quantile Scaling** fit duy nhất trên Val để kéo độ phủ về đúng chuẩn `90%` với độ rộng nhỏ nhất cần thiết.

### Câu 5: *Xử lý các khung giờ đóng cửa ban đêm như thế nào? Vì sao không dùng MAPE?*
> **Trả lời:** Thay vì xóa giờ đóng cửa (gây đứt gãy trục thời gian 24h) hoặc ép cứng `01:00–04:00 = 0` (làm mất `1.629–3.012` lượt khách thật ở giờ `01:00`), chúng tôi xác định mặt nạ đóng cửa thực tế từ tập Train (`T2–T6: 3h`, `T7: 3–4h`, `CN: 3–6h`), mask chúng khỏi Pinball Loss khi train và ép `0` khi dự báo. Với dữ liệu có nhiều giờ bằng `0` hoặc rất nhỏ, **MAPE** bị chia 0 hoặc nổ sai số nên chúng tôi thay bằng **WAPE (%)** để phản ánh đúng tỷ lệ sai số theo tổng lượng khách thực.

### Câu 6: *Ở bài toán Day-Ahead, mô hình dùng `X_fut` chứa thời tiết tương lai — điều này có bị xem là Data Leakage không?*
> **Trả lời:** Về mặt vận hành thực tế, lịch ngày mai, ngày lễ California và **dự báo thời tiết 24h tới** là các thông tin **hoàn toàn biết trước** khi lập lịch tàu đêm hôm trước. Việc dùng dữ liệu quan trắc Open-Meteo lịch sử làm đại diện (*proxy*) cho dự báo thời tiết 24h là chuẩn mực phổ biến trong văn liệu giao thông công cộng; tuy nhiên chúng tôi ghi nhận rõ giả định này (sai số của dự báo thời tiết thực tế có thể làm tăng nhẹ sai số dự báo lưu lượng vào ngày mưa lớn đột ngột).

### Câu 7: *Tại sao kết quả smoke test tại máy không được dùng làm kết quả báo cáo cuối cùng?*
> **Trả lời:** Script [smoke_test_step2.py](file:///d:/BART/tests/smoke_test_step2.py) chỉ chạy 2 epoch trên tập mẫu nhỏ bằng CPU nhằm mục đích **kiểm thử kỹ thuật** (shape, NaN, non-crossing, memory, export Parquet và tính hợp lệ của notebook Kaggle). Toàn bộ số liệu báo cáo và đầu vào chính thức cho Bước 3 (`yellow_line_test_forecast.parquet`) sẽ lấy từ lần huấn luyện hội tụ đầy đủ trên **Kaggle GPU (T4/P100)** với toàn bộ `17.353` cửa sổ Train, `181` ngày Val và `518` ngày Test.

---

## 8. Kết quả thực nghiệm chính thức trên Kaggle GPU (Tesla T4, 14,6 GB VRAM)

Trích nguyên văn từ [model_comparison.md](file:///d:/BART/reports/step2_evidence/tables/model_comparison.md) (`518` ngày Test `2025-07-01` → `2026-11-30`, `crossing_count = 0` trên mọi mô hình):

| Phạm vi | Mô hình | MAE | RMSE | WAPE (%) | Pinball P50 | Pinball P90 | P90 Cov Active (%) | P90 Cov All (%) | Mean Width | Crossing |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `All_Network_95` | Seasonal Naive | 83.954 | 250.631 | 15.846 | 41.977 | 17.486 | 82.13 | 83.28 | 78.576 | 0 |
| `All_Network_95` | **LightGBM** | **55.346** | **153.870** | **10.446** | **27.673** | **15.331** | 88.12 | 88.89 | 84.192 | 0 |
| `All_Network_95` | LSTM | 71.335 | 186.554 | 13.464 | 35.667 | 22.190 | 84.71 | 85.70 | 89.045 | 0 |
| `All_Network_95` | Graph WaveNet | 62.460 | 155.935 | 11.789 | 31.230 | 17.727 | 84.75 | 85.73 | 85.326 | 0 |
| `All_Network_95` | Graph WaveNet (Cal) | 62.460 | 155.935 | 11.789 | 31.230 | 16.946 | **88.94** | **89.65** | 106.487 | 0 |
| `Yellow_Line_48` | Seasonal Naive | 108.358 | 314.430 | 15.000 | 54.179 | 21.763 | 81.79 | 82.97 | 100.263 | 0 |
| `Yellow_Line_48` | **LightGBM** | **71.677** | **193.110** | **9.922** | **35.838** | **19.252** | 87.72 | 88.51 | 106.484 | 0 |
| `Yellow_Line_48` | LSTM | 92.569 | 233.022 | 12.814 | 46.285 | 28.631 | 85.40 | 86.33 | 115.329 | 0 |
| `Yellow_Line_48` | Graph WaveNet | 80.721 | 193.111 | 11.174 | 40.360 | 22.307 | 85.67 | 86.58 | 110.864 | 0 |
| `Yellow_Line_48` | Graph WaveNet (Cal) | 80.721 | 193.111 | 11.174 | 40.360 | 21.274 | **89.75** | **90.40** | 138.358 | 0 |
| `Yellow_Peak_AM_PM` | Seasonal Naive | 214.531 | 542.649 | 14.539 | 107.266 | 35.667 | 80.68 | 80.68 | 168.772 | 0 |
| `Yellow_Peak_AM_PM` | LightGBM | **133.692** | 315.479 | **9.061** | **66.846** | **33.202** | 86.99 | 86.99 | 170.114 | 0 |
| `Yellow_Peak_AM_PM` | LSTM | 175.958 | 383.766 | 11.925 | 87.979 | 55.941 | 80.98 | 80.98 | 171.653 | 0 |
| `Yellow_Peak_AM_PM` | Graph WaveNet | 150.616 | **311.378** | 10.207 | 75.308 | 40.410 | 83.09 | 83.09 | 168.126 | 0 |
| `Yellow_Peak_AM_PM` | Graph WaveNet (Cal) | 150.616 | **311.378** | 10.207 | 75.308 | 37.455 | **87.96** | **87.96** | 209.821 | 0 |

### Phân tích trung thực & định hướng cho Bước 3 (Robust MILP)
1. **Đóng góp của đồ thị không–thời gian:** `Graph WaveNet (Cal)` đánh bại áp đảo `LSTM` (`-12,8%` WAPE, `-17,1%` RMSE trên `Yellow_Line_48`) và `Seasonal Naive` (`-25,5%` WAPE, `-38,6%` RMSE), chứng minh thành phần Diffusion GCN + Adaptive Adjacency (`95×95`) mang lại lợi ích rõ rệt so với học sâu thuần chuỗi thời gian.
2. **Sự đánh đổi với `LightGBM`:** `LightGBM` đứng đầu về MAE/WAPE/Pinball P50 (`9,922%` vs `11,174%` trên tuyến Yellow) nhờ đặc trưng trễ mạnh (`83,07%` Gain) và khả năng thích ứng tốt với *regime drift* tăng trưởng `+24%` (2023→2026) vốn làm mạng nơ-ron sớm chạm đỉnh validation (`GWN best=8`, `LSTM best=5`). Tuy nhiên ở **khung giờ cao điểm `Yellow_Peak_AM_PM`**, **`Graph WaveNet` đạt RMSE thấp nhất toàn bảng (`311,378` vs `315,479` của LightGBM)** và sau Conformal Calibration đạt **độ phủ P90 sát mục tiêu `90%` nhất trên mọi phạm vi** (`89,75%` active trên `Yellow_Line_48` vs `87,72%` của LightGBM) — đặc tính rất có lợi cho biên an toàn chống quá tải đỉnh trong Robust MILP. File `yellow_line_test_forecast.parquet` lưu sẵn đầy đủ dự báo của **cả 4 mô hình** (`y_p50/y_p90_cal`, `lgbm_p50/lgbm_p90`, `lstm_p50/lstm_p90`, `naive_p50/naive_p90`), cho phép Bước 3 chạy **đối chứng nhạy cảm (*sensitivity analysis*)** trực tiếp giữa GWN (Cal) và LightGBM!

### Checklist hoàn tất Bước 2 (Local + Kaggle GPU)
- Kaggle Dataset: `tradamduy/bart-step2-dataset` (`ready`).
- Kaggle Kernel: `tradamduy/bart-step-2-kaggle-training` (`COMPLETE` trên **Tesla T4**, `8.950s`, `0` lỗi OOM/NaN).
- Đầu ra chính thức cho Bước 3: [yellow_line_test_forecast.parquet](file:///d:/BART/data/predictions/yellow_line_test_forecast.parquet) (**`596.736` dòng** = `518 × 24 × 48`, `0` NaN, `0` giá trị âm, `0` crossing, `0` rò rỉ giờ đóng cửa).
- Bộ bằng chứng 300 DPI: `5/5` biểu đồ trong `reports/step2_evidence/figures/` (đã qua Visual QA) và bảng số liệu trong `reports/step2_evidence/tables/`.
- `tests/smoke_test_step2.py`: **ALL PASS** | `tests/verify_step1.py`: **12/12 PASS**.
