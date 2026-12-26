# Tổng Hợp Hồ Sơ Toàn Đề Tài — Predict-then-Optimize BART San Francisco

> File này được sinh tự động bởi `src/step4/run_evaluation.py` từ 4 hồ sơ số liệu gốc (`metrics_digest.json` Bước 1–4), sẵn sàng đưa thẳng vào **Báo cáo Word** và **Slide bảo vệ PowerPoint**.

---

## 1. Bảng KPI xuyên suốt cả 4 bước (Data → ST-GNN → Robust MILP → SimPy)

| Giai đoạn | Chỉ số cốt lõi | Kết quả thực tế | Ý nghĩa |
| :--- | :--- | :--- | :--- |
| **Bước 1: Dữ liệu & Đồ thị** | Cửa sổ dữ liệu liên tục | `2023-01-01 → 2026-11-30` (`34,320` giờ) | Loại COVID (2020–2022 chỉ bằng 19,6%–33,0% năm 2019) |
| **Bước 1: Đồ thị BART** | Quy mô mạng & bảo toàn | `50` ga cha, `47` ga heavy-rail, `95` cạnh có hướng | Khớp 100% mã ga, `verify_step1.py`: **12/12 PASS** |
| **Bước 2: ST-GNN (Yellow 48 cạnh)** | WAPE / RMSE / P90 Cov | `Graph WaveNet (Cal)`: WAPE **`11.174%`**, RMSE **`193.111`**, Cov90 **`89.75%`** | Vượt `LSTM` (12.814%) & `Naive` (15.000%); `LightGBM` đạt WAPE 9.922% |
| **Bước 2: Cao điểm AM/PM** | RMSE nút cổ chai đỉnh | `GWN (Cal)`: **`311.378`** vs `LightGBM`: `315.479` | GWN tốt nhất về RMSE đỉnh & độ phủ P90 sát 90% nhất |
| **Bước 3: Robust MILP (518 ngày)** | Tối ưu toàn cục `HiGHS` | `1,554` bài toán, **`100% Optimal` (`gap = 0%`)** | Thời gian giải ~`0,55s/ngày`; `verify_step3.py`: **17/17 PASS** |
| **Bước 3: Hiệu quả lý thuyết** | Chờ TB / Quá tải (`All_Test_518`) | `Robust`: **`5.017` phút** (`-26.69%`), quá tải **`10,718.7`** vs GTFS `62,037.8` | Cùng ngân sách toa-km (`-0.13%`) |
| **Bước 4: SimPy (353 ngày thường)** | Chờ TB / P95 / Bỏ lại | `Robust`: **`4.318` phút** (`-30.79%`), P95 **`8.739` phút**, Bỏ lại **`0.100%`** | `GTFS`: 6.239 phút / 12.074 phút / 0.284% |
| **Bước 4: SimPy (Top 50 ngày đỉnh)** | Bỏ lại: GTFS → Det → Rob → Oracle | `1.268%` → `0.707%` → **`0.254%`** → `0.071%` | Chứng minh trực tiếp giá trị biên an toàn **P90** |
| **Bước 4: Stress Test (+25% + trễ 12%)** | Bỏ lại khi sốc nặng | `Robust`: **`3.28%`** vs `Det`: `5.62%` vs `GTFS`: `8.38%` | Độ bền cao nhất khi vượt tải đột biến & trễ dây chuyền |

---

## 2. Danh mục đầy đủ Hồ sơ tài liệu bảo vệ (Docs)
- Bước 1: [step1_research_and_design.md](file:///d:/BART/docs/step1_research_and_design.md)
- Bước 2: [step2_research_and_design.md](file:///d:/BART/docs/step2_research_and_design.md)
- Bước 3: [step3_research_and_design.md](file:///d:/BART/docs/step3_research_and_design.md)
- Bước 4: [step4_research_and_design.md](file:///d:/BART/docs/step4_research_and_design.md)

## 3. Danh mục biểu đồ 300 DPI sẵn sàng chèn Word / PowerPoint (18 hình)

### Bước 1 — Dữ liệu & Đồ thị (`reports/step1_evidence/figures/`)
1. `fig1_bart_network_map.png` — Sơ đồ tọa độ thực mạng BART & highlight tuyến Yellow.
2. `fig2_yellow_bidirectional_24h.png` — Luồng thủy triều 2 chiều tuyến Yellow (AM 8,60:1 vs PM 5,17:1).
3. `fig3_weekday_variation_vs_gtfs.png` — Dị biệt T2 (`-15,7%`) & T6 (`-18,2%`) so với lịch GTFS cứng.
4. `fig4_weather_and_holiday_impact.png` — Tác động mưa (`-7,5%/-12,5%`) & ngày lễ (`-48,2%`).
5. `fig5_covid_regime_shift_2019_2026.png` — Bằng chứng loại giai đoạn COVID 2020–2022.

### Bước 2 — Dự báo ST-GNN (`reports/step2_evidence/figures/`)
6. `fig1_training_curves.png` — Đường cong hội tụ Train/Val Loss của LSTM & Graph WaveNet.
7. `fig2_yellow_bottleneck_5day_forecast.png` — Dự báo 5 ngày liên tiếp nút cổ chai (Ground Truth vs P50–P90).
8. `fig3_adaptive_adjacency_heatmap.png` — So sánh ma trận kề vật lý GTFS vs Adaptive Adjacency `95×95`.
9. `fig4_lgbm_feature_importance.png` — Top 18 đặc trưng LightGBM (Lag, Lịch, Thời tiết, Ngày lễ).
10. `fig5_model_comparison_bars.png` — So sánh WAPE, Pinball P90 & P90 Coverage của 4 mô hình.

### Bước 3 — Tối ưu hóa Robust MILP (`reports/step3_evidence/figures/`)
11. `fig1_peak_day_schedule_vs_demand.png` — Lịch Robust MILP (6/8/10 toa) vs GTFS trên đường tải P50/P90.
12. `fig2_adaptive_wed_vs_fri_rain_holiday.png` — Thích ứng T3–T4 đông vs T6 mưa vs Ngày lễ.
13. `fig3_pareto_epsilon_constraint.png` — Đường cong Pareto ($arepsilon$-Constraint) toa-km vs chờ/quá tải.
14. `fig4_sensitivity_beta_and_periods.png` — Độ nhạy $\beta$ & tái phân bổ toa-km theo 6 khối giờ.

### Bước 4 — Kiểm chứng vi mô SimPy (`reports/step4_evidence/figures/`)
15. `fig1_simpy_4scenarios_kpis.png` — So sánh Avg Wait, P95 Wait & Left-Behind Rate (4 kịch bản, CRN + $p$-value).
16. `fig2_queue_and_load_heatmap_peak_day.png` — Heatmap độ lấp đầy & điểm bỏ lại khách (`GTFS` vs `Robust`).
17. `fig3_stress_test_surge_curves.png` — Đường cong chịu tải Monte Carlo `0% → +25%` (+12% trễ tàu).
18. `fig4_gap_to_oracle_waterfall.png` — Phân rã Gap-to-Oracle: giá trị tối ưu lịch vs biên an toàn P90.

## 4. Các bảng số liệu chính (`.csv` / `.md`)
- Bước 1: `reports/step1_evidence/tables/` (`dataset_overview.md`, `line_comparison.csv`, `yellow_line_bidirectional_stats.csv`, `conservation_verification.csv`)
- Bước 2: `reports/step2_evidence/tables/` (`model_comparison.md`, `settled_vs_full_test.csv`)
- Bước 3: `reports/step3_evidence/tables/` (`scenario_comparison.md`, `pareto_epsilon_constraint.csv`, `sensitivity_beta.csv`, `sensitivity_forecast_model.csv`, `period_allocation_summary.csv`)
- Bước 4: `reports/step4_evidence/tables/` (`kpi_summary_4scenarios.md`, `statistical_tests.csv`, `stress_test_surge.csv`, `stress_test_trip_drop.csv`, `simpy_daily_metrics.csv`)
