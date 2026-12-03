# Trả lời góp ý lần 2 của thầy

## Tóm tắt

| Góp ý | Trả lời ngắn | Mục |
|---|---|---|
| Baseline đã đúng chưa: cài đặt, lý do chọn, evaluation framework | Protocol và dữ liệu đúng, tái lập được trên Kaggle. Grid gốc (Phụ lục C) chạm biên ở 5/5 mô hình; các bản `t` đã mở lưới và `b1t`, `b3t` qua cổng G2. Tham số còn chạm biên là do dữ liệu gần như không có tín hiệu (mô hình muốn đơn giản nhất), không phải cài đặt sai. | [1](#1-baseline-đã-đúng-chưa) |
| On-chain làm kết quả kém đi: có đảo ngược được không | Thêm 27 On-chain làm DA giảm ở 10/11 mô hình (không phép nào có ý nghĩa sau Holm). Phần "kém đi" gỡ được bằng regularize mạnh hoặc để inner CV tự chọn; phần "đảo thành có ích" thì không: inner CV từ chối On-chain ở 12/14 lần tune. | [2](#2-có-đảo-ngược-được-ảnh-hưởng-của-on-chain-không) |
| Thêm Flows có tốt hơn không, có phải gian lận không | Không có mô hình nào tốt hơn có ý nghĩa sau Holm. Trên 143 ngày Flows đúng thời điểm, log-loss kém đi ở 11/11 mô hình (p gộp = 0,35): mô hình train trên Flows đã tính lại, nơi các cột Flows khớp nhau tuyệt đối, rồi test trên Flows công bố lần đầu, nơi chúng mâu thuẫn nhau. Kết luận dựa trên bộ bỏ Flows. | [3](#3-flows-có-làm-mô-hình-tốt-hơn-không-có-phải-gian-lận-không) |
| 53% xảy ra khi nào, có đáng tin không | 53,25% là luật đảo chiều; `b1t` tự học lại đúng luật này (cùng hướng 95,9% số ngày). Có ý nghĩa thống kê, nhưng tập trung ở 2020–2021, đảo dấu năm 2026 và lỗ sau phí 10 bps: dùng làm mốc phải vượt, không dùng làm mô hình. | [4](#4-con-số-53-xảy-ra-khi-nào-có-đáng-tin-không) |
| Báo cáo như một nghiên cứu so sánh | Bảng so sánh 14 mô hình × 2 cấu hình × 2 bộ On-chain, các trục so sánh, hạn chế và cách viết kết luận. | [5](#5-tổng-hợp-so-sánh-các-baseline) |

## Cách đo

- **Protocol chung:** 82 fold walk-forward, 2.434 ngày test (01/01/2020 → 30/08/2026), cùng ngày test cho mọi mô hình.
- **Δ** = (cấu hình sau) − (cấu hình trước), ghép theo từng ngày test. ΔDA tính bằng điểm %.
- **CI 95%:** block bootstrap, khối 15 ngày, 2.000 lần.
- **Kiểm định:** ΔDA bằng McNemar, Δ log-loss bằng Diebold–Mariano. p hiệu chỉnh Holm trong mỗi họ phép so (11 mô hình học của một bộ đặc trưng). Code ở `pipeline/src/stats.py`.
- **Nơi chạy:** mọi số liệu B0–B5 chạy lại trên **Kaggle** với môi trường chuẩn (`kaggle/requirements.txt`: Python 3.13.11, torch 2.7.1 CPU), mỗi baseline 2 lần: bỏ Flows (27 On-chain) và có Flows (33 On-chain).
  - B4, B5: commit `81fee1f`.
  - B0–B3: commit `ef85272`. Commit này chỉ thêm một dòng vào `framework.yaml` so với `81fee1f`; code mô hình giống hệt. Notebook dùng cách chạy `b1t` mới (nay trên `main`, commit `1f3d117`; xem [mục 1.4](#14-lỗi-đã-sửa-trong-lúc-chạy)).
- **Kết quả gốc:** output 12 kernel nằm trong [`results/kaggle_runs/`](results/kaggle_runs/), bảng phân tích trong [`results/kaggle/`](results/kaggle/). Chạy lại phân tích từ gốc repo:
  ```bash
  python docs/feedback_review_2/src/analyze_kaggle.py docs/feedback_review_2/results/kaggle_runs docs/feedback_review_2/results/kaggle .
  ```

---

## 1. Baseline đã đúng chưa

### 1.1 Phần chung của mọi baseline

| Cài đặt | Giá trị | Lý do |
|---|---|---|
| Nhãn | 1[close ngày t+1 > close ngày t] | Bài toán dự báo hướng giá 1 ngày |
| Cửa sổ train | 730 ngày, trượt | 2 năm đủ bao một chu kỳ tăng / giảm; độ nhạy 365 / 1.095 ngày ở proposal mục 4.5 |
| Test | 30 ngày mỗi fold, bước 30 ngày, 82 fold | Mỗi ngày test được dự báo đúng một lần, không chồng lấn |
| Gap | 1 ngày giữa train và test | Nhãn của ngày train cuối dùng close của ngày test đầu |
| Tuning | Inner TimeSeriesSplit 5 split, gap 1, chỉ trong cửa sổ train; tiêu chí log-loss; tune lại mỗi 6 fold (14 lần) | Không dùng ngày test để chọn tham số; log-loss đo chất lượng xác suất, không bị ngưỡng 0,5 làm nhiễu |
| Đặc trưng | 10 OHLCV; + 27 On-chain (bỏ Flows) cho cấu hình chính | Flows trước 10/04/2026 không phải point-in-time ([mục 3](#3-flows-có-làm-mô-hình-tốt-hơn-không-có-phải-gian-lận-không)) |
| Mốc so sánh | Luật đảo chiều `b0rev` | Mốc DA mạnh nhất trong các luật, không cần học ([mục 4](#4-con-số-53-xảy-ra-khi-nào-có-đáng-tin-không)) |

**Evaluation framework** (`pipeline/configs/framework.yaml`, `pipeline/src/check_framework.py`) kiểm tự động:
- protocol khớp bảng trên;
- config hợp lệ (grid, seed, tên);
- dự báo đủ 2.434 ngày và trùng ngày với `b0rev`;
- nhãn tính lại từ data freeze khớp nhãn trong file dự báo;
- hai cổng tuning:
  - **G1:** log-loss inner CV thấp hơn mốc "đoán theo tỉ lệ ngày tăng" ở ≥ 70% số lần tune.
  - **G2:** mỗi tham số chạm đầu / cuối lưới ở ≤ 50% số lần tune. Chạm biên nhiều nghĩa là tham số tốt nhất có thể nằm ngoài lưới.

### 1.2 Từng baseline

Cột G2: số lần chọn đúng giá trị đầu / cuối lưới trên 14 lần tune, chạy Kaggle bỏ Flows, ghi "OHLCV / + On-chain". Đậm là FAIL (> 7/14).

| Mã | Mô hình | Cài đặt | Vì sao chọn các giá trị này | G2 |
|---|---|---|---|---|
| `b0maj` | Đoán theo lớp nhiều hơn | p̂ = tỉ lệ ngày tăng trong train | Mức sàn của log-loss | – |
| `b0pers` | Mai cùng chiều hôm nay | luật | Mức sàn của DA | – |
| `b0rev` | Mai ngược chiều hôm nay | chiều chọn lại trên từng cửa sổ train | Mốc DA mạnh nhất | – |
| `b1` | Logistic Regression | C ∈ {0,01; 0,1; 1; 10} | Grid gốc Phụ lục C | **C 14 / 14** (luôn chọn C = 0,01, nhỏ nhất) |
| `b1fs` | LR + chọn đặc trưng | như `b1` | Grid gốc | **C 13 / 13** |
| `b1t` | LR elastic-net, tune cả tập đặc trưng | C 10 giá trị 1e-4 → 10; L1 / L2 / elastic-net; class_weight; 5 tập đặc trưng | Mở C xuống 1e-4 vì `b1` chạm biên dưới; tune tập đặc trưng vì phần lớn 10 OHLCV không có tín hiệu | C 6 / 2: **qua G2**; G1 14 / 14 |
| `b2` | Random Forest | n_estimators {200, 500}; max_depth {3, 6, None}; min_samples_leaf {20, 50} | Grid gốc | **max_depth 8 / 8**; min_samples_leaf = 50 (lớn nhất) ở 14 / 14 (lưới 2 giá trị nên framework chỉ WARN) |
| `b2t` | Random Forest | 500 cây; min_samples_leaf {50 → 200}; max_features {sqrt; 0,33; 0,5}; max_samples {None; 0,5} | Chốt chỉ từ inner CV trên train fold 0 (trước 2020): mở lá lớn vì `b2` luôn chọn lá lớn nhất | min_samples_leaf 6 / 4: qua. **max_features 14 / 12** (xem dưới) |
| `b3` | SVM RBF | C {0,1; 1; 10}; gamma {0,001; 0,01; 0,1} | Grid gốc | **gamma 12 / 8; C 8 / 12** |
| `b3t` | SVM RBF | C 5 giá trị 0,01 → 100; gamma 6 giá trị 0,001 → 0,3 | Mở cả hai chiều vì `b3` chạm biên | C 6 / 6, gamma 4 / 5: **qua G2** |
| `b4` | XGBoost | learning_rate {0,01; 0,05}; max_depth {2, 3, 4}; số cây bằng early stopping | Grid gốc | **max_depth 14 / 12** |
| `b4t` | XGBoost | learning_rate 0,01; n_estimators {10 → 400}; max_depth {1, 2, 3}; min_child_weight {1, 20, 50, 100}; không early stopping | Early stopping trên 20% cuối train cho số cây rất bất ổn (1 → 1.000 cây); số cây thành tham số của grid. Grid chốt chỉ từ train fold 0 | n_estimators 3 / 3, min_child_weight 4 / 4: qua. **max_depth 12 / 11** (`max_depth = 1` ở 8 / 10 lần) |
| `b5` | LSTM | lookback 30, hidden 32, early stopping, 3 seed | Cấu hình ban đầu, không tune | – |
| `b5t` | LSTM cải tiến | lookback {3, 5, 10}; hidden {4, 8, 16}; lr {3e-4; 6e-4; 1e-3}; dropout 0,3; weight decay 0,1; 3 seed | Khảo sát chỉ trên train fold 0: lookback ngắn và mạng nhỏ tốt hơn rõ (`analyses/b5_evaluation`) | **lookback 12 / 11; lr 12 / 9**; hidden 2 / 5. G1 12 / 14 |

G1 chỉ kiểm được cho `b1t` và `b5t`, vì chỉ hai mô hình này ghi log-loss inner CV vào log. Số liệu G1 của các mô hình khác xem `analyses/tuning_summary/reports/tuning_summary.md`.

Ba trường hợp chạm biên cần đọc kỹ:
- **`b2t` max_features:** OHLCV có 10 đặc trưng, nên `sqrt` (3 đặc trưng) và `0,33` (3 đặc trưng) là **cùng một giá trị**. Lưới thực chất chỉ có 2 mức là 3 và 5 đặc trưng, nên "chạm biên" ở đây là ảo. Tham số chính mà `b2t` sinh ra để sửa (min_samples_leaf) đã qua G2.
- **`b4t` max_depth:** chọn `1` ở 8–10 / 14 lần. 1 là độ sâu nhỏ nhất có thể, nên không mở lưới thêm được: mô hình muốn đơn giản nhất có thể.
- **`b5t` lookback và lr:** chạm cả hai đầu (lookback 3 ở 4 lần, 10 ở 8 lần). Đây không phải lưới lệch một phía, mà lựa chọn không ổn định giữa các lần tune.

### 1.3 Đánh giá

- **Protocol và dữ liệu đúng.** Cả 12 kernel Kaggle PASS mọi mục protocol, sha256 data freeze, nhãn tính lại và giai đoạn test.
- **Kết quả tái lập được** (`results/kaggle/00_sanity.csv`):
  - `b0rev` giống hệt nhau ở cả 12 kernel.
  - Dự báo chỉ OHLCV giống hệt giữa hai lần chạy có / bỏ Flows. Riêng `b5` lệch tối đa 1,7·10⁻⁵ về xác suất, DA giống hệt.
  - B0, B1, B3, B5 khớp kết quả cũ trong repo (`pipeline/results/no_flows`, chạy trên máy cá nhân) tới ≤ 0,003 về xác suất. B4 khác vì code B4 đã đổi ở `81fee1f`.
- **Grid gốc (Phụ lục C) chưa đúng:** cả 5 mô hình `b1`–`b4` (và `b1fs`) chạm biên lưới ở phần lớn số lần tune.
- **Các bản `t` sửa được phần lớn:** `b1t`, `b3t` qua G2; tham số chính của `b2t` qua. Phần còn chạm biên (`b4t` max_depth = 1, `b5t`) nói cùng một điều với G1: log-loss inner CV của mô hình tốt nhất chỉ thấp hơn mốc "đoán theo tỉ lệ" ở chữ số thứ 3–4. OHLCV và On-chain ngày có rất ít tín hiệu về hướng giá ngày mai; baseline không cài đặt sai.
- **Tuning giúp log-loss, không giúp DA** (`results/kaggle/08_tuning_effect.csv`): bản `t` có log-loss thấp hơn bản gốc ở 8 / 10 cặp (mô hình × cấu hình), nhưng chỉ `b1 → b1t` (+ On-chain) có ý nghĩa sau Holm (−0,0056, p Holm 0,044). ΔDA lẫn lộn, không cặp nào có ý nghĩa.

### 1.4 Lỗi đã sửa trong lúc chạy

Cả ba lỗi đã sửa trên `main`.

| Lỗi | Hậu quả | Sửa |
|---|---|---|
| `framework.yaml` thiếu class `lstm_tuned` trong `special_runners` | Kernel `b5t` dừng ở bước kiểm config | PR #24 |
| Notebook Kaggle chạy `b1t` bằng `b1t_tuning.py --stage e1`. Lệnh này luôn thêm đủ 33 On-chain (kể cả Flows) và 11 OHLCV. Sau đó notebook còn chép `pipeline/results/b1t/` vào output. | `NO_FLOWS` không áp dụng cho `b1t`, và dự báo `b1t` mới bị ghi đè bằng dự báo cũ có sẵn trong repo | Chạy `b1t` bằng `rerun_e1.run_b1t` (10 OHLCV, bỏ Flows như các mô hình khác), bỏ bước chép (commit `1f3d117`) |
| `check_framework.py` báo `b2t` FAIL "max_samples = nan không có trong grid" | Báo lỗi giả. `None` trong grid được đọc lại từ CSV thành `NaN`, nên không bao giờ khớp `None` | Sửa cách đọc, thêm test |

---

## 2. Có đảo ngược được ảnh hưởng của On-chain không

### 2.1 On-chain làm kết quả kém đi ở đâu

Δ = (OHLCV + 27 On-chain) − (chỉ OHLCV), Kaggle, bỏ Flows (`results/kaggle/02_rq1_delta.csv`):

| Mô hình | Δ DA (điểm) [CI 95%] | Δ log-loss [CI 95%] | p DM | p DM Holm |
|---|---|---|---|---|
| `b1` | −1,03 [−2,88; +0,86] | +0,0051 [+0,0019; +0,0087] | 0,007 | 0,072 |
| `b1fs` | −0,41 [−2,51; +1,73] | +0,0033 [+0,0001; +0,0070] | 0,063 | 0,57 |
| `b1t` | −2,10 [−4,36; −0,04] | +0,0023 [−0,0002; +0,0047] | 0,078 | 0,63 |
| `b2` | −0,08 [−1,97; +1,69] | −0,0009 [−0,0037; +0,0019] | 0,56 | 1,00 |
| `b2t` | −1,44 [−3,29; +0,41] | −0,0000 [−0,0026; +0,0025] | 0,97 | 1,00 |
| `b3` | −0,66 [−2,63; +1,31] | −0,0066 [−0,0134; −0,0005] | 0,036 | 0,36 |
| `b3t` | −0,94 [−2,96; +1,07] | −0,0000 [−0,0042; +0,0034] | 1,00 | 1,00 |
| `b4` | −0,78 [−2,59; +0,95] | −0,0002 [−0,0049; +0,0043] | 0,92 | 1,00 |
| `b4t` | +0,04 [−1,81; +1,77] | −0,0004 [−0,0034; +0,0027] | 0,81 | 1,00 |
| `b5` | −1,03 [−3,08; +1,03] | +0,0002 [−0,0030; +0,0032] | 0,90 | 1,00 |
| `b5t` | −1,52 [−3,90; +0,95] | +0,0010 [−0,0019; +0,0040] | 0,49 | 1,00 |

- DA giảm ở **10 / 11** mô hình, trung bình khoảng −0,9 điểm. Chỉ `b4t` không giảm.
- **Không phép nào có ý nghĩa sau Holm**, cả DA (McNemar Holm ≥ 0,64) lẫn log-loss.
- Log-loss kém đi rõ nhất ở họ B1 (LR). `b3` là mô hình duy nhất có log-loss tốt lên (−0,0066), vì `b3` chỉ OHLCV có log-loss rất kém (0,7009). Đây là sửa một mô hình chưa tune tốt, không phải On-chain có tín hiệu: `b3t` không thấy hiệu ứng này.

### 2.2 Ba cách thử đảo ngược

Cách nào cũng chỉ dùng dữ liệu train để quyết định:

| Cách | Làm gì | Kết quả |
|---|---|---|
| A. Regularize mạnh hơn | `b4t`: cho inner CV chọn lá lớn (`min_child_weight` tới 100), cây nông (`max_depth` 1), ít cây | Thêm 27 On-chain: Δ DA **+0,04** điểm [−1,81; +1,77], Δ log-loss −0,0004 (p DM 0,81). Hết làm kém đi, nhưng không giúp |
| B. Thêm từng nhóm theo inner CV | Mỗi lần tune: thử thêm từng nhóm On-chain, chỉ giữ nếu log-loss inner giảm > 0,001 | Chọn **không nhóm nào ở 12 / 14** lần tune. Trên test: Δ DA +0,04 điểm [−0,45; +0,58], Δ log-loss +0,0006 (p DM 0,41) |
| C. Chỉ thêm một nhóm (ablation) | Thêm riêng Activity / Mining / Valuation vào OHLCV, cho 10 mô hình | 7 / 30 ô tốt hơn OHLCV, không ô nào có ý nghĩa sau Holm. Tốt nhất: Mining, −0,0037 log-loss (`b3`) |

Chi tiết cách B với `b4t` (grid mới, commit `81fee1f`):

- Chạy bằng chính `pipeline/src/gate.py` (`forward_groups`, ngưỡng 0,001), chỉ thay grid bằng grid của `b4t.yaml`. Ba lần chạy cùng fold, cùng tuning: chỉ OHLCV; thêm nhóm không có Flows; thêm nhóm có Flows.
- Nhóm được chọn: Mining 1 lần (cửa sổ train kết thúc 12/2020), Valuation 1 lần (06/2023). Flows **không được chọn lần nào**, nên hai bản có / không có Flows cho dự báo giống hệt nhau.
- Mô hình OHLCV vượt mốc "đoán theo tỉ lệ" trên inner CV ở cả 14 / 14 lần tune, nhưng chênh lệch chỉ 0,0001–0,0063 log-loss.
- Cách B chạy trên máy cá nhân (Apple M-series), không phải Kaggle. Số tuyệt đối của XGBoost có thể lệch so với Kaggle, nhưng ba lần chạy so với nhau trên cùng máy nên phép so vẫn hợp lệ.
- Kết quả cách B cho B1–B4 grid cũ (`docs/feedback_review/report.md`, mục 4b) cũng giống vậy: không chọn nhóm nào ở 9–13 / 14 lần.
- Code: [`src/stepwise_b4t.py`](src/stepwise_b4t.py). Kết quả: [`results/stepwise_b4t/`](results/stepwise_b4t/), gồm dự báo (`base.csv`, `sw_noflow.csv`, `sw_flow.csv`) và log mỗi lần tune (`log_*.csv`: tham số chọn, nhóm chọn, log-loss inner). Chạy lại từ gốc repo, mỗi lệnh khoảng 7 phút:
  ```bash
  for k in base sw_noflow sw_flow; do
    python docs/feedback_review_2/src/stepwise_b4t.py . docs/feedback_review_2/results/stepwise_b4t $k
  done
  ```

### 2.3 Kết luận

- **Phần "On-chain làm kết quả kém đi" gỡ được.** Khi regularize đủ mạnh hoặc để inner CV tự quyết có thêm hay không, Δ về khoảng 0. Phần kém đi trước đây là do mô hình overfit nhiễu của 27 cột thêm vào, không phải On-chain chứa tín hiệu ngược. Mô hình càng regularize mạnh thì càng ít bị kéo xuống: `b4t` +0,04 so với `b4` −0,78.
- **Phần "đảo thành có ích" không làm được.** Không cách nào cho Δ tốt hơn có ý nghĩa. Khi tự chọn trên dữ liệu train, mô hình gần như luôn từ chối On-chain.
- Điều này khớp với mục 1.3: cả OHLCV lẫn On-chain ngày đều có rất ít tín hiệu về hướng giá ngày mai.

---

## 3. Flows có làm mô hình tốt hơn không, có phải gian lận không

Câu hỏi: thêm Flows có làm mô hình tốt hơn không? Nếu có, cái lợi đó có thật hay do dữ liệu Flows "biết trước" tương lai?

### 3.1 Vì sao Flows có thể là gian lận

Flows (dòng BTC vào / ra sàn, CoinMetrics) dựa vào danh sách ví của từng sàn. Khi CoinMetrics gán nhãn thêm ví, họ **tính lại cả lịch sử**. Kiểm tra `status-time` (`data/raw/vi_ohlcv_flows/reports/flows_vintage.md`, góp ý 5 ở `docs/feedback_review/report.md`) cho thấy:
- Mọi giá trị Flows trước **10/04/2026** trong data freeze là giá trị tính lại vào tháng 4/2026, không phải giá trị có sẵn vào ngày đó. Đây là đoạn **restated**: 2.291 ngày test.
- Chỉ **143 ngày test cuối** (10/04 → 30/08/2026) là đúng thời điểm (**point-in-time**, PIT).
- Dịch trễ đặc trưng 1 ngày không sửa được vấn đề này, vì giá trị cũ đã bị thay hẳn.

Vậy nếu Flows "gian lận", dấu hiệu sẽ là: thêm Flows giúp mô hình ở đoạn restated, nhưng không giúp hoặc làm kém đi ở đoạn PIT.

### 3.2 Thí nghiệm

Mỗi baseline chạy hai lần trên Kaggle, khác nhau duy nhất ở bộ On-chain: 27 cột (bỏ Flows, `--no-flows`) và 33 cột (thêm 6 cột Flows). Cùng fold, cùng grid, cùng seed. Dự báo chỉ OHLCV của hai lần chạy giống hệt nhau (`b5` lệch ≤ 1,7·10⁻⁵), nên mọi khác biệt đến từ Flows.

**DA trên 2.434 ngày test (%):**

| Mô hình | Chỉ OHLCV | + 27 On-chain (bỏ Flows) | + 33 On-chain (có Flows) |
|---|---|---|---|
| `b1` | 51,11 | 50,08 | **51,89** |
| `b1fs` | 51,11 | 50,70 | 51,56 |
| `b1t` | 53,20 | 51,11 | 51,19 |
| `b2` | 51,23 | 51,15 | 51,44 |
| `b2t` | 51,15 | 49,71 | 49,22 |
| `b3` | 50,62 | 49,96 | 50,29 |
| `b3t` | 50,66 | 49,71 | 49,01 |
| `b4` | 50,53 | 49,75 | 50,16 |
| `b4t` | 51,11 | 51,15 | 50,08 |
| `b5` | 50,74 | 49,71 | 50,58 |
| `b5t` | 50,74 | 49,22 | 49,30 |
| `b0rev` (mốc) | 53,25 | 53,25 | 53,25 |

**Tác động của Flows:** Δ = (có Flows) − (bỏ Flows), cùng cấu hình OHLCV + On-chain. CI 95% trong ngoặc. Δ log-loss dương là kém đi. Bảng đầy đủ: [`results/kaggle/03_flows_effect.csv`](results/kaggle/03_flows_effect.csv).

| Mô hình | Toàn kỳ: Δ DA | Toàn kỳ: Δ log-loss | p McNemar Holm | Restated: Δ DA | PIT (143 ngày): Δ DA | PIT: Δ log-loss |
|---|---|---|---|---|---|---|
| `b1` | **+1,81 [+0,41; +3,16]** | +0,0002 | 0,15 | +1,57 | +5,59 [−3,50; +15,38] | +0,0020 |
| `b1fs` | +0,86 [−0,49; +2,22] | +0,0002 | 1,00 | +0,61 | +4,90 | +0,0010 |
| `b1t` | +0,08 [−1,19; +1,36] | −0,0004 | 1,00 | +0,09 | 0,00 | +0,0025 |
| `b2` | +0,29 [−1,15; +1,77] | +0,0004 | 1,00 | +0,57 | −4,20 | +0,0030 |
| `b2t` | −0,49 [−1,64; +0,58] | +0,0004 | 1,00 | −0,31 | −3,50 | +0,0114 |
| `b3` | +0,33 [−1,31; +1,89] | +0,0016 | 1,00 | +0,22 | +2,10 | +0,0013 |
| `b3t` | −0,70 [−2,26; +0,90] | +0,0007 | 1,00 | −0,17 | **−9,09 [−16,08; −2,10]** | **+0,0068 [+0,0007; +0,0134]** |
| `b4` | +0,41 [−1,11; +1,93] | −0,0011 | 1,00 | +0,61 | −2,80 | +0,0047 |
| `b4t` | **−1,07 [−2,01; −0,04]** | −0,0002 | 0,62 | −1,35 | +3,50 | +0,0003 |
| `b5` | +0,86 [−1,23; +2,84] | +0,0007 | 1,00 | +0,92 | 0,00 | +0,0081 |
| `b5t` | +0,08 [−2,63; +2,71] | −0,0005 | 1,00 | +0,44 | −5,59 | +0,0078 |

**Kiểm gộp** ([`results/kaggle/07_flows_pooled.csv`](results/kaggle/07_flows_pooled.csv)):
- **Vì sao phải gộp:** 11 mô hình dùng chung một tập ngày test, nên "11 / 11 mô hình" không phải 11 bằng chứng độc lập.
- **Cách gộp:** mỗi ngày lấy trung bình Δ (có − bỏ Flows) của 11 mô hình, rồi so đoạn PIT với đoạn restated. Bootstrap riêng từng đoạn.

| | Restated (2.291 ngày) | PIT (143 ngày) | PIT − restated | p |
|---|---|---|---|---|
| Δ log-loss trung bình | −0,0001 [−0,0010; +0,0008] | +0,0044 [−0,0034; +0,0147] | +0,0045 [−0,0036; +0,0149] | 0,35 |
| Δ DA trung bình (điểm) | +0,29 [−0,37; +0,92] | −0,83 [−3,69; +2,03] | −1,12 [−4,07; +1,91] | 0,50 |
| Số mô hình kém đi về log-loss | 6 / 11 | **11 / 11** | | |

### 3.3 Đọc kết quả

- **Flows không làm mô hình tốt hơn một cách đáng tin.** Không mô hình nào có Δ có ý nghĩa sau Holm. Chỉ có hai mô hình có CI không chứa 0, và chúng đi ngược chiều nhau:
  - **`b1` tốt lên +1,81 điểm DA** (p McNemar 0,013, Holm 0,15). Nhưng log-loss gần như không đổi (+0,0002), và `b1` có Flows vẫn có log-loss kém hơn `b1` chỉ OHLCV (0,7006 so với 0,6953). Lợi về DA không đi kèm xác suất tốt hơn. `b1` lại là mô hình chạm biên lưới 14 / 14 lần (mục 1.2), nên đây là mô hình kém tin cậy nhất để dựa vào.
  - **`b4t` kém đi −1,07 điểm.** `b4t` là bản regularize mạnh nhất, nên Flows đáng lẽ khó gây overfit nhất. Kết quả này cho thấy Flows thêm nhiễu chứ không thêm tín hiệu.
- **Không mô hình nào có Flows vượt được mốc `b0rev`.** Mô hình có Flows tốt nhất (`b1`, 51,89%) vẫn thấp hơn mốc 1,4 điểm.
- **Inner CV cũng từ chối Flows.** Ở cách B mục 2, stepwise trên dữ liệu train chọn Flows **0 / 14** lần tune.
- **Flows đổi hành vi của mô hình mà không đổi độ chính xác.**
  - `b5` có Flows chỉ đoán tăng ở 33% số ngày, so với 58% khi bỏ Flows, nhưng DA gần như không đổi.
  - Với `b5t`, inner CV chọn `hidden_size` = 4 (mạng nhỏ nhất) ở 9 / 14 lần khi có Flows, so với 5 / 14 lần khi bỏ Flows: mô hình phải co lại để chống nhiễu.
- **Dấu hiệu gian lận có hướng, nhưng chưa đủ để kết luận.**
  - Ở đoạn PIT, log-loss kém đi khi thêm Flows ở **cả 11 / 11 mô hình**. Ở đoạn restated chỉ 6 / 11, trung bình gần đúng 0.
  - Đây đúng là hình mẫu mà giả thuyết rò rỉ dự đoán: Flows trông "vô hại" trên dữ liệu đã tính lại và kém hơn trên dữ liệu thật.
  - `b3t` là mô hình duy nhất kém đi có ý nghĩa ở đoạn PIT, cả DA (−9,1 điểm) lẫn log-loss.
  - Nhưng phép kiểm gộp cho p = 0,35: CI của đoạn PIT quá rộng. Với 143 ngày, mỗi ngày đúng / sai đã bằng 0,7 điểm DA. Về DA, chiều này cũng không nhất quán: chỉ 5 / 11 mô hình kém đi.

### 3.4 Vì sao Flows làm mô hình kém đi, dù Flows "gian lận"

Kỳ vọng tự nhiên: Flows biết trước tương lai thì mô hình phải tốt lên. Có hai lý do mô hình không tốt lên.

**(a) Thông tin bị lộ không phải đáp án.**
- Thứ CoinMetrics tính lại là **danh sách ví của sàn**: phát hiện thêm ví thuộc sàn thì cộng ngược dòng tiền của ví đó vào lịch sử.
- Thông tin "lọt" từ tương lai là "ví nào thuộc sàn", không phải "ngày mai giá tăng hay giảm". Nó làm số liệu Flows quá khứ đầy đủ hơn, nhưng chỉ giúp được mô hình nếu Flows vốn liên quan đến hướng giá ngày hôm sau.
- Kết quả ở đoạn restated (Δ log-loss trung bình −0,0001, 6 / 11 mô hình kém đi) cho thấy Flows đã "sạch" mà vẫn gần như không có tín hiệu.

**(b) Ở 143 ngày cuối, mô hình học trên một loại dữ liệu và dự báo trên loại khác.**
- Khi dự báo cho đoạn PIT, cửa sổ train 730 ngày gồm toàn Flows **đã tính lại**, còn ngày test là Flows **công bố lần đầu**.
- Script kiểm: [`src/flows_shift.py`](src/flows_shift.py); bảng: [`results/flows_shift/`](results/flows_shift/).

| Kiểm tra | Đoạn restated (2.291 ngày) | Đoạn PIT (143 ngày) |
|---|---|---|
| Đẳng thức ΔSplyExNtv = FlowIn − FlowOut | Đúng ở 99,7% số ngày (lệch 0 BTC) | **Sai ở 100% số ngày**, lệch trung vị 485 BTC, 10% ngày lệch > 3.900 BTC |
| Tương quan ΔSplyExNtv với NetflowExNtv | **1,000**; mọi khối 143 ngày ≥ 0,9998 | **0,71** |
| Trung bình mỗi ngày: ΔSply / Netflow | −156 / −157 BTC (trùng nhau) | **+690 / −1.124 BTC** (trái dấu) |
| Số ngày ΔSply > Netflow | 50% | 99% |

- Hai nhóm cột Flows mà mô hình dùng (biến đổi của `SplyExNtv` và của `NetflowExNtv`) **luôn khớp tuyệt đối** trong mọi cửa sổ train.
- Ở đoạn PIT chúng **mâu thuẫn nhau**. Lượng BTC trên sàn báo tăng +690 BTC/ngày, trong khi dòng tiền ròng báo rút ra −1.124 BTC/ngày. Trong dữ liệu công bố lần đầu, hai chỉ số này chưa được đối chiếu với nhau.
- Mô hình học quan hệ "Sply và Netflow nói cùng một điều", rồi gặp dữ liệu mà quan hệ đó không còn. Dự báo vì thế lệch, đúng với việc log-loss kém đi ở 11 / 11 mô hình.

**Đối chứng: không phải do thị trường 2026 khác thường.** So phân phối từng đặc trưng giữa khối 143 ngày PIT và cửa sổ train ngay trước nó, với cùng phép so cho 72 khối 143 ngày trong đoạn restated.
- Đặc trưng Flows ở đoạn PIT lệch nhiều hơn khối restated trung vị, mức phân vị trung vị 80 / 100.
- Nhóm Mining, nhóm không bị tính lại, cũng lệch tương tự (phân vị 86).
- Vậy **phân phối riêng từng cột** của Flows không bất thường. Cái bất thường là **quan hệ giữa các cột Flows**, và chỉ Flows mới có quan hệ này bị gãy.

**Chưa kiểm được trực tiếp:**
- Tải lại Flows ngày 03/12/2026 vẫn giống hệt data freeze: CoinMetrics chưa tính lại đoạn PIT kể từ đợt 04/2026. Bản tải này được lưu ở `data/raw/vi_ohlcv_flows/data/vintages/2026-12-03/`.
- Vì vậy chưa so được giá trị công bố lần đầu với giá trị sau khi tính lại của cùng một ngày.
- Phần (b) là giải thích phù hợp nhất với số liệu, nhưng là bằng chứng gián tiếp. Muốn khẳng định nhân quả cần một trong hai cách:
  - chạy lại 11 mô hình với chỉ một trong hai nhóm cột (Sply hoặc Netflow);
  - chờ CoinMetrics tính lại đoạn PIT rồi so.

### 3.5 Kết luận

- **Thêm Flows không làm mô hình tốt hơn.** Không có Δ nào có ý nghĩa sau Holm. Mô hình duy nhất tốt lên về DA (`b1`) không tốt lên về log-loss và không vượt mốc.
- **"Gian lận" của Flows không đem lại lợi thế dự báo.** Thông tin lọt từ tương lai là danh sách ví của sàn, không phải hướng giá. Trên dữ liệu đã tính lại, Flows gần như không có tín hiệu.
- **Lý do Flows làm kém đi trên dữ liệu thật:** train trên Flows đã tính lại (các cột khớp nhau tuyệt đối), test trên Flows công bố lần đầu (các cột mâu thuẫn nhau). Log-loss kém đi ở 11 / 11 mô hình, nhưng phép kiểm gộp chưa có ý nghĩa (p = 0,35).
- **Đề xuất cho báo cáo:**
  - Kết luận RQ1 dựa trên cấu hình **bỏ Flows** (27 On-chain).
  - Kết quả có Flows ghi là **phân tích độ nhạy**, kèm bảng tách restated / PIT ở trên. Nếu sau này Flows cho kết quả tốt hơn, phải kiểm riêng trên đoạn PIT trước khi tin.
  - Nếu muốn dùng Flows trong thực tế: phải train trên chính loại dữ liệu sẽ có lúc dự báo (giá trị công bố lần đầu), không train trên lịch sử đã tính lại.
  - Tiếp tục lưu vintage Flows mỗi lần tải (`data/raw/vi_ohlcv_flows/data/vintages/`) để đoạn PIT dài dần. Khoảng 1 năm PIT (≈ 365 ngày) thì CI của Δ DA mỗi mô hình thu về khoảng ±5 điểm.

---

## 4. Con số 53% xảy ra khi nào, có đáng tin không

53% là DA của luật đảo chiều `b0rev` (53,25%: đoán ngày mai giá đi ngược hôm nay) và của `b1t` chỉ OHLCV (53,20%).

`b1t` đạt mức này vì nó **tự học lại luật đảo chiều**:
- Ở 14 lần tune, inner CV chọn tập đặc trưng chỉ gồm return hôm nay (`lag1`) hoặc dấu của nó (`sign`) ở 12 lần.
- Trên test, `b1t` đoán cùng hướng với `b0rev` ở **95,9%** số ngày (99,5–100% các năm 2020–2022).

Mô hình học, tự chọn trên dữ liệu train, đi tới cùng một luật. Nên câu hỏi thực chất là: **luật đảo chiều có đáng tin không**.

### 4.1 Có thật về mặt thống kê

| Kiểm tra | Kết quả |
|---|---|
| So với 50% (binomial, 2.434 ngày) | p = 0,0015 (hai phía) |
| CI 95% (block bootstrap) | [51,3%; 55,2%] |
| So với tỉ lệ ngày tăng (đoán "luôn tăng") | 50,9% |
| Giai đoạn **trước** test (08/2017 → 12/2019, 866 ngày) | 53,2%, p = 0,03 |
| Chiều luật chọn trên train | "ngược" ở 79 / 82 fold |

Luật đã đúng 53% trước giai đoạn test, và chiều của nó nhất quán trên train. Nên đây không phải con số chọn ra sau khi nhìn test.

### 4.2 Nhưng không ổn định

| Năm | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 (đến 08) |
|---|---|---|---|---|---|---|---|
| DA | **58,5%** | **56,4%** | 51,0% | 54,8% | 54,1% | 51,0% | **43,8%** |
| p so với 50% | 0,001 | 0,016 | 0,75 | 0,08 | 0,13 | 0,75 | 0,06 |

| Theo regime | Bear | Bull | Sideways |
|---|---|---|---|
| DA (số ngày) | 56,7% (282) | 54,2% (1.250) | 50,9% (902) |

- Nửa đầu giai đoạn test 55,4%, nửa sau 51,1%.
- Chỉ 2020 và 2021 có ý nghĩa riêng. Đó là hai năm biến động mạnh (COVID, bull run 2021): giá hay vọt rồi điều chỉnh ngay hôm sau.
- Năm 2026 luật **thua tung đồng xu** (43,8%).
- Luật đúng khi thị trường giảm mạnh hoặc biến động, gần 50% khi đi ngang.
- `b1t` theo đúng mô hình này: DA năm 2020–2024 trùng `b0rev`, và 2026 cũng chỉ còn 45,9%.

### 4.3 Không có giá trị kinh tế

Giao dịch theo luật: mua khi luật đoán tăng, bán khống khi đoán giảm, đổi vị thế ở 53,5% số ngày.

| Chi phí mỗi lượt giao dịch | Log-return tổng 2020 → 08/2026 | Năm hoá | Sharpe |
|---|---|---|---|
| 0 | +2,28 | +34% | 0,56 |
| 5 bps | +0,98 | +15% | 0,24 |
| 10 bps | −0,33 | −5% | −0,08 |
| 20 bps | −2,93 | −44% | −0,72 |
| *Mua và giữ* | *+2,39* | *+36%* | *0,58* |

- Trước chi phí, luật chỉ ngang mua và giữ. Toàn bộ lợi nhuận đến từ 2020–2021 (+1,44 và +1,41 log-return). Từ 2022 lãi lỗ đan xen, 2026 lỗ −0,44.
- Với chi phí 10 bps mỗi lượt (mức phí taker thường gặp trên sàn lớn), luật đã lỗ.

*Ghi chú: bảng 4.3 dùng luật "luôn đảo chiều" (DA 53,49%); `b0rev` chọn chiều theo từng cửa sổ train nên khác ở 3 / 82 fold (53,25%).*

### 4.4 Kết luận

53% **có thật nhưng không đáng tin để dự báo**:
1. Có ý nghĩa thống kê trên toàn kỳ và đã xuất hiện trước giai đoạn test, nên không phải do chọn lọc sau. Mô hình học (`b1t`) cũng tự tìm ra nó.
2. Nhưng nó đến chủ yếu từ 2020–2021, yếu dần theo thời gian và đảo dấu năm 2026. Đây là đặc điểm của một giai đoạn thị trường, không phải quy luật ổn định.
3. Không có giá trị kinh tế sau chi phí giao dịch.
4. Vì vậy dùng `b0rev` làm **mốc phải vượt**, không phải làm mô hình dự báo. Chưa mô hình có học nào vượt mốc này (mục 5).

---

## 5. Tổng hợp so sánh các baseline

### 5.1 Câu hỏi và thiết kế

- **RQ1:** thêm On-chain vào OHLCV có cải thiện dự báo hướng giá BTC 1 ngày không?
- **Thiết kế so sánh:** 14 mô hình (3 luật B0, 11 mô hình học B1–B5) × 2 cấu hình (chỉ OHLCV; OHLCV + On-chain) × 2 bộ On-chain (bỏ Flows; có Flows).
- **Điều kiện so sánh:** mọi mô hình cùng ngày test, cùng fold, cùng môi trường Kaggle.
- **Bốn trục so sánh:**
  1. giữa các mô hình;
  2. có / không On-chain (RQ1, mục 2);
  3. grid gốc / grid tune lại (mục 1);
  4. có / không Flows (mục 3).

### 5.2 Kết quả chính (bỏ Flows)

| Mô hình | DA chỉ OHLCV | DA + On-chain | Log-loss chỉ OHLCV | Log-loss + On-chain | AUC chỉ OHLCV | Δ DA so với `b0rev` (chỉ OHLCV) | Thời gian Kaggle (phút): bỏ / có Flows |
|---|---|---|---|---|---|---|---|
| `b0rev` | **53,25** | 53,25 | – | – | 0,533 | 0 | 2–4 \* |
| `b0maj` | 50,08 | 50,08 | 0,6938 | 0,6938 | 0,501 | −3,16 | 2,8 / 3,3 |
| `b0pers` | 46,51 | 46,51 | – | – | 0,465 | −6,74 (Holm 0,04) | 2,9 / 2,8 |
| `b1` | 51,11 | 50,08 | 0,6953 | 0,7004 | 0,510 | −2,14 | 2,6 / 2,7 |
| `b1fs` | 51,11 | 50,70 | 0,6933 | 0,6966 | 0,521 | −2,14 | 29,7 / 58,3 |
| `b1t` | **53,20** | 51,11 | **0,6926** | 0,6948 | 0,530 | −0,04 | 3,4 / 5,3 |
| `b2` | 51,23 | 51,15 | 0,6961 | 0,6952 | 0,514 | −2,01 | 34,3 / 43,0 |
| `b2t` | 51,15 | 49,71 | 0,6947 | 0,6946 | 0,517 | −2,10 | 91,4 / 105,8 |
| `b3` | 50,62 | 49,96 | 0,7009 | 0,6943 | 0,503 | −2,63 | 4,9 / 4,1 |
| `b3t` | 50,66 | 49,71 | 0,6959 | 0,6959 | 0,507 | −2,59 | 6,0 / 6,9 |
| `b4` | 50,53 | 49,75 | 0,6970 | 0,6967 | 0,511 | −2,71 | 5,2 / 5,7 |
| `b4t` | 51,11 | 51,15 | 0,6958 | 0,6954 | 0,513 | −2,14 | 12,0 / 12,2 |
| `b5` | 50,74 | 49,71 | 0,6950 | 0,6952 | 0,500 | −2,51 | 409,3 / 421,4 |
| `b5t` | 50,74 | 49,22 | 0,6941 | 0,6952 | 0,507 | −2,51 | 33,8 / 32,3 |

Bảng đầy đủ: `results/kaggle/01_metrics.csv` (mọi chỉ số), `04_vs_b0rev.csv` (so với mốc), `05_by_year.csv` (theo năm).

**Thời gian chạy** (`results/kaggle_runs/*/progress.csv`), Kaggle CPU 4 nhân, không GPU:
- Mỗi số gồm cả hai cấu hình (chỉ OHLCV và + On-chain), đủ 82 fold và mọi lần tune. Không tính thời gian dựng môi trường và bước kiểm cuối của notebook.
- Mỗi mô hình mất khoảng 2–3 phút cố định để nạp dữ liệu, nên các luật B0 cũng mất 2–4 phút. \* `b0rev` chạy kèm ở cả 12 kernel, mỗi lần 2,1–4,1 phút.
- Cùng một mô hình, máy Kaggle mỗi phiên một khác nên thời gian có thể lệch nhiều: `b1fs` mất 29,7 phút ở phiên bỏ Flows và 58,3 phút ở phiên có Flows. Thời gian không dùng để so tốc độ giữa hai bộ đặc trưng.
- Đắt nhất là `b5` (LSTM 3 seed, lookback 30, khoảng 7 giờ), rồi `b2t` (RF 500 cây × 24 tổ hợp, khoảng 1,5 giờ). `b5t` nhanh hơn `b5` khoảng 12 lần nhờ lookback ngắn và mạng nhỏ.

### 5.3 Các phát hiện

1. **Không mô hình học nào vượt luật đảo chiều.** Ngoài `b1t` chỉ OHLCV (−0,04 điểm, vì chính là luật đảo chiều), mọi mô hình thấp hơn mốc 2,0–4,0 điểm DA.
2. **Hầu như không mô hình nào vượt mốc log-loss "đoán theo tỉ lệ".** `b0maj` có log-loss 0,6938. Chỉ `b1t` (0,6926) và `b1fs` (0,6933), cả hai chỉ OHLCV, thấp hơn mốc này, và chỉ ở chữ số thứ 3. Mọi mô hình có On-chain đều cao hơn mốc.
3. **On-chain không giúp (RQ1: không).** DA giảm ở 10 / 11 mô hình, không phép nào có ý nghĩa sau Holm. Regularize mạnh hoặc chọn theo inner CV thì Δ về 0, nhưng không bao giờ thành dương có ý nghĩa (mục 2).
4. **Mô hình phức tạp hơn không tốt hơn.**
   - Xếp theo log-loss chỉ OHLCV: LR tune (`b1t`), LSTM tune (`b5t`), RF tune (`b2t`), XGBoost tune (`b4t`), SVM tune (`b3t`).
   - Mô hình tốt nhất là mô hình đơn giản nhất với 1 đặc trưng. Phù hợp với việc tín hiệu duy nhất ổn định trong dữ liệu là đảo chiều ngắn hạn.
5. **Tune lại grid cải thiện xác suất nhưng không cải thiện hướng.** Log-loss tốt lên ở 8 / 10 cặp, nhưng chỉ có ý nghĩa ở `b1 → b1t` (+ On-chain). ΔDA lẫn lộn.
6. **Flows không đổi kết luận** (mục 3): có hay bỏ Flows, On-chain đều không giúp. Trên 143 ngày Flows đúng thời điểm, Flows làm log-loss kém đi ở 11 / 11 mô hình (chưa có ý nghĩa). Lý do: các cột Flows khớp nhau tuyệt đối trong dữ liệu train đã tính lại, nhưng mâu thuẫn nhau trong dữ liệu công bố lần đầu.
7. **Không có gì ổn định theo thời gian.**
   - Mọi mô hình học và `b0rev` đều có DA năm 2020 (52,5–61,8%) cao hơn mọi năm sau.
   - Từ 2022 trở đi mọi mô hình học dao động 43,8–54,8% mỗi năm (cả hai cấu hình). Năm 2026 không mô hình học nào vượt 49,6% ở cấu hình chỉ OHLCV.
   - Riêng luật `b0pers` (cùng chiều hôm nay) thì ngược lại: 41,5% năm 2020, 53,7% năm 2026. Đây là mặt trái của việc luật đảo chiều yếu đi.

### 5.4 Hạn chế

- **Lực thống kê thấp.** Với 2.434 ngày, CI của ΔDA khoảng ±2 điểm. Một hiệu ứng On-chain cỡ 0,5–1 điểm, nếu có, không phát hiện được.
- **Đoạn point-in-time của Flows chỉ 143 ngày.** Chưa đủ để khẳng định hay bác bỏ rò rỉ.
- **On-chain theo ngày.** Kết luận chỉ áp dụng cho chân trời 1 ngày và đặc trưng ngày. Chân trời dài hơn (proposal có h = 7) chưa nằm trong báo cáo này.
- **G1 thiếu log cho `b2t`, `b3t`, `b4t`.** Pipeline chưa ghi log-loss inner CV của các mô hình này, nên cổng G1 phải lấy từ phân tích riêng (`analyses/tuning_summary`).
- **XGBoost và torch cho kết quả khác nhau giữa các máy.** Số chính thức là số chạy trên Kaggle; cách B mục 2 chạy trên máy cá nhân.

### 5.5 Cách viết kết luận trong báo cáo cuối

> Trên 2.434 ngày test walk-forward (2020–2026), không mô hình nào trong 11 mô hình học (LR, RF, SVM, XGBoost, LSTM; grid gốc và grid tune lại) vượt được luật đảo chiều một ngày (DA 53,25%). Thêm 27 đặc trưng On-chain ngày vào 10 đặc trưng OHLCV không cải thiện DA hay log-loss ở mô hình nào sau hiệu chỉnh Holm; DA giảm ở 10 / 11 mô hình. Khi để inner CV tự quyết, mô hình từ chối On-chain ở 12 / 14 lần tune. Kết quả không đổi khi thêm nhóm Flows, nhóm có lịch sử bị tính lại; trên 143 ngày Flows đúng thời điểm, Flows làm log-loss kém đi ở cả 11 mô hình (chưa có ý nghĩa thống kê). Luật đảo chiều có ý nghĩa thống kê nhưng tập trung ở 2020–2021, đảo dấu năm 2026 và không có lãi sau phí giao dịch 10 bps.

---

## Phụ lục: file

| File | Nội dung |
|---|---|
| [`src/analyze_kaggle.py`](src/analyze_kaggle.py) | Đọc output Kaggle, ghi các bảng `00`–`07` |
| [`src/stepwise_b4t.py`](src/stepwise_b4t.py) | Cách B mục 2: stepwise On-chain cho `b4t` |
| [`results/kaggle_runs/`](results/kaggle_runs/) | Output 12 kernel Kaggle: `<baseline>-<noflows / flows>/` gồm `predictions/`, `framework_check/`, `tuning/params/`, `log/` (`b1t`, `b5t`), `versions.txt` (commit, version thư viện), `progress.csv` |
| [`results/kaggle/`](results/kaggle/) | `00_sanity` tái lập · `01_metrics` · `02_rq1_delta` · `03_flows_effect` · `04_vs_b0rev` · `05_by_year` · `06_reversal_53` · `07_flows_pooled` · `08_tuning_effect` |
| [`results/stepwise_b4t/`](results/stepwise_b4t/) | Dự báo và log của cách B |
| [`src/flows_shift.py`](src/flows_shift.py), [`results/flows_shift/`](results/flows_shift/) | Mục 3.4: vintage Flows mới, đẳng thức ΔSply = In − Out, quan hệ Sply–Netflow, độ lệch phân phối từng đặc trưng |

`framework_check/checks.csv` của hai kernel B2 đã được chạy lại bằng `check_framework.py` bản sửa (mục 1.4), để bỏ FAIL giả "max_samples = nan". Các kernel khác giữ nguyên output Kaggle.
