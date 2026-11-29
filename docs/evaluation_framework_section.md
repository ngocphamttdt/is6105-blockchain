# Bản nháp mục Evaluation framework (báo cáo)

Gom từ `pipeline/configs/walkforward.yaml`, `pipeline/src/walkforward.py`, `pipeline/src/stats.py`, `pipeline/src/gate.py`, `analyses/metrics_check/`, `analyses/simple_split/` và `docs/feedback_review/report.md`. Mục này chỉ mô tả cách đánh giá; kết quả nằm ở các mục Baselines và Kết quả.

## Evaluation framework

Mọi baseline (B0–B5) và mọi cấu hình có On-chain được đánh giá theo cùng một bộ quy tắc dưới đây. Các quy tắc được chốt **trước khi chạy** và giống nhau cho mọi mô hình, nên khi hai kết quả khác nhau thì chỉ có thể do mô hình hoặc bộ đặc trưng, không phải do cách đo. Bộ quy tắc có 6 phần.

### 1. Dữ liệu và nhãn

- **Nguồn:** chỉ đọc từ data freeze v1.0 (`data/processed/`). Mỗi lần chạy đều so sha256 với `MANIFEST.json`; lệch thì dừng.
- **Nhãn:** y_t = 1[close_{t+1} > close_t], tức hướng giá ngày mai. Đã kiểm trên mọi dòng của mọi file dự báo (`analyses/metrics_check/`, phần 1).
- **Đặc trưng của baseline:** 10 đặc trưng OHLCV. On-chain dịch trễ 1 ngày vì được công bố trễ, và chỉ được thêm vào sau khi baseline OHLCV qua cổng (phần 6).
- **Định dạng dự báo chung:** `date, fold, y_true, p_hat, regime`. Mọi metric và kiểm định tính từ file này, nên một đoạn code dùng được cho mọi mô hình.

### 2. Cách chia dữ liệu theo thời gian

**Protocol chính: walk-forward** (`pipeline/configs/walkforward.yaml`)

| Tham số | Giá trị |
|---|---|
| Cửa sổ train | 730 ngày, trượt |
| Gap | 1 ngày (bỏ ngày train cuối, vì nhãn của ngày đó dùng giá của ngày test đầu) |
| Cửa sổ test | 30 ngày, bước 30 ngày |
| Giai đoạn test | 01/01/2020 → 30/08/2026, 82 fold, 2.434 ngày |

**Protocol phụ: chia cố định** (`analyses/simple_split/`), dùng để kiểm tra chéo kết quả của walk-forward:

| Đoạn | Từ | Đến | Dùng để |
|---|---|---|---|
| Train | 2018-01-01 | 2021-12-30 | học |
| Validation | 2022-01-01 | 2023-12-30 | chọn tham số |
| Test | 2024-01-01 | 2026-08-30 | chấm đúng 1 lần |

Ở cả hai protocol, dữ liệu dùng để học luôn nằm trước dữ liệu để chấm, và các bước tiền xử lý (winsorize, StandardScaler) được fit lại chỉ trên phần đang học.

### 3. Quy tắc tuning

- **Không bao giờ dùng test để chọn mô hình, tham số hay tập đặc trưng.**
- **Walk-forward:** tune bằng `TimeSeriesSplit(5, gap = 1)` chỉ bên trong cửa sổ train 730 ngày. Tune lại mỗi 6 fold, tức 14 lần trên 82 fold; các fold ở giữa dùng lại tham số nhưng vẫn học lại mô hình.
- **Chia cố định:** tune trên validation, rồi học lại trên train + validation với tham số đã chọn và chấm test 1 lần.
- **Tiêu chí chọn:** log-loss trung bình trên validation thấp nhất. Nếu bằng điểm, chọn tổ hợp đơn giản hơn.
- **Lưới tham số** được chốt trước khi chạy. Mọi mô hình báo cáo cả bản **trước tuning** (mặc định của thư viện) và **sau tuning** (`analyses/tuning_summary/`).
- Mô hình có tính ngẫu nhiên (RF, LSTM) chạy 3 seed (42, 43, 44) và lấy trung bình p̂.

### 4. Metric

| Metric | Vai trò | Mốc đoán bừa | Tốt khi |
|---|---|---|---|
| DA (accuracy, ngưỡng p̂ > 0,5) | **chính** | 50%; luôn đoán tăng ≈ tỷ lệ ngày tăng của test | cao |
| Log-loss | **chính**, cũng là tiêu chí tuning | 0,6931 (p̂ = 0,5) | thấp |
| Brier | phụ | 0,25 | thấp |
| AUC | phụ | 0,5 | cao |
| MCC, F1 macro | phụ, để phát hiện mô hình chỉ đoán một phía | 0 / ≈ 0,5 | cao |

Quy ước đọc:
- Log-loss và Brier: Δ **âm** mới là cải thiện.
- Không đọc log-loss và Brier của các luật B0 (p̂ chỉ là 0/1), và không đọc AUC của Majority.
- Mỗi kết quả luôn in kèm **% số ngày đoán tăng** và ma trận nhầm lẫn, để thấy mô hình có đang đoán lệch về một phía hay không.

Định nghĩa và cách tính đã được kiểm bằng cách tính tay trên ví dụ và đối chiếu với sklearn (`analyses/metrics_check/`).

### 5. Mốc so sánh và kiểm định

**Mốc so sánh (B0).** Một mô hình chỉ được coi là có tín hiệu nếu vượt các mốc không cần học:

| Mốc | Cách đoán |
|---|---|
| Majority | p̂ = tỷ lệ ngày tăng của phần train (mốc cho log-loss) |
| Buy-and-hold | luôn đoán tăng |
| Persistence | ngày mai cùng hướng hôm nay |
| Đảo chiều | ngày mai ngược hướng hôm nay; chiều của luật chọn trên train. Đây là mốc khó vượt nhất |

**Kiểm định** (`pipeline/src/stats.py`), luôn so hai mô hình **trên cùng các ngày test**:

| Phép | Dùng cho |
|---|---|
| CI 95% bằng circular block bootstrap (khối 15 ngày, 2.000 lần) | Δ DA và Δ log-loss, có tính đến tự tương quan theo thời gian |
| McNemar chính xác | Δ DA, chỉ đếm những ngày hai mô hình đoán khác nhau |
| Diebold–Mariano (Newey–West) | Δ log-loss |
| Holm | hiệu chỉnh khi kiểm nhiều phép cùng lúc |
| CI 95% của DA và p (DA = 50%) | một mô hình so với đoán bừa |

**Kiểm tra sanity:**
- Xáo nhãn: mô hình học trên nhãn bị xáo phải về ≈ 50% (đã chạy cho LR trong `analyses/baseline_check/`).
- Xem trực tiếp các dự báo đúng/sai, nhất là các ngày biến động mạnh.

### 6. Tiêu chí kết luận: cổng baseline

Một baseline OHLCV được coi là **ổn định** khi qua cả hai điều kiện (`pipeline/src/gate.py`), tính trên inner CV, không dùng test:

- **G1, vượt mốc:** log-loss validation thấp hơn Majority ở ít nhất 70% số lần tune (≥ 10/14).
- **G2, không chạm biên:** mỗi tham số nằm ở giá trị đầu hoặc cuối của lưới ở không quá 50% số lần tune. Nếu chạm biên nhiều hơn, lưới chưa đủ rộng và phải tune lại.

Baseline chính thức là mô hình qua cổng có log-loss validation trung bình thấp nhất. Kết quả test chỉ để báo cáo, không dùng để chọn.

**Thứ tự các bước:**
1. Hoàn thiện và tune từng baseline OHLCV.
2. Kiểm cổng. Chỉ mô hình qua cổng mới được dùng làm mốc.
3. Thêm On-chain theo từng nhóm (Activity, Flows, Mining, Valuation). Giữ nguyên mô hình và protocol, chọn nhóm trên inner CV; một nhóm chỉ được thêm nếu log-loss giảm hơn 0,001.
4. Kết luận "On-chain có ích" chỉ khi Δ có CI 95% không chứa 0 **và** vẫn có ý nghĩa sau hiệu chỉnh Holm.

### Kiểm một baseline có theo đúng framework chưa

Script `pipeline/src/check_framework.py` kiểm tự động các quy tắc trên. Mỗi dòng kết quả ghi rõ thuộc mục nào (§1–§6).

```bash
python pipeline/src/check_framework.py --stage config --models b5t   # vừa tạo config, trước khi chạy
python pipeline/src/check_framework.py --models b5t                  # sau khi chạy: kiểm cả dự báo và log tuning
python pipeline/src/check_framework.py                               # mọi baseline
```

FAIL nghĩa là vi phạm framework. WARN nghĩa là thiếu bằng chứng hoặc cần xem lại. Kết quả test chỉ in ra để tham khảo, không dùng để pass/fail. Chi tiết ghi ở `pipeline/results/framework_check/checks.csv`.
