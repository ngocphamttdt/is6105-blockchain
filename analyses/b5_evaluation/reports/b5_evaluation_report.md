# Đánh giá lại & Cải tiến Baseline B5 (LSTM) theo các Câu hỏi Nghiên cứu (RQ1–RQ3)

Báo cáo tổng hợp tự động bởi `analyses/b5_evaluation/src/b5_tables_report.py` trên **82 fold walk-forward (2.434 ngày test, 01/01/2020 → 30/08/2026)**, Data freeze v1.0.

## 1. Các lỗi ở B5 gốc (`model_lstm.py`) và khung đánh giá cũ (`analyses/lstm_tuning/`)

1. **Rò rỉ chuẩn hóa & thiếu gap nội bộ:** `regime/model_lstm.py` fit `StandardScaler` trên 100% cửa sổ train *trước khi* tách 20% cuối làm validation early stopping, đồng thời thiếu `gap=1` ngày giữa `fit` và `val` (nhãn ngày cuối của `fit` dùng giá đóng cửa của ngày đầu `val`).
2. **Bỏ phí 20% dữ liệu gần nhất (~146 ngày):** `model_lstm.py` dừng ở early stopping trên 80% dữ liệu đầu rồi đem dự báo thẳng tập test, không học lại trên 100% cửa sổ train.
3. **Không xáo batch, không winsorize, và quá khớp nặng trên On-chain:** `shuffle=False`, không có `QuantileClipper(0.01)` cho đặc trưng đuôi dày, `hidden_size=32`, `lookback=30`, `dropout=0`, `weight_decay=0` (~9.100 tham số trên ~584 ngày fit).
4. **Sập ngưỡng dự báo do khởi tạo bias ngẫu nhiên:** Lớp `Linear` mặc định khởi tạo bias ngẫu nhiên `[-0.18, +0.18]`; khi early stopping dừng ở epoch 1–5, xác suất `p_hat` bị lệch mạnh theo seed (`b5_ohlcv_onchain` trong E1 chỉ đoán tăng **33.4%** số ngày).
5. **Khung đánh giá cũ (`lstm_tuning.py`) bị rò rỉ tune & lệch RQ:** Bước A chọn tham số trên split cố định 2018–2023 rồi áp ngược lại cho walk-forward 2020–2026 (rò rỉ thông tin tương lai vào 48/82 fold đầu); chỉ chạy OHLCV-only, chưa có `no_flows`, chưa có kiểm định `stats.py`, chưa có RQ2 ablation/attribution và RQ3 regime.

## 2. Thiết kế B5t (`regime/model_lstm_tuned.py` & `pipeline/configs/models/b5t.yaml`)

- **Khắc phục triệt để:** `QuantileClipper(0.01) + StandardScaler` fit *riêng* trên phần fit trong early stopping (bỏ `gap=1`), học lại trên 100% train với `best_epoch`; thêm `LayerNorm`, `forget_gate bias = +1.0`, khởi tạo `fc.bias` theo prior (`0` khi `balanced=True`), `AdamW`, `dropout=0.3`, `weight_decay=0.1`, `grad_clip=1.0`, `balanced=True` (`pos_weight`), xáo batch tất định.
- **Khảo sát pre-2020 (chỉ fold 0: `2017-12-31 → 2019-12-30`):** cho thấy `lookback` ngắn (`3–10` ngày) và `hidden_size` nhỏ (`4, 8, 16`) vượt trội hoàn toàn `lookback=30, hidden=32` (cả về log-loss và chống overfit).
- **Grid của `b5t.yaml` (27 tổ hợp, không chạm test):** `lookback ∈ {3, 5, 10}` × `hidden_size ∈ {4, 8, 16}` × `lr ∈ {0.0003, 0.0006, 0.001}`, tune mỗi 6 fold bằng `TimeSeriesSplit(5, gap=1)` theo log-loss.

## 3. Kết quả trước/sau cải tiến và kiểm tra Cổng Baseline (Gate G1/G2)

![Trước và sau cải tiến & độ ổn định seed](../reports/figures/fig_01_before_after_tuning.png)

### 3.1 So sánh ghép cặp B5t − B5 (cùng 2.434 ngày test)

| feature_set   | config        |   da_old |   da_new |    d_da |   p_mcnemar |   f1m_old |   f1m_new |   ll_old |   ll_new |   d_logloss |   p_dm |   pct_up_old |   pct_up_new |
|:--------------|:--------------|---------:|---------:|--------:|------------:|----------:|----------:|---------:|---------:|------------:|-------:|-------------:|-------------:|
| ohlcv         | ohlcv         |   0.5074 |   0.5074 |  0.0000 |      1.0000 |    0.5039 |    0.5072 |   0.6950 |   0.6941 |     -0.0009 | 0.5239 |       0.5752 |       0.4708 |
| v1_no_flows   | ohlcv_onchain |   0.4971 |   0.4922 | -0.0049 |      0.7376 |    0.4934 |    0.4921 |   0.6952 |   0.6952 |     -0.0000 | 0.9759 |       0.5764 |       0.4803 |
| v2_no_flows   | ohlcv_onchain |   0.5058 |   0.5131 |  0.0074 |      0.6012 |    0.5039 |    0.5121 |   0.6953 |   0.6942 |     -0.0011 | 0.6033 |       0.5514 |       0.4454 |
| v1_with_flows | ohlcv_onchain |   0.5058 |   0.4930 | -0.0127 |      0.3469 |    0.4933 |    0.4925 |   0.6959 |   0.6946 |     -0.0013 | 0.4970 |       0.3344 |       0.4589 |

### 3.2 Cổng kiểm tra nội bộ (Gate G1/G2 trên 14 lần tune)

| feature_set   | config        |   n_beats_prior | G1   | edge_hits                                   | G2    | pass_gate   |   inner_logloss_mean |   inner_logloss_prior_mean |   mean_best_epoch |
|:--------------|:--------------|----------------:|:-----|:--------------------------------------------|:------|:------------|---------------------:|---------------------------:|------------------:|
| v1_no_flows   | ohlcv         |              12 | True | lookback 12/14; hidden_size 2/14; lr 12/14  | False | False       |               0.6920 |                     0.6950 |            8.0429 |
| v1_no_flows   | ohlcv_onchain |              12 | True | lookback 11/14; hidden_size 5/14; lr 9/14   | False | False       |               0.6922 |                     0.6950 |            9.7286 |
| v2_no_flows   | ohlcv_onchain |              11 | True | lookback 9/14; hidden_size 1/14; lr 9/14    | False | False       |               0.6938 |                     0.6950 |           14.6429 |
| v1_with_flows | ohlcv_onchain |              12 | True | lookback 11/14; hidden_size 10/14; lr 12/14 | False | False       |               0.6924 |                     0.6950 |           12.1571 |

### 3.3 Độ ổn định theo random seed (5 seed độc lập 0–4)

| model   | config        |   da_mean |   da_std |   da_min |   da_max |   f1_macro_mean |   f1_macro_std |   f1_macro_min |   f1_macro_max |   log_loss_mean |   log_loss_std |   log_loss_min |   log_loss_max |   auc_mean |   auc_std |   auc_min |   auc_max |   pct_up_mean |   pct_up_std |   pct_up_min |   pct_up_max |
|:--------|:--------------|----------:|---------:|---------:|---------:|----------------:|---------------:|---------------:|---------------:|----------------:|---------------:|---------------:|---------------:|-----------:|----------:|----------:|----------:|--------------:|-------------:|-------------:|-------------:|
| b5      | ohlcv         |    0.5020 |   0.0029 |   0.4975 |   0.5045 |          0.4884 |         0.0153 |         0.4690 |         0.5012 |          0.6966 |         0.0015 |         0.6947 |         0.6980 |     0.5029 |    0.0043 |    0.4959 |    0.5063 |        0.6171 |       0.1113 |       0.4655 |       0.7465 |
| b5      | ohlcv_onchain |    0.5008 |   0.0092 |   0.4918 |   0.5136 |          0.4903 |         0.0107 |         0.4722 |         0.4994 |          0.6961 |         0.0013 |         0.6948 |         0.6975 |     0.5063 |    0.0064 |    0.4967 |    0.5136 |        0.5477 |       0.1464 |       0.3242 |       0.6878 |
| b5t     | ohlcv         |    0.4979 |   0.0105 |   0.4819 |   0.5111 |          0.4975 |         0.0106 |         0.4813 |         0.5106 |          0.6966 |         0.0011 |         0.6957 |         0.6981 |     0.4976 |    0.0093 |    0.4859 |    0.5070 |        0.4653 |       0.0133 |       0.4511 |       0.4799 |
| b5t     | ohlcv_onchain |    0.5021 |   0.0109 |   0.4893 |   0.5164 |          0.5014 |         0.0109 |         0.4884 |         0.5159 |          0.6995 |         0.0018 |         0.6973 |         0.7018 |     0.4992 |    0.0095 |    0.4878 |    0.5094 |        0.4923 |       0.0393 |       0.4552 |       0.5345 |

| config        | metric   |   b5_mean |   b5_std |   b5t_mean |   b5t_std |   diff_mean |   diff_std |   t_stat |   p_paired_t |
|:--------------|:---------|----------:|---------:|-----------:|----------:|------------:|-----------:|---------:|-------------:|
| ohlcv         | da       |    0.5020 |   0.0029 |     0.4979 |    0.0105 |     -0.0040 |     0.0115 |  -0.7820 |       0.4779 |
| ohlcv         | f1_macro |    0.4884 |   0.0153 |     0.4975 |    0.0106 |      0.0091 |     0.0224 |   0.9096 |       0.4145 |
| ohlcv         | log_loss |    0.6966 |   0.0015 |     0.6966 |    0.0011 |      0.0001 |     0.0023 |   0.0634 |       0.9525 |
| ohlcv         | pct_up   |    0.6171 |   0.1113 |     0.4653 |    0.0133 |     -0.1518 |     0.1079 |  -3.1451 |       0.0347 |
| ohlcv_onchain | da       |    0.5008 |   0.0092 |     0.5021 |    0.0109 |      0.0012 |     0.0190 |   0.1448 |       0.8919 |
| ohlcv_onchain | f1_macro |    0.4903 |   0.0107 |     0.5014 |    0.0109 |      0.0111 |     0.0196 |   1.2680 |       0.2736 |
| ohlcv_onchain | log_loss |    0.6961 |   0.0013 |     0.6995 |    0.0018 |      0.0034 |     0.0024 |   3.1519 |       0.0345 |
| ohlcv_onchain | pct_up   |    0.5477 |   0.1464 |     0.4923 |    0.0393 |     -0.0555 |     0.1759 |  -0.7052 |       0.5196 |

## 4. RQ1: Thêm On-chain có cải thiện dự báo của B5 / B5t không?

![RQ1 Delta On-chain](../reports/figures/fig_02_rq1_delta_onchain.png)

### 4.1 Hiệu năng tổng thể (so với B0 và B1t–B4t trên `v1_no_flows`)

| model   | feature_set   | config        |     da |   f1_macro |     mcc |   log_loss |    brier |      auc |   pct_up |
|:--------|:--------------|:--------------|-------:|-----------:|--------:|-----------:|---------:|---------:|---------:|
| b0maj   | v1_no_flows   | ohlcv         | 0.5008 |     0.4909 | -0.0032 |   nan      | nan      | nan      |   0.6302 |
| b0pers  | v1_no_flows   | ohlcv         | 0.4651 |     0.4649 | -0.0702 |   nan      | nan      |   0.4649 |   0.5090 |
| b0rev   | v1_no_flows   | ohlcv         | 0.5325 |     0.5325 |  0.0651 |   nan      | nan      |   0.5326 |   0.4942 |
| b1t     | v1_no_flows   | ohlcv         | 0.5320 |     0.5320 |  0.0645 |     0.6926 |   0.2497 |   0.5300 |   0.4897 |
| b1t     | v1_no_flows   | ohlcv_onchain | 0.5070 |     0.5057 |  0.0125 |     0.6948 |   0.2508 |   0.5136 |   0.5427 |
| b2t     | v1_no_flows   | ohlcv         | 0.5090 |     0.5084 |  0.0172 |     0.6950 |   0.2509 |   0.5134 |   0.5259 |
| b2t     | v1_no_flows   | ohlcv_onchain | 0.4979 |     0.4979 | -0.0035 |     0.6947 |   0.2508 |   0.5052 |   0.4844 |
| b3t     | v1_no_flows   | ohlcv         | 0.5066 |     0.4698 |  0.0046 |     0.6959 |   0.2512 |   0.5066 |   0.7543 |
| b3t     | v1_no_flows   | ohlcv_onchain | 0.4971 |     0.4859 | -0.0112 |     0.6959 |   0.2514 |   0.4934 |   0.6389 |
| b4t     | v1_no_flows   | ohlcv         | 0.5045 |     0.4952 |  0.0046 |     0.6948 |   0.2508 |   0.5110 |   0.6265 |
| b4t     | v1_no_flows   | ohlcv_onchain | 0.4881 |     0.4823 | -0.0279 |     0.6970 |   0.2519 |   0.4915 |   0.5970 |
| b5      | v1_no_flows   | ohlcv         | 0.5074 |     0.5039 |  0.0122 |     0.6950 |   0.2509 |   0.4997 |   0.5752 |
| b5      | v1_no_flows   | ohlcv_onchain | 0.4971 |     0.4934 | -0.0086 |     0.6952 |   0.2510 |   0.5040 |   0.5764 |
| b5      | v2_no_flows   | ohlcv_onchain | 0.5058 |     0.5039 |  0.0097 |     0.6953 |   0.2510 |   0.5091 |   0.5514 |
| b5      | v1_with_flows | ohlcv_onchain | 0.5058 |     0.4933 |  0.0185 |     0.6959 |   0.2514 |   0.5090 |   0.3344 |
| b5t     | v1_no_flows   | ohlcv         | 0.5074 |     0.5072 |  0.0159 |     0.6941 |   0.2505 |   0.5074 |   0.4708 |
| b5t     | v1_no_flows   | ohlcv_onchain | 0.4922 |     0.4921 | -0.0149 |     0.6952 |   0.2510 |   0.4950 |   0.4803 |
| b5t     | v2_no_flows   | ohlcv_onchain | 0.5131 |     0.5121 |  0.0284 |     0.6942 |   0.2505 |   0.5163 |   0.4454 |
| b5t     | v1_with_flows | ohlcv_onchain | 0.4930 |     0.4925 | -0.0125 |     0.6946 |   0.2507 |   0.5105 |   0.4589 |

### 4.2 Bảng Δ = (OHLCV + On-chain) − (OHLCV-only) và kiểm định thống kê

| model   | feature_set   |   da_ohlcv |   da_onchain |    d_da |   d_da_lo |   d_da_hi |   p_mcnemar |   ll_ohlcv |   ll_onchain |   d_logloss |   d_logloss_lo |   d_logloss_hi |   p_dm |
|:--------|:--------------|-----------:|-------------:|--------:|----------:|----------:|------------:|-----------:|-------------:|------------:|---------------:|---------------:|-------:|
| b5      | v1_no_flows   |     0.5074 |       0.4971 | -0.0103 |   -0.0308 |    0.0103 |      0.3714 |     0.6950 |       0.6952 |      0.0002 |        -0.0030 |         0.0032 | 0.8994 |
| b5t     | v1_no_flows   |     0.5074 |       0.4922 | -0.0152 |   -0.0390 |    0.0095 |      0.2726 |     0.6941 |       0.6952 |      0.0010 |        -0.0019 |         0.0040 | 0.4931 |
| b5      | v2_no_flows   |     0.5074 |       0.5058 | -0.0016 |   -0.0238 |    0.0218 |      0.9142 |     0.6950 |       0.6953 |      0.0003 |        -0.0038 |         0.0046 | 0.8910 |
| b5t     | v2_no_flows   |     0.5074 |       0.5131 |  0.0058 |   -0.0206 |    0.0304 |      0.6846 |     0.6941 |       0.6942 |      0.0001 |        -0.0027 |         0.0030 | 0.9702 |
| b5      | v1_with_flows |     0.5074 |       0.5058 | -0.0016 |   -0.0255 |    0.0218 |      0.9184 |     0.6950 |       0.6959 |      0.0009 |        -0.0027 |         0.0045 | 0.6242 |
| b5t     | v1_with_flows |     0.5074 |       0.4930 | -0.0144 |   -0.0415 |    0.0127 |      0.3073 |     0.6941 |       0.6946 |      0.0005 |        -0.0029 |         0.0039 | 0.7695 |
| b1t     | v1_no_flows   |     0.5320 |       0.5070 | -0.0251 |   -0.0468 |   -0.0045 |      0.0218 |     0.6926 |       0.6948 |      0.0023 |        -0.0002 |         0.0047 | 0.0782 |
| b2t     | v1_no_flows   |     0.5090 |       0.4979 | -0.0111 |   -0.0292 |    0.0062 |      0.2425 |     0.6950 |       0.6947 |     -0.0003 |        -0.0028 |         0.0021 | 0.7845 |
| b3t     | v1_no_flows   |     0.5066 |       0.4971 | -0.0094 |   -0.0296 |    0.0107 |      0.3589 |     0.6959 |       0.6959 |     -0.0000 |        -0.0042 |         0.0034 | 0.9933 |
| b4t     | v1_no_flows   |     0.5045 |       0.4881 | -0.0164 |   -0.0325 |   -0.0012 |      0.0810 |     0.6948 |       0.6970 |      0.0022 |        -0.0007 |         0.0051 | 0.1441 |

### 4.3 So với các mốc cơ bản (`Always-Up`, `b0maj`, `b0rev`)

| model_config      |     da |   log_loss |   d_da_vs_up |   p_vs_up |   d_da_vs_b0maj |   p_da_vs_b0maj |   d_ll_vs_b0maj |   p_ll_vs_b0maj |   d_da_vs_b0rev |   d_da_vs_b0rev_lo |   d_da_vs_b0rev_hi |   p_vs_b0rev |
|:------------------|-------:|-----------:|-------------:|----------:|----------------:|----------------:|----------------:|----------------:|----------------:|-------------------:|-------------------:|-------------:|
| b5_ohlcv          | 0.5074 |     0.6950 |      -0.0016 |    0.9257 |          0.0066 |          0.5066 |          0.0012 |          0.3653 |         -0.0251 |            -0.0526 |             0.0025 |       0.0649 |
| b5_v1_no_flows    | 0.4971 |     0.6952 |      -0.0119 |    0.3832 |         -0.0037 |          0.7535 |          0.0014 |          0.2490 |         -0.0353 |            -0.0620 |            -0.0082 |       0.0132 |
| b5t_ohlcv         | 0.5074 |     0.6941 |      -0.0016 |    0.9334 |          0.0066 |          0.6456 |          0.0003 |          0.8221 |         -0.0251 |            -0.0505 |             0.0008 |       0.0703 |
| b5t_v1_no_flows   | 0.4922 |     0.6952 |      -0.0168 |    0.2607 |         -0.0086 |          0.5514 |          0.0013 |          0.3596 |         -0.0403 |            -0.0657 |            -0.0148 |       0.0041 |
| b5t_v2_no_flows   | 0.5131 |     0.6942 |       0.0041 |    0.8065 |          0.0123 |          0.3937 |          0.0003 |          0.8301 |         -0.0193 |            -0.0485 |             0.0086 |       0.1836 |
| b5t_v1_with_flows | 0.4930 |     0.6946 |      -0.0160 |    0.2950 |         -0.0078 |          0.6059 |          0.0008 |          0.6319 |         -0.0394 |            -0.0674 |            -0.0119 |       0.0062 |

## 5. RQ2: Giá trị On-chain đóng góp như thế nào vào kết quả dự đoán của LSTM?

![RQ2 Ablation và Integrated Gradients](../reports/figures/fig_03_rq2_ablation_and_ig.png)

![Phân bố theo độ trễ và theo năm](../reports/figures/fig_04_rq2_lag_and_year.png)

### 5.1 Ablation theo nhóm On-chain (`v1_no_flows`, 6 cấu hình)

| config         |     da |   f1_macro |   log_loss |    auc |    d_da |   p_mcnemar |   d_logloss |   d_logloss_lo |   d_logloss_hi |   p_dm |   p_dm_holm |
|:---------------|-------:|-----------:|-----------:|-------:|--------:|------------:|------------:|---------------:|---------------:|-------:|------------:|
| full           | 0.4922 |     0.4921 |     0.6952 | 0.4950 | -0.0152 |      0.2726 |      0.0010 |        -0.0019 |         0.0040 | 0.4931 |      1.0000 |
| plus_activity  | 0.5173 |     0.5172 |     0.6931 | 0.5185 |  0.0099 |      0.4745 |     -0.0010 |        -0.0037 |         0.0016 | 0.4716 |      1.0000 |
| plus_mining    | 0.4910 |     0.4907 |     0.6954 | 0.4931 | -0.0164 |      0.2225 |      0.0013 |        -0.0013 |         0.0042 | 0.3386 |      1.0000 |
| plus_valuation | 0.5000 |     0.4998 |     0.6952 | 0.5000 | -0.0074 |      0.5731 |      0.0011 |        -0.0017 |         0.0038 | 0.4447 |      1.0000 |
| drop_activity  | 0.5066 |     0.5063 |     0.6958 | 0.4924 | -0.0008 |      0.9761 |      0.0017 |        -0.0009 |         0.0045 | 0.2292 |      1.0000 |
| drop_mining    | 0.5189 |     0.5186 |     0.6938 | 0.5119 |  0.0115 |      0.4131 |     -0.0004 |        -0.0031 |         0.0024 | 0.7905 |      1.0000 |
| drop_valuation | 0.5111 |     0.5094 |     0.6963 | 0.5048 |  0.0037 |      0.8036 |      0.0022 |        -0.0013 |         0.0057 | 0.2220 |      1.0000 |

### 5.2 Phân bổ đóng góp theo Integrated Gradients (theo nhóm & độ trễ) và Out-of-sample Group Occlusion

| feature_set   |   OHLCV |   Activity |   Mining |   Valuation |   onchain_share |   max_repro_diff |   max_completeness_err |
|:--------------|--------:|-----------:|---------:|------------:|----------------:|-----------------:|-----------------------:|
| v1_no_flows   | 1.24817 |    1.17788 |  1.11072 |     1.14693 |         0.73351 |          0.00000 |                0.00005 |
| v2_no_flows   | 1.64447 |    1.34379 |  0.80208 |     0.27781 |         0.59577 |          0.00000 |                0.00005 |

| feature_set   | occluded_group   |   da_intact |   da_occluded |   d_da_occ_minus_intact |   ll_intact |   ll_occluded |   d_ll_occ_minus_intact |    p_dm |
|:--------------|:-----------------|------------:|--------------:|------------------------:|------------:|--------------:|------------------------:|--------:|
| v1_no_flows   | OHLCV            |     0.49219 |       0.49219 |                 0.00000 |     0.69516 |       0.69520 |                 0.00004 | 0.96325 |
| v1_no_flows   | Activity         |     0.49219 |       0.49055 |                -0.00164 |     0.69516 |       0.69598 |                 0.00082 | 0.34652 |
| v1_no_flows   | Mining           |     0.49219 |       0.49630 |                 0.00411 |     0.69516 |       0.69483 |                -0.00033 | 0.69048 |
| v1_no_flows   | Valuation        |     0.49219 |       0.50411 |                 0.01191 |     0.69516 |       0.69264 |                -0.00253 | 0.00780 |
| v1_no_flows   | All_Onchain      |     0.49219 |       0.50698 |                 0.01479 |     0.69516 |       0.69360 |                -0.00156 | 0.27255 |
| v2_no_flows   | OHLCV            |     0.51315 |       0.51150 |                -0.00164 |     0.69419 |       0.69406 |                -0.00013 | 0.89315 |
| v2_no_flows   | Activity         |     0.51315 |       0.51726 |                 0.00411 |     0.69419 |       0.69489 |                 0.00071 | 0.48704 |
| v2_no_flows   | Mining           |     0.51315 |       0.50822 |                -0.00493 |     0.69419 |       0.69509 |                 0.00090 | 0.25780 |
| v2_no_flows   | Valuation        |     0.51315 |       0.50781 |                -0.00534 |     0.69419 |       0.69489 |                 0.00070 | 0.22195 |
| v2_no_flows   | All_Onchain      |     0.51315 |       0.49219 |                -0.02095 |     0.69419 |       0.69532 |                 0.00113 | 0.45177 |

### 5.3 Top 15 đặc trưng quan trọng nhất theo |Integrated Gradients| (`v1_no_flows`)

|   rank | feature                | group     |   mean_abs_ig |   share_pct |   mean_signed_ig |
|-------:|:-----------------------|:----------|--------------:|------------:|-----------------:|
|      1 | rv_30d                 | OHLCV     |        0.1951 |      4.1660 |          -0.0427 |
|      2 | cm_TxCnt_logdiff       | Activity  |        0.1908 |      4.0735 |           0.0013 |
|      3 | cm_AdrActCnt_z90       | Activity  |        0.1811 |      3.8663 |           0.0111 |
|      4 | nvt_ratio_bc_logdiff   | Valuation |        0.1782 |      3.8050 |          -0.0162 |
|      5 | bc_difficulty_z90      | Mining    |        0.1703 |      3.6355 |           0.0134 |
|      6 | puell_multiple_logdiff | Valuation |        0.1695 |      3.6186 |           0.0019 |
|      7 | cm_CapMVRVCur_z90      | Valuation |        0.1639 |      3.4986 |           0.0127 |
|      8 | cm_TxCnt_ma7_30        | Activity  |        0.1510 |      3.2245 |           0.0232 |
|      9 | cm_FeeTotNtv_logdiff   | Mining    |        0.1502 |      3.2076 |          -0.0012 |
|     10 | logret_lag4            | OHLCV     |        0.1463 |      3.1237 |          -0.0128 |
|     11 | puell_multiple_z90     | Valuation |        0.1430 |      3.0528 |           0.0091 |
|     12 | rsi_14                 | OHLCV     |        0.1429 |      3.0517 |           0.0099 |
|     13 | cm_FeeTotNtv_z90       | Mining    |        0.1398 |      2.9844 |           0.0041 |
|     14 | nvt_ratio_bc_z90       | Valuation |        0.1358 |      2.8998 |           0.0018 |
|     15 | logret_lag1            | OHLCV     |        0.1330 |      2.8403 |          -0.0076 |

### 5.4 So sánh xếp hạng nhóm (Ablation vs IG vs Occlusion vs B1t/B2t SHAP)

| model             | rank_plus_ablation        | rank_drop_ablation        | rank_ig                   | rank_occlusion            |
|:------------------|:--------------------------|:--------------------------|:--------------------------|:--------------------------|
| b5t (v1_no_flows) | Activity>Valuation>Mining | Valuation>Activity>Mining | Activity>Valuation>Mining | Activity>Mining>Valuation |
| b1t (pipeline)    | Activity>Valuation>Mining | Mining>Valuation>Activity | Valuation>Activity>Mining | nan                       |
| b2t (pipeline)    | Mining>Valuation>Activity | Activity>Mining>Valuation | Activity>Valuation>Mining | nan                       |
| b5 (pipeline)     | Activity>Mining>Valuation | Activity>Mining>Valuation | nan                       | nan                       |

### 5.5 Dịch chuyển dự báo khi thêm On-chain

| model   | feature_set   |   corr_p_hat |   mean_abs_dp |   max_abs_dp |   n_flips |   flip_rate |   only_ohlcv_right |   only_onchain_right |   agree_b0rev_ohlcv |   agree_b0rev_onchain |
|:--------|:--------------|-------------:|--------------:|-------------:|----------:|------------:|-------------------:|---------------------:|--------------------:|----------------------:|
| b5      | v1_no_flows   |       0.4811 |        0.0243 |       0.2050 |       721 |      0.2962 |                373 |                  348 |              0.5657 |                0.5160 |
| b5t     | v1_no_flows   |       0.1011 |        0.0319 |       0.1628 |      1077 |      0.4425 |                557 |                  520 |              0.5485 |                0.5292 |
| b5      | v2_no_flows   |       0.4258 |        0.0250 |       0.2964 |       776 |      0.3188 |                390 |                  386 |              0.5657 |                0.5238 |
| b5t     | v2_no_flows   |       0.2417 |        0.0304 |       0.1500 |      1024 |      0.4207 |                505 |                  519 |              0.5485 |                0.5082 |
| b5      | v1_with_flows |       0.4616 |        0.0295 |       0.2150 |       858 |      0.3525 |                431 |                  427 |              0.5657 |                0.5099 |
| b5t     | v1_with_flows |       0.1145 |        0.0354 |       0.1594 |      1109 |      0.4556 |                572 |                  537 |              0.5485 |                0.5037 |

## 6. RQ3: Δ của B5 / B5t theo chế độ thị trường (HMM vs Xu hướng) & Kiểm định Placebo

![RQ3 Regime Delta](../reports/figures/fig_05_rq3_regime_delta.png)

| model   | feature_set   | scheme   | regime   |   n_days |   da_ohlcv |   da_onchain |    d_da |   d_da_lo |   d_da_hi |   d_logloss | ci_excludes_0   |
|:--------|:--------------|:---------|:---------|---------:|-----------:|-------------:|--------:|----------:|----------:|------------:|:----------------|
| b5      | v1_no_flows   | hmm      | Bull     |     1250 |     0.5112 |       0.4952 | -0.0160 |   -0.0448 |    0.0104 |      0.0008 | False           |
| b5      | v1_no_flows   | hmm      | Sideways |      902 |     0.5111 |       0.5022 | -0.0089 |   -0.0421 |    0.0244 |     -0.0010 | False           |
| b5      | v1_no_flows   | hmm      | Bear     |      282 |     0.4787 |       0.4894 |  0.0106 |   -0.0532 |    0.0781 |      0.0013 | False           |
| b5      | v1_no_flows   | trend    | Bull     |     1032 |     0.5174 |       0.5029 | -0.0145 |   -0.0388 |    0.0107 |      0.0031 | False           |
| b5      | v1_no_flows   | trend    | Sideways |      631 |     0.5166 |       0.4802 | -0.0365 |   -0.0840 |    0.0095 |     -0.0005 | False           |
| b5      | v1_no_flows   | trend    | Bear     |      771 |     0.4864 |       0.5032 |  0.0169 |   -0.0233 |    0.0532 |     -0.0030 | False           |
| b5t     | v1_no_flows   | hmm      | Bull     |     1250 |     0.5072 |       0.4808 | -0.0264 |   -0.0616 |    0.0088 |      0.0017 | False           |
| b5t     | v1_no_flows   | hmm      | Sideways |      902 |     0.5188 |       0.5000 | -0.0188 |   -0.0576 |    0.0200 |      0.0016 | False           |
| b5t     | v1_no_flows   | hmm      | Bear     |      282 |     0.4716 |       0.5177 |  0.0461 |   -0.0390 |    0.1348 |     -0.0037 | False           |
| b5t     | v1_no_flows   | trend    | Bull     |     1032 |     0.5155 |       0.5000 | -0.0155 |   -0.0533 |    0.0252 |      0.0017 | False           |
| b5t     | v1_no_flows   | trend    | Sideways |      631 |     0.5182 |       0.5119 | -0.0063 |   -0.0555 |    0.0428 |     -0.0011 | False           |
| b5t     | v1_no_flows   | trend    | Bear     |      771 |     0.4877 |       0.4656 | -0.0220 |   -0.0687 |    0.0246 |      0.0018 | False           |
| b5t     | v2_no_flows   | hmm      | Bull     |     1250 |     0.5072 |       0.5152 |  0.0080 |   -0.0264 |    0.0416 |     -0.0005 | False           |
| b5t     | v2_no_flows   | hmm      | Sideways |      902 |     0.5188 |       0.5133 | -0.0055 |   -0.0499 |    0.0366 |      0.0011 | False           |
| b5t     | v2_no_flows   | hmm      | Bear     |      282 |     0.4716 |       0.5035 |  0.0319 |   -0.0461 |    0.1028 |     -0.0009 | False           |
| b5t     | v2_no_flows   | trend    | Bull     |     1032 |     0.5155 |       0.5262 |  0.0107 |   -0.0291 |    0.0523 |     -0.0018 | False           |
| b5t     | v2_no_flows   | trend    | Sideways |      631 |     0.5182 |       0.4960 | -0.0222 |   -0.0745 |    0.0317 |      0.0036 | False           |
| b5t     | v2_no_flows   | trend    | Bear     |      771 |     0.4877 |       0.5097 |  0.0220 |   -0.0246 |    0.0687 |     -0.0003 | False           |

### Kiểm định Placebo (1.000 lần xáo thứ tự đợt regime)

| model   | feature_set   | scheme   |   bull_minus_bear |   null_lo |   null_hi |      p |   n_runs |   p_holm |
|:--------|:--------------|:---------|------------------:|----------:|----------:|-------:|---------:|---------:|
| b5      | v1_no_flows   | hmm      |           -0.0266 |   -0.0639 |    0.0634 | 0.4715 |      884 |   1.0000 |
| b5      | v1_no_flows   | trend    |           -0.0314 |   -0.0428 |    0.0457 | 0.1948 |       41 |   0.9740 |
| b5t     | v1_no_flows   | hmm      |           -0.0725 |   -0.0906 |    0.0805 | 0.0919 |      884 |   0.5514 |
| b5t     | v1_no_flows   | trend    |            0.0065 |   -0.0557 |    0.0541 | 0.8222 |       41 |   1.0000 |
| b5t     | v2_no_flows   | hmm      |           -0.0239 |   -0.0901 |    0.0800 | 0.5814 |      884 |   1.0000 |
| b5t     | v2_no_flows   | trend    |           -0.0114 |   -0.0508 |    0.0531 | 0.6703 |       41 |   1.0000 |

## 7. Backtest Long/Flat (phí 0.1%/lượt)

| model_config      |   cum_return |   sharpe |     mdd |   n_trades |   pct_days_long |
|:------------------|-------------:|---------:|--------:|-----------:|----------------:|
| b0rev             |       2.1071 |   0.6070 | -0.7069 |  1302.0000 |          0.4942 |
| b5_ohlcv          |       0.9941 |   0.4551 | -0.8515 |   363.0000 |          0.5752 |
| b5_v1_no_flows    |      -0.3050 |   0.1574 | -0.8701 |   431.0000 |          0.5764 |
| b5t_ohlcv         |       0.0977 |   0.2683 | -0.7661 |   669.0000 |          0.4708 |
| b5t_v1_no_flows   |       0.4073 |   0.3461 | -0.6961 |   655.0000 |          0.4803 |
| b5t_v2_no_flows   |      -0.0126 |   0.2267 | -0.7936 |   590.0000 |          0.4454 |
| b5t_v1_with_flows |       1.5216 |   0.5496 | -0.5842 |   622.0000 |          0.4589 |
| buy_and_hold      |       9.9015 |   0.9012 | -0.7663 |     1.0000 |          1.0000 |
