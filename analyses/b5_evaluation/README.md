# Đánh giá & Cải tiến Baseline B5 (LSTM → B5t)

Thư mục này sửa các lỗi thiết kế/đánh giá của baseline B5 (`regime/model_lstm.py`, `analyses/lstm_tuning/`), đồng thời tích hợp phiên bản cải tiến **`b5t`** vào `pipeline/` và đánh giá đầy đủ theo đúng các câu hỏi nghiên cứu **RQ1–RQ3**.

## Cấu trúc

```
analyses/b5_evaluation/
├── README.md
├── src/
│   ├── explore_pre2020.py     Khảo sát lưới trước 2020 (chỉ train fold 0: 2017-12-31 → 2019-12-30)
│   ├── run_b5_eval.py         Chạy các thí nghiệm B5/B5t qua 82 fold walk-forward
│   └── b5_tables_report.py    Tính bảng thống kê (stats.py, backtest.py), vẽ hình và xuất báo cáo
├── results/
│   ├── explore_pre2020_grid.csv
│   ├── v1_no_flows/           RQ1 chính: 10 OHLCV vs +27 On-chain bỏ Flows (+ attribution)
│   ├── v2_no_flows/           Độ nhạy: 17 On-chain đã lọc theo EDA (+ attribution, đối chứng B5 cũ)
│   ├── v1_with_flows/         Độ nhạy: 33 On-chain có Flows (tách restated ≤ 09/04/2026 vs PIT ≥ 10/04/2026)
│   ├── ablation/              RQ2: 6 cấu hình plus_*/drop_* cho Activity, Mining, Valuation
│   ├── seed_stability/        Đo biến động 5 random seed [0..4] của B5 cũ vs B5t mới
│   └── tables/                Toàn bộ bảng CSV đã kiểm định (McNemar, DM, block bootstrap, Holm, placebo)
└── reports/
    ├── figures/               5 biểu đồ PNG
    └── b5_evaluation_report.md
```

## Chạy lại từ thư mục gốc repo

```bash
/Users/yuji/anaconda3/bin/python regime/model_lstm_tuned.py --test
/Users/yuji/anaconda3/bin/python pipeline/src/run_all.py --test
/Users/yuji/anaconda3/bin/python analyses/b5_evaluation/src/run_b5_eval.py --stage test
/Users/yuji/anaconda3/bin/python analyses/b5_evaluation/src/explore_pre2020.py
/Users/yuji/anaconda3/bin/python analyses/b5_evaluation/src/run_b5_eval.py --stage all
```
