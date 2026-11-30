"""
explore_pre2020.py  –  Khảo sát siêu tham số B5t CHỈ trên dữ liệu trước 2020 (train fold 0: 2017-12-31 → 2019-12-30).

Không chạm bất kỳ ngày test nào (>= 2020-01-01). Dùng TimeSeriesSplit(5, gap=1) bên trong cửa sổ train 730 ngày
trên cả hai cấu hình:
  - ohlcv (10 đặc trưng OHLCV)
  - ohlcv_onchain (10 OHLCV + 27 On-chain v1 bỏ Flows)

Ghi kết quả ra analyses/b5_evaluation/results/explore_pre2020_grid.csv.

Chạy:
    /Users/yuji/anaconda3/bin/python analyses/b5_evaluation/src/explore_pre2020.py
"""
from __future__ import annotations

import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "pipeline" / "src"))
sys.path.insert(0, str(ROOT / "regime"))

from data import DATE, TARGET, load_config, load_master, write_csv  # noqa: E402
from features import build_dataset  # noqa: E402
from model_lstm_tuned import DEFAULT_FIXED, _prepare_arrays, tune_lstm_inner_cv  # noqa: E402
from run_all import drop_groups_sets, ohlcv10_sets  # noqa: E402
from walkforward import fold_indices, make_folds  # noqa: E402

OUT_CSV = Path(__file__).resolve().parents[1] / "results" / "explore_pre2020_grid.csv"


def main():
    t0 = time.time()
    fe_cfg = load_config("features_onchain.yaml")
    wf_cfg = load_config("walkforward.yaml")
    data, sets = build_dataset(load_master(), fe_cfg)
    sets = drop_groups_sets(ohlcv10_sets(sets), fe_cfg, ["Flows"])
    folds = make_folds(data.loc[data[TARGET].notna(), DATE], **wf_cfg)
    f0 = folds[0]
    assert f0.train_end < pd.Timestamp("2020-01-01"), f"Leakage: {f0}"
    print(f"Khảo sát pre-2020 trên fold 0: train {f0.train_start.date()} -> {f0.train_end.date()}")

    # Giai đoạn 1: khảo sát rộng lookback x hidden_size x weight_decay x lr
    grid_stage1 = {
        "lookback": [5, 10, 20, 30],
        "hidden_size": [8, 16, 32],
        "dropout": [0.2],
        "weight_decay": [1e-4, 1e-2, 1e-1],
        "lr": [3e-4, 1e-3],
        "balanced": [False],
    }

    frames = []
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=8, mp_context=ctx) as pool:
        for cfg_name in ("ohlcv", "ohlcv_onchain"):
            cols = sets[cfg_name]
            df_s, raw_all, y_all = _prepare_arrays(data, cols)
            tr_idx, _ = fold_indices(df_s, f0, TARGET)
            tr_pos = tr_idx.to_numpy(dtype=np.int64)

            print(f"\n[Stage 1] {cfg_name} ({len(cols)} features)...", flush=True)
            _, cv1, prior_ll = tune_lstm_inner_cv(
                raw_all,
                y_all,
                tr_pos,
                param_grid=grid_stage1,
                fixed_params=DEFAULT_FIXED,
                inner_splits=wf_cfg["inner_splits"],
                gap_days=wf_cfg["gap_days"],
                tune_seeds=(42, 43),
                max_workers=8,
                pool=pool,
            )
            cv1["stage"] = "stage1_broad"
            cv1["config"] = cfg_name
            cv1["n_features"] = len(cols)
            frames.append(cv1)
            print(f"  prior_logloss={prior_ll:.5f}; top 5:")
            print(cv1.head(5)[["lookback", "hidden_size", "weight_decay", "lr", "inner_logloss", "inner_da", "mean_best_epoch"]].to_string(index=False))

            # Giai đoạn 2: kiểm tra dropout, balanced, và biên lookback=3, weight_decay=0.5 quanh cấu hình tốt
            top_lb = sorted(cv1.head(6)["lookback"].unique().tolist())
            top_hs = sorted(cv1.head(6)["hidden_size"].unique().tolist())
            grid_stage2 = {
                "lookback": sorted(set(top_lb + [3])),
                "hidden_size": top_hs,
                "dropout": [0.0, 0.2, 0.4],
                "weight_decay": [1e-3, 1e-2, 1e-1, 0.5],
                "lr": sorted(cv1.head(4)["lr"].unique().tolist()),
                "balanced": [False, True],
            }
            print(f"\n[Stage 2] {cfg_name}: kiểm tra dropout, balanced & biên...", flush=True)
            _, cv2, _ = tune_lstm_inner_cv(
                raw_all,
                y_all,
                tr_pos,
                param_grid=grid_stage2,
                fixed_params=DEFAULT_FIXED,
                inner_splits=wf_cfg["inner_splits"],
                gap_days=wf_cfg["gap_days"],
                tune_seeds=(42, 43),
                max_workers=8,
                pool=pool,
            )
            cv2["stage"] = "stage2_refine"
            cv2["config"] = cfg_name
            cv2["n_features"] = len(cols)
            frames.append(cv2)
            print(cv2.head(8)[["lookback", "hidden_size", "dropout", "weight_decay", "lr", "balanced", "inner_logloss", "inner_da", "mean_best_epoch"]].to_string(index=False))

    out = pd.concat(frames, ignore_index=True)
    write_csv(out, OUT_CSV)
    print(f"\nĐã lưu {OUT_CSV} ({len(out)} dòng) sau {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
