"""
run_b5_eval.py  –  Framework đánh giá và cải thiện B5 (LSTM) cho các câu hỏi nghiên cứu RQ1–RQ3.

Tách biệt hoàn toàn khỏi kết quả lịch sử trong pipeline/results/predictions/ và pipeline/results/no_flows/.
Mọi đầu ra lưu dưới analyses/b5_evaluation/results/ và analyses/b5_evaluation/reports/.

Các stage:
  --stage test         Chạy unit test của framework đánh giá
  --stage main         Chạy B5t trên bộ chuẩn v1 no_flows (10 OHLCV vs 10 OHLCV + 27 On-chain bỏ Flows)
  --stage v2           Chạy B5t và B5 (cũ) trên v2 no_flows (17 On-chain đã lọc theo EDA)
  --stage flows        Chạy B5t trên v1 with_flows (33 On-chain có Flows, kiểm tra cận trên & PIT)
  --stage ablation     Chạy B5t trên 6 cấu hình ablation theo nhóm (plus_*/drop_* cho Activity/Mining/Valuation)
  --stage attribution  Integrated Gradients + Out-of-sample Group Occlusion trên B5t (v1_no_flows & v2_no_flows)
  --stage seeds        Đánh giá độ ổn định theo 5 random seed [0..4] của B5 (cũ) vs B5t (mới)
  --stage tables       Tổng hợp toàn bộ bảng kết quả & kiểm định thống kê (stats.py, backtest.py)
  --stage report       Vẽ 5 biểu đồ và xuất báo cáo b5_evaluation_report.md
  --stage all          Chạy tuần tự mọi stage

Chạy từ thư mục gốc repo:
    /Users/yuji/anaconda3/bin/python analyses/b5_evaluation/src/run_b5_eval.py --stage test
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
EVAL_DIR = Path(__file__).resolve().parents[1]
RES_DIR = EVAL_DIR / "results"
REP_DIR = EVAL_DIR / "reports"

sys.path.insert(0, str(ROOT / "pipeline" / "src"))
sys.path.insert(0, str(ROOT / "regime"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import DATE, PREDICTION_COLS, TARGET, load_config, load_master, read_csv_dated, write_csv  # noqa: E402
from features import build_dataset, feature_groups  # noqa: E402
from features_ohlcv import FEATURES_10  # noqa: E402
from run_all import attach_regime, drop_groups_sets, load_regime_map, ohlcv10_sets  # noqa: E402
from walkforward import make_folds  # noqa: E402

ABLATION_CONFIGS = {
    "plus_activity": ["Flows", "Mining", "Valuation"],
    "plus_mining": ["Flows", "Activity", "Valuation"],
    "plus_valuation": ["Flows", "Activity", "Mining"],
    "drop_activity": ["Flows", "Activity"],
    "drop_mining": ["Flows", "Mining"],
    "drop_valuation": ["Flows", "Valuation"],
}


def load_ctx(fe_yaml: str = "features_onchain.yaml", drop_groups: tuple[str, ...] = ("Flows",)):
    """Nạp data freeze, bộ đặc trưng ohlcv10 + on-chain theo drop_groups, và 82 fold walk-forward."""
    fe_cfg = load_config(fe_yaml)
    wf_cfg = load_config("walkforward.yaml")
    data, sets = build_dataset(load_master(), fe_cfg)
    sets = ohlcv10_sets(sets)
    if drop_groups:
        sets = drop_groups_sets(sets, fe_cfg, list(drop_groups))
    folds = make_folds(data.loc[data[TARGET].notna(), DATE], **wf_cfg)
    rmap = load_regime_map()
    return data, sets, folds, wf_cfg, fe_cfg, rmap


def _run_b5t_subprocess(data, feature_cols, folds, cfg, wf_cfg, fixed_params_by_fold=None):
    from model_lstm_tuned import run_lstm_tuned

    return run_lstm_tuned(
        data,
        folds,
        list(feature_cols),
        param_grid=cfg.get("param_grid") or {},
        fixed_params=cfg.get("params") or {},
        seeds=tuple(cfg["seeds"]),
        tune_seeds=tuple(cfg.get("tune_seeds", [cfg["seeds"][0]])),
        retune_every=int(wf_cfg.get("retune_every", 6)),
        inner_splits=int(wf_cfg.get("inner_splits", 5)),
        gap_days=int(wf_cfg.get("gap_days", 1)),
        max_workers=8,
        fixed_params_by_fold=fixed_params_by_fold,
        verbose=True,
    )


def run_b5t_config(data, feature_cols, folds, wf_cfg, rmap, out_dir: Path, config_label: str):
    """Chạy B5t trong tiến trình con, lưu mean predictions, per-seed predictions, và tune_log."""
    cfg = load_config("models/b5t.yaml")
    t0 = time.time()
    print(f"\n==> B5t [{out_dir.name} | {config_label}] ({len(feature_cols)} features, {len(folds)} folds)...", flush=True)
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(1, mp_context=ctx) as pool:
        mean_df, seed_dfs, tune_log = pool.submit(
            _run_b5t_subprocess, data, list(feature_cols), folds, cfg, wf_cfg
        ).result()

    mean_df = attach_regime(mean_df, rmap)
    write_csv(mean_df, out_dir / "predictions" / f"b5t_{config_label}.csv")
    for seed, sdf in seed_dfs.items():
        write_csv(attach_regime(sdf, rmap), out_dir / "predictions" / "b5t_seeds" / f"b5ts{seed}_{config_label}.csv")
    if len(tune_log):
        write_csv(tune_log, out_dir / "log" / f"b5t_tune_log_{config_label}.csv")
    da = ((mean_df["p_hat"] > 0.5).astype(int) == mean_df["y_true"]).mean()
    print(f"    Xong {config_label}: DA={da:.4f} sau {time.time() - t0:.1f}s", flush=True)
    return mean_df, tune_log


def _run_b5_old_single_seed(data, feature_cols, folds, seed, params):
    import torch
    torch.set_num_threads(2)
    from model_lstm import run_lstm

    with contextlib.redirect_stdout(io.StringIO()):
        return run_lstm(data, folds, list(feature_cols), seed=int(seed), **params)


def run_b5_old_config(data, feature_cols, folds, rmap, out_dir: Path, config_label: str):
    """Chạy B5 gốc (regime/model_lstm.py) để đối chứng công bằng trên tập feature mới (vd: v2_no_flows)."""
    cfg = load_config("models/b5.yaml")
    t0 = time.time()
    print(f"\n==> B5 cũ [{out_dir.name} | {config_label}] ({len(feature_cols)} features)...", flush=True)
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(len(cfg["seeds"]), mp_context=ctx) as pool:
        jobs = [pool.submit(_run_b5_old_single_seed, data, list(feature_cols), folds, s, cfg["params"]) for s in cfg["seeds"]]
        runs = [j.result() for j in jobs]
    for seed, sdf in zip(cfg["seeds"], runs):
        write_csv(attach_regime(sdf, rmap), out_dir / "predictions" / "b5_seeds" / f"b5s{seed}_{config_label}.csv")
    mean_df = runs[0].copy()
    mean_df["p_hat"] = np.mean([r["p_hat"].to_numpy() for r in runs], axis=0)
    mean_df = attach_regime(mean_df, rmap)
    write_csv(mean_df, out_dir / "predictions" / f"b5_{config_label}.csv")
    da = ((mean_df["p_hat"] > 0.5).astype(int) == mean_df["y_true"]).mean()
    print(f"    Xong B5 cũ {config_label}: DA={da:.4f} sau {time.time() - t0:.1f}s", flush=True)
    return mean_df


def stage_main():
    data, sets, folds, wf_cfg, _, rmap = load_ctx("features_onchain.yaml", ("Flows",))
    out = RES_DIR / "v1_no_flows"
    run_b5t_config(data, sets["ohlcv"], folds, wf_cfg, rmap, out, "ohlcv")
    run_b5t_config(data, sets["ohlcv_onchain"], folds, wf_cfg, rmap, out, "ohlcv_onchain")


def stage_v2():
    data, sets, folds, wf_cfg, _, rmap = load_ctx("features_onchain_v2.yaml", ("Flows",))
    out = RES_DIR / "v2_no_flows"
    # Tái sử dụng ohlcv từ v1_no_flows (cùng 10 đặc trưng OHLCV)
    oh_src = RES_DIR / "v1_no_flows" / "predictions" / "b5t_ohlcv.csv"
    if not oh_src.exists():
        run_b5t_config(data, sets["ohlcv"], folds, wf_cfg, rmap, RES_DIR / "v1_no_flows", "ohlcv")
    write_csv(read_csv_dated(oh_src), out / "predictions" / "b5t_ohlcv.csv")
    run_b5t_config(data, sets["ohlcv_onchain"], folds, wf_cfg, rmap, out, "ohlcv_onchain")
    # Chạy thêm B5 cũ trên v2_no_flows để so trước/sau tuning trên dữ liệu đã lọc EDA
    run_b5_old_config(data, sets["ohlcv_onchain"], folds, rmap, out, "ohlcv_onchain")


def stage_flows():
    data, sets, folds, wf_cfg, _, rmap = load_ctx("features_onchain.yaml", ())
    out = RES_DIR / "v1_with_flows"
    oh_src = RES_DIR / "v1_no_flows" / "predictions" / "b5t_ohlcv.csv"
    if not oh_src.exists():
        run_b5t_config(data, sets["ohlcv"], folds, wf_cfg, rmap, RES_DIR / "v1_no_flows", "ohlcv")
    write_csv(read_csv_dated(oh_src), out / "predictions" / "b5t_ohlcv.csv")
    run_b5t_config(data, sets["ohlcv_onchain"], folds, wf_cfg, rmap, out, "ohlcv_onchain")


def stage_ablation():
    oh_src = RES_DIR / "v1_no_flows" / "predictions" / "b5t_ohlcv.csv"
    if not oh_src.exists():
        raise FileNotFoundError("Cần chạy --stage main trước để có b5t_ohlcv.csv.")
    oh_df = read_csv_dated(oh_src)
    for cfg_name, drop_g in ABLATION_CONFIGS.items():
        data, sets, folds, wf_cfg, _, rmap = load_ctx("features_onchain.yaml", tuple(drop_g))
        out = RES_DIR / "ablation" / cfg_name
        write_csv(oh_df, out / "predictions" / "b5t_ohlcv.csv")
        run_b5t_config(data, sets["ohlcv_onchain"], folds, wf_cfg, rmap, out, "ohlcv_onchain")


def _run_attribution_subprocess(data, folds, feature_cols, groups_map, tune_log_df, fixed_params, seeds, ref_preds):
    from model_lstm_tuned import run_lstm_attribution

    return run_lstm_attribution(
        data,
        folds,
        feature_cols,
        groups_map,
        tune_log_df,
        fixed_params=fixed_params,
        seeds=tuple(seeds),
        ref_preds=ref_preds,
        steps=64,
        max_workers=8,
    )


def stage_attribution():
    cfg = load_config("models/b5t.yaml")
    ctx = multiprocessing.get_context("spawn")
    for tag, fe_yaml, folder in [
        ("v1_no_flows", "features_onchain.yaml", RES_DIR / "v1_no_flows"),
        ("v2_no_flows", "features_onchain_v2.yaml", RES_DIR / "v2_no_flows"),
    ]:
        data, sets, folds, _, fe_cfg, rmap = load_ctx(fe_yaml, ("Flows",))
        fg = feature_groups(**fe_cfg)
        groups_map = {"OHLCV": list(FEATURES_10)}
        for g in ("Activity", "Mining", "Valuation"):
            if g in fg:
                groups_map[g] = list(fg[g])

        ref_preds = read_csv_dated(folder / "predictions" / "b5t_ohlcv_onchain.csv")
        tune_log = pd.read_csv(folder / "log" / "b5t_tune_log_ohlcv_onchain.csv")
        t0 = time.time()
        print(f"\n==> Attribution (Integrated Gradients + Occlusion) cho {tag}...", flush=True)
        with ProcessPoolExecutor(1, mp_context=ctx) as pool:
            att = pool.submit(
                _run_attribution_subprocess,
                data,
                folds,
                sets["ohlcv_onchain"],
                groups_map,
                tune_log,
                cfg["params"],
                cfg["seeds"],
                ref_preds,
            ).result()

        att_dir = folder / "attribution"
        att_dir.mkdir(parents=True, exist_ok=True)
        write_csv(att["ig_abs_day"], att_dir / "ig_abs_day.csv")
        write_csv(att["ig_signed_day"], att_dir / "ig_signed_day.csv")
        write_csv(att["lag_profile"], att_dir / "lag_profile.csv")
        for g_name, odf in att["occlusion_preds"].items():
            write_csv(attach_regime(odf, rmap), att_dir / f"occlusion_{g_name}.csv")
        meta = {
            "tag": tag,
            "max_repro_diff": float(att["max_repro_diff"]),
            "max_completeness_err": float(att["max_completeness_err"]),
            "n_days": int(len(att["rebuilt_preds"])),
            "groups": groups_map,
        }
        (att_dir / "attribution_meta.json").write_text(json.dumps(meta, indent=2))
        print(
            f"    {tag} xong sau {time.time() - t0:.1f}s | "
            f"max_repro_diff={meta['max_repro_diff']:.3e}, max_comp_err={meta['max_completeness_err']:.3e}",
            flush=True,
        )
        assert meta["max_repro_diff"] < 1e-4, f"Attribution repro diff quá lớn: {meta['max_repro_diff']}"
        assert meta["max_completeness_err"] < 1e-4, f"Attribution IG error quá lớn: {meta['max_completeness_err']}"


def _run_seed_audit_b5t_subprocess(data, feature_cols, folds, cfg, wf_cfg, fixed_params_by_fold, seeds):
    from model_lstm_tuned import run_lstm_tuned

    _, seed_dfs, _ = run_lstm_tuned(
        data,
        folds,
        list(feature_cols),
        param_grid=None,
        fixed_params=cfg.get("params") or {},
        seeds=tuple(seeds),
        retune_every=int(wf_cfg.get("retune_every", 6)),
        inner_splits=int(wf_cfg.get("inner_splits", 5)),
        gap_days=int(wf_cfg.get("gap_days", 1)),
        max_workers=8,
        fixed_params_by_fold=fixed_params_by_fold,
        verbose=False,
    )
    return seed_dfs


def stage_seeds():
    """So sánh độ nhạy 5 seed [0..4] giữa B5 (cũ) và B5t (mới) trên ohlcv và v1_no_flows."""
    from model_lstm_tuned import params_map_from_tune_log

    data, sets, folds, wf_cfg, _, rmap = load_ctx("features_onchain.yaml", ("Flows",))
    b5_cfg = load_config("models/b5.yaml")
    b5t_cfg = load_config("models/b5t.yaml")
    seeds = [0, 1, 2, 3, 4]
    out_dir = RES_DIR / "seed_stability"
    out_dir.mkdir(parents=True, exist_ok=True)
    ctx = multiprocessing.get_context("spawn")

    for config_label in ("ohlcv", "ohlcv_onchain"):
        cols = sets[config_label]
        t0 = time.time()
        print(f"\n==> Seed stability [b5 vs b5t | {config_label}] seeds={seeds}...", flush=True)

        # B5 cũ: 5 seeds
        with ProcessPoolExecutor(len(seeds), mp_context=ctx) as pool:
            jobs = [pool.submit(_run_b5_old_single_seed, data, list(cols), folds, s, b5_cfg["params"]) for s in seeds]
            old_runs = [j.result() for j in jobs]
        for s, df in zip(seeds, old_runs):
            write_csv(attach_regime(df, rmap), out_dir / f"b5_s{s}_{config_label}.csv")

        # B5t mới: dùng đúng params theo từng fold đã tune ở v1_no_flows
        tlog = pd.read_csv(RES_DIR / "v1_no_flows" / "log" / f"b5t_tune_log_{config_label}.csv")
        pmap = params_map_from_tune_log(tlog, folds)
        with ProcessPoolExecutor(1, mp_context=ctx) as pool:
            new_runs = pool.submit(
                _run_seed_audit_b5t_subprocess, data, list(cols), folds, b5t_cfg, wf_cfg, pmap, seeds
            ).result()
        for s, df in new_runs.items():
            write_csv(attach_regime(df, rmap), out_dir / f"b5t_s{s}_{config_label}.csv")

        print(f"    Xong seed stability {config_label} sau {time.time() - t0:.1f}s", flush=True)


def stage_tables():
    import b5_tables_report as tr

    tr.build_all_tables()


def stage_report():
    import b5_tables_report as tr

    tr.make_figures_and_report()


def stage_test():
    import b5_tables_report as tr

    # Kiểm tải dữ liệu thật không NaN ở vùng warm-up
    data, sets, folds, _, fe_cfg, rmap = load_ctx("features_onchain.yaml", ("Flows",))
    assert len(sets["ohlcv"]) == 10 and len(sets["ohlcv_onchain"]) == 37
    assert len(folds) == 82
    assert rmap is not None and len(rmap) >= 2434
    n_nan = int(data.loc[data[DATE] >= folds[0].train_start - pd.Timedelta(days=35), sets["ohlcv_onchain"]].isna().sum().sum())
    assert n_nan == 0, f"Có {n_nan} ô NaN trước hoặc trong cửa sổ train fold 0"
    tr._tests()
    print("Tất cả test run_b5_eval đều PASS")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--stage",
        required=True,
        choices=["test", "main", "v2", "flows", "ablation", "attribution", "seeds", "tables", "report", "all"],
    )
    args = ap.parse_args(argv)
    if args.stage == "test":
        stage_test()
    elif args.stage == "main":
        stage_main()
    elif args.stage == "v2":
        stage_v2()
    elif args.stage == "flows":
        stage_flows()
    elif args.stage == "ablation":
        stage_ablation()
    elif args.stage == "attribution":
        stage_attribution()
    elif args.stage == "seeds":
        stage_seeds()
    elif args.stage == "tables":
        stage_tables()
    elif args.stage == "report":
        stage_report()
    elif args.stage == "all":
        stage_test()
        stage_main()
        stage_v2()
        stage_flows()
        stage_ablation()
        stage_attribution()
        stage_seeds()
        stage_tables()
        stage_report()
    return 0


if __name__ == "__main__":
    sys.exit(main())
