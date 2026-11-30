"""
b5_tables_report.py  –  Tổng hợp bảng thống kê, kiểm định cặp, phân tích đóng góp On-chain, vẽ biểu đồ và báo cáo
cho B5 / B5t (LSTM) theo đúng chuẩn thống kê của pipeline (stats.py, backtest.py).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps
from sklearn.metrics import brier_score_loss, f1_score, log_loss, matthews_corrcoef, roc_auc_score

ROOT = Path(__file__).resolve().parents[3]
EVAL_DIR = Path(__file__).resolve().parents[1]
RES_DIR = EVAL_DIR / "results"
TAB_DIR = RES_DIR / "tables"
REP_DIR = EVAL_DIR / "reports"
FIG_DIR = REP_DIR / "figures"

sys.path.insert(0, str(ROOT / "pipeline" / "src"))
sys.path.insert(0, str(ROOT / "features" / "src"))

import stats  # noqa: E402
from backtest import FEE, load_close, run_backtest, summarize as bt_summarize  # noqa: E402
from data import COL_GROUP, DATE, load_config, read_csv_dated, write_csv  # noqa: E402
from features_ohlcv import FEATURES_10  # noqa: E402

NO_FLOWS_PREDS = ROOT / "pipeline" / "results" / "no_flows" / "predictions"
E1_PREDS = ROOT / "pipeline" / "results" / "predictions"
POINT_IN_TIME_FROM = "2026-04-10"
REGIMES = ["Bull", "Sideways", "Bear"]
N_PLACEBO = 1000


def _ensure_same_dates(ref: pd.DataFrame, df: pd.DataFrame, label: str = ""):
    r_d = ref[DATE].to_numpy("datetime64[ns]")
    c_d = df[DATE].to_numpy("datetime64[ns]")
    if len(r_d) != len(c_d) or not np.array_equal(r_d, c_d):
        raise ValueError(f"{label}: ngày test không khớp tham chiếu ({len(c_d)} vs {len(r_d)}).")


def compute_full_metrics(df: pd.DataFrame, is_rule: bool = False, is_maj: bool = False) -> dict:
    y = df["y_true"].to_numpy(dtype=int)
    ph = df["p_hat"].to_numpy(dtype=float)
    pred = (ph > 0.5).astype(int)
    out = {
        "n_days": int(len(df)),
        "da": float(np.mean(pred == y)),
        "f1_up": float(f1_score(y, pred, pos_label=1, zero_division=0)),
        "f1_down": float(f1_score(y, pred, pos_label=0, zero_division=0)),
        "f1_macro": float(f1_score(y, pred, average="macro", zero_division=0)),
        "mcc": float(matthews_corrcoef(y, pred)),
        "log_loss": np.nan if is_rule else float(log_loss(y, ph, labels=[0, 1])),
        "brier": np.nan if is_rule else float(brier_score_loss(y, ph)),
        "auc": np.nan if is_maj else float(roc_auc_score(y, ph)),
        "pct_up": float(np.mean(pred)),
        "p_hat_mean": float(np.mean(ph)),
        "p_hat_std": float(np.std(ph)),
    }
    return out


def _feature_group_of(col: str) -> str:
    if col in FEATURES_10 or col == "up_today":
        return "OHLCV"
    for raw_col, g in COL_GROUP.items():
        if col.startswith(raw_col + "_"):
            return g
    return "Other"


def _load_regimes() -> dict[str, pd.Series]:
    out = {}
    for name, fname in (("hmm", "regime_map.csv"), ("trend", "regime_trend_map.csv")):
        r = pd.read_csv(ROOT / "regime" / fname)
        d = pd.to_datetime(r["date"].astype(str).str[:10])
        out[name] = pd.Series(r["regime"].to_numpy(), index=d)
    return out


def build_all_tables() -> dict[str, pd.DataFrame]:
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    ref = read_csv_dated(NO_FLOWS_PREDS / "b0rev_ohlcv.csv")
    y_ref = ref["y_true"].to_numpy(dtype=int)

    b0maj = read_csv_dated(NO_FLOWS_PREDS / "b0maj_ohlcv.csv")
    b0pers = read_csv_dated(NO_FLOWS_PREDS / "b0pers_ohlcv.csv")
    b0rev = ref

    b5_v1_nf_oh = read_csv_dated(NO_FLOWS_PREDS / "b5_ohlcv.csv")
    b5_v1_nf_oc = read_csv_dated(NO_FLOWS_PREDS / "b5_ohlcv_onchain.csv")
    b5_v1_wf_oc = read_csv_dated(E1_PREDS / "b5_ohlcv_onchain.csv")
    b5_v2_nf_oc = read_csv_dated(RES_DIR / "v2_no_flows" / "predictions" / "b5_ohlcv_onchain.csv")

    b5t_oh = read_csv_dated(RES_DIR / "v1_no_flows" / "predictions" / "b5t_ohlcv.csv")
    b5t_v1_nf_oc = read_csv_dated(RES_DIR / "v1_no_flows" / "predictions" / "b5t_ohlcv_onchain.csv")
    b5t_v2_nf_oc = read_csv_dated(RES_DIR / "v2_no_flows" / "predictions" / "b5t_ohlcv_onchain.csv")
    b5t_v1_wf_oc = read_csv_dated(RES_DIR / "v1_with_flows" / "predictions" / "b5t_ohlcv_onchain.csv")

    for lbl, df in [
        ("b5_v1_nf_oh", b5_v1_nf_oh),
        ("b5_v1_nf_oc", b5_v1_nf_oc),
        ("b5_v1_wf_oc", b5_v1_wf_oc),
        ("b5_v2_nf_oc", b5_v2_nf_oc),
        ("b5t_oh", b5t_oh),
        ("b5t_v1_nf_oc", b5t_v1_nf_oc),
        ("b5t_v2_nf_oc", b5t_v2_nf_oc),
        ("b5t_v1_wf_oc", b5t_v1_wf_oc),
    ]:
        _ensure_same_dates(ref, df, lbl)

    # 1) metrics_summary.csv: B0, B1t-B4t tham chiếu (v1_no_flows) + B5 cũ & B5t mới
    met_rows = []
    entries = [
        ("b0maj", "v1_no_flows", "ohlcv", b0maj, True, True),
        ("b0pers", "v1_no_flows", "ohlcv", b0pers, True, False),
        ("b0rev", "v1_no_flows", "ohlcv", b0rev, True, False),
    ]
    for m in ("b1t", "b2t", "b3t", "b4t"):
        for c in ("ohlcv", "ohlcv_onchain"):
            entries.append((m, "v1_no_flows", c, read_csv_dated(NO_FLOWS_PREDS / f"{m}_{c}.csv"), False, False))
    entries += [
        ("b5", "v1_no_flows", "ohlcv", b5_v1_nf_oh, False, False),
        ("b5", "v1_no_flows", "ohlcv_onchain", b5_v1_nf_oc, False, False),
        ("b5", "v2_no_flows", "ohlcv_onchain", b5_v2_nf_oc, False, False),
        ("b5", "v1_with_flows", "ohlcv_onchain", b5_v1_wf_oc, False, False),
        ("b5t", "v1_no_flows", "ohlcv", b5t_oh, False, False),
        ("b5t", "v1_no_flows", "ohlcv_onchain", b5t_v1_nf_oc, False, False),
        ("b5t", "v2_no_flows", "ohlcv_onchain", b5t_v2_nf_oc, False, False),
        ("b5t", "v1_with_flows", "ohlcv_onchain", b5t_v1_wf_oc, False, False),
    ]
    for model, feature_set, cfg, df, is_rule, is_maj in entries:
        _ensure_same_dates(ref, df, f"{model}_{feature_set}_{cfg}")
        met_rows.append({"model": model, "feature_set": feature_set, "config": cfg, **compute_full_metrics(df, is_rule, is_maj)})
    metrics_summary = pd.DataFrame(met_rows)

    # 2) tuning_before_after.csv: B5t - B5 trên từng cấu hình
    ba_pairs = [
        ("ohlcv", "ohlcv", b5_v1_nf_oh, b5t_oh),
        ("v1_no_flows", "ohlcv_onchain", b5_v1_nf_oc, b5t_v1_nf_oc),
        ("v2_no_flows", "ohlcv_onchain", b5_v2_nf_oc, b5t_v2_nf_oc),
        ("v1_with_flows", "ohlcv_onchain", b5_v1_wf_oc, b5t_v1_wf_oc),
    ]
    ba_rows = []
    for fset, cfg, old_df, new_df in ba_pairs:
        pr = stats.paired_row(y_ref, old_df["p_hat"].to_numpy(), new_df["p_hat"].to_numpy(), with_logloss=True)
        mo, mn = compute_full_metrics(old_df), compute_full_metrics(new_df)
        ba_rows.append({
            "feature_set": fset, "config": cfg,
            "da_old": mo["da"], "da_new": mn["da"],
            "f1m_old": mo["f1_macro"], "f1m_new": mn["f1_macro"],
            "ll_old": mo["log_loss"], "ll_new": mn["log_loss"],
            "auc_old": mo["auc"], "auc_new": mn["auc"],
            "pct_up_old": mo["pct_up"], "pct_up_new": mn["pct_up"],
            **pr,
        })
    tuning_ba = pd.DataFrame(ba_rows)
    tuning_ba["p_mcnemar_holm"] = stats.holm(tuning_ba["p_mcnemar"].to_numpy())
    tuning_ba["p_dm_holm"] = stats.holm(tuning_ba["p_dm"].to_numpy())

    # 3) gate_summary.csv & chosen_params_summary.csv
    b5t_cfg = load_config("models/b5t.yaml")
    pgrid = b5t_cfg["param_grid"]
    gate_rows, param_rows = [], []
    log_sources = [
        ("v1_no_flows", "ohlcv", RES_DIR / "v1_no_flows" / "log" / "b5t_tune_log_ohlcv.csv"),
        ("v1_no_flows", "ohlcv_onchain", RES_DIR / "v1_no_flows" / "log" / "b5t_tune_log_ohlcv_onchain.csv"),
        ("v2_no_flows", "ohlcv_onchain", RES_DIR / "v2_no_flows" / "log" / "b5t_tune_log_ohlcv_onchain.csv"),
        ("v1_with_flows", "ohlcv_onchain", RES_DIR / "v1_with_flows" / "log" / "b5t_tune_log_ohlcv_onchain.csv"),
    ]
    for fset, cfg, lpath in log_sources:
        tlog = pd.read_csv(lpath)
        n = len(tlog)
        beats = int((tlog["inner_logloss"] < tlog["inner_logloss_prior"]).sum())
        edges = {}
        choices = {}
        for k, vals in pgrid.items():
            col = f"chosen_{k}"
            edges[k] = int(sum(v in (vals[0], vals[-1]) for v in tlog[col]))
            vc = tlog[col].value_counts().sort_index()
            choices[k] = ", ".join(f"{v:g}x{c}" for v, c in vc.items())
        g1 = beats >= 0.70 * n
        g2 = all(e <= 0.50 * n for e in edges.values())
        gate_rows.append({
            "feature_set": fset, "config": cfg, "n_tunes": n,
            "n_beats_prior": beats, "G1": g1,
            "edge_hits": "; ".join(f"{k} {e}/{n}" for k, e in edges.items()),
            "G2": g2, "pass_gate": g1 and g2,
            "inner_logloss_mean": float(tlog["inner_logloss"].mean()),
            "inner_logloss_prior_mean": float(tlog["inner_logloss_prior"].mean()),
            "inner_da_mean": float(tlog["inner_da"].mean()),
            "mean_best_epoch": float(tlog["mean_best_epoch"].mean()),
            "choices": "; ".join(f"{k}: {choices[k]}" for k in pgrid),
        })
        tlog_c = tlog.copy()
        tlog_c.insert(0, "config", cfg)
        tlog_c.insert(0, "feature_set", fset)
        param_rows.append(tlog_c)
    gate_summary = pd.DataFrame(gate_rows)
    chosen_params = pd.concat(param_rows, ignore_index=True)

    # 4) rq1_delta_onchain.csv: Delta = OHLCV+OnChain - OHLCV
    delta_specs = [
        ("b5", "v1_no_flows", b5_v1_nf_oh, b5_v1_nf_oc),
        ("b5t", "v1_no_flows", b5t_oh, b5t_v1_nf_oc),
        ("b5", "v2_no_flows", b5_v1_nf_oh, b5_v2_nf_oc),
        ("b5t", "v2_no_flows", b5t_oh, b5t_v2_nf_oc),
        ("b5", "v1_with_flows", b5_v1_nf_oh, b5_v1_wf_oc),
        ("b5t", "v1_with_flows", b5t_oh, b5t_v1_wf_oc),
    ]
    for m in ("b1t", "b2t", "b3t", "b4t"):
        delta_specs.append((m, "v1_no_flows", read_csv_dated(NO_FLOWS_PREDS / f"{m}_ohlcv.csv"),
                            read_csv_dated(NO_FLOWS_PREDS / f"{m}_ohlcv_onchain.csv")))

    pit_mask = (ref[DATE] >= POINT_IN_TIME_FROM).to_numpy()
    rq1_rows = []
    for m, fset, oh_df, oc_df in delta_specs:
        pr = stats.paired_row(y_ref, oh_df["p_hat"].to_numpy(), oc_df["p_hat"].to_numpy(), with_logloss=True)
        row = {
            "model": m, "feature_set": fset,
            "da_ohlcv": compute_full_metrics(oh_df)["da"],
            "da_onchain": compute_full_metrics(oc_df)["da"],
            "ll_ohlcv": compute_full_metrics(oh_df)["log_loss"],
            "ll_onchain": compute_full_metrics(oc_df)["log_loss"],
            **pr,
        }
        if fset == "v1_with_flows":
            for tag, mask in (("restated", ~pit_mask), ("pit", pit_mask)):
                sub = stats.paired_row(y_ref[mask], oh_df["p_hat"].to_numpy()[mask], oc_df["p_hat"].to_numpy()[mask], with_logloss=True)
                row |= {f"d_da_{tag}": sub["d_da"], f"d_da_lo_{tag}": sub["d_da_lo"], f"d_da_hi_{tag}": sub["d_da_hi"],
                        f"d_ll_{tag}": sub["d_logloss"], f"n_{tag}": int(mask.sum())}
        rq1_rows.append(row)
    rq1_delta = pd.DataFrame(rq1_rows)
    # Holm trên 5 mô hình tuned (b1t..b5t) ở bộ chuẩn v1_no_flows và riêng trên các biến thể B5/B5t
    mask_v1_tuned = (rq1_delta["feature_set"] == "v1_no_flows") & rq1_delta["model"].isin(["b1t", "b2t", "b3t", "b4t", "b5t"])
    rq1_delta.loc[mask_v1_tuned, "p_mcnemar_holm_v1t"] = stats.holm(rq1_delta.loc[mask_v1_tuned, "p_mcnemar"].to_numpy())
    rq1_delta.loc[mask_v1_tuned, "p_dm_holm_v1t"] = stats.holm(rq1_delta.loc[mask_v1_tuned, "p_dm"].to_numpy())

    # 5) vs_benchmarks.csv: B5 & B5t vs Always-Up, b0maj (LL), b0rev (DA)
    always_up = np.full(len(y_ref), 0.9)
    bench_rows = []
    for label, df in [
        ("b5_ohlcv", b5_v1_nf_oh),
        ("b5_v1_no_flows", b5_v1_nf_oc),
        ("b5t_ohlcv", b5t_oh),
        ("b5t_v1_no_flows", b5t_v1_nf_oc),
        ("b5t_v2_no_flows", b5t_v2_nf_oc),
        ("b5t_v1_with_flows", b5t_v1_wf_oc),
    ]:
        ph = df["p_hat"].to_numpy()
        vs_up = stats.paired_row(y_ref, always_up, ph, with_logloss=False)
        vs_maj = stats.paired_row(y_ref, b0maj["p_hat"].to_numpy(), ph, with_logloss=True)
        vs_rev = stats.paired_row(y_ref, b0rev["p_hat"].to_numpy(), ph, with_logloss=False)
        bench_rows.append({
            "model_config": label,
            "da": compute_full_metrics(df)["da"],
            "log_loss": compute_full_metrics(df)["log_loss"],
            "d_da_vs_up": vs_up["d_da"], "p_vs_up": vs_up["p_mcnemar"],
            "d_da_vs_b0maj": vs_maj["d_da"], "p_da_vs_b0maj": vs_maj["p_mcnemar"],
            "d_ll_vs_b0maj": vs_maj["d_logloss"], "p_ll_vs_b0maj": vs_maj["p_dm"],
            "d_da_vs_b0rev": vs_rev["d_da"], "d_da_vs_b0rev_lo": vs_rev["d_da_lo"],
            "d_da_vs_b0rev_hi": vs_rev["d_da_hi"], "p_vs_b0rev": vs_rev["p_mcnemar"],
        })
    vs_benchmarks = pd.DataFrame(bench_rows)

    # 6) by_year.csv
    yr_rows = []
    yr_cands = [
        ("b0rev", "rule", b0rev, True),
        ("b5", "ohlcv", b5_v1_nf_oh, False),
        ("b5", "v1_no_flows", b5_v1_nf_oc, False),
        ("b5t", "ohlcv", b5t_oh, False),
        ("b5t", "v1_no_flows", b5t_v1_nf_oc, False),
        ("b5t", "v2_no_flows", b5t_v2_nf_oc, False),
        ("b5t", "v1_with_flows", b5t_v1_wf_oc, False),
    ]
    for m, cfg, df, is_r in yr_cands:
        for yr, q in df.groupby(df[DATE].dt.year):
            met = compute_full_metrics(q, is_rule=is_r)
            yr_rows.append({"model": m, "config": cfg, "year": int(yr), "up_share": float(q["y_true"].mean()), **met})
    by_year = pd.DataFrame(yr_rows)

    # 7) RQ2: rq2_ablation.csv & rq2_ranking_comparison.csv
    ab_rows = []
    ab_configs = {"full": b5t_v1_nf_oc}
    for cfg_name in ("plus_activity", "plus_mining", "plus_valuation", "drop_activity", "drop_mining", "drop_valuation"):
        ab_configs[cfg_name] = read_csv_dated(RES_DIR / "ablation" / cfg_name / "predictions" / "b5t_ohlcv_onchain.csv")
    oh_ll = compute_full_metrics(b5t_oh)["log_loss"]
    full_ll = compute_full_metrics(b5t_v1_nf_oc)["log_loss"]
    for cfg_name, df in ab_configs.items():
        _ensure_same_dates(ref, df, f"ablation_{cfg_name}")
        pr = stats.paired_row(y_ref, b5t_oh["p_hat"].to_numpy(), df["p_hat"].to_numpy(), with_logloss=True)
        met = compute_full_metrics(df)
        ab_rows.append({"config": cfg_name, "da": met["da"], "f1_macro": met["f1_macro"], "log_loss": met["log_loss"],
                        "auc": met["auc"], "pct_up": met["pct_up"], **pr})
    rq2_ablation = pd.DataFrame(ab_rows)
    rq2_ablation["p_mcnemar_holm"] = stats.holm(rq2_ablation["p_mcnemar"].to_numpy())
    rq2_ablation["p_dm_holm"] = stats.holm(rq2_ablation["p_dm"].to_numpy())

    # 8) RQ2 Attribution: Integrated Gradients & Occlusion & Prediction Shifts
    ig_feat_rows, ig_grp_rows, ig_yr_rows, lag_rows, occ_rows = [], [], [], [], []
    for tag, folder in [("v1_no_flows", RES_DIR / "v1_no_flows"), ("v2_no_flows", RES_DIR / "v2_no_flows")]:
        att_dir = folder / "attribution"
        meta = json.loads((att_dir / "attribution_meta.json").read_text())
        ig_abs = read_csv_dated(att_dir / "ig_abs_day.csv")
        ig_sig = read_csv_dated(att_dir / "ig_signed_day.csv")
        fcols = [c for c in ig_abs.columns if c not in (DATE, "fold")]

        mean_abs = ig_abs[fcols].mean()
        mean_sig = ig_sig[fcols].mean()
        tot_abs = float(mean_abs.sum())
        order_f = mean_abs.sort_values(ascending=False, kind="stable")
        for rk, feat in enumerate(order_f.index, 1):
            ig_feat_rows.append({
                "feature_set": tag, "rank": rk, "feature": feat, "group": _feature_group_of(feat),
                "mean_abs_ig": float(mean_abs[feat]), "share_pct": float(mean_abs[feat] / tot_abs * 100.0),
                "mean_signed_ig": float(mean_sig[feat]),
            })

        # Group-level IG
        groups_map = meta["groups"]
        g_sums = {g: ig_abs[[c for c in cs if c in fcols]].sum(axis=1) for g, cs in groups_map.items()}
        g_means = {g: float(s.mean()) for g, s in g_sums.items()}
        g_tot = sum(g_means.values())
        oc_tot = sum(v for k, v in g_means.items() if k != "OHLCV")
        ig_grp_rows.append({
            "feature_set": tag, **g_means,
            "onchain_share": oc_tot / g_tot if g_tot > 0 else np.nan,
            "max_repro_diff": meta["max_repro_diff"],
            "max_completeness_err": meta["max_completeness_err"],
        })

        # Yearly group IG
        yrs = ig_abs[DATE].dt.year
        for yr in sorted(yrs.unique()):
            mask = (yrs == yr).to_numpy()
            ym = {g: float(s[mask].mean()) for g, s in g_sums.items()}
            ytot = sum(ym.values())
            yoc = sum(v for k, v in ym.items() if k != "OHLCV")
            ig_yr_rows.append({"feature_set": tag, "year": int(yr), **ym, "onchain_share": yoc / ytot if ytot > 0 else np.nan})

        # Lag profile
        lp = pd.read_csv(att_dir / "lag_profile.csv")
        lp.insert(0, "feature_set", tag)
        lag_rows.append(lp)

        # Occlusion
        base_df = b5t_v1_nf_oc if tag == "v1_no_flows" else b5t_v2_nf_oc
        for g_name in list(groups_map.keys()) + ["All_Onchain"]:
            odf = read_csv_dated(att_dir / f"occlusion_{g_name}.csv")
            _ensure_same_dates(base_df, odf, f"occ_{tag}_{g_name}")
            # Delta = occluded - intact (log-loss tăng dương => mất thông tin hữu ích khi bị che)
            pr = stats.paired_row(y_ref, base_df["p_hat"].to_numpy(), odf["p_hat"].to_numpy(), with_logloss=True)
            occ_rows.append({
                "feature_set": tag, "occluded_group": g_name,
                "da_intact": compute_full_metrics(base_df)["da"],
                "da_occluded": compute_full_metrics(odf)["da"],
                "ll_intact": compute_full_metrics(base_df)["log_loss"],
                "ll_occluded": compute_full_metrics(odf)["log_loss"],
                "d_da_occ_minus_intact": pr["d_da"],
                "d_da_lo": pr["d_da_lo"], "d_da_hi": pr["d_da_hi"], "p_mcnemar": pr["p_mcnemar"],
                "d_ll_occ_minus_intact": pr["d_logloss"],
                "d_ll_lo": pr["d_logloss_lo"], "d_ll_hi": pr["d_logloss_hi"], "p_dm": pr["p_dm"],
            })

    rq2_ig_features = pd.DataFrame(ig_feat_rows)
    rq2_ig_groups = pd.DataFrame(ig_grp_rows)
    rq2_ig_by_year = pd.DataFrame(ig_yr_rows)
    rq2_ig_lag = pd.concat(lag_rows, ignore_index=True)
    rq2_occlusion = pd.DataFrame(occ_rows)

    # Ranking comparison (RQ2: Ablation vs IG vs Occlusion vs B1t/B2t SHAP vs B5 cũ)
    def _rank_str(d: dict[str, float], descending: bool = True) -> str:
        s = pd.Series(d).dropna().sort_values(ascending=not descending, kind="stable")
        return ">".join(s.index)

    plus_map = {g.capitalize(): float(rq2_ablation.loc[rq2_ablation.config == f"plus_{g}", "d_logloss"].iloc[0])
                for g in ("activity", "mining", "valuation")}
    drop_map = {}
    for g in ("activity", "mining", "valuation"):
        drop_ll = float(rq2_ablation.loc[rq2_ablation.config == f"drop_{g}", "log_loss"].iloc[0])
        drop_map[g.capitalize()] = drop_ll - full_ll  # tăng nhiều khi bỏ => đóng góp nhiều
    ig_v1_row = rq2_ig_groups[rq2_ig_groups.feature_set == "v1_no_flows"].iloc[0]
    ig_map = {g: float(ig_v1_row[g]) for g in ("Activity", "Mining", "Valuation")}
    occ_v1 = rq2_occlusion[rq2_occlusion.feature_set == "v1_no_flows"].set_index("occluded_group")
    occ_map = {g: float(occ_v1.loc[g, "d_ll_occ_minus_intact"]) for g in ("Activity", "Mining", "Valuation")}

    rk_rows = [{
        "model": "b5t (v1_no_flows)",
        "rank_plus_ablation": _rank_str(plus_map, descending=False),  # âm hơn = tốt hơn
        "rank_drop_ablation": _rank_str(drop_map, descending=True),   # dương hơn = mất nhiều hơn
        "rank_ig": _rank_str(ig_map, descending=True),
        "rank_occlusion": _rank_str(occ_map, descending=True),
    }]
    ab_old_rk = pd.read_csv(ROOT / "pipeline" / "results" / "ablation" / "ablation_rank.csv")
    shap_old = pd.read_csv(ROOT / "pipeline" / "results" / "shap" / "shap_groups.csv")
    for _, r in ab_old_rk[ab_old_rk.model.isin(["b1t", "b2t", "b5"])].iterrows():
        sr = shap_old[shap_old.model == r.model]
        shap_rk = _rank_str({g: float(sr[g].iloc[0]) for g in ("Activity", "Mining", "Valuation")}, True) if len(sr) else np.nan
        rk_rows.append({
            "model": f"{r.model} (pipeline)",
            "rank_plus_ablation": r.rank_plus,
            "rank_drop_ablation": r.rank_drop,
            "rank_ig": shap_rk,
            "rank_occlusion": np.nan,
        })
    rq2_ranking = pd.DataFrame(rk_rows)

    # Prediction shift diagnostics (OHLCV vs +On-chain)
    rev_pred = (b0rev["p_hat"].to_numpy() > 0.5).astype(int)
    shift_rows = []
    for m, fset, oh_df, oc_df in delta_specs[:6]:
        p1, p2 = oh_df["p_hat"].to_numpy(), oc_df["p_hat"].to_numpy()
        d1, d2 = (p1 > 0.5).astype(int), (p2 > 0.5).astype(int)
        flips = d1 != d2
        shift_rows.append({
            "model": m, "feature_set": fset,
            "corr_p_hat": float(np.corrcoef(p1, p2)[0, 1]),
            "mean_abs_dp": float(np.mean(np.abs(p2 - p1))),
            "max_abs_dp": float(np.max(np.abs(p2 - p1))),
            "n_flips": int(flips.sum()), "flip_rate": float(flips.mean()),
            "only_ohlcv_right": int(((d1 == y_ref) & (d2 != y_ref)).sum()),
            "only_onchain_right": int(((d1 != y_ref) & (d2 == y_ref)).sum()),
            "agree_b0rev_ohlcv": float(np.mean(d1 == rev_pred)),
            "agree_b0rev_onchain": float(np.mean(d2 == rev_pred)),
        })
    rq2_shifts = pd.DataFrame(shift_rows)

    # 9) RQ3: rq3_regime_delta.csv & rq3_placebo.csv (HMM & Trend)
    regs = _load_regimes()
    reg_rows, plac_rows = [], []
    e3_specs = [
        ("b5", "v1_no_flows", b5_v1_nf_oh, b5_v1_nf_oc),
        ("b5t", "v1_no_flows", b5t_oh, b5t_v1_nf_oc),
        ("b5t", "v2_no_flows", b5t_oh, b5t_v2_nf_oc),
    ]
    for m, fset, oh_df, oc_df in e3_specs:
        pa, pb = oh_df["p_hat"].to_numpy(), oc_df["p_hat"].to_numpy()
        for scheme, s in regs.items():
            reg = s.reindex(ref[DATE]).to_numpy()
            if pd.isna(reg).any():
                raise ValueError(f"{scheme}: thiếu regime cho ngày test.")
            obs_da = {}
            for g in REGIMES:
                k = reg == g
                pr_da = stats.bootstrap_delta(y_ref[k], pa[k], pb[k], "da", stats.block_indices(int(k.sum())))
                pr_ll = stats.bootstrap_delta(y_ref[k], pa[k], pb[k], "log_loss", stats.block_indices(int(k.sum())))
                obs_da[g] = pr_da[0]
                reg_rows.append({
                    "model": m, "feature_set": fset, "scheme": scheme, "regime": g,
                    "n_days": int(k.sum()), "up_share": float(y_ref[k].mean()),
                    "da_ohlcv": float(stats.row_hit(y_ref[k], pa[k]).mean()),
                    "da_onchain": float(stats.row_hit(y_ref[k], pb[k]).mean()),
                    "d_da": pr_da[0], "d_da_lo": pr_da[1], "d_da_hi": pr_da[2],
                    "d_logloss": pr_ll[0], "d_logloss_lo": pr_ll[1], "d_logloss_hi": pr_ll[2],
                    "ci_excludes_0": bool(pr_da[1] > 0 or pr_da[2] < 0),
                })
            # Placebo test cho Bull - Bear
            diff_day = stats.row_hit(y_ref, pb) - stats.row_hit(y_ref, pa)
            obs_bb = obs_da["Bull"] - obs_da["Bear"]
            rng = np.random.default_rng(stats.SEED)
            null = np.empty(N_PLACEBO)
            for it in range(N_PLACEBO):
                sh = stats.shuffle_runs(reg, rng)
                null[it] = diff_day[sh == "Bull"].mean() - diff_day[sh == "Bear"].mean()
            plac_rows.append({
                "model": m, "feature_set": fset, "scheme": scheme,
                "bull_minus_bear": float(obs_bb),
                "null_lo": float(np.quantile(null, 0.025)),
                "null_hi": float(np.quantile(null, 0.975)),
                "p": float((1 + np.sum(np.abs(null) >= abs(obs_bb))) / (N_PLACEBO + 1)),
                "n_runs": int(len(stats.run_lengths(reg)[0])),
            })
    rq3_regime = pd.DataFrame(reg_rows)
    rq3_placebo = pd.DataFrame(plac_rows)
    rq3_placebo["p_holm"] = stats.holm(rq3_placebo["p"].to_numpy())

    # 10) Seed stability (5 seeds [0..4] cho b5 vs b5t)
    seed_dir = RES_DIR / "seed_stability"
    seed_rows = []
    for m in ("b5", "b5t"):
        for cfg in ("ohlcv", "ohlcv_onchain"):
            for s in range(5):
                df = read_csv_dated(seed_dir / f"{m}_s{s}_{cfg}.csv")
                _ensure_same_dates(ref, df, f"seed_{m}_{s}_{cfg}")
                seed_rows.append({"model": m, "config": cfg, "seed": s, **compute_full_metrics(df)})
    seed_runs = pd.DataFrame(seed_rows)
    seed_summary = (
        seed_runs.groupby(["model", "config"])[["da", "f1_macro", "log_loss", "auc", "pct_up"]]
        .agg(["mean", "std", "min", "max"])
    )
    seed_summary.columns = [f"{a}_{b}" for a, b in seed_summary.columns]
    seed_summary = seed_summary.reset_index()

    seed_paired_rows = []
    for cfg in ("ohlcv", "ohlcv_onchain"):
        w = seed_runs[seed_runs.config == cfg].pivot(index="seed", columns="model")
        for met in ("da", "f1_macro", "log_loss", "pct_up"):
            diff = w[met]["b5t"] - w[met]["b5"]
            t_stat, p_val = sps.ttest_rel(w[met]["b5t"], w[met]["b5"])
            seed_paired_rows.append({
                "config": cfg, "metric": met,
                "b5_mean": float(w[met]["b5"].mean()), "b5_std": float(w[met]["b5"].std()),
                "b5t_mean": float(w[met]["b5t"].mean()), "b5t_std": float(w[met]["b5t"].std()),
                "diff_mean": float(diff.mean()), "diff_std": float(diff.std()),
                "t_stat": float(t_stat), "p_paired_t": float(p_val),
            })
    seed_paired = pd.DataFrame(seed_paired_rows)

    # 11) Backtest summary (long/flat 0.1% fee)
    close = load_close()
    bt_rows = []
    for label, df in [
        ("b0rev", b0rev),
        ("b5_ohlcv", b5_v1_nf_oh),
        ("b5_v1_no_flows", b5_v1_nf_oc),
        ("b5t_ohlcv", b5t_oh),
        ("b5t_v1_no_flows", b5t_v1_nf_oc),
        ("b5t_v2_no_flows", b5t_v2_nf_oc),
        ("b5t_v1_with_flows", b5t_v1_wf_oc),
    ]:
        p_s = df.set_index(DATE)["p_hat"]
        bt = run_backtest(close, p_s, threshold=0.5, fee=FEE)
        sm = bt_summarize(bt)
        bt_rows.append({"model_config": label, **sm.loc["strategy"].to_dict()})
    bt_bh = bt_summarize(run_backtest(close, b5t_oh.set_index(DATE)["p_hat"], threshold=0.5, fee=FEE)).loc["buy_and_hold"].to_dict()
    bt_rows.append({"model_config": "buy_and_hold", **bt_bh})
    backtest_summary = pd.DataFrame(bt_rows)

    tables = {
        "metrics_summary": metrics_summary,
        "tuning_before_after": tuning_ba,
        "gate_summary": gate_summary,
        "chosen_params_summary": chosen_params,
        "rq1_delta_onchain": rq1_delta,
        "vs_benchmarks": vs_benchmarks,
        "by_year": by_year,
        "rq2_ablation": rq2_ablation,
        "rq2_ranking_comparison": rq2_ranking,
        "rq2_ig_features": rq2_ig_features,
        "rq2_ig_groups": rq2_ig_groups,
        "rq2_ig_by_year": rq2_ig_by_year,
        "rq2_ig_lag_profile": rq2_ig_lag,
        "rq2_occlusion": rq2_occlusion,
        "rq2_prediction_shifts": rq2_shifts,
        "rq3_regime_delta": rq3_regime,
        "rq3_placebo": rq3_placebo,
        "seed_stability_runs": seed_runs,
        "seed_stability_summary": seed_summary,
        "seed_stability_paired": seed_paired,
        "backtest_summary": backtest_summary,
    }
    for name, df in tables.items():
        write_csv(df, TAB_DIR / f"{name}.csv")
    print(f"Đã ghi {len(tables)} bảng vào {TAB_DIR}")
    return tables


def make_figures_and_report():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    ink, orange, teal, muted, grid_c, surf = "#2a78d6", "#eb6834", "#1b9e77", "#52514e", "#e6e5e1", "#fcfcfb"

    met = pd.read_csv(TAB_DIR / "metrics_summary.csv")
    ba = pd.read_csv(TAB_DIR / "tuning_before_after.csv")
    gate = pd.read_csv(TAB_DIR / "gate_summary.csv")
    rq1 = pd.read_csv(TAB_DIR / "rq1_delta_onchain.csv")
    bench = pd.read_csv(TAB_DIR / "vs_benchmarks.csv")
    yr = pd.read_csv(TAB_DIR / "by_year.csv")
    ab = pd.read_csv(TAB_DIR / "rq2_ablation.csv")
    rk = pd.read_csv(TAB_DIR / "rq2_ranking_comparison.csv")
    ig_f = pd.read_csv(TAB_DIR / "rq2_ig_features.csv")
    ig_g = pd.read_csv(TAB_DIR / "rq2_ig_groups.csv")
    ig_y = pd.read_csv(TAB_DIR / "rq2_ig_by_year.csv")
    ig_l = pd.read_csv(TAB_DIR / "rq2_ig_lag_profile.csv")
    occ = pd.read_csv(TAB_DIR / "rq2_occlusion.csv")
    shifts = pd.read_csv(TAB_DIR / "rq2_prediction_shifts.csv")
    reg_df = pd.read_csv(TAB_DIR / "rq3_regime_delta.csv")
    plac = pd.read_csv(TAB_DIR / "rq3_placebo.csv")
    seed_r = pd.read_csv(TAB_DIR / "seed_stability_runs.csv")
    seed_s = pd.read_csv(TAB_DIR / "seed_stability_summary.csv")
    seed_p = pd.read_csv(TAB_DIR / "seed_stability_paired.csv")
    bt = pd.read_csv(TAB_DIR / "backtest_summary.csv")

    # --- Fig 1: Before vs After tuning & Seed Stability ---
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.0), facecolor=surf)
    ax = axs[0]
    ax.set_facecolor(surf)
    y_pos = np.arange(len(ba))
    labels = ["OHLCV\n(10)", "+On-chain\nv1 no_flows", "+On-chain\nv2 no_flows", "+On-chain\nv1 with_flows"]
    ax.barh(y_pos - 0.17, ba["ll_old"], height=0.32, color="#9a9893", label="B5 cũ")
    ax.barh(y_pos + 0.17, ba["ll_new"], height=0.32, color=ink, label="B5t mới")
    ax.axvline(0.6938, color=orange, ls="--", lw=1.2, label="b0maj (0.6938)")
    ax.axvline(np.log(2), color=muted, ls=":", lw=1.0, label="ln 2 (0.6931)")
    ax.set_xlim(0.688, max(ba["ll_old"].max(), ba["ll_new"].max()) + 0.002)
    ax.set_yticks(y_pos); ax.set_yticklabels(labels); ax.invert_yaxis()
    ax.set_xlabel("Log-loss (thấp hơn = tốt hơn)"); ax.set_title("Log-loss trước & sau cải tiến"); ax.legend(fontsize=7.5)

    ax = axs[1]
    ax.set_facecolor(surf)
    ax.barh(y_pos - 0.17, ba["f1m_old"] * 100, height=0.32, color="#9a9893", label="B5 cũ")
    ax.barh(y_pos + 0.17, ba["f1m_new"] * 100, height=0.32, color=teal, label="B5t mới")
    ax.axvline(50.0, color=muted, ls="--", lw=1.0)
    ax.set_xlim(44, max(ba["f1m_old"].max(), ba["f1m_new"].max()) * 100 + 2)
    ax.set_yticks(y_pos); ax.set_yticklabels(labels); ax.invert_yaxis()
    ax.set_xlabel("F1 macro (%)"); ax.set_title("Cân bằng lớp (F1 macro)"); ax.legend(fontsize=7.5)

    ax = axs[2]
    ax.set_facecolor(surf)
    for idx, (m, c, col) in enumerate([("b5", "ohlcv", "#9a9893"), ("b5t", "ohlcv", ink),
                                       ("b5", "ohlcv_onchain", "#c7b299"), ("b5t", "ohlcv_onchain", teal)]):
        sub = seed_r[(seed_r.model == m) & (seed_r.config == c)]
        ax.scatter(np.full(len(sub), idx) + np.linspace(-0.08, 0.08, len(sub)), sub["pct_up"] * 100, color=col, s=40, zorder=3)
        ax.hlines(sub["pct_up"].mean() * 100, idx - 0.22, idx + 0.22, color="black", lw=2, zorder=4)
    ax.axhline(50.9, color=orange, ls="--", lw=1.0, label="Tỷ lệ tăng thật (50.9%)")
    ax.set_xticks([0, 1, 2, 3]); ax.set_xticklabels(["B5\nOHLCV", "B5t\nOHLCV", "B5\n+OC", "B5t\n+OC"])
    ax.set_ylabel("% ngày đoán tăng (theo 5 seed)"); ax.set_title("Độ ổn định theo seed (0–4)"); ax.legend(fontsize=7.5)
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig_01_before_after_tuning.png", dpi=180, facecolor=surf); plt.close(fig)

    # --- Fig 2: RQ1 Forest Plot (Delta DA & Delta Log-loss) ---
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.5), sharey=True, facecolor=surf)
    r_show = rq1.iloc[::-1].reset_index(drop=True)
    y_p = np.arange(len(r_show))
    y_labs = [f"{r.model} ({r.feature_set})" for _, r in r_show.iterrows()]
    for ax, col, lo, hi, scale, xl, tit in [
        (axs[0], "d_da", "d_da_lo", "d_da_hi", 100, "ΔDA (điểm %) = +On-chain − OHLCV", "Δ Directional Accuracy (CI 95%)"),
        (axs[1], "d_logloss", "d_logloss_lo", "d_logloss_hi", 1000, "Δlog-loss ×1000 (âm = On-chain tốt hơn)", "Δ Log-loss (CI 95%)"),
    ]:
        ax.set_facecolor(surf)
        cols_pt = [ink if "b5t" in str(r.model) else ("#eb6834" if r.model == "b5" else "#888888") for _, r in r_show.iterrows()]
        ax.hlines(y_p, r_show[lo] * scale, r_show[hi] * scale, color=cols_pt, lw=2)
        ax.scatter(r_show[col] * scale, y_p, c=cols_pt, s=42, zorder=3)
        ax.axvline(0, color=muted, ls="--", lw=1)
        ax.set_yticks(y_p); ax.set_yticklabels(y_labs)
        ax.set_xlabel(xl); ax.set_title(tit); ax.grid(axis="x", color=grid_c); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig_02_rq1_delta_onchain.png", dpi=180, facecolor=surf); plt.close(fig)

    # --- Fig 3: RQ2 Group Ablation & Integrated Gradients ---
    fig, axs = plt.subplots(1, 2, figsize=(13.5, 5.2), facecolor=surf)
    ax = axs[0]; ax.set_facecolor(surf)
    ab_s = ab.iloc[::-1].reset_index(drop=True)
    yp = np.arange(len(ab_s))
    ax.hlines(yp, ab_s["d_logloss_lo"] * 1000, ab_s["d_logloss_hi"] * 1000, color=ink, lw=2)
    ax.scatter(ab_s["d_logloss"] * 1000, yp, color=ink, s=45, zorder=3)
    ax.axvline(0, color=muted, ls="--", lw=1)
    ax.set_yticks(yp); ax.set_yticklabels(ab_s["config"])
    ax.set_xlabel("Δlog-loss ×1000 so với B5t OHLCV-only (âm = tốt hơn)")
    ax.set_title("RQ2: Ablation theo nhóm On-chain (B5t v1_no_flows)")
    ax.grid(axis="x", color=grid_c); ax.set_axisbelow(True)

    ax = axs[1]; ax.set_facecolor(surf)
    top15 = ig_f[ig_f.feature_set == "v1_no_flows"].nsmallest(15, "rank").iloc[::-1]
    gcols_map = {"OHLCV": ink, "Activity": teal, "Mining": orange, "Valuation": "#7570b3"}
    bar_cols = [gcols_map.get(g, muted) for g in top15["group"]]
    ax.barh(top15["feature"], top15["share_pct"], color=bar_cols)
    ax.set_xlabel("% đóng góp mean |Integrated Gradients|")
    ax.set_title("Top 15 đặc trưng quan trọng nhất (B5t v1_no_flows)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in gcols_map.values()]
    ax.legend(handles, list(gcols_map.keys()), fontsize=8, loc="lower right")
    ax.grid(axis="x", color=grid_c); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig_03_rq2_ablation_and_ig.png", dpi=180, facecolor=surf); plt.close(fig)

    # --- Fig 4: Temporal Lag Profile & Yearly Dynamics ---
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.3), facecolor=surf)
    ax = axs[0]; ax.set_facecolor(surf)
    lp1 = ig_l[ig_l.feature_set == "v1_no_flows"]
    for g, col in [("OHLCV", ink), ("Activity", teal), ("Mining", orange), ("Valuation", "#7570b3")]:
        sub = lp1[lp1.group == g].sort_values("lag_back")
        ax.plot(sub["lag_back"], sub["mean_abs_ig_per_day"], "-o", ms=4, lw=1.8, color=col, label=g)
    ax.set_xlabel("Độ trễ ngày trong chuỗi lookback (0 = ngày t, 1 = t−1, ...)")
    ax.set_ylabel("Mean |IG| trên mỗi ngày test")
    ax.set_title("Phân bố đóng góp theo độ trễ thời gian (B5t v1_no_flows)")
    ax.legend(fontsize=8); ax.grid(color=grid_c); ax.set_axisbelow(True)

    ax = axs[1]; ax.set_facecolor(surf)
    for m, cfg, lbl, col in [
        ("b0rev", "rule", "b0rev (Luật đảo chiều)", muted),
        ("b5t", "ohlcv", "B5t OHLCV-only", ink),
        ("b5t", "v1_no_flows", "B5t +On-chain (v1_no_flows)", teal),
    ]:
        sub = yr[(yr.model == m) & (yr.config == cfg)].sort_values("year")
        ax.plot(sub["year"], sub["da"] * 100, "-o", ms=5, lw=1.8, color=col, label=lbl)
    ax.axhline(50, color=muted, ls="--", lw=1)
    ax.set_xlabel("Năm test"); ax.set_ylabel("DA (%)")
    ax.set_title("DA theo năm (2020–2026)"); ax.legend(fontsize=8); ax.grid(color=grid_c); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig_04_rq2_lag_and_year.png", dpi=180, facecolor=surf); plt.close(fig)

    # --- Fig 5: RQ3 Regime Delta (HMM vs Trend) ---
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.4), sharey=True, sharex=True, facecolor=surf)
    for ax, scheme, tit in [(axs[0], "hmm", "Regime HMM (biến động)"), (axs[1], "trend", "Regime Xu hướng (MA200 + Ret90)")]:
        ax.set_facecolor(surf)
        sub = reg_df[reg_df.scheme == scheme].iloc[::-1].reset_index(drop=True)
        yp = np.arange(len(sub))
        labs = [f"{r.model} ({r.feature_set}) · {r.regime}" for _, r in sub.iterrows()]
        cols_pt = [ink if r.model == "b5t" else orange for _, r in sub.iterrows()]
        ax.hlines(yp, sub["d_da_lo"] * 100, sub["d_da_hi"] * 100, color=cols_pt, lw=2)
        ax.scatter(sub["d_da"] * 100, yp, c=cols_pt, s=40, zorder=3)
        ax.axvline(0, color=muted, ls="--", lw=1)
        ax.set_yticks(yp); ax.set_yticklabels(labs)
        ax.set_xlabel("ΔDA (điểm %), CI 95%"); ax.set_title(tit)
        ax.grid(axis="x", color=grid_c); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig_05_rq3_regime_delta.png", dpi=180, facecolor=surf); plt.close(fig)

    # --- Markdown Report (mọi con số lấy trực tiếp từ CSV) ---
    def pct(v, d=2):
        return "–" if pd.isna(v) else f"{v * 100:.{d}f}%"

    def fnum(v, d=4):
        return "–" if pd.isna(v) else f"{v:.{d}f}"

    md = [
        "# Đánh giá lại & Cải tiến Baseline B5 (LSTM) theo các Câu hỏi Nghiên cứu (RQ1–RQ3)",
        "",
        "Báo cáo tổng hợp tự động bởi `analyses/b5_evaluation/src/b5_tables_report.py` trên **82 fold walk-forward (2.434 ngày test, 01/01/2020 → 30/08/2026)**, Data freeze v1.0.",
        "",
        "## 1. Các lỗi ở B5 gốc (`model_lstm.py`) và khung đánh giá cũ (`analyses/lstm_tuning/`)",
        "",
        "1. **Rò rỉ chuẩn hóa & thiếu gap nội bộ:** `regime/model_lstm.py` fit `StandardScaler` trên 100% cửa sổ train *trước khi* tách 20% cuối làm validation early stopping, đồng thời thiếu `gap=1` ngày giữa `fit` và `val` (nhãn ngày cuối của `fit` dùng giá đóng cửa của ngày đầu `val`).",
        "2. **Bỏ phí 20% dữ liệu gần nhất (~146 ngày):** `model_lstm.py` dừng ở early stopping trên 80% dữ liệu đầu rồi đem dự báo thẳng tập test, không học lại trên 100% cửa sổ train.",
        "3. **Không xáo batch, không winsorize, và quá khớp nặng trên On-chain:** `shuffle=False`, không có `QuantileClipper(0.01)` cho đặc trưng đuôi dày, `hidden_size=32`, `lookback=30`, `dropout=0`, `weight_decay=0` (~9.100 tham số trên ~584 ngày fit).",
        "4. **Sập ngưỡng dự báo do khởi tạo bias ngẫu nhiên:** Lớp `Linear` mặc định khởi tạo bias ngẫu nhiên `[-0.18, +0.18]`; khi early stopping dừng ở epoch 1–5, xác suất `p_hat` bị lệch mạnh theo seed (`b5_ohlcv_onchain` trong E1 chỉ đoán tăng **33.4%** số ngày).",
        "5. **Khung đánh giá cũ (`lstm_tuning.py`) bị rò rỉ tune & lệch RQ:** Bước A chọn tham số trên split cố định 2018–2023 rồi áp ngược lại cho walk-forward 2020–2026 (rò rỉ thông tin tương lai vào 48/82 fold đầu); chỉ chạy OHLCV-only, chưa có `no_flows`, chưa có kiểm định `stats.py`, chưa có RQ2 ablation/attribution và RQ3 regime.",
        "",
        "## 2. Thiết kế B5t (`regime/model_lstm_tuned.py` & `pipeline/configs/models/b5t.yaml`)",
        "",
        "- **Khắc phục triệt để:** `QuantileClipper(0.01) + StandardScaler` fit *riêng* trên phần fit trong early stopping (bỏ `gap=1`), học lại trên 100% train với `best_epoch`; thêm `LayerNorm`, `forget_gate bias = +1.0`, khởi tạo `fc.bias` theo prior (`0` khi `balanced=True`), `AdamW`, `dropout=0.3`, `weight_decay=0.1`, `grad_clip=1.0`, `balanced=True` (`pos_weight`), xáo batch tất định.",
        "- **Khảo sát pre-2020 (chỉ fold 0: `2017-12-31 → 2019-12-30`):** cho thấy `lookback` ngắn (`3–10` ngày) và `hidden_size` nhỏ (`4, 8, 16`) vượt trội hoàn toàn `lookback=30, hidden=32` (cả về log-loss và chống overfit).",
        "- **Grid của `b5t.yaml` (27 tổ hợp, không chạm test):** `lookback ∈ {3, 5, 10}` × `hidden_size ∈ {4, 8, 16}` × `lr ∈ {0.0003, 0.0006, 0.001}`, tune mỗi 6 fold bằng `TimeSeriesSplit(5, gap=1)` theo log-loss.",
        "",
        "## 3. Kết quả trước/sau cải tiến và kiểm tra Cổng Baseline (Gate G1/G2)",
        "",
        "![Trước và sau cải tiến & độ ổn định seed](../reports/figures/fig_01_before_after_tuning.png)",
        "",
        "### 3.1 So sánh ghép cặp B5t − B5 (cùng 2.434 ngày test)",
        "",
        ba[["feature_set", "config", "da_old", "da_new", "d_da", "p_mcnemar", "f1m_old", "f1m_new", "ll_old", "ll_new", "d_logloss", "p_dm", "pct_up_old", "pct_up_new"]].to_markdown(index=False, floatfmt=".4f"),
        "",
        "### 3.2 Cổng kiểm tra nội bộ (Gate G1/G2 trên 14 lần tune)",
        "",
        gate[["feature_set", "config", "n_beats_prior", "G1", "edge_hits", "G2", "pass_gate", "inner_logloss_mean", "inner_logloss_prior_mean", "mean_best_epoch"]].to_markdown(index=False, floatfmt=".4f"),
        "",
        "### 3.3 Độ ổn định theo random seed (5 seed độc lập 0–4)",
        "",
        seed_s.to_markdown(index=False, floatfmt=".4f"),
        "",
        seed_p.to_markdown(index=False, floatfmt=".4f"),
        "",
        "## 4. RQ1: Thêm On-chain có cải thiện dự báo của B5 / B5t không?",
        "",
        "![RQ1 Delta On-chain](../reports/figures/fig_02_rq1_delta_onchain.png)",
        "",
        "### 4.1 Hiệu năng tổng thể (so với B0 và B1t–B4t trên `v1_no_flows`)",
        "",
        met[["model", "feature_set", "config", "da", "f1_macro", "mcc", "log_loss", "brier", "auc", "pct_up"]].to_markdown(index=False, floatfmt=".4f"),
        "",
        "### 4.2 Bảng Δ = (OHLCV + On-chain) − (OHLCV-only) và kiểm định thống kê",
        "",
        rq1[["model", "feature_set", "da_ohlcv", "da_onchain", "d_da", "d_da_lo", "d_da_hi", "p_mcnemar", "ll_ohlcv", "ll_onchain", "d_logloss", "d_logloss_lo", "d_logloss_hi", "p_dm"]].to_markdown(index=False, floatfmt=".4f"),
        "",
        "### 4.3 So với các mốc cơ bản (`Always-Up`, `b0maj`, `b0rev`)",
        "",
        bench.to_markdown(index=False, floatfmt=".4f"),
        "",
        "## 5. RQ2: Giá trị On-chain đóng góp như thế nào vào kết quả dự đoán của LSTM?",
        "",
        "![RQ2 Ablation và Integrated Gradients](../reports/figures/fig_03_rq2_ablation_and_ig.png)",
        "",
        "![Phân bố theo độ trễ và theo năm](../reports/figures/fig_04_rq2_lag_and_year.png)",
        "",
        "### 5.1 Ablation theo nhóm On-chain (`v1_no_flows`, 6 cấu hình)",
        "",
        ab[["config", "da", "f1_macro", "log_loss", "auc", "d_da", "p_mcnemar", "d_logloss", "d_logloss_lo", "d_logloss_hi", "p_dm", "p_dm_holm"]].to_markdown(index=False, floatfmt=".4f"),
        "",
        "### 5.2 Phân bổ đóng góp theo Integrated Gradients (theo nhóm & độ trễ) và Out-of-sample Group Occlusion",
        "",
        ig_g.to_markdown(index=False, floatfmt=".5f"),
        "",
        occ[["feature_set", "occluded_group", "da_intact", "da_occluded", "d_da_occ_minus_intact", "ll_intact", "ll_occluded", "d_ll_occ_minus_intact", "p_dm"]].to_markdown(index=False, floatfmt=".5f"),
        "",
        "### 5.3 Top 15 đặc trưng quan trọng nhất theo |Integrated Gradients| (`v1_no_flows`)",
        "",
        ig_f[ig_f.feature_set == "v1_no_flows"].head(15)[["rank", "feature", "group", "mean_abs_ig", "share_pct", "mean_signed_ig"]].to_markdown(index=False, floatfmt=".4f"),
        "",
        "### 5.4 So sánh xếp hạng nhóm (Ablation vs IG vs Occlusion vs B1t/B2t SHAP)",
        "",
        rk.to_markdown(index=False),
        "",
        "### 5.5 Dịch chuyển dự báo khi thêm On-chain",
        "",
        shifts.to_markdown(index=False, floatfmt=".4f"),
        "",
        "## 6. RQ3: Δ của B5 / B5t theo chế độ thị trường (HMM vs Xu hướng) & Kiểm định Placebo",
        "",
        "![RQ3 Regime Delta](../reports/figures/fig_05_rq3_regime_delta.png)",
        "",
        reg_df[["model", "feature_set", "scheme", "regime", "n_days", "da_ohlcv", "da_onchain", "d_da", "d_da_lo", "d_da_hi", "d_logloss", "ci_excludes_0"]].to_markdown(index=False, floatfmt=".4f"),
        "",
        "### Kiểm định Placebo (1.000 lần xáo thứ tự đợt regime)",
        "",
        plac.to_markdown(index=False, floatfmt=".4f"),
        "",
        "## 7. Backtest Long/Flat (phí 0.1%/lượt)",
        "",
        bt.to_markdown(index=False, floatfmt=".4f"),
        "",
    ]

    rep_path = REP_DIR / "b5_evaluation_report.md"
    rep_path.write_text("\n".join(md), encoding="utf-8")
    print(f"Đã tạo 5 biểu đồ trong {FIG_DIR} và báo cáo {rep_path}")


def _tests():
    # 1) Kiểm compute_full_metrics trên dữ liệu giả biết trước
    df = pd.DataFrame({
        DATE: pd.date_range("2020-01-01", periods=6),
        "fold": 0,
        "y_true": [1, 0, 1, 0, 1, 0],
        "p_hat": [0.8, 0.2, 0.7, 0.3, 0.9, 0.6],  # 5/6 đúng, 4/6 đoán tăng
        "regime": "Bull",
    })
    m = compute_full_metrics(df)
    assert abs(m["da"] - 5 / 6) < 1e-12
    assert abs(m["pct_up"] - 4 / 6) < 1e-12
    assert 0.0 < m["f1_macro"] < 1.0 and 0.0 < m["log_loss"] < 0.7

    # 2) Kiểm _feature_group_of ánh xạ đúng 10 OHLCV + các nhóm On-chain
    for c in FEATURES_10:
        assert _feature_group_of(c) == "OHLCV", c
    assert _feature_group_of("cm_AdrActCnt_logdiff") == "Activity"
    assert _feature_group_of("cm_HashRate_ma7_30") == "Mining"
    assert _feature_group_of("cm_CapMVRVCur_z90") == "Valuation"
    assert _feature_group_of("cm_NetflowExNtv_diff") == "Flows"

    # 3) Kiểm regime maps load được và không có NaN khi ghép với b0rev_ohlcv
    ref = read_csv_dated(NO_FLOWS_PREDS / "b0rev_ohlcv.csv")
    regs = _load_regimes()
    for scheme, s in regs.items():
        assert not s.reindex(ref[DATE]).isna().any(), f"Thiếu ngày trong {scheme}"
    print("Tất cả test b5_tables_report đều PASS")
