"""Phân tích kết quả Kaggle B0–B5 (code commit 81fee1f; tên file giữ từ lần đầu chỉ có B4/B5), hai bộ đặc trưng: bỏ Flows (27 On-chain) và có Flows (33).

python analyze_kaggle.py <thư mục kết quả Kaggle> <thư mục ghi bảng> <repo>
  vd. từ gốc repo: python docs/feedback_review_2/src/analyze_kaggle.py docs/feedback_review_2/results/kaggle_runs \
        docs/feedback_review_2/results/kaggle .
  Mỗi thư mục con tên <mô hình>-<noflows|flows> là output một kernel (predictions/*.csv).

Bảng:
  00_sanity.csv          kiểm chéo: b0rev giống hệt giữa các kernel; dự báo ohlcv giống hệt giữa có/bỏ Flows;
                         so với kết quả cũ trong repo (results/no_flows) để thấy mức lệch tái lập
  01_metrics.csv         DA, log-loss, AUC, % đoán tăng cho mỗi mô hình × bộ đặc trưng × cấu hình
  02_rq1_delta.csv       Δ = (OHLCV + On-chain) − OHLCV, CI block bootstrap, McNemar, DM, Holm
  03_flows_effect.csv    Δ = (On-chain có Flows) − (On-chain bỏ Flows), toàn kỳ / restated / point-in-time
  04_vs_b0rev.csv        Δ DA so với luật đảo chiều
  05_by_year.csv         DA theo năm
  06_reversal_53.csv     luật đảo chiều 53,25%: kiểm định, CI, theo năm, theo regime
  07_flows_pooled.csv    kiểm gộp Flows trên mọi mô hình học (B1–B5): mỗi ngày lấy trung bình Δ (có − bỏ Flows) của
                         các mô hình, rồi so đoạn point-in-time với đoạn restated (block bootstrap riêng từng đoạn).
                         Gộp theo ngày vì mọi mô hình dùng chung ngày test: 11 mô hình không phải 11 bằng chứng độc lập.
Luật B0 (b0maj, b0pers) không dùng đặc trưng nên Δ luôn bằng 0: không đưa vào bảng 02, 03 và họ Holm.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score

ROOT, OUT, REPO = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, str(REPO / "pipeline" / "src"))
import stats  # noqa: E402

OUT.mkdir(parents=True, exist_ok=True)
PIT_FROM = "2026-04-10"          # pipeline/src/experiments.py: Flows đúng thời điểm từ ngày này
SETS = {"noflows": "bỏ Flows (27)", "flows": "có Flows (33)"}
ORDER = ["b0maj", "b0pers", "b1", "b1fs", "b1t", "b2", "b2t", "b3", "b3t", "b4", "b4t", "b5", "b5t"]


def load_preds():
    """{(set, model, config): DataFrame}; đọc mọi thư mục kernel <mã>-<noflows|flows>."""
    preds, src = {}, {}
    for kdir in sorted(ROOT.glob("*-*flows")):
        fset = kdir.name.split("-", 1)[1]
        for f in [*kdir.glob("results_*/predictions/*.csv"), *kdir.glob("predictions/*.csv")]:
            model, config = f.stem.split("_", 1)
            d = pd.read_csv(f, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
            key = (fset, model, config)
            if model == "b0rev" and key in preds:            # b0rev có ở mọi kernel: giữ một, kiểm giống hệt
                src.setdefault(key, []).append((kdir.name, d))
                continue
            preds[key], src[key] = d, [(kdir.name, d)]
    return preds, src


def metric_row(d):
    y, p = d.y_true.to_numpy(), d.p_hat.to_numpy()
    rule = set(np.unique(p)) <= {0.0, 1.0}
    return {"n": len(d), "da": stats.row_hit(y, p).mean(),
            "log_loss": np.nan if rule else stats.row_log_loss(y, p).mean(),
            "auc": roc_auc_score(y, p) if len(np.unique(p)) > 1 else np.nan,
            "pct_up": (p > 0.5).mean()}


preds, src = load_preds()
_found = {m for _, m, _ in preds} - {"b0rev"}
MODELS = [m for m in ORDER if m in _found] + sorted(_found - set(ORDER))   # mọi mô hình đã tải, theo thứ tự baseline
have = sorted({(s, m) for s, m, _ in preds})
print("Có:", have)

# ---------- 00 sanity ----------
san = []
for key, lst in src.items():
    if key[1] == "b0rev" and len(lst) > 1:
        base = lst[0][1]
        for name, d in lst[1:]:
            san.append({"check": "b0rev giống hệt giữa kernel", "item": f"{key[0]}/{key[2]}: {lst[0][0]} vs {name}",
                        "max_abs_diff": float(np.abs(base.p_hat - d.p_hat).max())})
for m in MODELS:
    a, b = preds.get(("noflows", m, "ohlcv")), preds.get(("flows", m, "ohlcv"))
    if a is not None and b is not None:
        san.append({"check": "ohlcv không phụ thuộc Flows", "item": m,
                    "max_abs_diff": float(np.abs(a.p_hat - b.p_hat).max())})
old = REPO / "pipeline" / "results" / "no_flows" / "predictions"
for (s, m, c), d in preds.items():
    f = old / f"{m}_{c}.csv"
    if s == "noflows" and f.exists():
        o = pd.read_csv(f, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
        if len(o) == len(d) and (o.date.values == d.date.values).all():
            san.append({"check": "lệch so với repo results/no_flows (code cũ, máy khác)", "item": f"{m}_{c}",
                        "max_abs_diff": float(np.abs(o.p_hat - d.p_hat).max()),
                        "da_repo": stats.row_hit(o.y_true, o.p_hat).mean(),
                        "da_kaggle": stats.row_hit(d.y_true, d.p_hat).mean()})
pd.DataFrame(san).to_csv(OUT / "00_sanity.csv", index=False)

# ---------- 01 metrics ----------
met = [{"set": s, "model": m, "config": c, **metric_row(d)} for (s, m, c), d in sorted(preds.items())]
pd.DataFrame(met).to_csv(OUT / "01_metrics.csv", index=False)

# ---------- 02 RQ1 Δ, 03 Flows ----------
keep = ("d_da", "d_da_lo", "d_da_hi", "d_logloss", "d_logloss_lo", "d_logloss_hi")


def paired(a, b):
    assert (a.date.values == b.date.values).all()
    y = a.y_true.to_numpy()
    r = stats.paired_row(y, a.p_hat.to_numpy(), b.p_hat.to_numpy())
    pit = (a.date >= PIT_FROM).to_numpy()
    for tag, mask in (("restated", ~pit), ("pit", pit)):
        sub = stats.paired_row(y[mask], a.p_hat.to_numpy()[mask], b.p_hat.to_numpy()[mask])
        r |= {f"{k}_{tag}": sub[k] for k in keep}
    r["n_days_pit"] = int(pit.sum())
    return r


LEARNED = [m for m in MODELS if not m.startswith("b0")]   # B0 là luật, không dùng đặc trưng
rq1, fl = [], []
for s in SETS:
    for m in LEARNED:
        a, b = preds.get((s, m, "ohlcv")), preds.get((s, m, "ohlcv_onchain"))
        if a is not None and b is not None:
            rq1.append({"set": s, "model": m, **paired(a, b)})
for m in LEARNED:
    a, b = preds.get(("noflows", m, "ohlcv_onchain")), preds.get(("flows", m, "ohlcv_onchain"))
    if a is not None and b is not None:
        fl.append({"model": m, **paired(a, b)})
for t, name in ((rq1, "02_rq1_delta.csv"), (fl, "03_flows_effect.csv")):
    t = pd.DataFrame(t)
    if len(t):                                   # Holm trong từng bộ đặc trưng (một họ = các mô hình học)
        g = t["set"] if "set" in t else pd.Series("all", index=t.index)
        for col in ("p_mcnemar", "p_dm"):
            t[f"{col}_holm"] = pd.concat([pd.Series(stats.holm(x[col]), index=x.index) for _, x in t.groupby(g)])
    t.to_csv(OUT / name, index=False)

# ---------- 04 vs b0rev, 05 by year ----------
vs, yr = [], []
for (s, m, c), d in sorted(preds.items()):
    rev = preds.get((s, "b0rev", c))
    if m != "b0rev" and rev is not None:
        r = stats.paired_row(d.y_true.to_numpy(), rev.p_hat.to_numpy(), d.p_hat.to_numpy(), with_logloss=False)
        vs.append({"set": s, "model": m, "config": c, "da_model": metric_row(d)["da"],
                   "da_b0rev": metric_row(rev)["da"], **r})
    for y_, q in d.groupby(d.date.dt.year):
        yr.append({"set": s, "model": m, "config": c, "year": y_, "n": len(q),
                   "da": stats.row_hit(q.y_true, q.p_hat).mean()})
vs = pd.DataFrame(vs)
if len(vs):
    vs["p_mcnemar_holm"] = stats.holm(vs.p_mcnemar)
vs.to_csv(OUT / "04_vs_b0rev.csv", index=False)
pd.DataFrame(yr).pivot_table(index=["set", "model", "config"], columns="year", values="da").round(4) \
    .to_csv(OUT / "05_by_year.csv")

# ---------- 06 luật đảo chiều 53% ----------
rev = next((d for (s, m, c), d in preds.items() if m == "b0rev" and c == "ohlcv"), None)
if rev is not None:
    h = stats.row_hit(rev.y_true, rev.p_hat)
    n, k = len(h), int(h.sum())
    boots = h[stats.block_indices(n)].mean(1)
    rows = [{"group": "toàn kỳ", "n": n, "da": h.mean(), "p_binom_vs_50": binomtest(k, n, 0.5).pvalue,
             "ci_lo": np.quantile(boots, 0.025), "ci_hi": np.quantile(boots, 0.975),
             "up_rate": rev.y_true.mean()}]
    for lab, g in [("năm", rev.date.dt.year), ("regime", rev.regime), ("nửa", np.where(np.arange(n) < n // 2,
                                                                                         "nửa đầu", "nửa sau"))]:
        for v, idx in pd.Series(range(n)).groupby(np.asarray(g)):
            hh = h[idx.to_numpy()]
            rows.append({"group": f"{lab}={v}", "n": len(hh), "da": hh.mean(),
                         "p_binom_vs_50": binomtest(int(hh.sum()), len(hh), 0.5).pvalue})
    pd.DataFrame(rows).to_csv(OUT / "06_reversal_53.csv", index=False)

# ---------- 07 kiểm gộp Flows: point-in-time vs restated ----------
pairs = [(preds[("noflows", m, "ohlcv_onchain")], preds[("flows", m, "ohlcv_onchain")]) for m in LEARNED
         if ("noflows", m, "ohlcv_onchain") in preds and ("flows", m, "ohlcv_onchain") in preds]
if pairs:
    pit = (pairs[0][0].date >= PIT_FROM).to_numpy()
    q = lambda x: (np.quantile(x, 0.025), np.quantile(x, 0.975))
    rows = []
    for metric, f, worse in (("log_loss", stats.row_log_loss, 1), ("da", stats.row_hit, -1)):
        per = [f(a.y_true.to_numpy(), b.p_hat.to_numpy()) - f(a.y_true.to_numpy(), a.p_hat.to_numpy()) for a, b in pairs]
        d = np.mean(per, axis=0)                                  # Δ trung bình các mô hình, mỗi ngày
        dr, dp = d[~pit], d[pit]
        br = dr[stats.block_indices(len(dr))].mean(1)
        bp = dp[stats.block_indices(len(dp), seed=stats.SEED + 1)].mean(1)
        did = bp - br
        rows.append({"metric": metric, "n_models": len(pairs), "n_restated": len(dr), "n_pit": len(dp),
                     "delta_restated": dr.mean(), "restated_lo": q(br)[0], "restated_hi": q(br)[1],
                     "delta_pit": dp.mean(), "pit_lo": q(bp)[0], "pit_hi": q(bp)[1],
                     "pit_minus_restated": dp.mean() - dr.mean(), "did_lo": q(did)[0], "did_hi": q(did)[1],
                     "p_did": min(1.0, 2 * min((did <= 0).mean(), (did >= 0).mean())),
                     "n_models_pit_worse": int(sum(worse * x[pit].mean() > 0 for x in per)),
                     "n_models_restated_worse": int(sum(worse * x[~pit].mean() > 0 for x in per))})
    pd.DataFrame(rows).to_csv(OUT / "07_flows_pooled.csv", index=False)

print("Đã ghi:", sorted(p.name for p in OUT.glob("*.csv")))
