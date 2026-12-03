"""Vì sao thêm Flows làm mô hình kém đi ở 143 ngày point-in-time (PIT)? Giả thuyết: mô hình train trên Flows đã được
CoinMetrics tính lại (restated), nhưng test trên Flows công bố lần đầu, nên hai bên lệch nhau.

python docs/feedback_review_2/src/flows_shift.py <repo> <thư mục ghi bảng>

Ba phép kiểm, không dùng nhãn hay dự báo:
  1. vintage    Tải lại Flows hôm nay (lưu data/raw/vi_ohlcv_flows/data/vintages/<ngày>/flows_vintage.csv; đã có thì
                dùng lại), so với data freeze: các ngày PIT đã bị sửa chưa, và status-time của chúng.
  2. identity   Đẳng thức ΔSplyExNtv = FlowIn − FlowOut trong freeze: đúng trên đoạn restated, sai trên đoạn PIT nghĩa
                là hai đoạn được tạo theo hai cách khác nhau. Kèm tương quan ΔSply với Netflow (= In − Out) từng đoạn:
                hai cột Flows mà mô hình dùng có còn mang cùng thông tin không.
  3. drift      Với từng đặc trưng On-chain: lệch chuẩn hoá giữa một khối test 143 ngày và cửa sổ train 730 ngày ngay
                trước nó, |mean_test − mean_train| / std_train. Mốc so: mọi khối 143 ngày bắt đầu ở đầu một fold, nằm hẳn
                trong đoạn restated (2020-01 → 2026-04). Khối PIT lệch hơn hầu hết khối restated thì là bất thường.
                Nhóm Activity / Mining / Valuation là đối chứng: chúng không bị tính lại, nên nếu chỉ Flows bất thường
                thì nguyên nhân là cách tạo dữ liệu, không phải thị trường 2026 khác thường.
Bảng: flows_vintage_check.csv, flows_identity.csv, flows_relation.csv, flows_drift.csv, flows_drift_by_group.csv
"""
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO, OUT = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
sys.path.insert(0, str(REPO / "pipeline" / "src"))
sys.path.insert(0, str(REPO / "data" / "raw" / "vi_ohlcv_flows" / "src"))
from data import load_config, load_master  # noqa: E402
from features import build_dataset, feature_groups  # noqa: E402

OUT.mkdir(parents=True, exist_ok=True)
PIT_FROM, TEST_FROM, TEST_TO = pd.Timestamp("2026-04-10"), pd.Timestamp("2020-01-01"), pd.Timestamp("2026-08-30")
TRAIN, STEP, TOL = 730, 30, 1.0
METRICS = ["FlowInExNtv", "FlowOutExNtv", "SplyExNtv"]

master = load_master()

# ---------- 1. vintage mới ----------
vdir = REPO / "data" / "raw" / "vi_ohlcv_flows" / "data" / "vintages" / datetime.now(timezone.utc).strftime("%Y-%m-%d")
path = vdir / "flows_vintage.csv"
if not path.exists():
    from flows_vintage import fetch
    new = fetch(METRICS[0])
    for m in METRICS[1:]:
        new = new.merge(fetch(m), on="date", how="outer")
    vdir.mkdir(parents=True, exist_ok=True)
    new.sort_values("date").to_csv(path, index=False)
new = pd.read_csv(path, parse_dates=["date"])
j = master[["date"] + [f"cm_{m}" for m in METRICS]].merge(new, on="date")
j = j[j.date <= TEST_TO + pd.Timedelta(days=1)]
pit = j.date >= PIT_FROM
rows = []
for m in METRICS:
    d = (j[m] - j[f"cm_{m}"]).abs()
    st = pd.to_datetime(j[f"{m}_status_time"], utc=True, format="ISO8601")
    lag_h = (st - (j.date + pd.Timedelta(days=1)).dt.tz_localize("UTC")).dt.total_seconds() / 3600
    for seg, mask in (("restated", ~pit), ("pit", pit)):
        rows.append({"vintage": vdir.name, "metric": m, "segment": seg, "n_days": int(mask.sum()),
                     "n_changed_vs_freeze": int((d[mask] > TOL).sum()), "max_abs_change_btc": float(d[mask].max()),
                     "n_recomputed_after_48h": int((lag_h[mask] > 48).sum()),
                     "latest_status_time": str(st[mask].max())})
pd.DataFrame(rows).to_csv(OUT / "flows_vintage_check.csv", index=False)

# ---------- 2. đẳng thức ΔSply = In − Out ----------
m = master.sort_values("date")
res = (m.cm_SplyExNtv.diff() - (m.cm_FlowInExNtv - m.cm_FlowOutExNtv)).abs()
gross = (m.cm_FlowInExNtv + m.cm_FlowOutExNtv)
seg = np.where(m.date >= PIT_FROM, "pit", "restated")
keep = (m.date >= TEST_FROM) & (m.date <= TEST_TO)
idt = (pd.DataFrame({"segment": seg, "res": res, "rel": res / gross})[keep]
       .groupby("segment").agg(n_days=("res", "size"), share_off_gt_1btc=("res", lambda x: (x > TOL).mean()),
                               median_residual_btc=("res", "median"), p90_residual_btc=("res", lambda x: x.quantile(.9)),
                               median_residual_pct_of_gross_flow=("rel", lambda x: 100 * x.median())))
idt.to_csv(OUT / "flows_identity.csv")

# ---------- 2b. quan hệ giữa hai loại cột Flows mà mô hình dùng (Sply và Netflow) ----------
dS, nf = m.cm_SplyExNtv.diff(), m.cm_NetflowExNtv            # NetflowExNtv = FlowIn − FlowOut (lệch < 1e-10)
rel = []
for name, k in (("restated", keep & (m.date < PIT_FROM)), ("pit", keep & (m.date >= PIT_FROM))):
    rel.append({"segment": name, "n_days": int(k.sum()), "corr_dSply_netflow": np.corrcoef(dS[k], nf[k])[0, 1],
                "mean_dSply_btc": dS[k].mean(), "mean_netflow_btc": nf[k].mean(),
                "mean_dSply_minus_netflow_btc": (dS - nf)[k].mean(), "share_dSply_gt_netflow": ((dS - nf)[k] > 0).mean()})
blocks = [keep & (m.date >= s) & (m.date < s + pd.Timedelta(days=143)) & (m.date < PIT_FROM)
          for s in pd.date_range(TEST_FROM, PIT_FROM - pd.Timedelta(days=143), freq=f"{STEP}D")]
rel[0]["min_corr_143d_blocks"] = min(np.corrcoef(dS[b], nf[b])[0, 1] for b in blocks)
pd.DataFrame(rel).to_csv(OUT / "flows_relation.csv", index=False)

# ---------- 3. drift đặc trưng: khối PIT so với các khối restated ----------
fe = load_config("features_onchain.yaml")
data, _ = build_dataset(master, fe)
data = data.set_index("date").sort_index()
groups = dict(feature_groups(**fe))
starts = pd.date_range(TEST_FROM, TEST_TO, freq=f"{STEP}D")
n_pit = int(((data.index >= PIT_FROM) & (data.index <= TEST_TO)).sum())


def shift(col, t0):
    """|mean khối test n_pit ngày từ t0 − mean train 730 ngày trước đó| / std train; và KS."""
    test = data.loc[t0: t0 + pd.Timedelta(days=n_pit - 1), col].dropna()
    train = data.loc[t0 - pd.Timedelta(days=TRAIN + 1): t0 - pd.Timedelta(days=2), col].dropna()
    from scipy.stats import ks_2samp
    return abs(test.mean() - train.mean()) / train.std(), ks_2samp(test, train).statistic


null_starts = [s for s in starts if s + pd.Timedelta(days=n_pit - 1) < PIT_FROM]
out = []
for g, cols in groups.items():
    for c in cols:
        smd_pit, ks_pit = shift(c, PIT_FROM)
        nul = np.array([shift(c, s) for s in null_starts])
        out.append({"group": g, "feature": c, "smd_pit": smd_pit, "smd_null_median": np.median(nul[:, 0]),
                    "smd_pctile": 100 * (nul[:, 0] < smd_pit).mean(), "ks_pit": ks_pit,
                    "ks_null_median": np.median(nul[:, 1]), "ks_pctile": 100 * (nul[:, 1] < ks_pit).mean(),
                    "n_null_blocks": len(nul)})
dr = pd.DataFrame(out)
dr.to_csv(OUT / "flows_drift.csv", index=False)
dr.groupby("group")[["smd_pit", "smd_null_median", "smd_pctile", "ks_pctile"]].median() \
  .to_csv(OUT / "flows_drift_by_group.csv")
print(pd.DataFrame(rows).to_string(), "\n", idt.round(3).to_string(), "\n", dr.round(3).to_string())
