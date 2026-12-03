"""Stepwise On-chain (gate.py --stage stepwise) cho b4t với grid mới của b4t.yaml (commit 81fee1f).

Dùng lại nguyên gate.run / forward_groups: tune trên OHLCV bằng inner CV, rồi thêm từng nhóm On-chain chỉ khi log-loss
inner giảm > 0,001. Không dùng ngày test để chọn. Ba lần chạy, cùng fold, cùng grid:
  base       b4t chỉ OHLCV (mốc)
  sw_noflow  stepwise với Activity, Mining, Valuation
  sw_flow    stepwise với Activity, Flows, Mining, Valuation

python stepwise_b4t.py <repo> <out_dir> <base|sw_noflow|sw_flow>
"""
import sys
import time
from pathlib import Path

REPO, OUT, KIND = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
sys.path.insert(0, str(REPO / "pipeline" / "src"))
import gate  # noqa: E402
from experiments import setup  # noqa: E402
from features import feature_groups  # noqa: E402
from models import load_model  # noqa: E402

gate.GRID_WIDE["b4t"] = load_model("b4t")[1]
print("grid b4t:", gate.GRID_WIDE["b4t"], flush=True)

data, sets, folds, wf, fe = setup("features_onchain_v2.yaml")
allg = feature_groups(**fe)
order = {"base": None,
         "sw_noflow": ["Activity", "Mining", "Valuation"],
         "sw_flow": ["Activity", "Flows", "Mining", "Valuation"]}[KIND]
groups = None if order is None else {g: allg[g] for g in order}
if groups:
    print({g: len(c) for g, c in groups.items()}, flush=True)

t = time.time()
p, log = gate.run(data, folds, "b4t", wf, sets["ohlcv"], groups)
OUT.mkdir(parents=True, exist_ok=True)
p.to_csv(OUT / f"{KIND}.csv", index=False)
log.to_csv(OUT / f"log_{KIND}.csv", index=False)
print(f"{KIND}: xong sau {(time.time() - t) / 60:.1f} phút", flush=True)
if groups:
    print(log.groups.value_counts().to_dict())
