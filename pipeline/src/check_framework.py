"""
check_framework.py  –  Kiểm một baseline đã theo đúng evaluation framework chưa
(docs/evaluation_framework_section.md). Mỗi dòng kết quả ghi rõ thuộc mục nào (§1–§6) của framework.

Ba tầng kiểm:
  protocol  configs/walkforward.yaml khớp protocol đã chốt (§2, §3)
  config    configs/models/{mã}.yaml: tên, mức tune, grid, seed, tham số hợp lệ (§3)     -> kiểm TRƯỚC khi chạy
  results   results/predictions/{mã}_{config}.csv và log tuning: cùng ngày test, nhãn đúng, p̂ hợp lệ,
            không đoán lệch một phía, G2 không chạm biên lưới (§1, §2, §4, §6)            -> kiểm SAU khi chạy

Mức: FAIL = vi phạm framework, phải sửa trước khi đưa vào báo cáo. WARN = cần xem lại hoặc thiếu bằng chứng.
Kết quả test (DA, log-loss, so với luật đảo chiều) chỉ in để tham khảo, KHÔNG dùng để pass/fail (§3).
Mọi ngưỡng và giá trị đã chốt nằm ở configs/framework.yaml; script không viết cứng thông số nào của framework.

  python pipeline/src/check_framework.py                    # mọi mô hình, mọi tầng
  python pipeline/src/check_framework.py --models b2t b4t   # chỉ vài mô hình
  python pipeline/src/check_framework.py --stage config     # chỉ kiểm config (chưa chạy mô hình)
  python pipeline/src/check_framework.py --results /kaggle/working/results   # kiểm thư mục --out của run_all.py
  python pipeline/src/check_framework.py --test             # test của chính script này

Output: in bảng ra màn hình, ghi results/framework_check/{checks,summary}.csv. Thoát với mã 1 nếu có FAIL.
"""
import argparse
import sys
from numbers import Number
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import log_loss

import stats
from data import CONFIG_DIR, DATE, PREDICTION_COLS, RESULTS, TARGET, load_config, load_master, write_csv
from features import make_target
from models import REGISTRY, RULE_FUNCS
from walkforward import make_folds

# ----------------------------------------------------------------------------
# Thông số của framework: đọc từ configs/framework.yaml (xem file đó để biết đang kiểm những gì)
# ----------------------------------------------------------------------------
FW = load_config("framework.yaml")
PROTOCOL = FW["protocol"]
N_TEST_DAYS = FW["test_period"]["n_days"]
TEST_FIRST, TEST_LAST = pd.Timestamp(FW["test_period"]["first_day"]), pd.Timestamp(FW["test_period"]["last_day"])
N_FOLDS = FW["test_period"]["n_folds"]
CONFIGS = tuple(FW["feature_configs"])
REFERENCE = FW["reference_model"]
BASELINES = set(FW["naming"]["baselines"])
TUNING_LEVELS = set(FW["naming"]["tuning_levels"])
FORBIDDEN = FW["naming"]["forbidden_in_name"]
STOCHASTIC = set(FW["reproducibility"]["stochastic_classes"])
MIN_SEEDS = FW["reproducibility"]["min_seeds"]
SPECIAL = FW["special_runners"]
ONE_SIDED = FW["one_sided_threshold"]
EDGE_SHARE = FW["edge_share"]
MODEL_DIR = CONFIG_DIR / "models"
OUT_DIR = RESULTS / "framework_check"


def _row(level, model, section, rule, msg):
    return {"level": level, "model": model, "section": section, "rule": rule, "message": msg}


# ----------------------------------------------------------------------------
# Tầng 1: protocol
# ----------------------------------------------------------------------------
def check_protocol(wf):
    out = []
    for k, v in PROTOCOL.items():
        got = wf.get(k)
        ok = str(got) == str(v)
        out.append(_row("PASS" if ok else "FAIL", "(protocol)", "§2/§3", f"walkforward.{k}",
                        f"{got}" if ok else f"{got} ≠ {v} đã chốt trong framework"))
    return out


# ----------------------------------------------------------------------------
# Tầng 2: config của một mô hình
# ----------------------------------------------------------------------------
def _is_sorted(values):
    nums = [v for v in values if isinstance(v, Number) and not isinstance(v, bool)]
    return nums == sorted(nums)


def check_config(name, cfg, all_names=()):
    """Kiểm một config (dict đã đọc từ YAML). all_names: mã của mọi config, để kiểm bản gốc của bản tune lại."""
    out, R = [], lambda lv, sec, rule, msg: out.append(_row(lv, name, sec, rule, msg))
    tuning, cls, grid = cfg.get("tuning"), cfg.get("class"), cfg.get("param_grid") or {}
    params = cfg.get("params") or {}

    # Tên và nhãn: khớp quy ước của configs/models/README.md
    R("PASS" if cfg.get("baseline") in BASELINES else "FAIL", "§3", "baseline", f"baseline = {cfg.get('baseline')}")
    R("PASS" if tuning in TUNING_LEVELS else "FAIL", "§3", "tuning", f"tuning = {tuning}")
    R("FAIL" if FORBIDDEN in name else "PASS", "§1", "tên không có '_'",
      f"file dự báo {{mã}}_{{config}}.csv tách theo '{FORBIDDEN}' đầu tiên" if FORBIDDEN in name else "ok")
    if tuning in TUNING_LEVELS:
        ok = name.endswith("t") == (tuning == "retuned")
        R("PASS" if ok else "FAIL", "§3", "hậu tố t ⇔ retuned", "ok" if ok else f"mã '{name}' nhưng tuning = {tuning}")
    if cfg.get("baseline") and not name.startswith(cfg["baseline"].lower()):
        R("WARN", "§3", "mã khớp baseline", f"mã '{name}' không bắt đầu bằng '{cfg['baseline'].lower()}'")

    # Có cách chạy được
    if cls == "rule":
        ok = cfg.get("rule") in RULE_FUNCS
        R("PASS" if ok else "FAIL", "§5", "luật B0", f"rule = {cfg.get('rule')}" if ok else
          f"rule '{cfg.get('rule')}' không có trong RULE_FUNCS {sorted(RULE_FUNCS)}")
    elif cls in SPECIAL:
        R("PASS", "§3", "runner", f"class {cls} chạy bằng {SPECIAL[cls]}")
    elif cls is None:
        ok = "seeds" in cfg
        R("PASS" if ok else "FAIL", "§3", "runner", "không có class, chạy theo seeds (B5)" if ok else
          "thiếu class và không có seeds: không có runner nào chạy được config này")
    elif cls not in REGISTRY:
        R("FAIL", "§3", "runner", f"class '{cls}' chưa đăng ký trong REGISTRY {sorted(REGISTRY)}")

    # Grid khớp mức tune
    if tuning == "none" and grid:
        R("FAIL", "§3", "grid khớp mức tune", "tuning = none nhưng có param_grid")
    if tuning in {"original_grid", "retuned"}:
        if not grid:
            R("FAIL", "§3", "grid khớp mức tune", f"tuning = {tuning} nhưng không có param_grid")
        else:
            R("PASS", "§3", "grid khớp mức tune", " × ".join(f"{k}[{len(v)}]" for k, v in grid.items()))
    for k, v in grid.items():
        if not isinstance(v, list) or not v:
            R("FAIL", "§3", "grid hợp lệ", f"{k}: phải là list không rỗng")
            continue
        if len(set(map(str, v))) != len(v):
            R("FAIL", "§3", "grid hợp lệ", f"{k}: có giá trị trùng {v}")
        if not _is_sorted(v):
            R("WARN", "§6", "grid tăng dần", f"{k} = {v}: không tăng dần, kiểm chạm biên (G2) sẽ sai nghĩa")
        if k in params:
            R("WARN", "§3", "grid không trùng params", f"{k} vừa cố định trong params vừa nằm trong grid")
    if grid and all(len(v) == 1 for v in grid.values() if isinstance(v, list)):
        R("WARN", "§3", "grid có lựa chọn", "mọi tham số chỉ có 1 giá trị: thực chất không tune")

    # Tham số có thật trong mô hình (bắt lỗi gõ sai tên, vd. min_sample_leaf)
    if cls in REGISTRY:
        try:
            valid = set(REGISTRY[cls]().get_params())
        except Exception as e:          # vd. xgboost chưa cài
            R("WARN", "§3", "tham số hợp lệ", f"không khởi tạo được {cls} để kiểm ({type(e).__name__})")
        else:
            bad = sorted((set(params) | set(grid)) - valid)
            R("FAIL" if bad else "PASS", "§3", "tham số hợp lệ",
              f"{cls} không có tham số {bad}" if bad else "ok")

    # Tái lập được
    if cls in STOCHASTIC:
        ok = "random_state" in params
        R("PASS" if ok else "FAIL", "§3", "seed cố định",
          f"random_state = {params['random_state']}" if ok else "mô hình ngẫu nhiên nhưng thiếu random_state")
    if "seeds" in cfg:
        n = len(cfg["seeds"] or [])
        R("PASS" if n >= MIN_SEEDS else "WARN", "§3", "số seed", f"{n} seed {cfg['seeds']}")

    # Bản tune lại phải nằm cạnh bản gốc để báo cáo trước / sau tuning
    if tuning == "retuned":
        base = name[:-1]
        ok = base in all_names
        R("PASS" if ok else "WARN", "§3", "có bản trước tuning",
          f"so được với '{base}'" if ok else f"không có config '{base}': thiếu mốc trước tuning")
    return out


# ----------------------------------------------------------------------------
# Tầng 3: kết quả
# ----------------------------------------------------------------------------
def label_table():
    """Nhãn tính lại từ data freeze (load_master kiểm sha256, §1) và fold của từng ngày test (§2)."""
    m = load_master(verify=True)
    m[TARGET] = make_target(m["ohlcv_close"])
    folds = make_folds(m.loc[m[TARGET].notna(), DATE], **load_config("walkforward.yaml"))
    fold_of = {d: f.fold_id for f in folds for d in pd.date_range(f.test_start, f.test_end)}
    lab = m[[DATE, TARGET]].dropna().set_index(DATE)[TARGET].astype(int)
    return lab, fold_of


def check_predictions(name, config, p, ref, lab, fold_of, is_rule):
    """p: file dự báo; ref: file dự báo của mốc REFERENCE cùng config (None nếu chưa có)."""
    out, R = [], lambda lv, sec, rule, msg: out.append(_row(lv, f"{name}_{config}", sec, rule, msg))
    if list(p.columns) != PREDICTION_COLS:
        R("FAIL", "§1", "định dạng", f"cột {list(p.columns)} ≠ {PREDICTION_COLS}")
        return out, {}
    d = p[DATE]
    ok = d.is_unique and len(p) == N_TEST_DAYS and d.min() == TEST_FIRST and d.max() == TEST_LAST
    R("PASS" if ok else "FAIL", "§2", "giai đoạn test",
      f"{len(p)} ngày, {d.min().date()} → {d.max().date()}" + ("" if d.is_unique else ", có ngày trùng"))
    if ref is not None:
        same = len(ref) == len(p) and np.array_equal(ref[DATE].to_numpy(), d.to_numpy())
        R("PASS" if same else "FAIL", "§5", f"cùng ngày test với {REFERENCE}",
          "ok" if same else "khác ngày test: không so cặp được (bootstrap, McNemar)")
    else:
        R("WARN", "§5", f"cùng ngày test với {REFERENCE}", f"chưa có {REFERENCE}_{config}.csv")

    bad_fold = int((p["fold"].to_numpy() != d.map(fold_of).to_numpy()).sum())
    R("FAIL" if bad_fold else "PASS", "§2", "fold đúng lịch walk-forward",
      f"{bad_fold} ngày gán sai fold" if bad_fold else "ok")
    y_true = d.map(lab)
    bad_y = int((y_true.isna() | (y_true.to_numpy() != p["y_true"].to_numpy())).sum())
    R("FAIL" if bad_y else "PASS", "§1", "nhãn = 1[close t+1 > close t]",
      f"{bad_y} ngày lệch nhãn tính lại từ data freeze" if bad_y else "ok")

    ph = p["p_hat"].to_numpy(float)
    if not (np.isfinite(ph).all() and ((ph >= 0) & (ph <= 1)).all()):
        R("FAIL", "§4", "p̂ hợp lệ", "p̂ có NaN hoặc nằm ngoài [0, 1]")
        return out, {}
    if is_rule and not np.isin(ph, [0, 1]).all():
        R("FAIL", "§4", "p̂ của luật là 0/1", "luật B0 phải cho p̂ ∈ {0, 1}")
    up = float((ph > 0.5).mean())
    lopsided = max(up, 1 - up) > ONE_SIDED
    R("WARN" if lopsided and not name.startswith("b0") else "PASS", "§4", "không đoán lệch một phía",
      f"đoán tăng {up:.1%} số ngày")

    y = p["y_true"].to_numpy(int)
    info = {"model": name, "config": config, "n_days": len(p), "pct_up": up, "da": stats.row_hit(y, ph).mean(),
            "log_loss": np.nan if is_rule else log_loss(y, ph, labels=[0, 1])}
    if ref is not None and len(ref) == len(p) and name != REFERENCE:
        r = stats.paired_row(y, ref["p_hat"].to_numpy(float), ph, with_logloss=False)
        info |= {"d_da_vs_b0rev": r["d_da"], "d_da_lo": r["d_da_lo"], "d_da_hi": r["d_da_hi"],
                 "p_mcnemar_vs_b0rev": r["p_mcnemar"]}
    return out, info


def check_tuning_log(name, config, cfg, log):
    """G2 (§6): mỗi tham số chạm đầu/cuối lưới ở ≤ 50% số lần tune; giá trị chọn phải nằm trong grid (§3)."""
    out, R = [], lambda lv, sec, rule, msg: out.append(_row(lv, f"{name}_{config}", sec, rule, msg))
    grid = cfg.get("param_grid") or {}
    n_expected = -(-N_FOLDS // PROTOCOL["retune_every"])
    R("PASS" if len(log) == n_expected else "WARN", "§3", "số lần tune", f"{len(log)} (chốt {n_expected})")
    for k, values in grid.items():
        col = f"chosen_{k}"
        if col not in log or len(values) < 2:
            continue
        # list, không dùng Series.map: trên cột số thực, pandas đổi None trả lại thành NaN và None trong grid không khớp
        chosen = [None if pd.isna(v) else v for v in log[col]]
        outside = [v for v in chosen if not any(str(v) == str(g) or (isinstance(g, Number) and v is not None
                                                                      and np.isclose(float(v), g)) for g in values)]
        if outside:
            R("FAIL", "§3", "giá trị chọn nằm trong grid", f"{k}: {sorted(set(map(str, outside)))} không có trong "
              f"grid của config hiện tại (log từ grid khác?)")
            continue
        edge = sum(str(v) in (str(values[0]), str(values[-1])) or
                   (v is not None and isinstance(values[0], Number) and
                    any(np.isclose(float(v), e) for e in (values[0], values[-1]) if e is not None)) for v in chosen)
        if len(values) == 2:            # lưới 2 giá trị: mọi lựa chọn đều là biên, G2 không có nghĩa
            R("WARN", "§6", "G2 không chạm biên", f"{k}: lưới chỉ có 2 giá trị {values}, không kiểm được biên")
            continue
        R("PASS" if edge <= EDGE_SHARE * len(log) else "FAIL", "§6", "G2 không chạm biên",
          f"{k}: chạm biên {edge}/{len(log)} lần")
    return out


def tuning_log_path(name, config, results=RESULTS):
    return Path(results) / "tuning" / "params" / f"{name}_{config}.csv"


# ----------------------------------------------------------------------------
# Chạy
# ----------------------------------------------------------------------------
def load_configs():
    return {p.stem: yaml.safe_load(p.read_text()) for p in sorted(MODEL_DIR.glob("*.yaml"))}


def run(models=None, stage="all", results=RESULTS):
    results = Path(results)
    cfgs = load_configs()
    names = models or list(cfgs)
    rows, infos = [], []
    if stage in ("all", "config"):
        rows += check_protocol(load_config("walkforward.yaml"))
        for n in names:
            if n not in cfgs:
                rows.append(_row("FAIL", n, "§3", "có config", f"không có {MODEL_DIR / (n + '.yaml')}"))
                continue
            rows += check_config(n, cfgs[n], cfgs)
    if stage in ("all", "results"):
        lab, fold_of = label_table()
        pred = results / "predictions"
        refs = {c: pd.read_csv(pred / f"{REFERENCE}_{c}.csv", parse_dates=[DATE])
                for c in CONFIGS if (pred / f"{REFERENCE}_{c}.csv").exists()}
        for n in names:
            cfg = cfgs.get(n, {})
            for c in CONFIGS:
                f = pred / f"{n}_{c}.csv"
                if not f.exists():
                    hint = " (b1t ghi ở results/b1t/)" if cfg.get("class") in SPECIAL else ""
                    rows.append(_row("WARN", f"{n}_{c}", "§2", "có file dự báo", f"chưa có {f.name}{hint}"))
                    continue
                r, info = check_predictions(n, c, pd.read_csv(f, parse_dates=[DATE]), refs.get(c), lab, fold_of,
                                            cfg.get("class") == "rule")
                rows += r
                if info:
                    infos.append(info)
                if cfg.get("param_grid"):
                    log = tuning_log_path(n, c, results)
                    if log.exists():
                        rows += check_tuning_log(n, c, cfg, pd.read_csv(log))
                    else:
                        rows.append(_row("WARN", f"{n}_{c}", "§6", "có log tuning",
                                         f"không có {log}: chưa kiểm được G2 "
                                         f"và chưa có bằng chứng trước / sau tuning"))
    return pd.DataFrame(rows), pd.DataFrame(infos)


def report(checks, summary, out_dir=OUT_DIR):
    out_dir = Path(out_dir)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_colwidth", 90)
    for lv in ("FAIL", "WARN"):
        part = checks[checks.level == lv]
        if len(part):
            print(f"\n== {lv} ({len(part)}) ==")
            print(part[["model", "section", "rule", "message"]].to_string(index=False))
    counts = checks.pivot_table(index="model", columns="level", values="rule", aggfunc="count", fill_value=0)
    print("\n== Số phép kiểm theo mô hình ==")
    print(counts.reindex(columns=[c for c in ("FAIL", "WARN", "PASS") if c in counts]).to_string())
    if len(summary):
        print("\n== Kết quả test, chỉ để tham khảo (không dùng để pass/fail, §3) ==")
        print(summary.round(4).to_string(index=False))
    write_csv(checks, out_dir / "checks.csv")
    if len(summary):
        write_csv(summary, out_dir / "summary.csv")
    n_fail = int((checks.level == "FAIL").sum())
    print(f"\n{n_fail} FAIL, {int((checks.level == 'WARN').sum())} WARN. Chi tiết: {out_dir / 'checks.csv'}")
    return n_fail


# ----------------------------------------------------------------------------
# Test:  python check_framework.py --test
# ----------------------------------------------------------------------------
def _levels(rows, rule):
    return {r["level"] for r in rows if r["rule"] == rule}


def _tests():
    # 1) Mọi config hiện có đọc được và không lỗi khi kiểm
    cfgs = load_configs()
    for n, c in cfgs.items():
        check_config(n, c, cfgs)

    # 2) Bắt được các lỗi thường gặp khi tạo config mới
    good = {"baseline": "B2", "tuning": "retuned", "class": "random_forest", "params": {"random_state": 0},
            "param_grid": {"min_samples_leaf": [50, 100]}}
    rows = check_config("b2t", good, {"b2", "b2t"})
    assert not any(r["level"] == "FAIL" for r in rows), rows
    assert "FAIL" in _levels(check_config("b2x", good, {"b2"}), "hậu tố t ⇔ retuned")
    assert "FAIL" in _levels(check_config("b2_t", good, {"b2"}), "tên không có '_'")
    typo = {**good, "param_grid": {"min_sample_leaf": [50, 100]}}
    assert "FAIL" in _levels(check_config("b2t", typo, {"b2"}), "tham số hợp lệ")
    assert "FAIL" in _levels(check_config("b2t", {**good, "params": {}}, {"b2"}), "seed cố định")
    assert "FAIL" in _levels(check_config("b2t", {**good, "param_grid": {}}, {"b2"}), "grid khớp mức tune")
    assert "WARN" in _levels(check_config("b2t", {**good, "param_grid": {"min_samples_leaf": [100, 50]}}, {"b2"}),
                             "grid tăng dần")
    assert "WARN" in _levels(check_config("b2t", good, set()), "có bản trước tuning")
    assert "FAIL" in _levels(check_config("b0x", {"baseline": "B0", "tuning": "none", "class": "rule",
                                                  "rule": "khong_co"}), "luật B0")

    # 3) Protocol lệch thì FAIL
    assert "FAIL" in _levels(check_protocol({**PROTOCOL, "gap_days": 0}), "walkforward.gap_days")
    assert not any(r["level"] == "FAIL" for r in check_protocol(PROTOCOL))

    # 4) G2: chạm biên > 50% số lần tune thì FAIL; giá trị ngoài grid thì FAIL
    cfg = {"param_grid": {"C": [0.01, 0.1, 1]}}
    edge = pd.DataFrame({"chosen_C": [0.01] * 10 + [0.1] * 4})
    assert "FAIL" in _levels(check_tuning_log("b1", "ohlcv", cfg, edge), "G2 không chạm biên")
    mid = pd.DataFrame({"chosen_C": [0.1] * 10 + [1.0] * 4})
    assert _levels(check_tuning_log("b1", "ohlcv", cfg, mid), "G2 không chạm biên") == {"PASS"}
    assert "FAIL" in _levels(check_tuning_log("b1", "ohlcv", cfg, pd.DataFrame({"chosen_C": [10.0] * 14})),
                             "giá trị chọn nằm trong grid")
    # None trong grid (vd. max_samples của b2t): log CSV đọc lại thành NaN trong cột số thực, vẫn phải khớp None
    none_cfg = {"param_grid": {"max_samples": [None, 0.5, 0.8]}}
    none_log = pd.DataFrame({"chosen_max_samples": [np.nan] * 8 + [0.5] * 6})
    assert "FAIL" not in _levels(check_tuning_log("b2t", "ohlcv", none_cfg, none_log), "giá trị chọn nằm trong grid")
    assert _levels(check_tuning_log("b2t", "ohlcv", none_cfg, none_log), "G2 không chạm biên") == {"FAIL"}

    # 5) Dự báo: nhãn sai, thiếu ngày, lệch một phía đều bị bắt
    dates = pd.date_range(TEST_FIRST, TEST_LAST)
    lab = pd.Series(np.arange(len(dates)) % 2, index=dates)
    fold_of = {d: i // 30 for i, d in enumerate(dates)}
    p = pd.DataFrame({"date": dates, "fold": [fold_of[d] for d in dates], "y_true": lab.to_numpy(),
                      "p_hat": np.where(lab.to_numpy() == 1, 0.6, 0.4), "regime": pd.NA})
    rows, info = check_predictions("b9", "ohlcv", p, p, lab, fold_of, False)
    assert not any(r["level"] == "FAIL" for r in rows) and info["da"] == 1.0
    bad = p.assign(y_true=1 - p.y_true)
    assert "FAIL" in _levels(check_predictions("b9", "ohlcv", bad, p, lab, fold_of, False)[0],
                             "nhãn = 1[close t+1 > close t]")
    assert "FAIL" in _levels(check_predictions("b9", "ohlcv", p.iloc[:-1], p, lab, fold_of, False)[0],
                             "giai đoạn test")
    assert "WARN" in _levels(check_predictions("b9", "ohlcv", p.assign(p_hat=0.7), p, lab, fold_of, False)[0],
                             "không đoán lệch một phía")
    print("Tất cả test check_framework đều PASS")


if __name__ == "__main__":
    if "--test" in sys.argv:
        _tests()
        sys.exit(0)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--stage", choices=["all", "config", "results"], default="all")
    ap.add_argument("--results", default=str(RESULTS),
                    help="thư mục kết quả cần kiểm (có predictions/), vd. thư mục --out của run_all.py")
    a = ap.parse_args()
    sys.exit(1 if report(*run(a.models, a.stage, a.results), Path(a.results) / "framework_check") else 0)
