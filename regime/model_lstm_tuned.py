"""
model_lstm_tuned.py  –  B5t LSTM cải tiến, chống rò rỉ và có tuning theo walk-forward.

Khác biệt chính so với model_lstm.py (b5 gốc):
  1. Chống rò rỉ nội bộ: fit QuantileClipper + StandardScaler CHỈ trên phần fit (trước split early stopping),
     bỏ gap=1 ngày giữa fit và validation nội bộ, sau đó học lại trên 100% cửa sổ train với best_epoch.
  2. Khởi tạo ổn định: forget-gate bias = +1.0, LayerNorm(hidden_size), Xavier nhỏ trên lớp linear cuối,
     và bias đầu ra khởi tạo theo log-odds của tỷ lệ nhãn train (hoặc 0 khi balanced=True) để tránh lệch
     hướng ngẫu nhiên khi early stopping dừng sớm.
  3. Regularization & ổn định huấn luyện: AdamW (weight_decay), Dropout, gradient clipping (max_norm=1.0),
     xáo trộn batch tất định theo generator.
  4. Tuning theo TimeSeriesSplit(5, gap=1) nội bộ cửa sổ train 730 ngày, mỗi retune_every=6 fold,
     theo tiêu chí log-loss (trùng giao thức với b1t/b2t/b3t/b4t).
  5. Attribution (Integrated Gradients theo log-odds) và Group Occlusion trên chuỗi test cho RQ2.

Chạy test:
    /Users/yuji/anaconda3/bin/python regime/model_lstm_tuned.py --test
"""
from __future__ import annotations

import copy
import itertools
import multiprocessing
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

PIPELINE_SRC = Path(__file__).resolve().parents[1] / "pipeline" / "src"
if str(PIPELINE_SRC) not in sys.path:
    sys.path.insert(0, str(PIPELINE_SRC))

from data import CLOSE, DATE, PREDICTION_COLS, TARGET, load_config, make_synthetic_master  # noqa: E402
from walkforward import QuantileClipper, fold_indices, inner_cv, make_folds  # noqa: E402

DEFAULT_FIXED = {
    "num_layers": 1,
    "max_epochs": 50,
    "patience": 6,
    "batch_size": 32,
    "val_frac": 0.2,
    "gap": 1,
    "clip_q": 0.01,
    "grad_clip": 1.0,
    "layer_norm": True,
    "min_delta": 1e-6,
}

DEFAULT_TUNABLE = {
    "lookback": 10,
    "hidden_size": 16,
    "dropout": 0.2,
    "weight_decay": 1e-2,
    "lr": 1e-3,
    "balanced": False,
}


def _set_seed(seed: int) -> torch.Generator:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    return g


class TunedLSTMClassifier(nn.Module):
    """LSTM 1 lớp + LayerNorm tùy chọn + Dropout + Linear với khởi tạo ổn định."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 16,
        num_layers: int = 1,
        dropout: float = 0.2,
        layer_norm: bool = True,
        init_bias: float = 0.0,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        # Khởi tạo forget-gate bias = +1.0 để truyền thông tin chuỗi ổn định hơn ở các epoch đầu
        for layer in range(num_layers):
            for bias_name in (f"bias_ih_l{layer}", f"bias_hh_l{layer}"):
                b = getattr(self.lstm, bias_name)
                with torch.no_grad():
                    b.zero_()
                    b[hidden_size : 2 * hidden_size].fill_(1.0 if bias_name.startswith("bias_ih") else 0.0)
        self.norm = nn.LayerNorm(hidden_size) if layer_norm else nn.Identity()
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, 1)
        nn.init.xavier_uniform_(self.fc.weight, gain=0.2)
        nn.init.constant_(self.fc.bias, float(init_bias))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        h = self.norm(out[:, -1, :])
        return self.fc(self.drop(h)).squeeze(-1)


def _fit_transform_features(
    raw_all: np.ndarray,
    fit_rows: np.ndarray,
    clip_q: float | None = 0.01,
) -> tuple[np.ndarray, dict]:
    """Fit QuantileClipper + StandardScaler CHỈ trên fit_rows, transform toàn bộ raw_all."""
    X_fit = raw_all[fit_rows].astype(np.float64)
    if not np.isfinite(X_fit).all():
        raise ValueError("Dữ liệu fit chứa NaN hoặc vô cực.")

    clipper = None
    if clip_q is not None and clip_q > 0:
        clipper = QuantileClipper(clip_q).fit(X_fit)
        X_fit_c = clipper.transform(X_fit)
    else:
        X_fit_c = X_fit

    scaler = StandardScaler().fit(X_fit_c)
    valid = np.isfinite(raw_all).all(axis=1)
    Z = np.full(raw_all.shape, np.nan, dtype=np.float32)
    X_valid = raw_all[valid].astype(np.float64)
    if clipper is not None:
        X_valid = clipper.transform(X_valid)
    Z[valid] = scaler.transform(X_valid).astype(np.float32)

    info = {
        "mean": scaler.mean_.copy(),
        "scale": scaler.scale_.copy(),
        "lo": clipper.lo_.copy() if clipper is not None else None,
        "hi": clipper.hi_.copy() if clipper is not None else None,
    }
    return Z, info


def _make_sequences(Z: np.ndarray, positions: np.ndarray, lookback: int) -> np.ndarray:
    """Cắt chuỗi lookback ngày kết thúc tại mỗi vị trí trong positions."""
    positions = np.asarray(positions, dtype=np.int64)
    idx = positions[:, None] + np.arange(-lookback + 1, 1, dtype=np.int64)[None, :]
    if idx.min() < 0:
        raise ValueError(f"Thiếu lịch sử cho lookback={lookback} (min idx={idx.min()}).")
    seq = Z[idx]
    if not np.isfinite(seq).all():
        raise ValueError("Chuỗi đặc trưng chứa NaN/Inf (không đủ warm-up trước cửa sổ).")
    return seq.astype(np.float32, copy=False)


def _compute_init_bias(y: np.ndarray, balanced: bool) -> float:
    if balanced:
        return 0.0
    p = float(np.clip(np.mean(y), 1e-4, 1.0 - 1e-4))
    return float(np.log(p / (1.0 - p)))


def _train_single(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    params: dict,
    seed: int,
    epochs: int | None = None,
    X_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
) -> tuple[TunedLSTMClassifier, int, float]:
    """Huấn luyện một mô hình TunedLSTMClassifier trên CPU."""
    g = _set_seed(seed)
    device = torch.device("cpu")

    balanced = bool(params.get("balanced", False))
    init_bias = _compute_init_bias(y_fit, balanced)

    model = TunedLSTMClassifier(
        input_size=X_fit.shape[2],
        hidden_size=int(params["hidden_size"]),
        num_layers=int(params.get("num_layers", 1)),
        dropout=float(params["dropout"]),
        layer_norm=bool(params.get("layer_norm", True)),
        init_bias=init_bias,
    ).to(device)

    if balanced:
        n_pos = float(np.sum(y_fit == 1))
        n_neg = float(np.sum(y_fit == 0))
        pos_w = torch.tensor([max(n_neg, 1.0) / max(n_pos, 1.0)], dtype=torch.float32, device=device)
        train_crit = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    else:
        train_crit = nn.BCEWithLogitsLoss()
    val_crit = nn.BCEWithLogitsLoss()  # Luôn đánh giá val theo log-loss không trọng số

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(params["lr"]),
        weight_decay=float(params["weight_decay"]),
    )

    Xt = torch.from_numpy(X_fit).to(device)
    yt = torch.from_numpy(y_fit.astype(np.float32)).to(device)
    if X_val is not None:
        Xv = torch.from_numpy(X_val).to(device)
        yv = torch.from_numpy(y_val.astype(np.float32)).to(device)

    batch_size = int(params.get("batch_size", 32))
    max_epochs = int(params.get("max_epochs", 50)) if epochs is None else int(epochs)
    patience = int(params.get("patience", 6))
    min_delta = float(params.get("min_delta", 1e-6))
    grad_clip = float(params.get("grad_clip", 1.0))

    best_loss = float("inf")
    best_state = None
    best_epoch = max_epochs
    wait = 0

    for ep in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(len(Xt), generator=g)
        for i in range(0, len(Xt), batch_size):
            b = perm[i : i + batch_size]
            opt.zero_grad()
            loss = train_crit(model(Xt[b]), yt[b])
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            opt.step()

        if X_val is None:
            continue

        model.eval()
        with torch.no_grad():
            v_loss = float(val_crit(model(Xv), yv).item())

        if v_loss < best_loss - min_delta:
            best_loss = v_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = ep
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    if X_val is not None and best_state is not None:
        model.load_state_dict(best_state)
    return model, max(int(best_epoch), 1), float(best_loss)


def fit_predict_indices(
    raw_all: np.ndarray,
    y_all: np.ndarray,
    train_pos: np.ndarray,
    eval_pos: np.ndarray,
    params: dict,
    seed: int,
    return_artifacts: bool = False,
) -> dict:
    """
    Fit hoàn toàn không rò rỉ trên train_pos và dự báo trên eval_pos:
      1) Chia train_pos thành fit (80%) và val (20%) có bỏ gap ngày ở giữa.
      2) Fit clipper+scaler CHỈ trên fit, chạy early stopping để tìm best_epoch.
      3) Fit clipper+scaler trên 100% train_pos, huấn luyện lại từ đầu đúng best_epoch, dự báo eval_pos.
    """
    train_pos = np.asarray(train_pos, dtype=np.int64)
    eval_pos = np.asarray(eval_pos, dtype=np.int64)
    lookback = int(params["lookback"])
    clip_q = params.get("clip_q", 0.01)
    val_frac = float(params.get("val_frac", 0.2))
    gap = int(params.get("gap", 1))

    cut = int(len(train_pos) * (1.0 - val_frac))
    fit_end = cut - gap
    if fit_end <= 10 or cut >= len(train_pos):
        raise ValueError(f"Không đủ mẫu train ({len(train_pos)}) cho val_frac={val_frac}, gap={gap}.")

    fit_pos = train_pos[:fit_end]
    val_pos = train_pos[cut:]

    # Bước 1–2: early stopping không rò rỉ (scaler fit chỉ trên fit_pos)
    Z_es, _ = _fit_transform_features(raw_all, fit_pos, clip_q=clip_q)
    X_fit = _make_sequences(Z_es, fit_pos, lookback)
    X_val = _make_sequences(Z_es, val_pos, lookback)
    y_fit = y_all[fit_pos]
    y_val = y_all[val_pos]

    _, best_epoch, best_val_loss = _train_single(
        X_fit, y_fit, params, seed=seed, epochs=None, X_val=X_val, y_val=y_val
    )

    # Bước 3: học lại trên 100% train_pos với số epoch tốt nhất
    Z_full, scaler_info = _fit_transform_features(raw_all, train_pos, clip_q=clip_q)
    X_train_full = _make_sequences(Z_full, train_pos, lookback)
    y_train_full = y_all[train_pos]
    X_eval = _make_sequences(Z_full, eval_pos, lookback)

    model, _, _ = _train_single(X_train_full, y_train_full, params, seed=seed, epochs=best_epoch)
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(X_eval))
        p_hat = torch.sigmoid(logits).cpu().numpy().astype(float)

    out = {
        "p_hat": p_hat,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
    }
    if return_artifacts:
        out["model"] = model
        out["X_eval"] = X_eval
        out["scaler_info"] = scaler_info
        out["fit_pos"] = fit_pos
        out["val_pos"] = val_pos
    return out


def _prepare_arrays(df: pd.DataFrame, feature_cols: list[str]) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    df_s = df.sort_values(DATE).reset_index(drop=True)
    if df_s[DATE].duplicated().any():
        raise ValueError("Ngày bị trùng.")
    if (df_s[DATE].diff().iloc[1:] != pd.Timedelta(days=1)).any():
        raise ValueError("Dataset phải có đủ ngày liên tục.")
    raw_all = df_s[list(feature_cols)].to_numpy(dtype=np.float64)
    y_all = df_s[TARGET].to_numpy(dtype=np.float64)
    return df_s, raw_all, y_all


def _worker_eval_split(task: tuple) -> tuple:
    """Worker cho inner CV: đánh giá 1 (combo_idx, split_idx, seed) trên CPU 1 thread."""
    torch.set_num_threads(1)
    combo_idx, split_idx, seed, raw_all, y_all, tr_pos, va_pos, params = task
    res = fit_predict_indices(raw_all, y_all, tr_pos, va_pos, params, seed=seed)
    return combo_idx, split_idx, seed, res["p_hat"], res["best_epoch"]


def _worker_run_fold_seed(task: tuple) -> tuple:
    """Worker cho walk-forward: chạy 1 (fold_id, seed) trên CPU 1 thread."""
    torch.set_num_threads(1)
    fold_id, seed, raw_all, y_all, tr_pos, te_pos, params = task
    res = fit_predict_indices(raw_all, y_all, tr_pos, te_pos, params, seed=seed)
    return fold_id, seed, res["p_hat"], res["best_epoch"], res["best_val_loss"]


def expand_param_grid(param_grid: dict | None, fixed_params: dict | None = None) -> list[dict]:
    """Mở rộng param_grid (dict -> list[dict]) kết hợp cùng fixed_params."""
    base = {**DEFAULT_FIXED, **DEFAULT_TUNABLE, **(fixed_params or {})}
    if not param_grid:
        return [base]
    keys = list(param_grid.keys())
    vals = [v if isinstance(v, (list, tuple)) else [v] for v in param_grid.values()]
    combos = []
    for prod in itertools.product(*vals):
        c = dict(base)
        for k, v in zip(keys, prod):
            c[k] = v
        combos.append(c)
    return combos


def _combo_sort_key(row: dict) -> tuple:
    """Tie-break tất định: log-loss làm tròn 6 chữ số → mô hình đơn giản hơn."""
    return (
        round(float(row["inner_logloss"]), 6),
        int(row["hidden_size"]),
        int(row["lookback"]),
        -float(row["weight_decay"]),
        -float(row["dropout"]),
        float(row["lr"]),
        int(bool(row["balanced"])),
    )


def tune_lstm_inner_cv(
    raw_all: np.ndarray,
    y_all: np.ndarray,
    train_pos: np.ndarray,
    param_grid: dict,
    fixed_params: dict | None = None,
    inner_splits: int = 5,
    gap_days: int = 1,
    tune_seeds: tuple[int, ...] = (42, 43),
    max_workers: int = 8,
    pool: ProcessPoolExecutor | None = None,
) -> tuple[dict, pd.DataFrame, float]:
    """Tune tham số trên TimeSeriesSplit(inner_splits, gap=gap_days) bên trong train_pos."""
    combos = expand_param_grid(param_grid, fixed_params)
    splits = list(inner_cv(inner_splits, gap_days).split(train_pos))
    prior_losses = []
    for tr_i, va_i in splits:
        p_prior = float(np.mean(y_all[train_pos[tr_i]]))
        prior_losses.append(log_loss(y_all[train_pos[va_i]].astype(int), np.full(len(va_i), p_prior), labels=[0, 1]))
    prior_logloss = float(np.mean(prior_losses))

    tasks = []
    for c_idx, cfg in enumerate(combos):
        for s_idx, (tr_i, va_i) in enumerate(splits):
            tr_p, va_p = train_pos[tr_i], train_pos[va_i]
            for seed in tune_seeds:
                tasks.append((c_idx, s_idx, int(seed), raw_all, y_all, tr_p, va_p, cfg))

    if pool is not None:
        results = list(pool.map(_worker_eval_split, tasks))
    elif max_workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(
            max_workers=min(max_workers, len(tasks)),
            mp_context=multiprocessing.get_context("spawn"),
        ) as ex:
            results = list(ex.map(_worker_eval_split, tasks))
    else:
        results = [_worker_eval_split(t) for t in tasks]

    # Gộp dự báo theo (combo_idx, split_idx) bằng trung bình tune_seeds
    grouped: dict[tuple[int, int], list[np.ndarray]] = {}
    epochs_map: dict[int, list[int]] = {i: [] for i in range(len(combos))}
    for c_idx, s_idx, _, p_hat, ep in results:
        grouped.setdefault((c_idx, s_idx), []).append(p_hat)
        epochs_map[c_idx].append(ep)

    rows = []
    tunable_keys = list(param_grid.keys()) if param_grid else list(DEFAULT_TUNABLE.keys())
    for c_idx, cfg in enumerate(combos):
        split_ll = []
        split_da = []
        for s_idx, (_, va_i) in enumerate(splits):
            p_mean = np.mean(grouped[(c_idx, s_idx)], axis=0)
            y_va = y_all[train_pos[va_i]].astype(int)
            split_ll.append(log_loss(y_va, p_mean, labels=[0, 1]))
            split_da.append(float(np.mean((p_mean > 0.5).astype(int) == y_va)))
        row = {k: cfg[k] for k in tunable_keys}
        row |= {
            "lookback": int(cfg["lookback"]),
            "hidden_size": int(cfg["hidden_size"]),
            "dropout": float(cfg["dropout"]),
            "weight_decay": float(cfg["weight_decay"]),
            "lr": float(cfg["lr"]),
            "balanced": bool(cfg["balanced"]),
            "inner_logloss": float(np.mean(split_ll)),
            "inner_da": float(np.mean(split_da)),
            "inner_logloss_prior": prior_logloss,
            "mean_best_epoch": float(np.mean(epochs_map[c_idx])),
            "_combo_idx": c_idx,
        }
        rows.append(row)

    cv_df = pd.DataFrame(rows)
    best_row = min(rows, key=_combo_sort_key)
    best_params = dict(combos[best_row["_combo_idx"]])
    cv_df = cv_df.drop(columns=["_combo_idx"]).sort_values("inner_logloss").reset_index(drop=True)
    return best_params, cv_df, prior_logloss


def run_lstm_tuned(
    data: pd.DataFrame,
    folds: list,
    feature_cols: list[str],
    param_grid: dict | None = None,
    fixed_params: dict | None = None,
    seeds: tuple[int, ...] = (42, 43, 44),
    tune_seeds: tuple[int, ...] = (42, 43),
    retune_every: int = 6,
    inner_splits: int = 5,
    gap_days: int = 1,
    max_workers: int = 8,
    fixed_params_by_fold: dict[int, dict] | None = None,
    verbose: bool = True,
) -> tuple[pd.DataFrame, dict[int, pd.DataFrame], pd.DataFrame]:
    """
    Chạy walk-forward cho B5t:
      - Tune mỗi retune_every fold bằng TimeSeriesSplit nội bộ cửa sổ train (nếu param_grid không rỗng và
        không truyền fixed_params_by_fold).
      - Dự báo mỗi fold bằng trung bình `seeds`.
    Trả về: (mean_predictions_df, {seed: seed_df}, tune_log_df).
    """
    df_s, raw_all, y_all = _prepare_arrays(data, feature_cols)
    base = {**DEFAULT_FIXED, **DEFAULT_TUNABLE, **(fixed_params or {})}
    tunable_keys = list(param_grid.keys()) if param_grid else list(DEFAULT_TUNABLE.keys())

    fold_train_test = []
    for fold in folds:
        tr_idx, te_idx = fold_indices(df_s, fold, TARGET)
        expected_train = (fold.train_end - fold.train_start).days + 1
        if len(tr_idx) != expected_train:
            raise ValueError(f"Fold {fold.fold_id}: train có {len(tr_idx)}/{expected_train} nhãn.")
        if len(te_idx) == 0:
            raise ValueError(f"Fold {fold.fold_id}: không có ngày test có nhãn.")
        fold_train_test.append((fold, tr_idx.to_numpy(dtype=np.int64), te_idx.to_numpy(dtype=np.int64)))

    tune_rows = []
    chosen_by_fold: dict[int, dict] = {}
    n_combos = len(expand_param_grid(param_grid, fixed_params))

    use_pool = max_workers > 1
    ctx = multiprocessing.get_context("spawn")
    with (ProcessPoolExecutor(max_workers=max_workers, mp_context=ctx) if use_pool else _DummyPool()) as pool:
        current_best = dict(base)
        for i, (fold, tr_pos, _) in enumerate(fold_train_test):
            if fixed_params_by_fold is not None:
                p_over = fixed_params_by_fold[fold.fold_id]
                current_best = {**base, **p_over}
            elif param_grid and (i % retune_every == 0):
                current_best, cv_df, prior_ll = tune_lstm_inner_cv(
                    raw_all,
                    y_all,
                    tr_pos,
                    param_grid=param_grid,
                    fixed_params=fixed_params,
                    inner_splits=inner_splits,
                    gap_days=gap_days,
                    tune_seeds=tuple(tune_seeds),
                    max_workers=max_workers,
                    pool=pool if use_pool else None,
                )
                best_rec = cv_df.iloc[0]
                t_row = {
                    "fold": fold.fold_id,
                    "train_start": fold.train_start.date(),
                    "train_end": fold.train_end.date(),
                    "n_combos": n_combos,
                    **{f"chosen_{k}": current_best[k] for k in tunable_keys},
                    "inner_logloss": float(best_rec["inner_logloss"]),
                    "inner_da": float(best_rec["inner_da"]),
                    "inner_logloss_prior": float(prior_ll),
                    "mean_best_epoch": float(best_rec["mean_best_epoch"]),
                }
                tune_rows.append(t_row)
                if verbose:
                    desc = ", ".join(f"{k}={current_best[k]}" for k in tunable_keys)
                    print(
                        f"  [tune fold {fold.fold_id:02d}] {desc} | "
                        f"inner_LL={best_rec['inner_logloss']:.5f} (prior={prior_ll:.5f})",
                        flush=True,
                    )
            chosen_by_fold[fold.fold_id] = dict(current_best)

        # Chạy toàn bộ (fold, seed)
        pred_tasks = []
        for fold, tr_pos, te_pos in fold_train_test:
            cfg = chosen_by_fold[fold.fold_id]
            for seed in seeds:
                pred_tasks.append((fold.fold_id, int(seed), raw_all, y_all, tr_pos, te_pos, cfg))

        if use_pool:
            pred_results = list(pool.map(_worker_run_fold_seed, pred_tasks))
        else:
            pred_results = [_worker_run_fold_seed(t) for t in pred_tasks]

    # Sắp xếp kết quả theo seed và fold
    by_fold_seed: dict[tuple[int, int], tuple[np.ndarray, int, float]] = {
        (fid, s): (ph, ep, vl) for fid, s, ph, ep, vl in pred_results
    }
    seed_dfs: dict[int, pd.DataFrame] = {}
    for seed in seeds:
        parts = []
        for fold, _, te_pos in fold_train_test:
            ph, _, _ = by_fold_seed[(fold.fold_id, int(seed))]
            parts.append(
                pd.DataFrame(
                    {
                        "date": df_s.loc[te_pos, DATE].to_numpy(),
                        "fold": fold.fold_id,
                        "y_true": y_all[te_pos].astype(int),
                        "p_hat": ph,
                        "regime": pd.NA,
                    }
                )
            )
        seed_dfs[int(seed)] = pd.concat(parts, ignore_index=True)[PREDICTION_COLS]

    mean_df = seed_dfs[int(seeds[0])].copy()
    mean_df["p_hat"] = np.mean([seed_dfs[int(s)]["p_hat"].to_numpy() for s in seeds], axis=0)
    tune_log_df = pd.DataFrame(tune_rows)
    return mean_df[PREDICTION_COLS], seed_dfs, tune_log_df


class _DummyPool:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


_GL_CACHE = {k: np.polynomial.legendre.leggauss(k) for k in (8, 16, 64)}


def _gl_panel(model: TunedLSTMClassifier, X_t: torch.Tensor, a: float, b: float, pts: int) -> np.ndarray:
    nodes, weights = _GL_CACHE[pts] if pts in _GL_CACHE else np.polynomial.legendre.leggauss(pts)
    alphas = 0.5 * (b - a) * nodes + 0.5 * (a + b)
    ws = 0.5 * (b - a) * weights
    grad_sum = torch.zeros_like(X_t)
    for alpha, w in zip(alphas, ws):
        x_step = (float(alpha) * X_t).detach().requires_grad_(True)
        out = model(x_step).sum()
        (grad,) = torch.autograd.grad(out, x_step)
        grad_sum += float(w) * grad.detach()
    return (X_t * grad_sum).numpy()


def _adaptive_ig_sample(model: TunedLSTMClassifier, x_single: torch.Tensor, tol: float = 1e-6, max_depth: int = 8) -> np.ndarray:
    def integrate(a: float, b: float, depth: int) -> np.ndarray:
        i8 = _gl_panel(model, x_single, a, b, 8)
        i16 = _gl_panel(model, x_single, a, b, 16)
        if abs(float(i16.sum() - i8.sum())) < tol or depth >= max_depth:
            return i16
        mid = 0.5 * (a + b)
        return integrate(a, mid, depth + 1) + integrate(mid, b, depth + 1)

    return integrate(0.0, 1.0, 0)


def integrated_gradients_lstm(
    model: TunedLSTMClassifier,
    X_test: np.ndarray,
    steps: int = 64,
) -> tuple[np.ndarray, float]:
    """
    Integrated Gradients theo logit f(x) với baseline x0 = 0 (trung bình sau chuẩn hóa).
    Dùng cầu phương Gauss-Legendre 64 điểm, kết hợp tinh chỉnh thích nghi (adaptive bisection) cho
    các mẫu có đỉnh gradient cục bộ do LayerNorm để đảm bảo sai số hoàn chỉnh < 1e-4.
    Trả (ig [N, L, D], max_completeness_error).
    """
    model.eval()
    X_t = torch.from_numpy(np.asarray(X_test, dtype=np.float32))
    ig = _gl_panel(model, X_t, 0.0, 1.0, steps)

    with torch.no_grad():
        f_x = model(X_t).numpy()
        f_0 = model(torch.zeros_like(X_t)).numpy()

    errs = np.abs(ig.sum(axis=(1, 2)) + f_0 - f_x)
    for idx in np.flatnonzero(errs > 5e-5):
        ig[idx : idx + 1] = _adaptive_ig_sample(model, X_t[idx : idx + 1], tol=1e-6, max_depth=8)

    err = float(np.max(np.abs(ig.sum(axis=(1, 2)) + f_0 - f_x)))
    return ig, err


def params_map_from_tune_log(tune_log_df: pd.DataFrame, folds: list) -> dict[int, dict]:
    """Ánh xạ mọi fold_id sang dict tham số đã chọn từ tune_log_df (fold tune gần nhất <= fold_id)."""
    tunable_cols = [c for c in tune_log_df.columns if c.startswith("chosen_")]
    tlog = tune_log_df.sort_values("fold").reset_index(drop=True)
    out = {}
    for fold in folds:
        sub = tlog[tlog["fold"] <= fold.fold_id]
        if sub.empty:
            raise ValueError(f"Không có dòng tune_log cho fold <= {fold.fold_id}.")
        row = sub.iloc[-1]
        out[fold.fold_id] = {c.removeprefix("chosen_"): _coerce_scalar(row[c]) for c in tunable_cols}
    return out


def _coerce_scalar(v):
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, (np.integer, int)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        return float(v)
    if isinstance(v, str):
        if v.lower() == "true":
            return True
        if v.lower() == "false":
            return False
    return v


def _worker_fold_attribution(task: tuple) -> dict:
    """Dựng lại mô hình cho 1 fold × các seed, tính IG và occlusion logits trên CPU 1 thread."""
    torch.set_num_threads(1)
    fold_id, raw_all, y_all, tr_pos, te_pos, te_dates, cfg, seeds, feature_cols, groups_map, steps = task
    col_idx = {c: j for j, c in enumerate(feature_cols)}

    seed_p = []
    ig_abs_sum = None
    ig_signed_sum = None
    max_comp_err = 0.0
    occ_probs: dict[str, list[np.ndarray]] = {g: [] for g in groups_map}

    for seed in seeds:
        art = fit_predict_indices(raw_all, y_all, tr_pos, te_pos, cfg, seed=int(seed), return_artifacts=True)
        model = art["model"]
        X_eval = art["X_eval"]
        seed_p.append(art["p_hat"])

        ig, err = integrated_gradients_lstm(model, X_eval, steps=steps)
        max_comp_err = max(max_comp_err, err)
        ig_abs_sum = np.abs(ig) if ig_abs_sum is None else ig_abs_sum + np.abs(ig)
        ig_signed_sum = ig if ig_signed_sum is None else ig_signed_sum + ig

        # Out-of-sample occlusion (zeroing standardized features of group g in X_eval)
        with torch.no_grad():
            for g_name, g_cols in groups_map.items():
                idxs = [col_idx[c] for c in g_cols if c in col_idx]
                X_occ = X_eval.copy()
                if idxs:
                    X_occ[:, :, idxs] = 0.0
                p_occ = torch.sigmoid(model(torch.from_numpy(X_occ))).numpy().astype(float)
                occ_probs[g_name].append(p_occ)

    n_seeds = len(seeds)
    mean_p = np.mean(seed_p, axis=0)
    mean_ig_abs = ig_abs_sum / n_seeds         # [N_test, L, D]
    mean_ig_signed = ig_signed_sum / n_seeds   # [N_test, L, D]
    mean_occ = {g: np.mean(plist, axis=0) for g, plist in occ_probs.items()}

    return {
        "fold_id": fold_id,
        "dates": te_dates,
        "y_true": y_all[te_pos].astype(int),
        "p_hat": mean_p,
        "lookback": int(cfg["lookback"]),
        "max_comp_err": max_comp_err,
        "ig_abs_feat_day": mean_ig_abs.sum(axis=1),       # [N_test, D] tổng |IG| qua các bước thời gian
        "ig_signed_feat_day": mean_ig_signed.sum(axis=1), # [N_test, D]
        "ig_abs_lag": mean_ig_abs.sum(axis=0),            # [L, D] tổng |IG| theo lag trong fold
        "occ_probs": mean_occ,
    }


def run_lstm_attribution(
    data: pd.DataFrame,
    folds: list,
    feature_cols: list[str],
    groups_map: dict[str, list[str]],
    tune_log_df: pd.DataFrame,
    fixed_params: dict | None = None,
    seeds: tuple[int, ...] = (42, 43, 44),
    ref_preds: pd.DataFrame | None = None,
    steps: int = 64,
    max_workers: int = 8,
) -> dict:
    """
    Tính Integrated Gradients và Out-of-sample Group Occlusion cho toàn bộ walk-forward B5t.
    groups_map: dict {group_name: [cols]}, ví dụ {"OHLCV": [...], "Activity": [...], ...}.
    """
    df_s, raw_all, y_all = _prepare_arrays(data, feature_cols)
    base = {**DEFAULT_FIXED, **DEFAULT_TUNABLE, **(fixed_params or {})}
    p_by_fold = params_map_from_tune_log(tune_log_df, folds)

    # Thêm nhóm "All_Onchain" vào occlusion nếu chưa có
    oc_cols = [c for g, cs in groups_map.items() if g != "OHLCV" for c in cs]
    occ_groups = {**groups_map, "All_Onchain": oc_cols}

    tasks = []
    for fold in folds:
        tr_idx, te_idx = fold_indices(df_s, fold, TARGET)
        tr_pos = tr_idx.to_numpy(dtype=np.int64)
        te_pos = te_idx.to_numpy(dtype=np.int64)
        te_dates = df_s.loc[te_pos, DATE].to_numpy()
        cfg = {**base, **p_by_fold[fold.fold_id]}
        tasks.append(
            (fold.fold_id, raw_all, y_all, tr_pos, te_pos, te_dates, cfg, seeds, list(feature_cols), occ_groups, steps)
        )

    if max_workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(
            max_workers=min(max_workers, len(tasks)),
            mp_context=multiprocessing.get_context("spawn"),
        ) as pool:
            fold_res = list(pool.map(_worker_fold_attribution, tasks))
    else:
        fold_res = [_worker_fold_attribution(t) for t in tasks]

    fold_res.sort(key=lambda r: r["fold_id"])
    dates_all = np.concatenate([r["dates"] for r in fold_res])
    y_true_all = np.concatenate([r["y_true"] for r in fold_res])
    p_hat_all = np.concatenate([r["p_hat"] for r in fold_res])
    fold_ids_all = np.concatenate([np.full(len(r["dates"]), r["fold_id"], dtype=int) for r in fold_res])
    max_comp_err = max(r["max_comp_err"] for r in fold_res)

    max_repro_diff = np.nan
    if ref_preds is not None:
        ref_s = ref_preds.sort_values(DATE).reset_index(drop=True)
        if not np.array_equal(ref_s[DATE].to_numpy("datetime64[ns]"), dates_all.astype("datetime64[ns]")):
            raise ValueError("Ngày dựng lại không khớp ref_preds.")
        max_repro_diff = float(np.max(np.abs(ref_s["p_hat"].to_numpy() - p_hat_all)))

    ig_abs_mat = np.vstack([r["ig_abs_feat_day"] for r in fold_res])       # [N, D]
    ig_signed_mat = np.vstack([r["ig_signed_feat_day"] for r in fold_res]) # [N, D]

    ig_day_df = pd.DataFrame(ig_abs_mat, columns=feature_cols)
    ig_day_df.insert(0, "fold", fold_ids_all)
    ig_day_df.insert(0, DATE, dates_all)

    ig_signed_df = pd.DataFrame(ig_signed_mat, columns=feature_cols)
    ig_signed_df.insert(0, "fold", fold_ids_all)
    ig_signed_df.insert(0, DATE, dates_all)

    # Lag profile: lag_back = 0 nghĩa là ngày t (bước cuối cùng trong chuỗi lookback), 1 = t-1, ...
    lag_rows = []
    total_days = len(dates_all)
    for r in fold_res:
        L = r["lookback"]
        arr = r["ig_abs_lag"]  # [L, D]
        for pos_idx in range(L):
            lag_back = L - 1 - pos_idx
            for g_name, g_cols in groups_map.items():
                idxs = [feature_cols.index(c) for c in g_cols if c in feature_cols]
                val = float(arr[pos_idx, idxs].sum()) if idxs else 0.0
                lag_rows.append({"fold": r["fold_id"], "lag_back": lag_back, "group": g_name, "sum_abs_ig": val})
    lag_df = (
        pd.DataFrame(lag_rows)
        .groupby(["lag_back", "group"], as_index=False)["sum_abs_ig"]
        .sum()
    )
    lag_df["mean_abs_ig_per_day"] = lag_df["sum_abs_ig"] / total_days

    occ_preds = {
        g_name: pd.DataFrame(
            {
                DATE: dates_all,
                "fold": fold_ids_all,
                "y_true": y_true_all,
                "p_hat": np.concatenate([r["occ_probs"][g_name] for r in fold_res]),
                "regime": pd.NA,
            }
        )[PREDICTION_COLS]
        for g_name in occ_groups
    }

    rebuilt_df = pd.DataFrame(
        {
            DATE: dates_all,
            "fold": fold_ids_all,
            "y_true": y_true_all,
            "p_hat": p_hat_all,
            "regime": pd.NA,
        }
    )[PREDICTION_COLS]

    return {
        "rebuilt_preds": rebuilt_df,
        "max_repro_diff": max_repro_diff,
        "max_completeness_err": max_comp_err,
        "ig_abs_day": ig_day_df,
        "ig_signed_day": ig_signed_df,
        "lag_profile": lag_df,
        "occlusion_preds": occ_preds,
    }


# ----------------------------------------------------------------------------
# Unit Tests:  /Users/yuji/anaconda3/bin/python regime/model_lstm_tuned.py --test
# ----------------------------------------------------------------------------
def _tests():
    torch.set_num_threads(1)
    m = make_synthetic_master(seed=42)
    m[TARGET] = (m[CLOSE].shift(-1) > m[CLOSE]).astype(float).where(m[CLOSE].shift(-1).notna())
    # Dùng 3 cột giả chuẩn hóa sẵn kiểu return/level
    m["f1"] = np.log(m[CLOSE] / m[CLOSE].shift(1)).fillna(0.0)
    m["f2"] = np.log(m["ohlcv_volume"] / m["ohlcv_volume"].shift(1)).fillna(0.0)
    m["f3"] = np.log(m["cm_AdrActCnt"] / m["cm_AdrActCnt"].shift(1)).fillna(0.0)
    cols = ["f1", "f2", "f3"]
    folds = make_folds(m.loc[m[TARGET].notna(), DATE], **load_config("walkforward.yaml"))
    df_s, raw_all, y_all = _prepare_arrays(m, cols)
    f0 = folds[0]
    tr_idx, te_idx = fold_indices(df_s, f0, TARGET)
    tr_pos, te_pos = tr_idx.to_numpy(dtype=np.int64), te_idx.to_numpy(dtype=np.int64)
    params = {**DEFAULT_FIXED, **DEFAULT_TUNABLE, "lookback": 5, "hidden_size": 8, "max_epochs": 6, "patience": 2}

    # 1) Zero future leakage: nhân dữ liệu test lên 1000 lần -> trọng số và scaler giữ nguyên;
    #    nhân dữ liệu sau test_end lên 1000 lần -> dự báo giữ nguyên tuyệt đối
    res_orig = fit_predict_indices(raw_all, y_all, tr_pos, te_pos, params, seed=42, return_artifacts=True)
    raw_broken_te = raw_all.copy()
    raw_broken_te[te_pos] *= 1000.0
    res_broken_te = fit_predict_indices(raw_broken_te, y_all, tr_pos, te_pos, params, seed=42, return_artifacts=True)
    np.testing.assert_allclose(res_orig["scaler_info"]["mean"], res_broken_te["scaler_info"]["mean"], atol=1e-12)
    for k in res_orig["model"].state_dict():
        assert torch.allclose(res_orig["model"].state_dict()[k], res_broken_te["model"].state_dict()[k])
    raw_broken_fut = raw_all.copy()
    raw_broken_fut[te_pos[-1] + 1 :] *= 1000.0
    res_broken_fut = fit_predict_indices(raw_broken_fut, y_all, tr_pos, te_pos, params, seed=42)
    np.testing.assert_allclose(res_orig["p_hat"], res_broken_fut["p_hat"], atol=1e-12)

    # 2) Internal gap=1 & fit-only scaler
    cut = int(len(tr_pos) * (1.0 - params["val_frac"]))
    assert res_orig["fit_pos"][-1] + 1 == tr_pos[cut - 1]
    assert res_orig["val_pos"][0] - res_orig["fit_pos"][-1] == 2  # gap 1 ngày giữa fit và val

    # 3) Prior-bias init test: ở epoch 0 trên chuỗi có nhãn lệch (~75% = 1), p_hat ban đầu gần ~0.75
    y_skew = y_all.copy()
    y_skew[tr_pos] = (np.arange(len(tr_pos)) % 4 != 0).astype(float)
    _set_seed(0)
    m_init = TunedLSTMClassifier(3, 8, init_bias=_compute_init_bias(y_skew[tr_pos], balanced=False))
    m_init.eval()
    with torch.no_grad():
        p0 = torch.sigmoid(m_init(torch.from_numpy(res_orig["X_eval"]))).numpy().mean()
    assert abs(p0 - 0.75) < 0.05, f"Bias init lệch: p0={p0}"

    # 4) Determinism test
    res_dup = fit_predict_indices(raw_all, y_all, tr_pos, te_pos, params, seed=42)
    np.testing.assert_allclose(res_orig["p_hat"], res_dup["p_hat"], atol=1e-7)

    # 5) Signal recovery + Integrated Gradients completeness test
    rng = np.random.default_rng(7)
    n = 1200
    dates_syn = pd.date_range("2018-01-01", periods=n, freq="D")
    sig = rng.normal(0, 1, n)
    noise1 = rng.normal(0, 1, n)
    noise2 = rng.normal(0, 1, n)
    y_syn = (sig + 0.25 * rng.normal(0, 1, n) > 0).astype(float)
    df_syn = pd.DataFrame({DATE: dates_syn, "sig": sig, "n1": noise1, "n2": noise2, TARGET: y_syn})
    raw_syn = df_syn[["sig", "n1", "n2"]].to_numpy()
    p_syn = {**DEFAULT_FIXED, **DEFAULT_TUNABLE, "lookback": 5, "hidden_size": 16, "max_epochs": 25, "patience": 5, "weight_decay": 1e-3, "dropout": 0.1}
    art_syn = fit_predict_indices(raw_syn, y_syn, np.arange(50, 900), np.arange(900, 1150), p_syn, seed=42, return_artifacts=True)
    auc_syn = roc_auc_score(y_syn[900:1150], art_syn["p_hat"])
    assert auc_syn > 0.78, f"Signal recovery AUC quá thấp: {auc_syn:.3f}"
    ig, comp_err = integrated_gradients_lstm(art_syn["model"], art_syn["X_eval"], steps=50)
    assert comp_err < 1e-4, f"IG completeness error quá lớn: {comp_err}"
    mean_ig = np.abs(ig).sum(axis=1).mean(axis=0)
    assert np.argmax(mean_ig) == 0 and mean_ig[0] > 3 * max(mean_ig[1], mean_ig[2]), f"IG sai thứ tự: {mean_ig}"

    # 6) Mini walk-forward + inner CV + attribution smoke test (2 folds, single-process)
    grid = {"lookback": [5], "hidden_size": [8], "dropout": [0.1], "weight_decay": [1e-2], "lr": [1e-3], "balanced": [False, True]}
    mean_p, seed_ps, tlog = run_lstm_tuned(
        df_s, folds[:2], cols, param_grid=grid, fixed_params={"max_epochs": 5, "patience": 2},
        seeds=(42, 43), tune_seeds=(42,), retune_every=6, inner_splits=3, max_workers=1, verbose=False,
    )
    assert len(mean_p) == 60 and len(seed_ps) == 2 and len(tlog) == 1
    assert mean_p["p_hat"].between(0, 1).all()
    att = run_lstm_attribution(
        df_s, folds[:2], cols, {"OHLCV": ["f1", "f2"], "Activity": ["f3"]},
        tlog, fixed_params={"max_epochs": 5, "patience": 2}, seeds=(42, 43),
        ref_preds=mean_p, steps=20, max_workers=1,
    )
    assert att["max_repro_diff"] < 1e-6, f"Attribution rebuild diff: {att['max_repro_diff']}"
    assert att["max_completeness_err"] < 1e-4, f"Attribution IG err: {att['max_completeness_err']}"

    print("Tất cả test model_lstm_tuned đều PASS")


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    if "--test" in sys.argv:
        _tests()
    else:
        _tests()
