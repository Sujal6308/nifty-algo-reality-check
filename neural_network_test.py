"""
Cross-Index Neural Network Test (MLP: 128 -> 64 -> 32)
------------------------------------------------------
Tests whether a real Neural Network (scikit-learn MLPClassifier — no PyTorch
install required) PLUS cross-index features from 15 CLEAN Nifty indices + INDIA VIX
beats our single-index Gradient Boosting baseline on untouched 2022-2026 data.

Strictly causal:
  - StandardScaler is fit ONLY on Train (< 2022-01-01)
  - Purge gap between Train and Test so labels never leak
  - Excludes corrupted `NIFTY COMMODITIES` CSV automatically
  - Evaluates single-position backtest with realistic costs & slippage

Educational / research use only. Not financial advice.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from ml_pipeline import (
    build_features,
    evaluate_predictions,
    load_ohlc_csv,
    make_long_labels,
    merge_vix,
)


CLEAN_INDEX_PREFIXES = [
    "NIFTY BANK",
    "NIFTY IT",
    "NIFTY AUTO",
    "NIFTY PHARMA",
    "NIFTY FMCG",
    "NIFTY METAL",
    "NIFTY ENERGY",
    "NIFTY INFRA",
    "NIFTY MEDIA",
    "NIFTY REALTY",
    "NIFTY PSU BANK",
    "NIFTY FIN SERVICE",
    "NIFTY CONSUMPTION",
    "NIFTY MNC",
    "NIFTY PSE",
]


def add_cross_index_features(
    df: pd.DataFrame,
    data_dir: Path,
    suffix: str,   # "60minute", "15minute", or "day"
) -> tuple[pd.DataFrame, list[str]]:
    """
    Merges returns & relative-strength features from all available clean Nifty
    sector indices strictly backward by timestamp (ZERO look-ahead).
    """
    out = df.sort_values("date").copy()
    nifty_ret1 = out["close"].pct_change(1)
    nifty_ret4 = out["close"].pct_change(4)
    new_cols: list[str] = []
    up_votes = []

    loaded_count = 0
    for prefix in CLEAN_INDEX_PREFIXES:
        fpath = data_dir / f"{prefix}_{suffix}.csv"
        if not fpath.exists():
            continue
        sec = load_ohlc_csv(fpath)[["date", "close"]].sort_values("date")
        tag = prefix.lower().replace(" ", "_")
        sec[f"{tag}_r1"] = sec["close"].pct_change(1)
        sec[f"{tag}_r4"] = sec["close"].pct_change(4)
        sec = sec.drop(columns=["close"])

        tol = pd.Timedelta("3D") if suffix == "day" else pd.Timedelta("2h")
        out = pd.merge_asof(out, sec, on="date", direction="backward", tolerance=tol)
        out[f"{tag}_r1"] = out[f"{tag}_r1"].ffill().fillna(0.0)
        out[f"{tag}_r4"] = out[f"{tag}_r4"].ffill().fillna(0.0)
        out[f"{tag}_rel4"] = out[f"{tag}_r4"] - nifty_ret4.fillna(0.0)

        new_cols.extend([f"{tag}_r1", f"{tag}_r4", f"{tag}_rel4"])
        up_votes.append((out[f"{tag}_r1"] > 0).astype(np.float64))
        loaded_count += 1

    if loaded_count > 0:
        vote_mat = np.column_stack(up_votes)
        r1_mat = np.column_stack([out[c].to_numpy() for c in new_cols if c.endswith("_r1")])
        out["sector_breadth_pct_up"] = vote_mat.mean(axis=1)
        out["sector_r1_mean"] = r1_mat.mean(axis=1)
        out["sector_r1_std"] = r1_mat.std(axis=1)
        out["sector_vs_nifty_r1"] = out["sector_r1_mean"] - nifty_ret1.fillna(0.0)
        new_cols.extend(["sector_breadth_pct_up", "sector_r1_mean", "sector_r1_std", "sector_vs_nifty_r1"])

    print(f"Merged cross-index features from {loaded_count} clean sector indices (+{len(new_cols)} features).")
    return out, new_cols


def train_and_eval_nn(
    label: str,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    args: argparse.Namespace,
) -> None:
    X_tr = train_df[feature_cols].to_numpy(dtype=np.float64)
    y_tr = train_df["target"].to_numpy()
    X_te = test_df[feature_cols].to_numpy(dtype=np.float64)
    y_te = test_df["target"].to_numpy()

    # Clip extreme outliers strictly using TRAIN percentiles, then scale using TRAIN only
    lo = np.percentile(X_tr, 0.5, axis=0)
    hi = np.percentile(X_tr, 99.5, axis=0)
    X_tr = np.clip(X_tr, lo, hi)
    X_te = np.clip(X_te, lo, hi)

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)

    print(f"\n--- {label} ({len(feature_cols)} features | Neural Net 128->64->32) ---")
    mlp = MLPClassifier(
        hidden_layer_sizes=(128, 64, 32),
        activation="relu",
        alpha=0.5,              # Strong L2 regularization to combat overfitting
        batch_size=256,
        learning_rate_init=0.001,
        max_iter=80,
        early_stopping=True,    # Stops automatically when internal validation stops improving
        validation_fraction=0.15,
        n_iter_no_change=8,
        random_state=42,
    )
    mlp.fit(X_tr_s, y_tr)

    tr_probs = mlp.predict_proba(X_tr_s)[:, 1]
    te_probs = mlp.predict_proba(X_te_s)[:, 1]
    tr_auc = roc_auc_score(y_tr, tr_probs)
    te_auc = roc_auc_score(y_te, te_probs)

    print(f"Epochs run: {mlp.n_iter_} | In-Sample AUC: {tr_auc:.4f} | Out-of-Sample AUC: {te_auc:.4f}")

    rows = []
    for th in (0.35, 0.40, 0.45, 0.50, 0.55):
        m, _ = evaluate_predictions(
            test_df, te_probs, th, args.horizon, args.sl_mult, args.rr, args.cost_pct, args.slippage_pct
        )
        rows.append(m)
    print(pd.DataFrame(rows).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-Index Neural Network Test on Nifty 50")
    parser.add_argument("--data-dir", type=Path, default=Path("Data"))
    parser.add_argument("--timeframe", choices=["15minute", "60minute", "day"], default="60minute")
    parser.add_argument("--split-date", default="2022-01-01")
    parser.add_argument("--horizon", type=int, default=16)
    parser.add_argument("--sl-mult", type=float, default=1.0)
    parser.add_argument("--rr", type=float, default=2.0)
    parser.add_argument("--cost-pct", type=float, default=0.06)
    parser.add_argument("--slippage-pct", type=float, default=0.02)
    args = parser.parse_args()

    nifty_path = args.data_dir / f"NIFTY 50_{args.timeframe}.csv"
    vix_path = args.data_dir / f"INDIA VIX_{args.timeframe}.csv"
    print(f"Loading {nifty_path}...")
    raw = load_ohlc_csv(nifty_path)
    raw = merge_vix(raw, vix_path, is_daily=(args.timeframe == "day"))

    print("Building single-index features + 22 candlestick patterns...")
    data, base_cols = build_features(raw)

    print("Adding cross-index sector breadth & relative-strength features...")
    data, cross_cols = add_cross_index_features(data, args.data_dir, args.timeframe)
    all_cols = base_cols + cross_cols

    data["target"] = make_long_labels(data, horizon=args.horizon, sl_mult=args.sl_mult, rr=args.rr)
    data = data.replace([np.inf, -np.inf], np.nan).dropna(subset=all_cols + ["atr_14"]).copy()
    data = data[data["target"] != -1].reset_index(drop=True)

    split_ts = pd.Timestamp(args.split_date)
    train_df = data[data["date"] < split_ts].copy()
    if len(train_df) > args.horizon:
        train_df = train_df.iloc[:-args.horizon].reset_index(drop=True)
    test_df = data[data["date"] >= split_ts].reset_index(drop=True)

    print(
        f"\nTimeframe: {args.timeframe} | Usable bars: {len(data)}\n"
        f"TRAIN: {len(train_df)} bars ({train_df['date'].iloc[0].date()} -> {train_df['date'].iloc[-1].date()}) | Pos rate: {train_df['target'].mean()*100:.2f}%\n"
        f"TEST : {len(test_df)} bars ({test_df['date'].iloc[0].date()} -> {test_df['date'].iloc[-1].date()}) | Pos rate: {test_df['target'].mean()*100:.2f}%\n"
    )

    train_and_eval_nn("TEST A: Nifty 50 + VIX Only", train_df, test_df, base_cols, args)
    train_and_eval_nn("TEST B: Nifty 50 + VIX + All 15 Clean Indices", train_df, test_df, all_cols, args)


if __name__ == "__main__":
    main()
