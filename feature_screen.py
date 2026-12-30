"""
Leak-Free Single-Feature Screening & Top-K Combination Tester
-------------------------------------------------------------
1. Removes all volume-based features (spot Nifty volume = 0).
2. Tests EVERY single feature individually using expanding Time-Series CV
   STRICTLY inside the training window (< 2022-01-01) so 2022-2026 stays 100% untouched.
3. Ranks all features by mean CV ROC-AUC (how well each feature alone separates TP vs SL).
4. Combines Top 5, Top 10, Top 15, Top 20, and ALL features -> trains on < 2022
   -> evaluates ONCE on strictly untouched 2022 -> latest Out-of-Sample data.

Educational / research use only. Not financial advice.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from ml_pipeline import (
    build_features,
    evaluate_predictions,
    load_ohlc_csv,
    make_long_labels,
    merge_vix,
)


def score_single_feature_cv(
    train_df: pd.DataFrame,
    feature: str,
    splits: list[tuple[np.ndarray, np.ndarray]],
) -> float:
    """Expanding time-series CV ROC-AUC for one feature alone (no peeking at test set)."""
    X = train_df[[feature]].to_numpy(dtype=np.float64)
    y = train_df["target"].to_numpy()
    aucs = []
    for tr_idx, val_idx in splits:
        if len(np.unique(y[tr_idx])) < 2 or len(np.unique(y[val_idx])) < 2:
            continue
        clf = HistGradientBoostingClassifier(
            max_iter=60,
            learning_rate=0.05,
            max_leaf_nodes=7,
            min_samples_leaf=200,
            l2_regularization=10.0,
            random_state=42,
        )
        clf.fit(X[tr_idx], y[tr_idx])
        probs = clf.predict_proba(X[val_idx])[:, 1]
        aucs.append(roc_auc_score(y[val_idx], probs))
    return float(np.mean(aucs)) if aucs else 0.5


def make_expanding_splits(n: int, n_folds: int = 3, purge: int = 16) -> list[tuple[np.ndarray, np.ndarray]]:
    """Creates expanding chronological CV splits with a purge gap."""
    fold_size = n // (n_folds + 1)
    splits = []
    for k in range(1, n_folds + 1):
        tr_end = k * fold_size
        val_start = tr_end + purge
        val_end = min(tr_end + fold_size, n)
        if tr_end > 200 and val_end - val_start > 200:
            splits.append((np.arange(0, tr_end), np.arange(val_start, val_end)))
    return splits


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-feature screening & Top-K combination test")
    parser.add_argument("--csv", type=Path, default=Path("Data/NIFTY 50_60minute.csv"))
    parser.add_argument("--vix-csv", type=Path, default=Path("Data/INDIA VIX_15minute.csv"))
    parser.add_argument("--split-date", default="2022-01-01")
    parser.add_argument("--horizon", type=int, default=16)
    parser.add_argument("--sl-mult", type=float, default=1.0)
    parser.add_argument("--rr", type=float, default=2.0)
    parser.add_argument("--cost-pct", type=float, default=0.06)
    parser.add_argument("--slippage-pct", type=float, default=0.02)
    parser.add_argument("--ranking-out", type=Path, default=Path("feature_ranking.csv"))
    args = parser.parse_args()

    print(f"Loading {args.csv}...")
    raw = load_ohlc_csv(args.csv)
    is_daily = "day" in args.csv.name.lower() or "daily" in args.csv.name.lower()
    raw = merge_vix(raw, args.vix_csv, is_daily=is_daily)

    print("Building all non-volume features + 22 candlestick patterns...")
    data, feature_cols = build_features(raw)
    data["target"] = make_long_labels(data, horizon=args.horizon, sl_mult=args.sl_mult, rr=args.rr)
    data = data.dropna(subset=feature_cols + ["atr_14"]).copy()
    data = data[data["target"] != -1].reset_index(drop=True)

    split_ts = pd.Timestamp(args.split_date)
    train_df = data[data["date"] < split_ts].copy()
    if len(train_df) > args.horizon:
        train_df = train_df.iloc[:-args.horizon].reset_index(drop=True)
    test_df = data[data["date"] >= split_ts].reset_index(drop=True)

    print(
        f"\nTRAIN (< {args.split_date}): {len(train_df)} bars | Features tested: {len(feature_cols)}\n"
        f"TEST  (>= {args.split_date}): {len(test_df)} bars (UNTOUCHED during feature ranking!)\n"
    )

    # Step 1: Score EVERY single feature independently using CV inside TRAIN ONLY
    splits = make_expanding_splits(len(train_df), n_folds=3, purge=args.horizon)
    print(f"Scoring {len(feature_cols)} features individually using {len(splits)}-fold expanding Time-Series CV...")
    ranking = []
    for idx, feat in enumerate(feature_cols, 1):
        auc = score_single_feature_cv(train_df, feat, splits)
        ranking.append({"Feature": feat, "CV_ROC_AUC": round(auc, 4)})
        if idx % 20 == 0 or idx == len(feature_cols):
            print(f"  ...scored {idx}/{len(feature_cols)} features")

    rank_df = pd.DataFrame(ranking).sort_values("CV_ROC_AUC", ascending=False).reset_index(drop=True)
    rank_df.to_csv(args.ranking_out, index=False)

    print("\n=== TOP 20 INDIVIDUAL FEATURES (Strict Train-Only CV AUC) ===")
    print(rank_df.head(20).to_string(index=False))
    print("\n=== BOTTOM 10 INDIVIDUAL FEATURES ===")
    print(rank_df.tail(10).to_string(index=False))
    print(f"\nFull ranking of all {len(rank_df)} features saved to: {args.ranking_out}")

    # Step 2: Combine Top K features and test ONCE on untouched 2022 -> latest data
    print("\n=== STEP 2: COMBINED TOP-K MODELS ON UNTOUCHED OUT-OF-SAMPLE (2022 -> latest) ===")
    ordered_feats = rank_df["Feature"].tolist()
    y_train = train_df["target"].to_numpy()
    y_test = test_df["target"].to_numpy()

    combo_rows = []
    for label, k in (("Top 5", 5), ("Top 10", 10), ("Top 15", 15), ("Top 20", 20), ("ALL", len(ordered_feats))):
        chosen = ordered_feats[:k]
        model = HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.03,
            max_leaf_nodes=15,
            min_samples_leaf=200,
            l2_regularization=10.0,
            random_state=42,
        )
        model.fit(train_df[chosen], y_train)
        tr_auc = roc_auc_score(y_train, model.predict_proba(train_df[chosen])[:, 1])
        te_probs = model.predict_proba(test_df[chosen])[:, 1]
        te_auc = roc_auc_score(y_test, te_probs)

        for th in (0.45, 0.50, 0.55):
            m, _ = evaluate_predictions(
                test_df, te_probs, th, args.horizon, args.sl_mult, args.rr, args.cost_pct, args.slippage_pct
            )
            combo_rows.append({
                "Model": label,
                "Feats": k,
                "IS_AUC": round(tr_auc, 4),
                "OOS_AUC": round(te_auc, 4),
                "Th": th,
                "Trades": m["Trades"],
                "Win%": m["Win %"],
                "Gross": m["Gross P&L"],
                "Costs": m["Costs"],
                "Net P&L": m["Net P&L"],
                "Ret%": m["Return %"],
                "PF": m["PF"],
                "MaxDD%": m["Max DD %"],
            })

    combo_df = pd.DataFrame(combo_rows)
    print(combo_df.to_string(index=False))

    print(
        "\nLook closely: Did combining ONLY the Top 5/10/15 beat ALL 81 features on OOS_AUC & Net P&L?\n"
        "If yes, removing noisy features helped! If not, the signal ceiling is genuinely low."
    )


if __name__ == "__main__":
    main()
