"""
Layer 2 baseline: XGBoost tabular classifier on engineered features + rule-engine flags.

Input:
    data/processed/edge_features.parquet
    data/processed/rule_flags.parquet
    data/processed/motif_features.parquet    (only with --motifs)
    data/processed/behaviour_features.parquet (only with --behaviour)

Output (suffix is empty for the default baseline run, so the baseline is never overwritten):
    artifacts/baseline_xgb{suffix}.json
    data/processed/baseline_scores{suffix}.parquet -> edge_id, y, split, score

Uses the same chronological train/val/test split as everything upstream: trains on train,
uses val for early stopping and for comparing variants. Test is printed only with --test.

Run:
    python src/models/tabular/train_baseline.py                    # baseline
    python src/models/tabular/train_baseline.py --motifs           # + pass-through features
    python src/models/tabular/train_baseline.py --motifs --seed 1
    python src/models/tabular/train_baseline.py --behaviour        # + sender behaviour shares
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score

PROC = Path("data/processed")
ARTIFACTS = Path("artifacts")

# Rule-engine outputs are included as features here (not as fixed heuristic thresholds) --
# a learned model can combine even a weak/noisy rule (e.g. r_high_velocity) with other
# signals non-linearly, so it is not excluded the way it was from the standalone rule score.
RULE_COLS = ["r_structuring", "r_high_velocity", "r_amount_anomaly", "r_fan_pattern", "rule_score"]

FEATURE_COLS = [
    "amount", "log_amount", "hour", "dayofweek",
    "same_currency", "cross_border", "payment_type_code",
    "src_txn_count_7d", "src_amount_sum_7d", "src_txn_count_30d", "src_amount_sum_30d",
    "src_seconds_since_prev_txn", "src_new_counterparties_30d", "src_amount_zscore",
    "dst_txn_count_7d", "dst_amount_sum_7d", "dst_txn_count_30d", "dst_amount_sum_30d",
    "dst_seconds_since_prev_txn", "dst_new_counterparties_30d", "dst_amount_zscore",
] + RULE_COLS

# Cycle columns are deliberately left out: they showed no laundering signal on train.
MOTIF_COLS = ["passthrough_ratio", "hours_since_inflow"]

BEHAVIOUR_COLS = [
    "payment_type_share", "cross_border_share", "same_currency_share",
    "hour_share", "sender_history_n",
]


def precision_at_k(y_true: np.ndarray, scores: np.ndarray, k: int) -> float:
    if k <= 0 or k > len(scores):
        return float("nan")
    order = np.argsort(-scores)[:k]
    return float(y_true[order].mean())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--motifs", action="store_true", help="add pass-through features")
    parser.add_argument("--behaviour", action="store_true", help="add sender behaviour features")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--test", action="store_true", help="also report the test split")
    args = parser.parse_args()

    suffix = (("_motif" if args.motifs else "") + ("_behaviour" if args.behaviour else "")
              + (f"_seed{args.seed}" if args.seed else ""))
    feature_cols = (FEATURE_COLS + (MOTIF_COLS if args.motifs else [])
                    + (BEHAVIOUR_COLS if args.behaviour else []))

    feats = pd.read_parquet(PROC / "edge_features.parquet")
    rules = pd.read_parquet(PROC / "rule_flags.parquet")[["edge_id", *RULE_COLS]]
    df = feats.merge(rules, on="edge_id", how="left")
    if args.motifs:
        motifs = pd.read_parquet(PROC / "motif_features.parquet")[["edge_id", *MOTIF_COLS]]
        df = df.merge(motifs, on="edge_id", how="left", validate="one_to_one")
    if args.behaviour:
        behaviour = pd.read_parquet(PROC / "behaviour_features.parquet")[["edge_id", *BEHAVIOUR_COLS]]
        df = df.merge(behaviour, on="edge_id", how="left", validate="one_to_one")

    for c in ["same_currency", "cross_border"]:
        df[c] = df[c].astype(int)
    for c in RULE_COLS:
        df[c] = df[c].fillna(0)
        if c != "rule_score":
            df[c] = df[c].astype(int)

    X = df[feature_cols]
    y = df["y"].to_numpy()
    split = df["split"].to_numpy()

    train_mask = split == "train"
    val_mask = split == "val"
    test_mask = split == "test"

    n_pos = max((y[train_mask] == 1).sum(), 1)
    n_neg = (y[train_mask] == 0).sum()
    scale_pos_weight = n_neg / n_pos

    model = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        tree_method="hist",
        early_stopping_rounds=30,
        random_state=args.seed,
        n_jobs=-1,
    )

    print(f"Training XGBoost ({len(feature_cols)} features, motifs={args.motifs}, behaviour={args.behaviour}, seed={args.seed})...")
    model.fit(
        X[train_mask], y[train_mask],
        eval_set=[(X[val_mask], y[val_mask])],
        verbose=False,
    )
    print(f"Best iteration: {model.best_iteration}")

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    model_path = ARTIFACTS / f"baseline_xgb{suffix}.json"
    scores_path = PROC / f"baseline_scores{suffix}.parquet"
    model.save_model(model_path)

    scores = model.predict_proba(X)[:, 1]
    out = df[["edge_id", "y", "split"]].copy()
    out["score"] = scores
    out.to_parquet(scores_path, index=False)

    print("\n===== MODEL EVALUATION =====")
    reports = [("val", val_mask)] + ([("test", test_mask)] if args.test else [])
    for name, mask in reports:
        yt, st = y[mask], scores[mask]
        auc = roc_auc_score(yt, st)
        ap = average_precision_score(yt, st)
        base_rate = yt.mean()
        print(f"\n--- {name.upper()} split ({mask.sum():,} txns, {int(yt.sum())} positives, "
              f"base rate {base_rate:.4%}) ---")
        print(f"  ROC-AUC: {auc:.4f}  PR-AUC (avg precision): {ap:.4f}")
        for k in (50, 100, 500, 1000):
            p = precision_at_k(yt, st, k)
            if not np.isnan(p):
                print(f"  Precision@{k}: {p:.4f}  (lift={p / base_rate:.1f}x base rate)")

    print("\n--- Feature importance (top 15, gain-based) ---")
    importance = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False)
    print(importance.head(15).to_string())

    print(f"\nSaved model: {model_path}")
    print(f"Saved scores: {scores_path}")


if __name__ == "__main__":
    main()