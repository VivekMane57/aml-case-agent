import pandas as pd
from pathlib import Path
from sklearn.metrics import average_precision_score

PROC = Path("data/processed")
meta = pd.read_parquet(PROC / "rule_flags.parquet")[["edge_id", "src", "dst", "split"]]
xgb = pd.read_parquet(PROC / "baseline_scores_behaviour.parquet")[["edge_id", "y", "score"]].rename(columns={"score": "xgb"})

tr = meta[meta["split"] == "train"]
seen_accts = set(tr["src"]) | set(tr["dst"])
val = meta[meta["split"] == "val"].merge(xgb, on="edge_id")

print(f"{'XGBoost alone':35s} val PR-AUC={average_precision_score(val['y'], val['xgb']):.4f}")

for path in sorted(PROC.glob("gnn_scores*.parquet")):
    g = pd.read_parquet(path)
    col = "score" if "score" in g.columns else [c for c in g.columns if "score" in c][0]
    df = val.merge(g[["edge_id", col]].rename(columns={col: "gnn"}), on="edge_id")
    seen = df["src"].isin(seen_accts) & df["dst"].isin(seen_accts)
    rx, rg = df["xgb"].rank(pct=True), df["gnn"].rank(pct=True)
    final = rx.where(~seen, 0.5 * rx + 0.5 * rg)
    print(f"{path.name:35s} val PR-AUC={average_precision_score(df['y'], final):.4f}")