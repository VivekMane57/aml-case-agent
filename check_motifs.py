import pandas as pd
from src.features import motif_features as m

edges = pd.read_parquet("data/processed/edges.parquet")
edges["timestamp"] = pd.to_datetime(edges["timestamp"])
train = edges[edges["split"] == "train"]
print("Columns:", list(train.columns))

for days in (7, 30, 90):
    out = m.motif_features(train, window=pd.Timedelta(days=days))
    t = train[["edge_id", "y"]].merge(out, on="edge_id")
    print(f"\n=== window {days}d: loop length ===")
    print(t.groupby("cycle_len")["y"].agg(["mean", "count"]).to_string())
    if days == 7:
        bins = [-0.001, 0, 0.5, 0.8, 1.2, 10]
        print("\n--- pass-through ratio (0 = no recent inflow) ---")
        print(t.groupby(pd.cut(t["passthrough_ratio"], bins), observed=True)["y"]
               .agg(["mean", "count"]).to_string())