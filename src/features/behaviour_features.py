"""Per-sender behaviour mismatch features, built from strictly earlier transactions only.

Idea adapted from Kaur et al. (ICSCA 2026), Sec. 5.1: compare each event with the
entity's own usual behaviour. Rows sharing a timestamp never see each other.

Input:  data/processed/edges.parquet
Output: data/processed/behaviour_features.parquet (edge_id + new columns)
"""
from pathlib import Path

import pandas as pd

PROC = Path("data/processed")
COLUMNS = {
    "payment_type": "payment_type_share",
    "cross_border": "cross_border_share",
    "same_currency": "same_currency_share",
    "hour": "hour_share",
}


def behaviour_features(edges: pd.DataFrame) -> pd.DataFrame:
    """For each row: share of the sender's earlier transactions with the same value."""
    ts = pd.to_datetime(edges["timestamp"])
    df = edges[["edge_id", "src", *COLUMNS]].assign(timestamp=ts)

    # rank(method="min") - 1 = number of strictly earlier rows in the group
    total = df.groupby("src")["timestamp"].rank(method="min") - 1
    out = pd.DataFrame({"edge_id": df["edge_id"]})
    for col, name in COLUMNS.items():
        same = df.groupby(["src", col])["timestamp"].rank(method="min") - 1
        out[name] = (same / total.where(total > 0)).astype("float32")  # NaN = no history
    out["sender_history_n"] = total.astype("int32")
    return out


def main() -> None:
    edges = pd.read_parquet(PROC / "edges.parquet")
    out = behaviour_features(edges)
    out.to_parquet(PROC / "behaviour_features.parquet", index=False)
    print(f"Rows: {len(out):,}")

    train = edges.loc[edges["split"] == "train", ["edge_id", "y"]].merge(out, on="edge_id")
    bins = [-0.001, 0, 0.1, 0.5, 0.9, 1.0]
    for name in COLUMNS.values():
        print(f"\n--- {name} (train) ---")
        print(train.groupby(pd.cut(train[name], bins), observed=True)["y"]
              .agg(["mean", "count"]).to_string())


if __name__ == "__main__":
    main()