"""
Time-ordered cycle and pass-through features (past transactions only).

Input:  data/processed/edges.parquet
Output: data/processed/motif_features.parquet   (keyed by edge_id)

Run:
    python src/features/motif_features.py
"""
from __future__ import annotations

from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd

PROC = Path("data/processed")
WINDOW = pd.Timedelta("7D")   # choose on validation only
MAX_HOPS = 4                  # longest loop, counting the current transfer
CAP = 20                      # stored incoming edges per account


def find_path(incoming, node, target, before, since, hops, visited):
    """Walk backwards in time from node until target is reached."""
    for ts, src, amt, eid in reversed(incoming.get(node, ())):
        if ts >= before:
            continue
        if ts < since:
            break
        if src == target:
            return [(eid, amt)]
        if hops > 1 and src not in visited:
            rest = find_path(incoming, src, target, ts, since, hops - 1, visited | {src})
            if rest:
                return rest + [(eid, amt)]
    return None


def motif_features(edges: pd.DataFrame, window=WINDOW) -> pd.DataFrame:
    e = edges.sort_values("timestamp", kind="mergesort")
    ts = e["timestamp"].to_numpy().astype("datetime64[s]").astype("int64").tolist()
    src, dst = e["src"].tolist(), e["dst"].tolist()
    amt, eid = e["amount"].tolist(), e["edge_id"].tolist()
    win = int(window.total_seconds())

    n = len(e)
    cycle_len = np.zeros(n, dtype=np.int8)
    cycle_ratio = np.zeros(n, dtype=np.float32)
    passthrough = np.zeros(n, dtype=np.float32)
    hours = np.full(n, np.nan, dtype=np.float32)
    cycle_ids = [""] * n

    incoming = defaultdict(lambda: deque(maxlen=CAP))
    start = 0
    while start < n:
        end = start
        while end < n and ts[end] == ts[start]:
            end += 1
        for i in range(start, end):          # read before write: same-time rows unseen
            u, v, since = src[i], dst[i], ts[i] - win
            if u != v:
                path = find_path(incoming, u, v, ts[i], since, MAX_HOPS - 1, {u, v})
                if path:
                    amounts = [a for _, a in path] + [amt[i]]
                    cycle_len[i] = len(amounts)
                    cycle_ratio[i] = min(amounts) / max(amounts) if max(amounts) else 0.0
                    cycle_ids[i] = ",".join(str(x) for x, _ in path)
            prior = [r for r in incoming.get(u, ()) if r[0] >= since]
            if prior:
                inflow = sum(r[2] for r in prior)
                passthrough[i] = min(amt[i] / inflow, 10.0) if inflow else 0.0
                hours[i] = (ts[i] - prior[-1][0]) / 3600
        for i in range(start, end):
            incoming[dst[i]].append((ts[i], src[i], amt[i], eid[i]))
        start = end

    return pd.DataFrame({
        "edge_id": eid,
        "cycle_len": cycle_len,
        "cycle_amt_ratio": cycle_ratio,
        "cycle_edge_ids": cycle_ids,
        "passthrough_ratio": passthrough,
        "hours_since_inflow": hours,
    })


def main() -> None:
    edges = pd.read_parquet(PROC / "edges.parquet")
    edges["timestamp"] = pd.to_datetime(edges["timestamp"])
    out = motif_features(edges)
    out.to_parquet(PROC / "motif_features.parquet", index=False)

    print(f"Rows: {len(out):,} | transfers closing a loop: {(out['cycle_len'] > 0).sum():,}")
    check = edges[["edge_id", "y", "split"]].merge(out, on="edge_id")
    train = check[check["split"] == "train"]          # inspect train only
    print("Train laundering rate by loop length (0 = no loop):")
    print(train.groupby("cycle_len")["y"].agg(["mean", "count"]).to_string())
    print(f"Saved: {PROC / 'motif_features.parquet'}")


if __name__ == "__main__":
    main()