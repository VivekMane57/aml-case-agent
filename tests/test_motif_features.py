import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.features.motif_features import motif_features  # noqa: E402


def run(rows):
    df = pd.DataFrame(rows, columns=["src", "dst", "amount", "hour"])
    df["timestamp"] = pd.Timestamp("2026-01-01") + pd.to_timedelta(df["hour"], unit="h")
    df["edge_id"] = range(len(df))
    return motif_features(df).set_index("edge_id")


def test_three_hop_loop():
    out = run([("A", "B", 100, 1), ("B", "C", 90, 2), ("C", "A", 80, 3)])
    assert out.loc[2, "cycle_len"] == 3
    assert out.loc[2, "cycle_edge_ids"] == "0,1"


def test_wrong_time_order_is_not_a_loop():
    out = run([("B", "C", 90, 1), ("A", "B", 100, 2), ("C", "A", 80, 3)])
    assert out["cycle_len"].max() == 0


def test_same_timestamp_is_not_visible():
    out = run([("A", "B", 100, 1), ("B", "A", 100, 1)])
    assert out["cycle_len"].max() == 0


def test_passthrough():
    out = run([("A", "B", 100, 1), ("B", "C", 90, 3)])
    assert round(float(out.loc[1, "passthrough_ratio"]), 2) == 0.9
    assert out.loc[1, "hours_since_inflow"] == 2