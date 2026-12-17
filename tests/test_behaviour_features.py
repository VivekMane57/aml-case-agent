import pandas as pd

from src.features.behaviour_features import behaviour_features


def _edges(rows):
    df = pd.DataFrame(rows, columns=["src", "timestamp", "payment_type"])
    df["edge_id"] = range(len(df))
    df["cross_border"] = 0
    df["same_currency"] = 1
    df["hour"] = 10
    return df


def test_share_uses_only_earlier_rows():
    out = behaviour_features(_edges([
        ("A", "2023-01-01 10:00", "Cash"),
        ("A", "2023-01-02 10:00", "Cash"),
        ("A", "2023-01-03 10:00", "Wire"),
    ]))
    assert pd.isna(out["payment_type_share"][0])
    assert out["payment_type_share"][1] == 1.0
    assert out["payment_type_share"][2] == 0.0
    assert out["sender_history_n"].tolist() == [0, 1, 2]


def test_same_timestamp_rows_do_not_see_each_other():
    out = behaviour_features(_edges([
        ("A", "2023-01-01 10:00", "Cash"),
        ("A", "2023-01-01 10:00", "Cash"),
    ]))
    assert out["sender_history_n"].tolist() == [0, 0]
    assert out["payment_type_share"].isna().all()


def test_senders_are_separate_and_row_order_is_kept():
    out = behaviour_features(_edges([
        ("A", "2023-01-02 10:00", "Cash"),
        ("B", "2023-01-01 10:00", "Cash"),
        ("A", "2023-01-01 10:00", "Wire"),
    ]))
    assert out["edge_id"].tolist() == [0, 1, 2]
    assert out["sender_history_n"].tolist() == [1, 0, 0]
    assert out["payment_type_share"][0] == 0.0