import pandas as pd

from src.sieve.graph_features import build_feature_frame


def test_future_rows_do_not_change_past_features(transaction_frame):
    first = build_feature_frame(transaction_frame.iloc[:5])
    complete = build_feature_frame(transaction_frame)

    pd.testing.assert_frame_equal(
        first.drop(columns=["timestamp"]),
        complete.iloc[:5].drop(columns=["timestamp"]),
    )


def test_current_edge_is_not_visible_to_its_own_features(transaction_frame):
    features = build_feature_frame(transaction_frame.iloc[:1])

    assert features.iloc[0]["sender_out_degree_1h"] == 0
    assert features.iloc[0]["receiver_in_degree_1h"] == 0
    assert features.iloc[0]["first_time_counterparty"] == 1


def test_composite_bank_identity_drives_cross_bank_feature(transaction_frame):
    features = build_feature_frame(transaction_frame)

    assert features.iloc[3]["cross_bank"] == 1
    assert transaction_frame.iloc[3]["sender_id"] != transaction_frame.iloc[3]["receiver_id"]

