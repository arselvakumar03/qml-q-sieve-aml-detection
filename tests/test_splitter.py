from src.data.splitter import chronological_split


def test_strict_60_10_10_20_split(transaction_frame):
    expanded = transaction_frame.loc[
        transaction_frame.index.repeat(10)
    ].reset_index(drop=True)
    expanded["timestamp"] += expanded.index.to_series().astype("timedelta64[s]")

    split = chronological_split(expanded)

    assert [len(split.train), len(split.val_a), len(split.val_b), len(split.test)] == [
        48,
        8,
        8,
        16,
    ]
    assert split.train["timestamp"].max() <= split.val_a["timestamp"].min()
    assert split.val_a["timestamp"].max() <= split.val_b["timestamp"].min()
    assert split.val_b["timestamp"].max() <= split.test["timestamp"].min()

