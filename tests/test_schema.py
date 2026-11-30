from src.data.schema import load_transactions


def test_loads_duplicate_account_header_and_sorts(aml_csv):
    loaded = load_transactions(aml_csv)

    assert loaded.frame["timestamp"].is_monotonic_increasing
    assert loaded.frame.iloc[0]["sender_id"] == "003:A"
    assert loaded.frame.iloc[0]["receiver_id"] == "003:A"
    assert loaded.frame.iloc[1]["sender_id"] == "001:A"
    assert loaded.frame.iloc[1]["receiver_id"] == "002:B"
    assert loaded.frame["original_row_id"].tolist() == [1, 0]


def test_rejects_schema_drift(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("Timestamp,Account\n2022/09/01 00:00,A\n", encoding="utf-8")

    try:
        load_transactions(path)
    except ValueError as exc:
        assert "Unexpected IBM AML schema" in str(exc)
    else:
        raise AssertionError("Schema drift was not rejected.")

