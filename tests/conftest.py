from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest


@pytest.fixture
def transaction_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "original_row_id": range(8),
            "timestamp": pd.to_datetime(
                [
                    "2022-09-01 00:00",
                    "2022-09-01 00:05",
                    "2022-09-01 00:10",
                    "2022-09-01 00:15",
                    "2022-09-01 00:20",
                    "2022-09-01 00:25",
                    "2022-09-01 00:30",
                    "2022-09-01 00:35",
                ]
            ),
            "from_bank": ["001"] * 8,
            "from_account": ["A", "B", "C", "A", "D", "E", "F", "G"],
            "to_bank": ["001", "001", "001", "002", "001", "001", "001", "001"],
            "to_account": ["B", "C", "A", "D", "E", "F", "G", "A"],
            "amount_received": [100.0, 90.0, 80.0, 120.0, 70.0, 60.0, 50.0, 40.0],
            "receiving_currency": ["US Dollar"] * 8,
            "amount_paid": [100.0, 90.0, 80.0, 120.0, 70.0, 60.0, 50.0, 40.0],
            "payment_currency": ["US Dollar"] * 8,
            "payment_format": ["Wire"] * 8,
            "is_laundering": [0, 0, 1, 0, 0, 1, 0, 1],
            "sender_id": ["001:A", "001:B", "001:C", "001:A", "001:D", "001:E", "001:F", "001:G"],
            "receiver_id": ["001:B", "001:C", "001:A", "002:D", "001:E", "001:F", "001:G", "001:A"],
        }
    )


@pytest.fixture
def aml_csv(tmp_path: Path) -> Path:
    path = tmp_path / "LI-Small_Trans.csv"
    path.write_text(
        "\n".join(
            [
                "Timestamp,From Bank,Account,To Bank,Account,Amount Received,Receiving Currency,Amount Paid,Payment Currency,Payment Format,Is Laundering",
                "2022/09/01 00:10,001,A,002,B,10.0,US Dollar,10.0,US Dollar,Wire,0",
                "2022/09/01 00:05,003,A,003,A,20.0,Euro,21.0,US Dollar,Cheque,1",
            ]
        ),
        encoding="utf-8",
    )
    return path

