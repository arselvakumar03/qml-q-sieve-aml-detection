import pytest

from src.quantum.backends import QBraidAdapter


def test_qbraid_batch_size_is_bounded():
    with pytest.raises(ValueError, match="between 15 and 25"):
        QBraidAdapter(batch_size=100)


def test_openquantum_requires_explicit_enablement():
    adapter = QBraidAdapter(device_id="openquantum:example", batch_size=20)

    with pytest.raises(ValueError, match="explicit enablement"):
        adapter.submit([object()], shots=100)

