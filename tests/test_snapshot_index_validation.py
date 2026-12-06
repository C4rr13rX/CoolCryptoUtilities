from __future__ import annotations

import pytest

from serverless.hybrid.sync_organism_snapshots import _validated_index


@pytest.mark.parametrize("field,value", [
    ("bytes", True), ("raw_bytes", False),
    ("bytes", -1), ("raw_bytes", 1.5), ("bytes", "12"),
])
def test_index_rejects_invalid_byte_sizes(field, value):
    row = {"id": "1", "ts": 1.0, field: value}
    with pytest.raises(RuntimeError, match="byte size"):
        _validated_index([row])


def test_legacy_index_may_omit_size_fields():
    assert _validated_index([{"id": "1", "ts": 1.0}])["1"]["ts"] == 1.0


def test_content_addressed_index_requires_both_valid_sizes():
    digest = "a" * 64
    with pytest.raises(RuntimeError, match="missing byte sizes"):
        _validated_index([{"id": "1", "ts": 1.0, "blob_sha256": digest}])

    valid = {"id": "1", "ts": 1.0, "blob_sha256": digest,
             "bytes": 10, "raw_bytes": 20}
    assert "1" in _validated_index([valid])
