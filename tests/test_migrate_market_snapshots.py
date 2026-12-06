from __future__ import annotations

import hashlib
import sqlite3
from copy import deepcopy
from types import SimpleNamespace

import pytest

from serverless.hybrid.migrate_market import migrate_blobs


class _Client:
    is_gcs = True


class _Storage:
    client = _Client()


class _Store:
    def __init__(self, existing=(), generation=0, fail_cas=False, read_error=None,
                 corrupt_readback=None):
        self.storage = _Storage()
        self.index = list(existing)
        self.generation = generation
        self.fail_cas = fail_cas
        self.read_error = read_error
        self.corrupt_readback = corrupt_readback
        self.uploads = []
        self.write_args = []

    def read_blob_index_versioned(self, table):
        assert table == "organism_snapshots"
        if self.read_error:
            raise self.read_error
        if self.corrupt_readback is not None and self.generation:
            return self.corrupt_readback(list(self.index)), self.generation
        return list(self.index), self.generation

    def write_blob_immutable(self, table, payload):
        assert table == "organism_snapshots"
        raw = payload.encode() if isinstance(payload, str) else payload
        digest = hashlib.sha256(raw).hexdigest()
        self.uploads.append((raw, digest))
        return len(raw) + 10, digest

    def write_blob(self, *args, **kwargs):  # pragma: no cover - must never be called
        raise AssertionError("snapshot baseline must not use mutable ID-based blobs")

    def write_blob_index(self, table, entries, *, expected_generation=None):
        self.write_args.append(expected_generation)
        if self.fail_cas:
            self.generation += 1
            raise RuntimeError("generation precondition failed")
        assert expected_generation == self.generation
        self.index = deepcopy(entries)
        self.generation += 1
        return len(entries)


def _db(rows):
    conn = sqlite3.connect(":memory:")
    conn.execute(
        "CREATE TABLE organism_snapshots (ts REAL PRIMARY KEY, payload TEXT NOT NULL)"
    )
    conn.executemany("INSERT INTO organism_snapshots VALUES (?, ?)", rows)
    conn.commit()
    return conn


def test_snapshot_baseline_refuses_existing_index_before_payload_writes():
    store = _Store(existing=[{"id": "old", "ts": 1.0}], generation=7)
    conn = _db([(2.0, '{"v":2}')])
    try:
        with pytest.raises(RuntimeError, match="index already exists"):
            migrate_blobs(store, conn, "organism_snapshots", False, True)
        assert store.uploads == []
        assert store.write_args == []
    finally:
        conn.close()


def test_snapshot_baseline_uses_immutable_blobs_and_create_only_index_cas():
    store = _Store()
    conn = _db([(1.0, '{"v":1}'), (2.0, '{"v":2}')])
    try:
        result = migrate_blobs(store, conn, "organism_snapshots", False, True,
                               batch_size=1, workers=2)
        assert result["rows"] == 2
        assert store.write_args == [0]
        assert store.generation == 1
        assert [item["id"] for item in store.index] == ["1", "2"]
        assert all(len(item["blob_sha256"]) == 64 for item in store.index)
        assert [item["blob_sha256"] for item in store.index] == [
            hashlib.sha256(b'{"v":1}').hexdigest(),
            hashlib.sha256(b'{"v":2}').hexdigest(),
        ]
    finally:
        conn.close()


def test_snapshot_baseline_cas_race_leaves_only_unindexed_immutable_objects():
    store = _Store(fail_cas=True)
    conn = _db([(1.0, '{"v":1}')])
    try:
        with pytest.raises(RuntimeError, match="generation precondition"):
            migrate_blobs(store, conn, "organism_snapshots", False, True)
        assert len(store.uploads) == 1
        assert store.index == []
        assert store.write_args == [0]
    finally:
        conn.close()


def test_snapshot_baseline_propagates_index_auth_failure_before_upload():
    store = _Store(read_error=PermissionError("access denied"))
    conn = _db([(1.0, '{"v":1}')])
    try:
        with pytest.raises(PermissionError, match="access denied"):
            migrate_blobs(store, conn, "organism_snapshots", False, True)
        assert store.uploads == []
    finally:
        conn.close()


def test_snapshot_baseline_readback_checks_compressed_and_raw_sizes():
    def corrupt(entries):
        entries[0]["bytes"] += 1
        return entries

    store = _Store(corrupt_readback=corrupt)
    conn = _db([(1.0, '{"v":1}')])
    try:
        with pytest.raises(RuntimeError, match="readback did not match"):
            migrate_blobs(store, conn, "organism_snapshots", False, True)
    finally:
        conn.close()


@pytest.mark.parametrize("corrupt,match", [
    (lambda rows: rows[0].update(id=""), "invalid or duplicate key"),
    (lambda rows: rows[0].update(ts=float("nan")), "invalid or duplicate key"),
])
def test_snapshot_baseline_readback_rejects_invalid_index_keys(corrupt, match):
    def alter(entries):
        corrupt(entries)
        return entries

    store = _Store(corrupt_readback=alter)
    conn = _db([(1.0, '{"v":1}')])
    try:
        with pytest.raises(RuntimeError, match=match):
            migrate_blobs(store, conn, "organism_snapshots", False, True)
    finally:
        conn.close()


def test_snapshot_baseline_rejects_non_gcs_before_upload():
    store = _Store()
    store.storage.client.is_gcs = False
    conn = _db([(1.0, '{"v":1}')])
    try:
        with pytest.raises(RuntimeError, match="requires a GCS client"):
            migrate_blobs(store, conn, "organism_snapshots", False, True)
        assert store.uploads == []
        assert store.write_args == []
    finally:
        conn.close()


def test_snapshot_baseline_rejects_nonpositive_rowids_before_upload():
    store = _Store()
    conn = _db([(1.0, '{"v":1}')])
    conn.execute("UPDATE organism_snapshots SET rowid = -1")
    conn.commit()
    try:
        with pytest.raises(RuntimeError, match="positive SQLite rowids"):
            migrate_blobs(store, conn, "organism_snapshots", False, True)
        assert store.uploads == []
    finally:
        conn.close()


def test_partial_snapshot_baseline_is_rejected_without_uploads():
    store = _Store()
    conn = _db([(1.0, '{"v":1}')])
    try:
        with pytest.raises(RuntimeError, match="partial organism snapshot baselines"):
            migrate_blobs(store, conn, "organism_snapshots", False, True, limit=1)
        assert store.uploads == []
    finally:
        conn.close()


def test_cli_returns_nonzero_when_snapshot_baseline_is_refused(tmp_path, monkeypatch, capsys):
    from serverless.hybrid import migrate_market

    source = _db([(1.0, '{"v":1}')])
    db_path = tmp_path / "market.db"
    destination = sqlite3.connect(db_path)
    source.backup(destination)
    destination.close()
    source.close()

    store = _Store(existing=[{"id": "old", "ts": 0.5}], generation=3)
    storage = SimpleNamespace(stats=SimpleNamespace(s3_puts=0), client=store.storage.client)
    monkeypatch.setattr(migrate_market, "SmartStorage", lambda **kwargs: storage)
    monkeypatch.setattr(migrate_market, "MarketStore", lambda storage: store)
    monkeypatch.setattr("sys.argv", ["migrate_market", "--sqlite", str(db_path),
                                    "--tables", "organism_snapshots"])
    assert migrate_market.main() == 1
    assert "migration failed for organism_snapshots" in capsys.readouterr().out
