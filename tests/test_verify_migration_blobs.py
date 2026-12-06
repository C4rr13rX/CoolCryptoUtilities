from __future__ import annotations

import json
import sqlite3

from serverless.hybrid import verify_migration as verifier


class _Client:
    pass


class _Storage:
    bucket = "synthetic"
    client = _Client()


class _Store:
    storage = _Storage()

    def __init__(self, entries, blobs):
        self.entries = entries
        self.blobs = blobs
        self.reads = []

    def read_blob_index(self, table):
        assert table == "organism_snapshots"
        return list(self.entries)

    def read_blob(self, table, ident, *, sha256=None):
        self.reads.append((str(ident), sha256))
        return self.blobs.get(sha256 if sha256 else str(ident))


def _source():
    conn = sqlite3.connect(":memory:")
    conn.execute(
        "CREATE TABLE organism_snapshots (ts REAL PRIMARY KEY, payload TEXT NOT NULL)"
    )
    rows = [(1.0, '{"a":1}'), (2.0, '{"a":2}')]
    conn.executemany("INSERT INTO organism_snapshots VALUES (?, ?)", rows)
    conn.commit()
    return conn, rows


def test_verifier_reads_digest_objects_and_checks_index_coverage(monkeypatch, capsys):
    conn, rows = _source()
    entries = [
        {"id": "1", "ts": 1.0, "blob_sha256": "a" * 64},
        {"id": "2", "ts": 2.000001, "blob_sha256": "b" * 64},
    ]
    store = _Store(entries, {"a" * 64: json.loads(rows[0][1]),
                             "b" * 64: json.loads(rows[1][1])})
    monkeypatch.setattr(verifier, "problems", [])
    monkeypatch.setattr(verifier, "checks", 0)
    try:
        verifier.verify_blobs(store, conn, sample=2)
        output = capsys.readouterr().out
        assert "index covers every source row" in output
        assert "sampled blobs byte-identical" in output
        assert not verifier.problems
        assert store.reads == [("1", "a" * 64), ("2", "b" * 64)]
    finally:
        conn.close()


def test_verifier_reports_missing_or_duplicate_index_ids(monkeypatch, capsys):
    conn, _ = _source()
    store = _Store([{"id": "1", "ts": 1.0}, {"id": "1", "ts": 1.0}], {})
    monkeypatch.setattr(verifier, "problems", [])
    monkeypatch.setattr(verifier, "checks", 0)
    try:
        verifier.verify_blobs(store, conn, sample=1)
        output = capsys.readouterr().out
        assert "[FAIL] organism_snapshots: remote index IDs unique" in output
        assert "[FAIL] organism_snapshots: index covers every source row" in output
        assert "[FAIL] organism_snapshots: sampled blobs byte-identical" in output
    finally:
        conn.close()


def test_verifier_keeps_legacy_id_blob_support(monkeypatch):
    conn, rows = _source()
    store = _Store(
        [{"id": "1", "ts": 1.0}, {"id": "2", "ts": 2.0}],
        {"1": json.loads(rows[0][1]), "2": json.loads(rows[1][1])},
    )
    monkeypatch.setattr(verifier, "problems", [])
    monkeypatch.setattr(verifier, "checks", 0)
    try:
        verifier.verify_blobs(store, conn, sample=2)
        assert store.reads == [("1", None), ("2", None)]
        assert not verifier.problems
    finally:
        conn.close()
