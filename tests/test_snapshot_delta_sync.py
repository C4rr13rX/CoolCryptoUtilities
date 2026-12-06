from __future__ import annotations

import gzip
import hashlib
import json
import sqlite3

import pytest

from serverless.hybrid.sync_organism_snapshots import (
    SYNC_STATE_KEY,
    SYNC_STATE_FORMAT,
    sync_changes,
    checkpoint_baseline,
    snapshot_status,
    main as snapshot_main,
)


class StoreError(Exception):
    def __init__(self, code):
        super().__init__(str(code))
        self.code = code


class FakeGCS:
    is_gcs = True

    def __init__(self, *, with_checkpoint=True):
        self.objects = {}
        self.generations = {}
        self.fail_checkpoint_once = False
        if with_checkpoint:
            self.objects[SYNC_STATE_KEY] = json.dumps({
                "format": SYNC_STATE_FORMAT, "high_watermark": 0,
            }).encode()
            self.generations[SYNC_STATE_KEY] = 1

    def get_object(self, *, Bucket, Key):
        if Key not in self.objects:
            raise StoreError(404)
        return {
            "Body": _Body(self.objects[Key]),
            "Generation": self.generations[Key],
        }

    def put_object(self, *, Bucket, Key, Body, IfGenerationMatch=None, **kwargs):
        if Key == SYNC_STATE_KEY and self.fail_checkpoint_once:
            self.fail_checkpoint_once = False
            raise StoreError(500)
        current = self.generations.get(Key, 0)
        if IfGenerationMatch is not None and int(IfGenerationMatch) != current:
            raise StoreError(412)
        self.objects[Key] = Body if isinstance(Body, bytes) else Body.read()
        self.generations[Key] = current + 1
        return {"Generation": self.generations[Key]}


class _Body:
    def __init__(self, value):
        self.value = value

    def read(self):
        return self.value


class FakeStorage:
    bucket = "fixture"

    def __init__(self, client):
        self.client = client


class FakeMarketStore:
    def __init__(self, client):
        self.storage = FakeStorage(client)
        self.index = [
            {"id": "1", "ts": 1.0, "bytes": 7, "raw_bytes": 6},
            {"id": "2", "ts": 2.0, "bytes": 7, "raw_bytes": 6},
        ]
        self.index_generation = 5
        self.blobs = {"1": b"before", "2": b"delete-me"}
        self.immutable_blobs = {}
        self.cas_conflict_once = False

    def read_blob_index_versioned(self, table):
        return list(self.index), self.index_generation

    def write_blob(self, table, ident, payload):
        raw = payload.encode() if isinstance(payload, str) else payload
        packed = gzip.compress(raw)
        self.blobs[str(ident)] = packed
        return len(packed)

    def write_blob_immutable(self, table, payload):
        raw = payload.encode() if isinstance(payload, str) else payload
        digest = hashlib.sha256(raw).hexdigest()
        packed = gzip.compress(raw, compresslevel=6, mtime=0)
        self.immutable_blobs.setdefault(digest, packed)
        assert hashlib.sha256(gzip.decompress(self.immutable_blobs[digest])).hexdigest() == digest
        return len(packed), digest

    def write_blob_index(self, table, entries, *, expected_generation=None):
        if self.cas_conflict_once:
            self.cas_conflict_once = False
            self.index.append({"id": "999", "ts": 99.0, "bytes": 4, "raw_bytes": 4})
            self.index_generation += 1
        if int(expected_generation) != self.index_generation:
            raise StoreError(412)
        self.index = list(entries)
        self.index_generation += 1
        return self.index_generation


def make_db(path, *, rows=()):
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE organism_snapshots (ts REAL PRIMARY KEY, payload TEXT NOT NULL)"
    )
    conn.execute(
        """CREATE TABLE _cloud_change_log (
            change_id INTEGER PRIMARY KEY AUTOINCREMENT,
            table_name TEXT NOT NULL, pk_json TEXT NOT NULL,
            operation TEXT NOT NULL, changed_at INTEGER NOT NULL
        )"""
    )
    conn.executemany("INSERT INTO organism_snapshots VALUES (?,?)", rows)
    conn.commit()
    conn.close()


def add_event(path, ts, operation="upsert"):
    conn = sqlite3.connect(path)
    conn.execute(
        "INSERT INTO _cloud_change_log(table_name,pk_json,operation,changed_at) "
        "VALUES(?,?,?,?)",
        ("organism_snapshots", json.dumps({"ts": float(ts)}), operation, 1),
    )
    conn.commit()
    conn.close()


def test_updates_and_deletes_commit_index_then_checkpoint(tmp_path):
    path = tmp_path / "db.sqlite"
    make_db(path, rows=[(1.0, "updated payload")])
    add_event(path, 1.0, "upsert")
    add_event(path, 2.0, "delete")
    client = FakeGCS()
    store = FakeMarketStore(client)

    result = sync_changes(store, path, max_rows=50, batch_bytes=1024)

    assert result["high_watermark"] == 2
    assert result["payloads_written"] == 1
    assert [(item["id"], item["ts"]) for item in store.index] == [("1", 1.0)]
    digest = hashlib.sha256(b"updated payload").hexdigest()
    assert gzip.decompress(store.immutable_blobs[digest]) == b"updated payload"
    assert store.blobs["2"] == b"delete-me"  # index removal; blob is left as an orphan
    checkpoint = json.loads(client.objects[SYNC_STATE_KEY])
    assert checkpoint["high_watermark"] == 2
    assert checkpoint["index_generation"] == store.index_generation
    conn = sqlite3.connect(path)
    assert conn.execute("SELECT count(*) FROM _cloud_change_log").fetchone()[0] == 0
    conn.close()


def test_timestamp_primary_key_change_replaces_existing_index_record(tmp_path):
    path = tmp_path / "timestamp-change.sqlite"
    make_db(path, rows=[(1.0, "new timestamp")])
    conn = sqlite3.connect(path)
    conn.execute("UPDATE organism_snapshots SET ts=3.0 WHERE ts=1.0")
    conn.commit()
    conn.close()
    add_event(path, 1.0, "delete")
    add_event(path, 3.0, "upsert")
    store = FakeMarketStore(FakeGCS())

    result = sync_changes(store, path)

    assert result["high_watermark"] == 2
    assert [(item["id"], item["ts"]) for item in store.index] == [("2", 2.0), ("1", 3.0)]
    digest = hashlib.sha256(b"new timestamp").hexdigest()
    assert gzip.decompress(store.immutable_blobs[digest]) == b"new timestamp"


def test_index_generation_conflict_retries_without_dropping_concurrent_entry(tmp_path):
    path = tmp_path / "cas.sqlite"
    make_db(path, rows=[(1.0, "changed")])
    add_event(path, 1.0)
    store = FakeMarketStore(FakeGCS())
    store.cas_conflict_once = True

    result = sync_changes(store, path, retries=3)

    assert result["high_watermark"] == 1
    assert {item["id"] for item in store.index} == {"1", "2", "999"}
    digest = hashlib.sha256(b"changed").hexdigest()
    assert gzip.decompress(store.immutable_blobs[digest]) == b"changed"


def test_checkpoint_failure_is_replayable_on_next_run(tmp_path):
    path = tmp_path / "retry.sqlite"
    make_db(path, rows=[(1.0, "changed")])
    add_event(path, 1.0)
    client = FakeGCS()
    client.fail_checkpoint_once = True
    store = FakeMarketStore(client)

    with pytest.raises(StoreError):
        sync_changes(store, path)
    assert json.loads(client.objects[SYNC_STATE_KEY])["high_watermark"] == 0
    digest = hashlib.sha256(b"changed").hexdigest()
    assert gzip.decompress(store.immutable_blobs[digest]) == b"changed"

    result = sync_changes(store, path)
    assert result["high_watermark"] == 1
    assert json.loads(client.objects[SYNC_STATE_KEY])["high_watermark"] == 1


def test_missing_verified_baseline_fails_closed_before_cloud_writes(tmp_path):
    path = tmp_path / "no-baseline.sqlite"
    make_db(path, rows=[(1.0, "changed")])
    add_event(path, 1.0)
    client = FakeGCS(with_checkpoint=False)
    store = FakeMarketStore(client)

    with pytest.raises(RuntimeError, match="no verified snapshot baseline"):
        sync_changes(store, path)
    assert client.objects == {}
    assert store.blobs["1"] == b"before"


def test_missing_upsert_row_fails_closed_before_any_cloud_write(tmp_path):
    path = tmp_path / "missing-upsert.sqlite"
    make_db(path)
    add_event(path, 1.0, "upsert")
    client = FakeGCS()
    store = FakeMarketStore(client)

    with pytest.raises(RuntimeError, match="upsert has no matching local row"):
        sync_changes(store, path)
    assert store.index_generation == 5
    assert store.blobs["1"] == b"before"
    assert store.immutable_blobs == {}
    assert json.loads(client.objects[SYNC_STATE_KEY])["high_watermark"] == 0


def test_stale_delete_and_unknown_operation_fail_before_cloud_writes(tmp_path):
    path = tmp_path / "invalid-operations.sqlite"
    make_db(path, rows=[(1.0, "still here")])
    add_event(path, 1.0, "delete")
    store = FakeMarketStore(FakeGCS())
    with pytest.raises(RuntimeError, match="delete still has a local row"):
        sync_changes(store, path)
    assert store.index_generation == 5

    path2 = tmp_path / "unknown-operation.sqlite"
    make_db(path2, rows=[(1.0, "payload")])
    add_event(path2, 1.0, "replace")
    store2 = FakeMarketStore(FakeGCS())
    with pytest.raises(RuntimeError, match="unsupported operation"):
        sync_changes(store2, path2)
    assert store2.index_generation == 5


def test_row_limit_never_splits_repeated_snapshot_key(tmp_path):
    path = tmp_path / "split-key-row-limit.sqlite"
    make_db(path, rows=[(1.0, "final")])
    add_event(path, 1.0, "delete")
    add_event(path, 1.0, "upsert")
    store = FakeMarketStore(FakeGCS())

    result = sync_changes(store, path, max_rows=1)

    assert result["changes"] == 0
    assert result["high_watermark"] == 0
    assert store.index_generation == 5
    assert store.blobs["1"] == b"before"


def test_planning_ceiling_fails_closed_before_any_cloud_write(tmp_path, monkeypatch):
    path = tmp_path / "planning-ceiling.sqlite"
    make_db(path, rows=[(1.0, "one"), (2.0, "two"), (3.0, "three")])
    add_event(path, 1.0)
    add_event(path, 2.0)
    add_event(path, 3.0)
    monkeypatch.setattr(
        "serverless.hybrid.sync_organism_snapshots.MAX_PENDING_SNAPSHOT_EVENTS", 2
    )
    store = FakeMarketStore(FakeGCS())

    with pytest.raises(RuntimeError, match="planning safety ceiling"):
        sync_changes(store, path)
    assert store.index_generation == 5
    assert store.immutable_blobs == {}


def test_byte_limit_stops_before_next_complete_key(tmp_path):
    path = tmp_path / "byte-limit.sqlite"
    make_db(path, rows=[(1.0, "small"), (2.0, "too-large")])
    add_event(path, 1.0, "upsert")
    add_event(path, 2.0, "upsert")
    store = FakeMarketStore(FakeGCS())

    result = sync_changes(store, path, max_rows=50, batch_bytes=6)

    assert result["high_watermark"] == 1
    assert result["changes"] == 1
    assert [item["ts"] for item in store.index] == [1.0, 2.0]


def test_duplicate_index_ids_fail_before_cloud_writes(tmp_path):
    path = tmp_path / "duplicate-index.sqlite"
    make_db(path, rows=[(1.0, "updated")])
    add_event(path, 1.0)
    store = FakeMarketStore(FakeGCS())
    store.index.append(dict(store.index[0]))

    with pytest.raises(RuntimeError, match="duplicate blob IDs"):
        sync_changes(store, path)
    assert store.blobs["1"] == b"before"
    assert store.index_generation == 5


def test_baseline_checkpoint_cannot_move_backwards():
    client = FakeGCS()
    store = FakeMarketStore(client)
    checkpoint_baseline(store, high_watermark=42)
    with pytest.raises(RuntimeError, match="must never move backwards"):
        checkpoint_baseline(store, high_watermark=0)
    assert json.loads(client.objects[SYNC_STATE_KEY])["high_watermark"] == 42


def test_checkpoint_baseline_creates_and_advances_checkpoint():
    client = FakeGCS(with_checkpoint=False)
    store = FakeMarketStore(client)

    # 1. Initial creation when no checkpoint exists (generation 0 -> 1)
    res1 = checkpoint_baseline(store, high_watermark=0)
    assert res1["format"] == SYNC_STATE_FORMAT
    assert res1["high_watermark"] == 0
    assert res1["generation"] == 1
    assert res1["previous_watermark"] is None
    assert json.loads(client.objects[SYNC_STATE_KEY])["high_watermark"] == 0

    # 2. Advance checkpoint to new watermark
    res2 = checkpoint_baseline(store, high_watermark=42)
    assert res2["high_watermark"] == 42
    assert res2["generation"] == 2
    assert res2["previous_watermark"] == 0
    assert json.loads(client.objects[SYNC_STATE_KEY])["high_watermark"] == 42

    # Negative watermark rejected
    with pytest.raises(ValueError, match="high_watermark must be non-negative"):
        checkpoint_baseline(store, high_watermark=-5)


def test_snapshot_status_offline_and_online(tmp_path):
    path = tmp_path / "status.sqlite"
    make_db(path, rows=[(10.0, "payload1"), (20.0, "payload2")])
    add_event(path, 10.0)
    add_event(path, 20.0)

    # Offline check (store=None)
    st_offline = snapshot_status(path, None)
    assert st_offline["local_snapshots_exist"] is True
    assert st_offline["local_rows"] == 2
    assert st_offline["local_max_ts"] == 20.0
    assert st_offline["journal_installed"] is True
    assert st_offline["journal_total_changes"] == 2
    assert st_offline["journal_max_change_id"] == 2
    assert st_offline["cloud_status"] == "offline_or_not_configured"
    assert st_offline["pending_journal_changes"] == 2

    # Online check with checkpoint at high_watermark=1
    client = FakeGCS(with_checkpoint=True)
    client.objects[SYNC_STATE_KEY] = json.dumps({
        "format": SYNC_STATE_FORMAT, "high_watermark": 1,
    }).encode()
    store = FakeMarketStore(client)

    st_online = snapshot_status(path, store)
    assert st_online["remote_watermark"] == 1
    assert st_online["remote_generation"] == 1
    assert st_online["pending_journal_changes"] == 1  # 2 - 1 = 1


def test_snapshot_main_cli_status_and_dry_run(tmp_path, monkeypatch, capsys):
    path = tmp_path / "cli.sqlite"
    make_db(path, rows=[(5.0, "test")])
    add_event(path, 5.0)

    # 1. Offline status CLI
    monkeypatch.setattr("sys.argv", ["sync_organism_snapshots.py", "--sqlite", str(path), "--status"])
    ret = snapshot_main()
    assert ret == 0
    captured = capsys.readouterr()
    assert '"local_rows": 1' in captured.out
    assert '"journal_total_changes": 1' in captured.out

    # 2. Offline default dry-run CLI
    monkeypatch.delenv("HYBRID_STORAGE_PROVIDER", raising=False)
    monkeypatch.delenv("HYBRID_BUCKET", raising=False)
    monkeypatch.setattr("sys.argv", ["sync_organism_snapshots.py", "--sqlite", str(path)])
    ret = snapshot_main()
    assert ret == 0
    captured = capsys.readouterr()
    assert "OFFLINE DRY RUN: organism_snapshots rows=1" in captured.out

