from __future__ import annotations

import json
import sqlite3

from serverless.hybrid.sync_sqlite_change_log import (
    CHANGE_SEGMENT_FORMAT,
    SNAPSHOT_TABLE,
    _prune_journal,
    _read_batch,
    sync_once,
)


def _db(path):
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE organism_snapshots (ts REAL PRIMARY KEY, payload TEXT NOT NULL)"
    )
    conn.execute("CREATE TABLE small_data (id INTEGER PRIMARY KEY, value TEXT)")
    conn.execute(
        """CREATE TABLE _cloud_change_log (
            change_id INTEGER PRIMARY KEY AUTOINCREMENT,
            table_name TEXT NOT NULL, pk_json TEXT NOT NULL,
            operation TEXT NOT NULL, changed_at INTEGER NOT NULL
        )"""
    )
    return conn


def test_snapshot_changes_are_key_only_and_do_not_materialize_payload(tmp_path):
    path = tmp_path / "capture.sqlite"
    conn = _db(path)
    payload = "x" * 2_000_000
    conn.execute("INSERT INTO organism_snapshots VALUES (?, ?)", (10.0, payload))
    conn.execute(
        "INSERT INTO _cloud_change_log(table_name,pk_json,operation,changed_at) "
        "VALUES(?,?,?,?)",
        (SNAPSHOT_TABLE, json.dumps({"ts": 10.0}), "upsert", 1),
    )
    conn.commit()
    conn.close()

    changes, high, encoded_bytes = _read_batch(path, 0, 100, 1024 * 1024)

    assert high == 1
    assert len(changes) == 1
    assert changes[0]["table"] == SNAPSHOT_TABLE
    assert changes[0]["operation"] == "upsert"
    assert changes[0]["row"] is None
    assert len(json.dumps(changes[0])) < 500
    assert encoded_bytes < 1024


def test_snapshot_delete_event_stays_tombstone_when_row_is_absent(tmp_path):
    path = tmp_path / "delete.sqlite"
    conn = _db(path)
    conn.execute(
        "INSERT INTO _cloud_change_log(table_name,pk_json,operation,changed_at) "
        "VALUES(?,?,?,?)",
        (SNAPSHOT_TABLE, json.dumps({"ts": 22.0}), "delete", 1),
    )
    conn.commit()
    conn.close()

    changes, _, _ = _read_batch(path, 0, 100, 1024 * 1024)
    assert changes[0]["operation"] == "delete"
    assert changes[0]["row"] is None


def test_generic_prune_retains_snapshot_rows_for_special_sync(tmp_path):
    path = tmp_path / "prune.sqlite"
    conn = _db(path)
    conn.executemany(
        "INSERT INTO _cloud_change_log(table_name,pk_json,operation,changed_at) "
        "VALUES(?,?,?,?)",
        [
            (SNAPSHOT_TABLE, json.dumps({"ts": 1.0}), "upsert", 1),
            ("small_data", json.dumps({"id": 1}), "upsert", 1),
        ],
    )
    conn.commit()
    conn.close()

    pruned = _prune_journal(path, 2)

    conn = sqlite3.connect(path)
    remaining = conn.execute(
        "SELECT table_name, pk_json FROM _cloud_change_log"
    ).fetchall()
    conn.close()
    assert pruned == 1
    assert remaining == [(SNAPSHOT_TABLE, json.dumps({"ts": 1.0}))]


class _FakeCloudChangeLog:
    def __init__(self, manifest):
        self.manifest = manifest
        self.segment_writes = 0
        self.manifest_writes = 0

    def read_manifest(self):
        return self.manifest, 0

    def put_segment(self, *_args):
        self.segment_writes += 1
        return {"format": CHANGE_SEGMENT_FORMAT, "key": "fixture/segment"}

    def commit_manifest(self, manifest, _generation):
        self.manifest_writes += 1
        self.manifest = manifest
        return 1


def _baseline_manifest(tables):
    return {
        "format": CHANGE_SEGMENT_FORMAT,
        "high_watermark": 0,
        "segments": [],
        "baseline": {
            "verified": True,
            "snapshot_id": "fixture-snapshot",
            "archive_manifest_key": "fixture/snapshot/_manifest.json",
            "change_watermark": 0,
            "tables": list(tables),
        },
    }


def test_sync_refuses_to_upload_or_prune_without_verified_baseline(tmp_path):
    from serverless.hybrid.sqlite_change_capture import install

    path = tmp_path / "missing-baseline.sqlite"
    conn = _db(path)
    conn.commit()
    install(conn, {"organism_snapshots", "small_data"})
    conn.execute(
        "INSERT INTO _cloud_change_log(table_name,pk_json,operation,changed_at) "
        "VALUES(?,?,?,?)",
        ("small_data", json.dumps({"id": 1}), "upsert", 1),
    )
    conn.commit()
    conn.close()
    cloud = _FakeCloudChangeLog({
        "format": CHANGE_SEGMENT_FORMAT, "high_watermark": 0, "segments": [],
    })

    import pytest
    with pytest.raises(RuntimeError, match="verified baseline checkpoint"):
        sync_once(path, cloud, dry_run=False)

    assert cloud.segment_writes == cloud.manifest_writes == 0
    conn = sqlite3.connect(path)
    assert conn.execute("SELECT count(*) FROM _cloud_change_log").fetchone()[0] == 1
    conn.close()


def test_sync_refuses_baseline_if_live_capture_is_incomplete(tmp_path):
    from serverless.hybrid.sqlite_change_capture import install

    path = tmp_path / "partial-capture.sqlite"
    conn = _db(path)
    install(conn, {"small_data"})
    conn.commit()
    conn.close()
    cloud = _FakeCloudChangeLog(
        _baseline_manifest(["organism_snapshots", "small_data"])
    )

    import pytest
    with pytest.raises(RuntimeError, match="table set and live capture coverage differ"):
        sync_once(path, cloud, dry_run=False)

    assert cloud.segment_writes == cloud.manifest_writes == 0


def test_checkpoint_baseline_updates_manifest_with_watermark_and_tables():
    from serverless.hybrid.sync_sqlite_change_log import checkpoint_baseline

    cloud = _FakeCloudChangeLog({
        "format": CHANGE_SEGMENT_FORMAT,
        "high_watermark": 0,
        "segments": [],
    })
    archive_manifest = {
        "snapshot_id": "snap-20261113",
        "tables": [
            {"table": "trade_fills", "change_watermark": 42, "change_capture_covered": True},
            {"table": "trade_outcomes", "change_watermark": 55, "change_capture_covered": True},
            {"table": "organism_snapshots", "rows": 100},  # special table preserved without watermark
        ],
    }
    archive_key = "database/trading_cache/archive/snap-20261113/_manifest.json"

    res = checkpoint_baseline(cloud, archive_manifest, archive_key, verified=True)
    assert res["status"] == "checkpointed"
    assert cloud.manifest_writes == 1
    assert cloud.manifest["baseline"]["snapshot_id"] == "snap-20261113"
    assert cloud.manifest["baseline"]["archive_manifest_key"] == archive_key
    assert cloud.manifest["baseline"]["change_watermark"] == 55
    assert cloud.manifest["baseline"]["tables"] == ["organism_snapshots", "trade_fills", "trade_outcomes"]
    assert cloud.manifest["baseline"]["verified"] is True
    assert cloud.manifest["high_watermark"] == 55


def test_checkpoint_baseline_validates_archive_manifest():
    import pytest
    from serverless.hybrid.sync_sqlite_change_log import checkpoint_baseline

    cloud = _FakeCloudChangeLog({
        "format": CHANGE_SEGMENT_FORMAT,
        "high_watermark": 0,
        "segments": [],
    })

    # Missing snapshot_id
    with pytest.raises(ValueError, match="missing valid snapshot_id"):
        checkpoint_baseline(cloud, {"tables": [{"table": "t1"}]}, "key")

    # Missing tables
    with pytest.raises(ValueError, match="has no tables"):
        checkpoint_baseline(cloud, {"snapshot_id": "s1", "tables": []}, "key")

    # Duplicate tables
    with pytest.raises(ValueError, match="duplicate table names"):
        checkpoint_baseline(cloud, {"snapshot_id": "s1", "tables": [
            {"table": "t1", "change_watermark": 1, "change_capture_covered": True},
            {"table": "t1", "change_watermark": 1, "change_capture_covered": True},
        ]}, "key")

    # Malformed table descriptor (not a dict)
    with pytest.raises(ValueError, match="malformed table descriptor"):
        checkpoint_baseline(cloud, {"snapshot_id": "s1", "tables": ["not-a-dict"]}, "key")

    # Missing table name
    with pytest.raises(ValueError, match="missing valid table name"):
        checkpoint_baseline(cloud, {"snapshot_id": "s1", "tables": [{"rows": 10}]}, "key")

    # Uncovered table descriptor
    with pytest.raises(ValueError, match="is not change_capture_covered"):
        checkpoint_baseline(cloud, {"snapshot_id": "s1", "tables": [
            {"table": "t1", "change_watermark": 10, "change_capture_covered": False}
        ]}, "key")

    # Missing change_watermark
    with pytest.raises(ValueError, match="missing valid change_watermark"):
        checkpoint_baseline(cloud, {"snapshot_id": "s1", "tables": [
            {"table": "t1", "change_capture_covered": True}
        ]}, "key")

    # Negative change_watermark
    with pytest.raises(ValueError, match="missing valid change_watermark"):
        checkpoint_baseline(cloud, {"snapshot_id": "s1", "tables": [
            {"table": "t1", "change_watermark": -5, "change_capture_covered": True}
        ]}, "key")

    # Non-integer / boolean change_watermark
    with pytest.raises(ValueError, match="missing valid change_watermark"):
        checkpoint_baseline(cloud, {"snapshot_id": "s1", "tables": [
            {"table": "t1", "change_watermark": True, "change_capture_covered": True}
        ]}, "key")

    with pytest.raises(ValueError, match="missing valid change_watermark"):
        checkpoint_baseline(cloud, {"snapshot_id": "s1", "tables": [
            {"table": "t1", "change_watermark": "100", "change_capture_covered": True}
        ]}, "key")


def test_checkpoint_baseline_refuses_legacy_unwatermarked_archive():
    import pytest
    from serverless.hybrid.sync_sqlite_change_log import checkpoint_baseline

    cloud = _FakeCloudChangeLog({
        "format": CHANGE_SEGMENT_FORMAT,
        "high_watermark": 0,
        "segments": [],
    })

    # Exact descriptor structure of legacy 20261112-active-db snapshot
    legacy_manifest = {
        "snapshot_id": "20261112-active-db",
        "tables": [
            {
                "table": "addressbook_addressbookentry",
                "rows": 10,
                "change_watermark": None,
                "change_capture_covered": False,
            },
            {
                "table": "organism_snapshots",
                "rows": 506046,
            },
        ],
    }

    with pytest.raises(ValueError, match="is not change_capture_covered"):
        checkpoint_baseline(cloud, legacy_manifest, "archive_key", verified=True)



def test_sync_once_succeeds_and_prunes_with_checkpointed_baseline(tmp_path):
    from serverless.hybrid.sqlite_change_capture import install
    from serverless.hybrid.sync_sqlite_change_log import checkpoint_baseline

    path = tmp_path / "sync-success.sqlite"
    conn = _db(path)
    conn.execute(
        """CREATE TABLE _cloud_change_capture_meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )"""
    )
    install(conn, {"small_data"})
    conn.commit()

    archive_manifest = {
        "snapshot_id": "snap-pilot-wave1",
        "tables": [
            {"table": "small_data", "change_watermark": 0, "change_capture_covered": True},
        ],
    }
    archive_key = "database/trading_cache/archive/snap-pilot-wave1/_manifest.json"

    cloud = _FakeCloudChangeLog({
        "format": CHANGE_SEGMENT_FORMAT,
        "high_watermark": 0,
        "segments": [],
    })
    checkpoint_baseline(cloud, archive_manifest, archive_key, verified=True)

    # Insert a change into the journal
    conn.execute("INSERT INTO small_data VALUES (1, 'hello')")
    conn.commit()
    conn.close()

    result = sync_once(path, cloud, dry_run=False)

    assert result["changes"] == 1
    assert result["high_watermark"] == 1
    assert result["pruned_journal_rows"] == 1
    assert cloud.segment_writes == 1
    assert cloud.manifest_writes == 2  # 1 for checkpoint, 1 for sync
    assert cloud.manifest["high_watermark"] == 1

    # Verify journal is pruned
    conn = sqlite3.connect(path)
    remaining = conn.execute("SELECT count(*) FROM _cloud_change_log").fetchone()[0]
    assert remaining == 0
    synced_meta = conn.execute(
        "SELECT value FROM _cloud_change_capture_meta WHERE key='synced_high_watermark'"
    ).fetchone()[0]
    assert int(synced_meta) == 1
    conn.close()

    # Second sync with no changes should produce no new segment writes
    second = sync_once(path, cloud, dry_run=False)
    assert second["changes"] == 0
    assert cloud.segment_writes == 1


def test_sync_once_dry_run_does_not_mutate_remote_or_prune_local(tmp_path):
    from serverless.hybrid.sqlite_change_capture import install
    from serverless.hybrid.sync_sqlite_change_log import checkpoint_baseline

    path = tmp_path / "sync-dryrun.sqlite"
    conn = _db(path)
    install(conn, {"small_data"})
    conn.commit()

    archive_manifest = {
        "snapshot_id": "snap-dry-run",
        "tables": [
            {"table": "small_data", "change_watermark": 0, "change_capture_covered": True},
        ],
    }
    archive_key = "database/trading_cache/archive/snap-dry-run/_manifest.json"

    cloud = _FakeCloudChangeLog({
        "format": CHANGE_SEGMENT_FORMAT,
        "high_watermark": 0,
        "segments": [],
    })
    checkpoint_baseline(cloud, archive_manifest, archive_key, verified=True)

    conn.execute("INSERT INTO small_data VALUES (10, 'dry-run-value')")
    conn.commit()
    conn.close()

    result = sync_once(path, cloud, dry_run=True)
    assert result["dry_run"] is True
    assert result["changes"] == 1
    assert result["high_watermark"] == 1
    assert cloud.segment_writes == 0
    assert cloud.manifest_writes == 1  # only initial checkpoint

    # Local journal must remain untouched
    conn = sqlite3.connect(path)
    remaining = conn.execute("SELECT count(*) FROM _cloud_change_log").fetchone()[0]
    assert remaining == 1
    conn.close()

