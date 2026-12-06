from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from serverless.hybrid.restore_full_sqlite_archive import (
    restore_into_connection,
    restore_to_path,
)


def part_bytes(records):
    sink = pa.BufferOutputStream()
    pq.write_table(pa.Table.from_pylist(records), sink, compression="zstd")
    return sink.getvalue().to_pybytes()


def fixture_archive():
    raw = part_bytes([
        {"__ccu_rowid__": 4, "id": 10, "name": "first"},
        {"__ccu_rowid__": 9, "id": 15, "name": "second"},
    ])
    schema = {
        "sqlite_schema": [
            {"type": "table", "name": "items", "table": "items",
             # Keep the archive rowid distinct from the business key so the
             # fixture proves that the exporter/restorer preserve both.
             "sql": "CREATE TABLE items (id INTEGER NOT NULL UNIQUE, name TEXT NOT NULL)"},
            {"type": "table", "name": "organism_snapshots",
             "table": "organism_snapshots",
             "sql": "CREATE TABLE organism_snapshots (ts REAL PRIMARY KEY, payload TEXT)"},
            {"type": "index", "name": "items_name_idx", "table": "items",
             "sql": "CREATE INDEX items_name_idx ON items(name)"},
        ],
        "sqlite_sequence": [],
    }
    archive = {
        "snapshot_id": "fixture-1",
        "row_count_including_external_snapshots": 3,
        "tables": [
            {"table": "items", "columns": ["id", "name"], "rows": 2,
             "parts": [{"key": "items/part-0.parquet", "rows": 2,
                        "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}]},
            {"table": "organism_snapshots", "columns": ["ts", "payload"],
             "rows": 1, "parts": []},
        ],
    }
    return archive, schema, {"items/part-0.parquet": raw}


def test_restore_rebuilds_local_tables_and_leaves_large_snapshots_external():
    archive, schema, objects = fixture_archive()
    conn = sqlite3.connect(":memory:")

    report = restore_into_connection(
        conn, archive, schema, objects.__getitem__,
        external_snapshot_index_rows=1, max_archive_bytes=1024 * 1024,
    )

    assert report["local_rows"] == 2
    assert report["external_snapshot_rows"] == 1
    assert report["integrity"] == "ok"
    assert conn.execute("SELECT rowid,id,name FROM items ORDER BY rowid").fetchall() == [
        (4, 10, "first"), (9, 15, "second"),
    ]
    assert conn.execute("SELECT count(*) FROM organism_snapshots").fetchone()[0] == 0
    assert conn.execute(
        "SELECT name FROM sqlite_master WHERE type='index' AND name='items_name_idx'"
    ).fetchone()
    conn.close()


def test_restore_succeeds_with_legacy_missing_columns_for_organism_snapshots():
    archive, schema, objects = fixture_archive()
    # Emulate real legacy GCS manifest 20261112-active-db where organism_snapshots has no 'columns' key
    snap_desc = next(t for t in archive["tables"] if t["table"] == "organism_snapshots")
    del snap_desc["columns"]
    assert "columns" not in snap_desc

    conn = sqlite3.connect(":memory:")
    report = restore_into_connection(
        conn, archive, schema, objects.__getitem__,
        external_snapshot_index_rows=1, max_archive_bytes=1024 * 1024,
    )
    assert report["local_rows"] == 2
    assert report["external_snapshot_rows"] == 1
    assert report["integrity"] == "ok"
    assert conn.execute("SELECT count(*) FROM organism_snapshots").fetchone()[0] == 0
    conn.close()


def test_restore_fails_when_organism_snapshots_explicit_columns_differ():
    archive, schema, objects = fixture_archive()
    snap_desc = next(t for t in archive["tables"] if t["table"] == "organism_snapshots")
    snap_desc["columns"] = ["payload", "ts"]  # Inverted from actual schema ['ts', 'payload']

    conn = sqlite3.connect(":memory:")
    with pytest.raises(ValueError, match="table 'organism_snapshots' column order differs from archive schema"):
        restore_into_connection(
            conn, archive, schema, objects.__getitem__,
            external_snapshot_index_rows=1, max_archive_bytes=1024 * 1024,
        )
    conn.close()


def test_restore_fails_when_regular_table_omits_columns():
    archive, schema, objects = fixture_archive()
    items_desc = next(t for t in archive["tables"] if t["table"] == "items")
    del items_desc["columns"]

    conn = sqlite3.connect(":memory:")
    with pytest.raises(ValueError, match="table 'items' column order differs from archive schema"):
        restore_into_connection(
            conn, archive, schema, objects.__getitem__,
            external_snapshot_index_rows=1, max_archive_bytes=1024 * 1024,
        )
    conn.close()


def test_restore_rejects_bad_hash_and_mismatched_external_index():
    archive, schema, objects = fixture_archive()
    conn = sqlite3.connect(":memory:")
    original = next(iter(objects.values()))
    tampered = bytes([original[0] ^ 1]) + original[1:]
    with pytest.raises(IOError, match="SHA-256 mismatch"):
        restore_into_connection(
            conn, archive, schema, lambda key: tampered,
            external_snapshot_index_rows=1, max_archive_bytes=1024 * 1024,
        )
    assert not conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='items'"
    ).fetchone()
    conn.close()

    conn = sqlite3.connect(":memory:")
    with pytest.raises(IOError, match="external snapshot index row count"):
        restore_into_connection(
            conn, archive, schema, objects.__getitem__,
            external_snapshot_index_rows=0, max_archive_bytes=1024 * 1024,
        )
    conn.close()


def test_restore_checks_archive_download_budget_and_target_emptiness():
    archive, schema, objects = fixture_archive()
    conn = sqlite3.connect(":memory:")
    with pytest.raises(ValueError, match="exceeding the configured restore limit"):
        restore_into_connection(
            conn, archive, schema, objects.__getitem__,
            external_snapshot_index_rows=1, max_archive_bytes=1,
        )
    conn.execute("CREATE TABLE existing (id INTEGER)")
    with pytest.raises(RuntimeError, match="target is not empty"):
        restore_into_connection(
            conn, archive, schema, objects.__getitem__,
            external_snapshot_index_rows=1, max_archive_bytes=1024 * 1024,
        )
    conn.close()


def test_total_row_count_mismatch_rolls_back_the_restore():
    archive, schema, objects = fixture_archive()
    archive["row_count_including_external_snapshots"] += 1
    conn = sqlite3.connect(":memory:")

    with pytest.raises(IOError, match="local plus external row count"):
        restore_into_connection(
            conn, archive, schema, objects.__getitem__,
            external_snapshot_index_rows=1, max_archive_bytes=1024 * 1024,
        )

    assert conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
    ).fetchall() == []
    conn.close()


def test_path_restore_publishes_create_only_and_cleans_failed_tempfile(tmp_path: Path):
    archive, schema, objects = fixture_archive()
    target = tmp_path / "recovery.sqlite"

    report = restore_to_path(
        target, archive, schema, objects.__getitem__,
        external_snapshot_index_rows=1, max_archive_bytes=1024 * 1024,
    )
    assert report["integrity"] == "ok"
    assert report["target"] == str(target)
    assert sqlite3.connect(target).execute("SELECT count(*) FROM items").fetchone()[0] == 2
    with pytest.raises(FileExistsError, match="refusing to replace"):
        restore_to_path(
            target, archive, schema, objects.__getitem__,
            external_snapshot_index_rows=1, max_archive_bytes=1024 * 1024,
        )

    broken_target = tmp_path / "broken.sqlite"
    with pytest.raises(IOError, match="SHA-256 mismatch"):
        restore_to_path(
            broken_target, archive, schema,
            lambda key: bytes([next(iter(objects.values()))[0] ^ 1])
            + next(iter(objects.values()))[1:],
            external_snapshot_index_rows=1, max_archive_bytes=1024 * 1024,
        )
    assert not broken_target.exists()
    assert not list(tmp_path.glob(".broken.sqlite.restore-*.sqlite"))


def fixture_watermarked_archive():
    raw = part_bytes([
        {"__ccu_rowid__": 4, "id": 10, "name": "first"},
        {"__ccu_rowid__": 9, "id": 15, "name": "second"},
    ])
    schema = {
        "sqlite_schema": [
            {"type": "table", "name": "items", "table": "items",
             "sql": "CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT NOT NULL)"},
            {"type": "table", "name": "organism_snapshots", "table": "organism_snapshots",
             "sql": "CREATE TABLE organism_snapshots (ts REAL PRIMARY KEY, payload TEXT)"},
        ],
        "sqlite_sequence": [],
    }
    archive = {
        "snapshot_id": "watermarked-1",
        "row_count_including_external_snapshots": 3,
        "tables": [
            {
                "table": "items",
                "columns": ["id", "name"],
                "rows": 2,
                "change_capture_covered": True,
                "change_watermark": 2,
                "parts": [{
                    "key": "items/part-0.parquet",
                    "rows": 2,
                    "bytes": len(raw),
                    "sha256": hashlib.sha256(raw).hexdigest(),
                }],
            },
            {
                "table": "organism_snapshots",
                "columns": ["ts", "payload"],
                "rows": 1,
                "parts": [],
            },
        ],
    }
    return archive, schema, {"items/part-0.parquet": raw}


class FakeReplayChangeLog:
    def __init__(self, manifest, segments):
        self.manifest = manifest
        self.segments = segments

    def read_manifest(self):
        return self.manifest, 0

    def load_segment(self, descriptor):
        return self.segments[descriptor["key"]]


def test_restore_into_connection_with_change_log_applies_incremental_overlay():
    archive, schema, objects = fixture_watermarked_archive()
    manifest = {
        "format": 2,
        "high_watermark": 4,
        "segments": [{
            "format": 2,
            "key": "segments/3-4.jsonl.gz",
            "first_change_id": 3,
            "last_change_id": 4,
            "changes": 2,
        }],
    }
    changes = [
        {"change_id": 3, "table": "items", "pk": {"id": 10}, "operation": "upsert",
         "row": {"id": 10, "name": "updated-first"}},
        {"change_id": 4, "table": "items", "pk": {"id": 20}, "operation": "upsert",
         "row": {"id": 20, "name": "third"}},
    ]
    change_log = FakeReplayChangeLog(manifest, {"segments/3-4.jsonl.gz": changes})
    conn = sqlite3.connect(":memory:")

    report = restore_into_connection(
        conn, archive, schema, objects.__getitem__,
        external_snapshot_index_rows=1, max_archive_bytes=1024 * 1024,
        change_log=change_log,
    )

    assert report["integrity"] == "ok"
    assert report["change_replay"]["changes_to_apply"] == 2
    assert report["change_replay"]["segments_read"] == 1
    rows = conn.execute("SELECT id, name FROM items ORDER BY id").fetchall()
    assert rows == [(10, "updated-first"), (15, "second"), (20, "third")]
    state = conn.execute(
        "SELECT table_name, base_watermark, applied_watermark FROM _cloud_replay_table_state"
    ).fetchall()
    assert state == [("items", 2, 4)]
    conn.close()


def test_restore_with_change_log_fails_and_cleans_up_when_archive_lacks_watermarks():
    # fixture_archive() has no change_watermark / change_capture_covered.
    archive, schema, objects = fixture_archive()
    manifest = {
        "format": 2,
        "high_watermark": 0,
        "segments": [],
    }
    change_log = FakeReplayChangeLog(manifest, {})
    conn = sqlite3.connect(":memory:")

    with pytest.raises(RuntimeError, match="has no safe change-capture watermark"):
        restore_into_connection(
            conn, archive, schema, objects.__getitem__,
            external_snapshot_index_rows=1, max_archive_bytes=1024 * 1024,
            change_log=change_log,
        )

    # Must cleanly leave no restored tables or replay state behind.
    assert conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
    ).fetchall() == []
    conn.close()


def test_restore_to_path_with_change_log_applies_replay_atomically(tmp_path: Path):
    archive, schema, objects = fixture_watermarked_archive()
    manifest = {
        "format": 2,
        "high_watermark": 4,
        "segments": [{
            "format": 2,
            "key": "segments/3-4.jsonl.gz",
            "first_change_id": 3,
            "last_change_id": 4,
            "changes": 2,
        }],
    }
    changes = [
        {"change_id": 3, "table": "items", "pk": {"id": 10}, "operation": "upsert",
         "row": {"id": 10, "name": "updated-first"}},
        {"change_id": 4, "table": "items", "pk": {"id": 20}, "operation": "upsert",
         "row": {"id": 20, "name": "third"}},
    ]
    change_log = FakeReplayChangeLog(manifest, {"segments/3-4.jsonl.gz": changes})
    target = tmp_path / "restored_replayed.sqlite"

    report = restore_to_path(
        target, archive, schema, objects.__getitem__,
        external_snapshot_index_rows=1, max_archive_bytes=1024 * 1024,
        change_log=change_log,
    )
    assert report["integrity"] == "ok"
    assert target.exists()
    assert report["change_replay"]["applied"] is True

    # Now verify failure on corrupt segment unlinks tempfile and does not create target
    broken_manifest = {
        "format": 2,
        "high_watermark": 3,
        "segments": [{
            "format": 2,
            "key": "segments/3-3.jsonl.gz",
            "first_change_id": 3,
            "last_change_id": 3,
            "changes": 1,
        }],
    }
    broken_changes = [
        {"change_id": 3, "table": "unrestored_table", "pk": {"id": 1}, "operation": "delete"},
    ]
    broken_log = FakeReplayChangeLog(broken_manifest, {"segments/3-3.jsonl.gz": broken_changes})
    failed_target = tmp_path / "failed.sqlite"

    with pytest.raises(RuntimeError, match="outside the restored snapshot"):
        restore_to_path(
            failed_target, archive, schema, objects.__getitem__,
            external_snapshot_index_rows=1, max_archive_bytes=1024 * 1024,
            change_log=broken_log,
        )
    assert not failed_target.exists()
    assert not list(tmp_path.glob(".failed.sqlite.restore-*.sqlite"))


def test_in_memory_drill_restores_and_verifies_without_disk_allocation():
    archive, schema, objects = fixture_archive()
    mem_conn = sqlite3.connect(":memory:")
    try:
        report = restore_into_connection(
            mem_conn, archive, schema, objects.__getitem__,
            external_snapshot_index_rows=1, max_archive_bytes=1024 * 1024,
        )
        assert report["integrity"] == "ok"
        assert report["restored_counts"] == {"items": 2, "organism_snapshots": 0}
        assert mem_conn.execute("SELECT COUNT(*) FROM items").fetchone()[0] == 2
    finally:
        mem_conn.close()


def test_restore_drill_records_verified_flag_to_db(tmp_path):
    from serverless.hybrid.storage_policy import FLAG_RESTORE_DRILL_VERIFIED, local_flag, set_control_flag

    control_db = tmp_path / "control.sqlite"
    conn = sqlite3.connect(control_db)
    conn.execute("CREATE TABLE control_flags (key TEXT PRIMARY KEY, value TEXT, updated INTEGER)")
    conn.commit()
    conn.close()

    assert not local_flag(control_db, FLAG_RESTORE_DRILL_VERIFIED)

    # Simulate recording verified flag upon successful restore drill
    with sqlite3.connect(control_db) as c:
        set_control_flag(c, FLAG_RESTORE_DRILL_VERIFIED, "1")

    assert local_flag(control_db, FLAG_RESTORE_DRILL_VERIFIED) is True

