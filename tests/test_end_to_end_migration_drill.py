"""End-to-end synthetic migration and restore drill.

Exercises the entire lifecycle:
1. Multi-wave change capture trigger installation.
2. Concurrent data changes (insert, update, delete).
3. Streaming watermarked baseline archive export.
4. Baseline checkpointing in change-log manifest.
5. Incremental change-log synchronization & journal pruning.
6. Clean database restoration from baseline + incremental overlay.
7. Post-restore SQLite integrity verification.
8. Bidirectional mode switching: local -> cloud -> local with rehydration.

Operates exclusively on synthetic in-memory/temp SQLite fixtures and test doubles.
Zero production database or live cloud state is mutated.
"""
from __future__ import annotations

import io
import json
import sqlite3
import tempfile
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from serverless.hybrid.migrate_full_sqlite_archive import export_table, schema_for
from serverless.hybrid.restore_full_sqlite_archive import restore_into_connection, restore_to_path
from serverless.hybrid.sqlite_change_capture import capture_status, install
from serverless.hybrid.storage_policy import (
    FLAG_CLOUD_SNAPSHOT_READS_ENABLED,
    FLAG_CLOUD_SYNC_ENABLED,
    FLAG_DELETE_LOCAL_AFTER_VERIFY,
    FLAG_RESTORE_DRILL_VERIFIED,
    FLAG_STORAGE_MODE,
    STORAGE_MODE_CLOUD,
    STORAGE_MODE_LOCAL,
    cleanup_local_table,
    get_storage_mode,
    local_flag,
    set_control_flag,
    switch_storage_mode,
)
from serverless.hybrid.sync_sqlite_change_log import GCSChangeLog, checkpoint_baseline, sync_once
from serverless.hybrid.verify_archive_against_source import verify_full_archive


class InMemoryObjectStorage:
    """In-memory S3/GCS test double with generation CAS and prefix listing."""

    is_gcs = True

    def __init__(self):
        self.objects: dict[str, dict[str, Any]] = {}
        self.generations: dict[str, int] = {}

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        if Key not in self.objects:
            err = Exception(f"NoSuchKey: {Key}")
            setattr(err, "code", 404)
            raise err
        entry = self.objects[Key]
        return {
            "Body": io.BytesIO(entry["Body"]),
            "Generation": self.generations.get(Key, 1),
            "ContentLength": len(entry["Body"]),
            "ETag": f"etag-{Key}",
        }

    def put_object(
        self,
        *,
        Bucket: str,
        Key: str,
        Body: bytes | Any,
        IfGenerationMatch: int | None = None,
        IfNoneMatch: str | None = None,
        **_ignored,
    ) -> dict[str, Any]:
        data = Body.read() if hasattr(Body, "read") else Body
        current_gen = self.generations.get(Key, 0)
        if IfNoneMatch == "*" and Key in self.objects:
            raise RuntimeError("PreconditionFailed: object already exists")
        if IfGenerationMatch is not None and current_gen != IfGenerationMatch:
            raise RuntimeError(f"PreconditionFailed: gen {current_gen} != expected {IfGenerationMatch}")

        new_gen = current_gen + 1
        self.objects[Key] = {"Body": data}
        self.generations[Key] = new_gen
        return {"Generation": new_gen, "ETag": f"etag-{new_gen}"}


def _create_synthetic_source_db(path: Path) -> sqlite3.Connection:
    """Create a synthetic database populated with control flags and trading tables."""
    conn = sqlite3.connect(str(path))
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("""
        CREATE TABLE control_flags (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL,
            updated INTEGER NOT NULL
        )
    """)
    conn.execute("""
        CREATE TABLE trade_fills (
            id INTEGER PRIMARY KEY,
            symbol TEXT NOT NULL,
            price REAL NOT NULL,
            amount REAL NOT NULL
        )
    """)
    conn.execute("""
        CREATE TABLE balances (
            token TEXT PRIMARY KEY,
            amount REAL NOT NULL
        )
    """)
    conn.execute("""
        CREATE TABLE feedback_events (
            event_id INTEGER PRIMARY KEY,
            detail TEXT NOT NULL
        )
    """)

    # Populate initial rows
    set_control_flag(conn, FLAG_CLOUD_SYNC_ENABLED, "1")
    set_control_flag(conn, FLAG_STORAGE_MODE, STORAGE_MODE_LOCAL)

    for i in range(1, 11):
        conn.execute("INSERT INTO trade_fills VALUES (?, ?, ?, ?)", (i, f"SYM_{i}", 100.0 + i, 1.5 * i))
    conn.execute("INSERT INTO balances VALUES ('USDC', 10000.0), ('WETH', 5.5)")
    conn.execute("INSERT INTO feedback_events VALUES (1, 'initial boot')")
    conn.commit()
    return conn


def test_full_migration_and_restore_drill_end_to_end(tmp_path: Path):
    """Full integrated lifecycle test proving end-to-end correctness."""
    source_db_path = tmp_path / "source_trading_cache.db"
    source_conn = _create_synthetic_source_db(source_db_path)
    storage = InMemoryObjectStorage()
    bucket = "test-migration-bucket"

    # Step 1: Install CDC Triggers across tables
    selected_tables = {"control_flags", "trade_fills", "balances", "feedback_events"}
    install(source_conn, selected_tables)

    status = capture_status(source_conn)
    assert status["fully_covered_count"] == 4
    assert status["journal_installed"] is True
    assert status["journal_row_count"] == 0

    # Step 2: Perform concurrent data modifications
    # Update fill 1, delete fill 2, insert fill 11
    source_conn.execute("UPDATE trade_fills SET price = 999.0 WHERE id = 1")
    source_conn.execute("DELETE FROM trade_fills WHERE id = 2")
    source_conn.execute("INSERT INTO trade_fills VALUES (11, 'SYM_11', 250.0, 3.0)")
    source_conn.execute("UPDATE balances SET amount = 12000.0 WHERE token = 'USDC'")
    source_conn.commit()

    # Step 3: Verify journal captures events
    status = capture_status(source_conn)
    assert status["journal_row_count"] == 4
    watermark_snapshot = status["journal_max_id"]

    # Step 4: Export full watermarked baseline archive
    snapshot_id = "20261114-baseline-drill"
    archive_manifest = {
        "snapshot_id": snapshot_id,
        "row_count_including_external_snapshots": 0,
        "tables": [],
    }

    schema_manifest = schema_for(source_conn)
    schema_key = f"database/trading_cache/archive/{snapshot_id}/schema.json"
    storage.put_object(Bucket=bucket, Key=schema_key, Body=json.dumps(schema_manifest).encode("utf-8"))

    # Export all application tables to mock storage
    all_tables = ["control_flags", "trade_fills", "balances", "feedback_events"]
    adapter = type("SmartStorageAdapter", (), {"client": storage, "bucket": bucket})()
    for tbl in all_tables:
        desc = export_table(
            source_conn,
            adapter,
            tbl,
            snapshot_id=snapshot_id,
            batch_size=1000,
            max_batch_bytes=1024 * 1024,
            dry_run=False,
        )
        archive_manifest["tables"].append(desc)
        archive_manifest["row_count_including_external_snapshots"] += desc["rows"]

    archive_key = f"database/trading_cache/archive/{snapshot_id}/archive.json"
    storage.put_object(Bucket=bucket, Key=archive_key, Body=json.dumps(archive_manifest).encode("utf-8"))

    # Step 5: Checkpoint the baseline into remote change-log manifest
    cloud_change_log = GCSChangeLog(storage=adapter)
    checkpoint_res = checkpoint_baseline(
        cloud_change_log,
        archive_manifest,
        archive_key,
        verified=True,
    )
    assert checkpoint_res["status"] == "checkpointed"
    assert checkpoint_res["baseline"]["change_watermark"] == watermark_snapshot

    # Step 6: Simulate additional writes after baseline checkpoint
    source_conn.execute("INSERT INTO feedback_events VALUES (2, 'post-baseline event')")
    source_conn.execute("UPDATE trade_fills SET price = 1000.0 WHERE id = 11")
    source_conn.commit()

    # Step 7: Sync incremental change-log segment to mock storage
    sync_res = sync_once(
        source_db_path,
        cloud_change_log,
        dry_run=False,
    )
    assert sync_res["changes"] >= 2
    assert sync_res["pruned_journal_rows"] >= 2

    # Step 8: Restore into a completely fresh destination database
    restored_db_path = tmp_path / "restored_drill.db"

    # Adapter to read objects from mock storage
    def load_part_bytes(key: str) -> bytes:
        return storage.get_object(Bucket=bucket, Key=key)["Body"].read()

    restore_report = restore_to_path(
        restored_db_path,
        archive_manifest,
        schema_manifest,
        load_part_bytes,
        external_snapshot_index_rows=0,
        max_archive_bytes=10 * 1024 * 1024,
        change_log=cloud_change_log,
    )

    assert restore_report["integrity"] == "ok"
    assert restore_report["change_replay"]["applied"] is True

    # Step 9: Verify data in restored database exactly matches current source state
    restored_conn = sqlite3.connect(str(restored_db_path))
    try:
        # Check SQLite integrity
        integ = restored_conn.execute("PRAGMA integrity_check").fetchone()[0]
        assert integ == "ok"

        # Verify trade_fills rows
        rows = dict(restored_conn.execute("SELECT id, price FROM trade_fills").fetchall())
        assert rows[1] == 999.0  # Updated in first change batch
        assert 2 not in rows    # Deleted in first change batch
        assert rows[11] == 1000.0  # Inserted in first, updated in second change batch

        # Verify balances
        usdc_bal = restored_conn.execute("SELECT amount FROM balances WHERE token = 'USDC'").fetchone()[0]
        assert usdc_bal == 12000.0

        # Verify feedback_events
        ev2 = restored_conn.execute("SELECT detail FROM feedback_events WHERE event_id = 2").fetchone()[0]
        assert ev2 == "post-baseline event"

    finally:
        restored_conn.close()

    # Step 10: Verify Bidirectional Storage Mode Switch on Source Database
    # Prove that local data eviction is blocked when drift is detected,
    # and safely permitted once a verified matching baseline is exported, followed by clean rehydration.
    set_control_flag(source_conn, FLAG_RESTORE_DRILL_VERIFIED, "1")
    set_control_flag(source_conn, FLAG_DELETE_LOCAL_AFTER_VERIFY, "1")

    # Switch to cloud mode
    res_cloud = switch_storage_mode(source_conn, STORAGE_MODE_CLOUD)
    assert res_cloud["status"] == "switched"
    assert get_storage_mode(source_conn) == STORAGE_MODE_CLOUD

    # 10a. Fail-safe verification: Attempting eviction against the stale initial baseline MUST be rejected
    proof_stale = verify_full_archive(source_conn, archive_manifest, load_part=load_part_bytes)
    assert proof_stale["status"] == "unverified_drift"
    with pytest.raises(PermissionError, match="Remote verification report is not positive"):
        cleanup_local_table(
            source_conn,
            "feedback_events",
            remote_manifest=archive_manifest,
            verification_report=proof_stale,
            dry_run=False,
        )

    # 10b. Export fresh verified baseline for current state
    snapshot_v2 = "20261114-baseline-v2"
    archive_manifest_v2 = {
        "snapshot_id": snapshot_v2,
        "row_count_including_external_snapshots": 0,
        "tables": [],
    }
    schema_manifest_v2 = schema_for(source_conn)
    schema_key_v2 = f"database/trading_cache/archive/{snapshot_v2}/schema.json"
    storage.put_object(Bucket=bucket, Key=schema_key_v2, Body=json.dumps(schema_manifest_v2).encode("utf-8"))
    for tbl in all_tables:
        desc = export_table(
            source_conn,
            adapter,
            tbl,
            snapshot_id=snapshot_v2,
            batch_size=1000,
            max_batch_bytes=1024 * 1024,
            dry_run=False,
        )
        archive_manifest_v2["tables"].append(desc)
        archive_manifest_v2["row_count_including_external_snapshots"] += desc["rows"]

    archive_key_v2 = f"database/trading_cache/archive/{snapshot_v2}/archive.json"
    storage.put_object(Bucket=bucket, Key=archive_key_v2, Body=json.dumps(archive_manifest_v2).encode("utf-8"))

    # Verify new archive matches live source 100%
    proof_v2 = verify_full_archive(source_conn, archive_manifest_v2, load_part=load_part_bytes)
    assert proof_v2["status"] == "verified"

    # Clean up / evict feedback_events table locally
    cleanup_res = cleanup_local_table(
        source_conn,
        "feedback_events",
        remote_manifest=archive_manifest_v2,
        verification_report=proof_v2,
        dry_run=False,
    )
    assert cleanup_res["status"] == "evicted"
    assert source_conn.execute("SELECT COUNT(*) FROM feedback_events").fetchone()[0] == 0

    # Switch back to local mode -> automatic rehydration and integrity check
    res_local = switch_storage_mode(
        source_conn,
        STORAGE_MODE_LOCAL,
        archive=archive_manifest_v2,
        schema=schema_manifest_v2,
        load_part=load_part_bytes,
        allow_rehydrate=True,
    )
    assert res_local["status"] == "switched"
    assert res_local["current_mode"] == STORAGE_MODE_LOCAL
    assert res_local["rehydrated"] is True
    assert get_storage_mode(source_conn) == STORAGE_MODE_LOCAL

    # Table is fully rehydrated and local deletion is automatically reset to false
    assert source_conn.execute("SELECT COUNT(*) FROM feedback_events").fetchone()[0] == 2
    assert local_flag(source_conn, FLAG_DELETE_LOCAL_AFTER_VERIFY) is False
    assert source_conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"

    source_conn.close()
