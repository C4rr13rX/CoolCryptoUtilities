"""End-to-end lifecycle integration test for the CoolCryptoUtilities hybrid cloud migration.

Proves:
1. Streaming migration without requiring a local backup or second DB copy.
2. CDC trigger capture, watermarking, and baseline checkpointing.
3. In-memory restore drill verification without disk allocation.
4. Storage policy switches guarding local data eviction (delete_local_after_verify).
5. Safe eviction preserving schemas and indexes.
6. Bidirectional rollback to local mode with full rehydration and integrity check.
"""
from __future__ import annotations

from io import BytesIO
import hashlib
import json
import sqlite3
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from serverless.hybrid.cleanup_source import evict_tables
from serverless.hybrid.migrate_full_sqlite_archive import application_tables, export_table, schema_for
from serverless.hybrid.restore_full_sqlite_archive import restore_into_connection
from serverless.hybrid.sqlite_change_capture import capture_status, install as install_cdc
from serverless.hybrid.verify_archive_against_source import verify_full_archive
from serverless.hybrid.storage_policy import (
    FLAG_CLOUD_SYNC_ENABLED,
    FLAG_DELETE_LOCAL_AFTER_VERIFY,
    FLAG_RESTORE_DRILL_VERIFIED,
    FLAG_STORAGE_MODE,
    STORAGE_MODE_CLOUD,
    STORAGE_MODE_LOCAL,
    can_delete_local_table,
    get_storage_mode,
    local_flag,
    set_control_flag,
    switch_storage_mode,
)
from serverless.hybrid.sync_sqlite_change_log import (
    CHANGE_SEGMENT_FORMAT,
    checkpoint_baseline,
)


class NotFound(Exception):
    code = 404


class InMemoryStorageDouble:
    """In-memory object storage double simulating GCS & change log adapter."""

    bucket = "test-ccu-bucket"

    def __init__(self):
        self.objects: dict[str, bytes] = {}
        self.generations: dict[str, int] = {}
        self._next_gen = 1
        self.client = self
        self.manifest = {
            "format": CHANGE_SEGMENT_FORMAT,
            "high_watermark": 0,
            "segments": [],
        }

    def put_object(self, *, Bucket: str = "", Key: str, Body: bytes, **kwargs) -> dict:
        self.objects[Key] = bytes(Body)
        gen = self._next_gen
        self._next_gen += 1
        self.generations[Key] = gen
        return {"generation": gen, "size": len(Body)}

    def get_object(self, *, Bucket: str = "", Key: str, **kwargs) -> dict:
        if Key not in self.objects:
            raise NotFound(f"Key not found: {Key}")
        return {"Body": BytesIO(self.objects[Key])}

    def read_manifest(self) -> tuple[dict | None, int | None]:
        return self.manifest, self._next_gen

    def commit_manifest(self, manifest: dict, if_generation_match: int | None = None) -> int:
        self.manifest = manifest
        self._next_gen += 1
        return self._next_gen


def test_complete_migration_lifecycle_end_to_end(tmp_path: Path):
    db_path = tmp_path / "lifecycle_trading.db"
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row

    # Step 1: Create application schema with multiple tables & primary keys
    conn.execute(
        "CREATE TABLE trading_pairs ("
        "id INTEGER PRIMARY KEY, "
        "symbol TEXT NOT NULL, "
        "base TEXT NOT NULL, "
        "quote TEXT NOT NULL, "
        "active INTEGER DEFAULT 1"
        ")"
    )
    conn.execute(
        "CREATE TABLE trade_orders ("
        "order_id INTEGER PRIMARY KEY, "
        "pair_id INTEGER NOT NULL, "
        "side TEXT NOT NULL, "
        "amount REAL NOT NULL, "
        "price REAL NOT NULL, "
        "created_at INTEGER NOT NULL"
        ")"
    )

    # Populate initial trading data
    for i in range(1, 6):
        conn.execute(
            "INSERT INTO trading_pairs VALUES (?, ?, ?, ?, 1)",
            (i, f"COIN{i}-USD", f"COIN{i}", "USD"),
        )
    for i in range(1, 21):
        conn.execute(
            "INSERT INTO trade_orders VALUES (?, ?, ?, ?, ?, ?)",
            (i, (i % 5) + 1, "BUY" if i % 2 == 0 else "SELL", float(i * 10), 100.0 + i, 1700000000 + i),
        )

    # Configure control flags: initially local mode with cloud sync enabled
    set_control_flag(conn, FLAG_CLOUD_SYNC_ENABLED, 1)
    set_control_flag(conn, FLAG_STORAGE_MODE, STORAGE_MODE_LOCAL)
    set_control_flag(conn, FLAG_RESTORE_DRILL_VERIFIED, 0)
    set_control_flag(conn, FLAG_DELETE_LOCAL_AFTER_VERIFY, 0)
    conn.commit()

    # Step 2: Install CDC Triggers across all application tables
    app_tables = [t for t in application_tables(conn) if t != "control_flags"]
    c_res = install_cdc(conn, app_tables)
    assert c_res["tables"] == len(app_tables)
    assert c_res["triggers"] == len(app_tables) * 3

    # Verify CDC status
    status = capture_status(conn)
    assert status["fully_covered_count"] == len(app_tables)
    assert set(status["fully_covered_tables"]) == set(app_tables)
    assert status["uncovered_tables"] == ["control_flags"]

    # Step 3: Stream export baseline archive into mock cloud storage
    cloud = InMemoryStorageDouble()
    snapshot_id = "lifecycle-snap-20261114"
    table_manifests = []

    for tbl in app_tables:
        meta = export_table(
            conn,
            cloud,
            tbl,
            snapshot_id=snapshot_id,
            batch_size=1000,
            max_batch_bytes=1024 * 1024,
            dry_run=False,
        )
        assert len(meta["content_sha256"]) == 64
        assert len(meta["schema_sha256"]) == 64
        table_manifests.append(meta)

    total_rows = sum(m["rows"] for m in table_manifests)

    # Create root archive manifest
    archive_manifest = {
        "snapshot_id": snapshot_id,
        "format": 1,
        "created_at": 1700000100,
        "sqlite_pages": 10,
        "page_size": 4096,
        "total_rows": total_rows,
        "row_count_including_external_snapshots": total_rows,
        "total_parts": len(table_manifests),
        "tables": table_manifests,
    }
    archive_manifest_key = f"snapshots/{snapshot_id}/manifest.json"
    cloud.put_object(
        Key=archive_manifest_key,
        Body=json.dumps(archive_manifest, indent=2).encode("utf-8"),
    )

    # Step 4: Checkpoint baseline in change-log manifest
    checkpoint_baseline(
        cloud,
        archive_manifest,
        archive_manifest_key,
        verified=False,
    )
    cl_manifest, _ = cloud.read_manifest()
    assert cl_manifest["baseline"]["snapshot_id"] == snapshot_id
    assert cl_manifest["baseline"]["verified"] is False
    assert len(cl_manifest["baseline"]["tables"]) == len(app_tables)

    # Step 5: Execute In-Memory Restore Drill (without disk allocation)
    drill_conn = sqlite3.connect(":memory:")
    drill_conn.row_factory = sqlite3.Row

    schema = schema_for(conn, app_tables)

    def mock_load_part(key: str) -> bytes:
        return cloud.get_object(Key=key)["Body"].read()

    drill_report = restore_into_connection(
        drill_conn,
        archive=archive_manifest,
        schema=schema,
        load_part=mock_load_part,
        external_snapshot_index_rows=None,
        max_archive_bytes=100 * 1024 * 1024,
    )
    assert drill_report["integrity"] == "ok"
    assert drill_report["table_count"] == len(app_tables)
    assert drill_report["local_rows"] == total_rows
    assert drill_report["restored_counts"]["trading_pairs"] == 5
    assert drill_report["restored_counts"]["trade_orders"] == 20

    # Verify drill integrity check passed
    drill_integrity = [row[0] for row in drill_conn.execute("PRAGMA integrity_check").fetchall()]
    assert drill_integrity == ["ok"]
    drill_conn.close()

    # Mark restore drill verified on the active connection
    set_control_flag(conn, FLAG_RESTORE_DRILL_VERIFIED, 1)
    conn.commit()

    # Step 6: Generate table verification proof report for all tables using verify_full_archive
    verification_report = verify_full_archive(conn, archive_manifest, load_part=mock_load_part)
    assert verification_report["status"] == "verified"
    assert len(verification_report["tables"]) == len(app_tables)

    # Protected system table (control_flags) must ALWAYS be refused
    allowed, reason = can_delete_local_table(
        conn,
        "control_flags",
        remote_manifest=archive_manifest,
        verification_report=verification_report,
    )
    assert not allowed
    assert "protected system table" in reason

    # Step 7: Verify safety switches block deletion while in local mode
    allowed, reason = can_delete_local_table(
        conn,
        "trading_pairs",
        remote_manifest=archive_manifest,
        verification_report=verification_report,
    )
    assert not allowed
    assert "Delete switch is disabled" in reason

    # Enable delete switch, but still in 'local' mode -> must still reject!
    set_control_flag(conn, FLAG_DELETE_LOCAL_AFTER_VERIFY, 1)
    conn.commit()
    allowed, reason = can_delete_local_table(
        conn,
        "trading_pairs",
        remote_manifest=archive_manifest,
        verification_report=verification_report,
    )
    assert not allowed
    assert "Storage mode is 'local'" in reason

    # Step 8: Switch storage mode to 'cloud'
    switch_res = switch_storage_mode(conn, STORAGE_MODE_CLOUD)
    assert switch_res["status"] == "switched"
    assert switch_res["current_mode"] == STORAGE_MODE_CLOUD

    # Now deletion is authorized
    allowed, reason = can_delete_local_table(
        conn,
        "trading_pairs",
        remote_manifest=archive_manifest,
        verification_report=verification_report,
    )
    assert allowed, reason
    assert "eligible for safe local space reclamation" in reason

    # Step 9: Reclaim local storage via evict_tables
    before_eviction_watermark = int(conn.execute(
        "SELECT COALESCE(MAX(change_id), 0) FROM _cloud_change_log"
    ).fetchone()[0])
    conn.close()  # close to test external process eviction
    evicted = evict_tables(
        db_path,
        tables=["trading_pairs", "trade_orders"],
        remote_manifest=archive_manifest,
        verification_report=verification_report,
        dry_run=False,
    )
    assert evicted == {"trading_pairs": 5, "trade_orders": 20}

    # Step 10: Verify local table schemas, indexes, and triggers remain intact
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    tp_count = conn.execute("SELECT COUNT(*) FROM trading_pairs").fetchone()[0]
    to_count = conn.execute("SELECT COUNT(*) FROM trade_orders").fetchone()[0]
    assert tp_count == 0
    assert to_count == 0
    assert conn.execute(
        "SELECT COALESCE(MAX(change_id), 0) FROM _cloud_change_log"
    ).fetchone()[0] == before_eviction_watermark
    capture_after_eviction = capture_status(conn)
    assert {"trading_pairs", "trade_orders"}.issubset(
        set(capture_after_eviction["fully_covered_tables"])
    )

    # The temporary CDC suppression applies only to the intentional eviction.
    # Normal writes after commit must still be captured for both tables.
    conn.execute("INSERT INTO trading_pairs VALUES (99, 'TEST-USD', 'TEST', 'USD', 1)")
    conn.execute(
        "INSERT INTO trade_orders VALUES (99, 99, 'BUY', 1.0, 1.0, 1700000099)"
    )
    captured_tables = {
        row[0] for row in conn.execute(
            "SELECT DISTINCT table_name FROM _cloud_change_log WHERE change_id>?",
            (before_eviction_watermark,),
        )
    }
    assert {"trading_pairs", "trade_orders"}.issubset(captured_tables)
    conn.rollback()
    assert conn.execute(
        "SELECT COALESCE(MAX(change_id), 0) FROM _cloud_change_log"
    ).fetchone()[0] == before_eviction_watermark

    # Ensure application queries execute without "no such table" errors
    res = conn.execute("SELECT * FROM trading_pairs WHERE symbol='COIN1-USD'").fetchall()
    assert len(res) == 0

    # Step 11: Bidirectional Rollback: Switch back to 'local' mode with table rehydration
    rollback_res = switch_storage_mode(
        conn,
        STORAGE_MODE_LOCAL,
        archive=archive_manifest,
        schema=schema,
        load_part=mock_load_part,
        allow_rehydrate=True,
    )
    assert rollback_res["status"] == "switched"
    assert rollback_res["current_mode"] == STORAGE_MODE_LOCAL
    assert rollback_res["rehydrated"] is True

    # Step 12: Verify all 25 rows and original data are fully restored
    restored_tp = conn.execute("SELECT COUNT(*) FROM trading_pairs").fetchone()[0]
    restored_to = conn.execute("SELECT COUNT(*) FROM trade_orders").fetchone()[0]
    assert restored_tp == 5
    assert restored_to == 20

    # Verify content fidelity
    first_order = conn.execute("SELECT * FROM trade_orders WHERE order_id=1").fetchone()
    assert first_order["pair_id"] == 2
    assert first_order["side"] == "SELL"
    assert first_order["price"] == 101.0

    # Verify deletion switch is disabled
    assert local_flag(conn, FLAG_DELETE_LOCAL_AFTER_VERIFY) is False
    assert get_storage_mode(conn) == STORAGE_MODE_LOCAL

    conn.close()


def test_stale_proof_aborts_two_table_batch_without_partial_eviction(tmp_path: Path):
    db_path = tmp_path / "stale_batch.db"
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute(
        "CREATE TABLE trading_pairs (id INTEGER PRIMARY KEY, symbol TEXT NOT NULL)"
    )
    conn.execute(
        "CREATE TABLE trade_orders (order_id INTEGER PRIMARY KEY, amount REAL NOT NULL)"
    )
    conn.executemany("INSERT INTO trading_pairs VALUES (?, ?)", [(1, "A-USD"), (2, "B-USD")])
    conn.executemany("INSERT INTO trade_orders VALUES (?, ?)", [(1, 10.0), (2, 20.0)])
    for key, value in (
        (FLAG_CLOUD_SYNC_ENABLED, 1),
        (FLAG_RESTORE_DRILL_VERIFIED, 1),
        (FLAG_DELETE_LOCAL_AFTER_VERIFY, 1),
        (FLAG_STORAGE_MODE, STORAGE_MODE_CLOUD),
    ):
        set_control_flag(conn, key, value)
    conn.commit()
    app_tables = ["trading_pairs", "trade_orders"]
    install_cdc(conn, app_tables)
    conn.commit()

    cloud = InMemoryStorageDouble()
    table_manifests = [
        export_table(
            conn, cloud, table, snapshot_id="stale-batch-snapshot",
            batch_size=100, max_batch_bytes=1024 * 1024, dry_run=False,
        )
        for table in app_tables
    ]
    total_rows = sum(item["rows"] for item in table_manifests)
    manifest = {
        "snapshot_id": "stale-batch-snapshot",
        "row_count_including_external_snapshots": total_rows,
        "tables": table_manifests,
    }
    report = verify_full_archive(
        conn, manifest,
        load_part=lambda key: cloud.get_object(Key=key)["Body"].read(),
    )
    assert report["status"] == "verified"

    # A genuine post-verification write must invalidate the whole batch.
    conn.execute("UPDATE trade_orders SET amount=amount+1 WHERE order_id=1")
    conn.commit()
    conn.close()

    with pytest.raises(PermissionError, match="Local changes were captured after verification"):
        evict_tables(
            db_path,
            tables=app_tables,
            remote_manifest=manifest,
            verification_report=report,
            dry_run=False,
        )

    conn = sqlite3.connect(db_path)
    assert conn.execute("SELECT COUNT(*) FROM trading_pairs").fetchone()[0] == 2
    assert conn.execute("SELECT COUNT(*) FROM trade_orders").fetchone()[0] == 2
    assert conn.execute(
        "SELECT amount FROM trade_orders WHERE order_id=1"
    ).fetchone()[0] == 11.0
    conn.close()
