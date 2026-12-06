"""Synthetic unit and integration tests for hybrid storage policy, local deletion switch, and bidirectional mode switching.

All tests operate strictly on disposable in-memory or temporary SQLite fixtures and in-memory object stores.
NO live databases or production cloud infrastructure are touched.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import tempfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from serverless.hybrid.storage_policy import (
    FLAG_CLOUD_SNAPSHOT_READS_ENABLED,
    FLAG_CLOUD_SYNC_ENABLED,
    FLAG_DELETE_LOCAL_AFTER_VERIFY,
    FLAG_RESTORE_DRILL_VERIFIED,
    FLAG_STORAGE_MODE,
    PROTECTED_TABLES,
    STORAGE_MODE_CLOUD,
    STORAGE_MODE_HYBRID,
    STORAGE_MODE_LOCAL,
    can_delete_local_table,
    cleanup_local_table,
    get_storage_mode,
    local_flag,
    set_control_flag,
    switch_storage_mode,
)
from serverless.hybrid.sqlite_change_capture import install as install_change_capture


def _init_synthetic_db() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute(
        "CREATE TABLE control_flags ("
        "key TEXT PRIMARY KEY, "
        "value TEXT, "
        "updated INTEGER"
        ")"
    )
    conn.execute(
        "CREATE TABLE market_stream ("
        "id INTEGER PRIMARY KEY, "
        "symbol TEXT, "
        "chain TEXT, "
        "price REAL, "
        "ts REAL"
        ")"
    )
    for i in range(1, 11):
        conn.execute(
            "INSERT INTO market_stream(id, symbol, chain, price, ts) VALUES (?, ?, ?, ?, ?)",
            (i, f"BTC_{i}", "solana", 50000.0 + i, 1700000000.0 + i),
        )
    conn.commit()
    return conn


def _part_bytes(records):
    sink = pa.BufferOutputStream()
    pq.write_table(pa.Table.from_pylist(records), sink, compression="zstd")
    return sink.getvalue().to_pybytes()


def test_storage_mode_defaults_and_updates():
    conn = _init_synthetic_db()
    try:
        assert get_storage_mode(conn) == STORAGE_MODE_LOCAL

        set_control_flag(conn, FLAG_STORAGE_MODE, STORAGE_MODE_HYBRID)
        assert get_storage_mode(conn) == STORAGE_MODE_HYBRID

        set_control_flag(conn, FLAG_STORAGE_MODE, "invalid_mode")
        assert get_storage_mode(conn) == STORAGE_MODE_LOCAL
    finally:
        conn.close()


def test_can_delete_local_table_safety_guards():
    conn = _init_synthetic_db()
    try:
        # 1. System and protected tables are always refused
        for protected in ["sqlite_master", "control_flags", "django_migrations", "auth_user", "_cloud_change_log"]:
            allowed, reason = can_delete_local_table(conn, protected)
            assert not allowed
            assert "protected system table" in reason

        # 2. Rejects when cloud sync is not enabled
        allowed, reason = can_delete_local_table(conn, "market_stream")
        assert not allowed
        assert "Cloud sync is not enabled" in reason

        # Enable cloud sync
        set_control_flag(conn, FLAG_CLOUD_SYNC_ENABLED, "1")
        allowed, reason = can_delete_local_table(conn, "market_stream")
        assert not allowed
        assert "Restore drill has not been verified" in reason

        # Enable restore drill verified
        set_control_flag(conn, FLAG_RESTORE_DRILL_VERIFIED, "1")
        allowed, reason = can_delete_local_table(conn, "market_stream")
        assert not allowed
        assert "Delete switch is disabled" in reason

        # Enable delete switch
        set_control_flag(conn, FLAG_DELETE_LOCAL_AFTER_VERIFY, "1")
        allowed, reason = can_delete_local_table(conn, "market_stream")
        assert not allowed
        assert "Storage mode is 'local'" in reason

        # Set mode to cloud
        set_control_flag(conn, FLAG_STORAGE_MODE, STORAGE_MODE_CLOUD)

        # Check with manifest missing table
        fake_manifest = {"snapshot_id": "snap-test", "tables": [{"table": "other_table"}]}
        allowed, reason = can_delete_local_table(
            conn, "market_stream", remote_manifest=fake_manifest,
            verification_report={"status": "verified", "snapshot_id": "snap-test", "tables": {}},
        )
        assert not allowed
        assert "must appear exactly once" in reason

        # Check with failed verification report
        digest = "a" * 64
        schema_digest = "b" * 64
        matching_manifest = {
            "snapshot_id": "snap-test",
            "tables": [{"table": "market_stream", "rows": 10,
                        "content_sha256": digest, "schema_sha256": schema_digest}],
        }
        failed_report = {"status": "checksum_mismatch"}
        allowed, reason = can_delete_local_table(
            conn, "market_stream", remote_manifest=matching_manifest, verification_report=failed_report
        )
        assert not allowed
        assert "Remote verification report is not positive" in reason

        # A generic positive status is not table-specific evidence.
        ok_report = {"status": "ok", "snapshot_id": "snap-test"}
        allowed, reason = can_delete_local_table(
            conn, "market_stream", remote_manifest=matching_manifest, verification_report=ok_report
        )
        assert not allowed
        assert "no table-specific evidence" in reason

        # Full evidence must agree with the remote manifest, including its watermark.
        ok_report["tables"] = {"market_stream": {
            "coverage": "complete", "integrity_check": "ok",
            "source_rows": 10, "remote_rows": 10,
            "source_sha256": digest, "remote_sha256": digest,
            "schema_sha256": schema_digest,
            "source_watermark": 25, "remote_watermark": 25,
        }}
        allowed, reason = can_delete_local_table(
            conn, "market_stream", remote_manifest=matching_manifest, verification_report=ok_report
        )
        assert allowed
        assert "eligible for safe local space reclamation" in reason
    finally:
        conn.close()


def test_cleanup_local_table_dry_run_and_execution():
    conn = _init_synthetic_db()
    try:
        install_change_capture(conn, {"market_stream"})
        set_control_flag(conn, FLAG_CLOUD_SYNC_ENABLED, "1")
        set_control_flag(conn, FLAG_RESTORE_DRILL_VERIFIED, "1")
        set_control_flag(conn, FLAG_DELETE_LOCAL_AFTER_VERIFY, "1")
        set_control_flag(conn, FLAG_STORAGE_MODE, STORAGE_MODE_CLOUD)

        digest = "a" * 64
        schema_digest = "b" * 64
        manifest = {"snapshot_id": "snap-cleanup", "tables": [{
            "table": "market_stream", "rows": 10,
            "content_sha256": digest, "schema_sha256": schema_digest,
        }]}
        report = {"status": "verified", "snapshot_id": "snap-cleanup", "tables": {
            "market_stream": {
                "coverage": "complete", "integrity_check": "ok",
                "source_rows": 10, "remote_rows": 10,
                "source_sha256": digest, "remote_sha256": digest,
                "schema_sha256": schema_digest,
                "source_watermark": 0, "remote_watermark": 0,
            },
        }}

        # Attempt on protected table raises PermissionError
        with pytest.raises(PermissionError, match="protected system table"):
            cleanup_local_table(conn, "control_flags", remote_manifest=manifest, verification_report=report)

        # Dry run does not delete
        res_dry = cleanup_local_table(
            conn, "market_stream", remote_manifest=manifest, verification_report=report, dry_run=True
        )
        assert res_dry["status"] == "dry_run"
        assert res_dry["rows_evictable"] == 10
        assert conn.execute("SELECT COUNT(*) FROM market_stream").fetchone()[0] == 10

        # Real execution deletes rows and records audit
        res_exec = cleanup_local_table(
            conn, "market_stream", remote_manifest=manifest, verification_report=report, dry_run=False
        )
        assert res_exec["status"] == "evicted"
        assert res_exec["rows_deleted"] == 10
        assert conn.execute("SELECT COUNT(*) FROM market_stream").fetchone()[0] == 0

        # Audit record is present in control_flags
        audit = conn.execute(
            "SELECT value FROM control_flags WHERE key='evicted_table_market_stream'"
        ).fetchone()[0]
        assert "evicted 10 rows" in audit
    finally:
        conn.close()


def test_cleanup_refuses_changes_after_verified_watermark():
    conn = _init_synthetic_db()
    try:
        install_change_capture(conn, {"market_stream"})
        set_control_flag(conn, FLAG_CLOUD_SYNC_ENABLED, "1")
        set_control_flag(conn, FLAG_RESTORE_DRILL_VERIFIED, "1")
        set_control_flag(conn, FLAG_DELETE_LOCAL_AFTER_VERIFY, "1")
        set_control_flag(conn, FLAG_STORAGE_MODE, STORAGE_MODE_CLOUD)
        digest = "a" * 64
        schema_digest = "b" * 64
        manifest = {"snapshot_id": "snap-watermark", "tables": [{
            "table": "market_stream", "rows": 10,
            "content_sha256": digest, "schema_sha256": schema_digest,
        }]}
        proof = {"status": "verified", "snapshot_id": "snap-watermark", "tables": {
            "market_stream": {
                "coverage": "complete", "integrity_check": "ok",
                "source_rows": 10, "remote_rows": 10,
                "source_sha256": digest, "remote_sha256": digest,
                "schema_sha256": schema_digest,
                "source_watermark": 0, "remote_watermark": 0,
            },
        }}
        conn.execute("UPDATE market_stream SET price=price+1 WHERE id=1")
        conn.commit()
        with pytest.raises(PermissionError, match="Local changes were captured after verification"):
            cleanup_local_table(
                conn, "market_stream", remote_manifest=manifest,
                verification_report=proof, dry_run=False,
            )
        assert conn.execute("SELECT COUNT(*) FROM market_stream").fetchone()[0] == 10
    finally:
        conn.close()


def test_switch_storage_mode_bidirectional_and_rehydration():
    with tempfile.TemporaryDirectory() as td:
        db_path = Path(td) / "source.db"
        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("CREATE TABLE control_flags (key TEXT PRIMARY KEY, value TEXT, updated INTEGER)")
            conn.execute("CREATE TABLE market_stream (id INTEGER PRIMARY KEY, symbol TEXT, price REAL)")
            for i in range(1, 6):
                conn.execute("INSERT INTO market_stream VALUES (?, ?, ?)", (i, f"COIN_{i}", 100.0 * i))
            conn.commit()

            # Build synthetic remote archive
            raw = _part_bytes([
                {"__ccu_rowid__": i, "id": i, "symbol": f"COIN_{i}", "price": 100.0 * i}
                for i in range(1, 6)
            ])
            archive = {
                "snapshot_id": "snap-test-1",
                "row_count_including_external_snapshots": 5,
                "tables": [
                    {
                        "table": "market_stream",
                        "columns": ["id", "symbol", "price"],
                        "rows": 5,
                        "content_sha256": hashlib.sha256(raw).hexdigest(),
                        "schema_sha256": "c" * 64,
                        "parts": [{
                            "key": "market_stream/part-0.parquet",
                            "rows": 5,
                            "bytes": len(raw),
                            "sha256": hashlib.sha256(raw).hexdigest(),
                        }],
                    }
                ],
            }
            schema = {
                "sqlite_schema": [
                    {
                        "type": "table",
                        "name": "market_stream",
                        "table": "market_stream",
                        "sql": "CREATE TABLE market_stream (id INTEGER PRIMARY KEY, symbol TEXT, price REAL)",
                    },
                    {
                        "type": "index",
                        "name": "idx_market_symbol",
                        "table": "market_stream",
                        "sql": "CREATE INDEX idx_market_symbol ON market_stream (symbol)",
                    },
                ],
                "sqlite_sequence": [
                    {"name": "market_stream", "seq": 5},
                ],
            }
            conn.execute("CREATE INDEX idx_market_symbol ON market_stream (symbol)")
            conn.commit()
            objects = {"market_stream/part-0.parquet": raw}

            install_change_capture(conn, {"market_stream"})

            # 1. Rejects switching to cloud if sync/drill not verified
            with pytest.raises(ValueError, match="hybrid_cloud_sync_enabled is not active"):
                switch_storage_mode(conn, STORAGE_MODE_CLOUD)

            set_control_flag(conn, FLAG_CLOUD_SYNC_ENABLED, "1")
            with pytest.raises(ValueError, match="hybrid_restore_drill_verified is not active"):
                switch_storage_mode(conn, STORAGE_MODE_CLOUD)

            set_control_flag(conn, FLAG_RESTORE_DRILL_VERIFIED, "1")

            # 2. Switch to cloud succeeds
            res_cloud = switch_storage_mode(conn, STORAGE_MODE_CLOUD)
            assert res_cloud["status"] == "switched"
            assert res_cloud["current_mode"] == STORAGE_MODE_CLOUD
            assert get_storage_mode(conn) == STORAGE_MODE_CLOUD
            assert local_flag(conn, FLAG_CLOUD_SNAPSHOT_READS_ENABLED) is True

            # Enable deletion switch and evict local rows
            set_control_flag(conn, FLAG_DELETE_LOCAL_AFTER_VERIFY, "1")
            cleanup_local_table(
                conn, "market_stream", remote_manifest=archive,
                verification_report={
                    "status": "verified", "snapshot_id": "snap-test-1", "tables": {
                        "market_stream": {
                            "coverage": "complete", "integrity_check": "ok",
                            "source_rows": 5, "remote_rows": 5,
                            "source_sha256": hashlib.sha256(raw).hexdigest(),
                            "remote_sha256": hashlib.sha256(raw).hexdigest(),
                            "schema_sha256": "c" * 64,
                            "source_watermark": 0, "remote_watermark": 0,
                        },
                    },
                },
                dry_run=False,
            )
            assert conn.execute("SELECT COUNT(*) FROM market_stream").fetchone()[0] == 0

            # 3. Switch back to local with rehydration
            res_local = switch_storage_mode(
                conn,
                STORAGE_MODE_LOCAL,
                archive=archive,
                schema=schema,
                load_part=lambda k: objects[k],
                allow_rehydrate=True,
            )
            assert res_local["status"] == "switched"
            assert res_local["current_mode"] == STORAGE_MODE_LOCAL
            assert res_local["rehydrated"] is True
            assert get_storage_mode(conn) == STORAGE_MODE_LOCAL

            # Local deletion flag must be automatically disabled
            assert local_flag(conn, FLAG_DELETE_LOCAL_AFTER_VERIFY) is False
            assert local_flag(conn, FLAG_CLOUD_SNAPSHOT_READS_ENABLED) is False

            # Table is rehydrated with original rows
            rows = conn.execute("SELECT COUNT(*) FROM market_stream").fetchone()[0]
            assert rows == 5

            # Secondary index was restored on rehydrated table
            idx = conn.execute(
                "SELECT sql FROM sqlite_master WHERE type='index' AND name='idx_market_symbol'"
            ).fetchone()
            assert idx is not None
            assert "CREATE INDEX idx_market_symbol ON market_stream (symbol)" in idx[0]

            # CDC capture triggers were re-established on rehydrated table
            triggers = conn.execute(
                "SELECT count(*) FROM sqlite_master WHERE type='trigger' AND name LIKE '_cloud_capture_%'"
            ).fetchone()[0]
            assert triggers == 3

        finally:
            conn.close()


def test_hybrid_storage_settings_view_contract():
    from core.views import HybridStorageSettingsView

    class FakeRequest:
        def __init__(self, user, body=b""):
            self.user = user
            self.body = body

    class FakeUser:
        def __init__(self, is_staff=True):
            self.is_staff = is_staff
            self.is_superuser = is_staff

    class FakeDB:
        def __init__(self):
            self.flags = {}
            self._conn = sqlite3.connect(":memory:")
            self._conn.row_factory = sqlite3.Row

        def get_control_flag(self, key):
            return self.flags.get(key)

        def set_control_flag(self, key, value):
            self.flags[key] = str(value)

    # Monkeypatch get_db
    import core.views as views_mod
    original_get_db = views_mod.get_db
    fake_db = FakeDB()
    views_mod.get_db = lambda: fake_db

    try:
        view = HybridStorageSettingsView()
        admin = FakeUser(is_staff=True)

        # Initial GET
        res = view.get(FakeRequest(admin))
        data = json.loads(res.content)
        assert data["settings"]["cloud_sync_enabled"] is False
        assert data["settings"]["delete_local_after_verify"] is False
        assert data["settings"]["storage_mode"] == "local"
        assert data["status"]["restore_drill_verified"] is False
        assert data["status"]["delete_after_verify_available"] is False

        # POST: enable delete_local_after_verify when not verified -> 409
        post_req = FakeRequest(
            admin,
            body=json.dumps({"settings": {"delete_local_after_verify": True}}).encode(),
        )
        res_conflict = view.post(post_req)
        assert res_conflict.status_code == 409
        err = json.loads(res_conflict.content)
        assert "locked until cloud sync is active and a restore drill has been verified" in err["detail"]

        # POST: switch to cloud when not verified -> 409
        post_cloud = FakeRequest(
            admin,
            body=json.dumps({"settings": {"storage_mode": "cloud"}}).encode(),
        )
        res_cloud_conflict = view.post(post_cloud)
        assert res_cloud_conflict.status_code == 409

        # Set prerequisites
        fake_db.set_control_flag("hybrid_cloud_sync_enabled", "1")
        fake_db.set_control_flag("hybrid_restore_drill_verified", "1")

        # Now enable delete_local_after_verify and switch to cloud -> 200 OK
        post_ok = FakeRequest(
            admin,
            body=json.dumps({
                "settings": {
                    "delete_local_after_verify": True,
                    "storage_mode": "cloud",
                }
            }).encode(),
        )
        res_ok = view.post(post_ok)
        assert res_ok.status_code == 200
        data_ok = json.loads(res_ok.content)
        assert data_ok["settings"]["delete_local_after_verify"] is True
        assert data_ok["settings"]["storage_mode"] == "cloud"

        # Switch back to local: should reset delete_local_after_verify to false
        post_back_local = FakeRequest(
            admin,
            body=json.dumps({
                "settings": {
                    "storage_mode": "local",
                }
            }).encode(),
        )
        res_back_local = view.post(post_back_local)
        assert res_back_local.status_code == 200
        data_local = json.loads(res_back_local.content)
        assert data_local["settings"]["storage_mode"] == "local"
        assert data_local["settings"]["delete_local_after_verify"] is False

    finally:
        views_mod.get_db = original_get_db
