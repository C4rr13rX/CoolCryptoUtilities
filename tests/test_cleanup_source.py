from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from serverless.hybrid.cleanup_source import evict_tables, main, safe_vacuum
from serverless.hybrid.sqlite_change_capture import install
from serverless.hybrid.storage_policy import (
    FLAG_CLOUD_SYNC_ENABLED,
    FLAG_DELETE_LOCAL_AFTER_VERIFY,
    FLAG_RESTORE_DRILL_VERIFIED,
    FLAG_STORAGE_MODE,
    STORAGE_MODE_CLOUD,
    STORAGE_MODE_LOCAL,
    set_control_flag,
)


@pytest.fixture
def test_db(tmp_path: Path) -> Path:
    db_path = tmp_path / "test_trading.db"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE orders (id INTEGER PRIMARY KEY, symbol TEXT, qty REAL)")
    conn.execute("INSERT INTO orders VALUES (1, 'BTC-USD', 1.5), (2, 'ETH-USD', 10.0)")
    # Set control flags
    set_control_flag(conn, FLAG_CLOUD_SYNC_ENABLED, 1)
    set_control_flag(conn, FLAG_RESTORE_DRILL_VERIFIED, 1)
    set_control_flag(conn, FLAG_DELETE_LOCAL_AFTER_VERIFY, 1)
    set_control_flag(conn, FLAG_STORAGE_MODE, STORAGE_MODE_CLOUD)
    # Install CDC triggers
    install(conn, {"orders"})
    conn.commit()
    conn.close()
    return db_path


def make_proof(db_path: Path, table: str = "orders") -> tuple[dict, dict]:
    manifest = {
        "snapshot_id": "test-snap-001",
        "tables": [
            {
                "table": table,
                "rows": 2,
                "content_sha256": "a" * 64,
                "schema_sha256": "b" * 64,
            }
        ],
    }
    report = {
        "status": "verified",
        "snapshot_id": "test-snap-001",
        "tables": {
            table: {
                "coverage": "complete",
                "integrity_check": "ok",
                "source_rows": 2,
                "remote_rows": 2,
                "manifest_rows": 2,
                "source_sha256": "a" * 64,
                "remote_sha256": "a" * 64,
                "manifest_hash": "a" * 64,
                "schema_sha256": "b" * 64,
                "source_watermark": 0,
                "remote_watermark": 0,
            }
        },
    }
    return manifest, report


def test_safe_vacuum_fails_when_disk_headroom_insufficient(tmp_path: Path):
    db_path = tmp_path / "tiny.db"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE t (x)")
    conn.close()

    # Mock disk_usage to report only 500 MB free (less than 1 GiB buffer)
    mock_usage = MagicMock()
    mock_usage.free = 500 * 1024 * 1024  # 500 MB
    with patch("shutil.disk_usage", return_value=mock_usage):
        with pytest.raises(RuntimeError) as exc_info:
            safe_vacuum(db_path, dry_run=False)
        assert "Insufficient disk space" in str(exc_info.value)
        assert "required for a safe SQLite VACUUM" in str(exc_info.value)


def test_safe_vacuum_succeeds_when_disk_headroom_sufficient(tmp_path: Path):
    db_path = tmp_path / "tiny.db"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE t (x)")
    conn.close()

    mock_usage = MagicMock()
    mock_usage.free = 50 * 1024 * 1024 * 1024  # 50 GB
    with patch("shutil.disk_usage", return_value=mock_usage):
        assert safe_vacuum(db_path, dry_run=True) is True
        assert safe_vacuum(db_path, dry_run=False) is True


def test_evict_tables_dry_run_preserves_data(test_db: Path):
    manifest, report = make_proof(test_db, "orders")
    removed = evict_tables(
        test_db,
        tables=["orders"],
        remote_manifest=manifest,
        verification_report=report,
        dry_run=True,
    )
    assert removed == {"orders": 2}

    # Verify rows were NOT deleted
    conn = sqlite3.connect(test_db)
    count = conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
    conn.close()
    assert count == 2


def test_evict_tables_live_deletes_data_and_preserves_schema(test_db: Path):
    manifest, report = make_proof(test_db, "orders")
    removed = evict_tables(
        test_db,
        tables=["orders"],
        remote_manifest=manifest,
        verification_report=report,
        dry_run=False,
    )
    assert removed == {"orders": 2}

    # Verify rows ARE deleted, but table schema remains intact
    conn = sqlite3.connect(test_db)
    count = conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
    assert count == 0

    # Test that inserting into the table still works (schema and triggers intact)
    conn.execute("INSERT INTO orders VALUES (3, 'SOL-USD', 25.0)")
    new_count = conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
    assert new_count == 1

    # Verify audit flag
    audit = conn.execute("SELECT value FROM control_flags WHERE key='evicted_table_orders'").fetchone()
    assert audit is not None
    assert "evicted 2 rows" in audit[0]
    conn.close()


def test_cleanup_source_main_refuses_when_flags_not_set(tmp_path: Path, monkeypatch):
    db_path = tmp_path / "unconfigured.db"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE orders (id INTEGER PRIMARY KEY)")
    conn.close()

    # Attempt to run --yes without storage flags
    exit_code = main_runner = main
    monkeypatch.setattr(
        "sys.argv",
        ["cleanup_source.py", "--sqlite", str(db_path), "--yes"],
    )
    assert main() == 1


def test_cleanup_source_main_dry_run_succeeds(test_db: Path, tmp_path: Path, monkeypatch):
    manifest, report = make_proof(test_db, "orders")
    m_path = tmp_path / "manifest.json"
    m_path.write_text(json.dumps(manifest), encoding="utf-8")
    r_path = tmp_path / "report.json"
    r_path.write_text(json.dumps(report), encoding="utf-8")

    monkeypatch.setattr(
        "sys.argv",
        [
            "cleanup_source.py",
            "--sqlite", str(test_db),
            "--manifest", str(m_path),
            "--verification-report", str(r_path),
            "--dry-run",
        ],
    )
    assert main() == 0

    # Ensure data is still present
    conn = sqlite3.connect(test_db)
    count = conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
    conn.close()
    assert count == 2
