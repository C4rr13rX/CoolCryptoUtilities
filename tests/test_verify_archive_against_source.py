from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from serverless.hybrid.sqlite_change_capture import install
from serverless.hybrid.storage_policy import (
    FLAG_CLOUD_SYNC_ENABLED,
    FLAG_DELETE_LOCAL_AFTER_VERIFY,
    FLAG_RESTORE_DRILL_VERIFIED,
    FLAG_STORAGE_MODE,
    STORAGE_MODE_CLOUD,
    can_delete_local_table,
    set_control_flag,
)
from serverless.hybrid.verify_archive_against_source import (
    compute_schema_hash,
    main,
    verify_full_archive,
    verify_table_proof,
)


@pytest.fixture
def sample_db(tmp_path: Path) -> Path:
    db = tmp_path / "test_verify.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT)")
    conn.execute("INSERT INTO users VALUES (1, 'Alice'), (2, 'Bob')")
    install(conn, {"users"})
    set_control_flag(conn, FLAG_CLOUD_SYNC_ENABLED, 1)
    set_control_flag(conn, FLAG_RESTORE_DRILL_VERIFIED, 1)
    set_control_flag(conn, FLAG_DELETE_LOCAL_AFTER_VERIFY, 1)
    set_control_flag(conn, FLAG_STORAGE_MODE, STORAGE_MODE_CLOUD)
    conn.commit()
    conn.close()
    return db


def test_verify_full_archive_produces_valid_storage_policy_proof(sample_db: Path):
    conn = sqlite3.connect(sample_db)
    ddl = conn.execute("SELECT sql FROM sqlite_master WHERE name='users'").fetchone()[0]
    expected_schema_hash = compute_schema_hash(ddl)
    conn.close()

    manifest = {
        "snapshot_id": "snap-12345",
        "tables": [
            {
                "table": "users",
                "rows": 2,
                "change_watermark": 0,
                "content_sha256": "c" * 64,
                "schema_sha256": expected_schema_hash,
            }
        ],
    }
    conn = sqlite3.connect(sample_db)
    try:
        report = verify_full_archive(conn, manifest)
        assert report["status"] == "verified"
        assert report["snapshot_id"] == "snap-12345"
        assert "users" in report["tables"]

        proof = report["tables"]["users"]
        assert proof["coverage"] == "complete"
        assert proof["integrity_check"] == "ok"
        assert proof["source_rows"] == 2
        assert proof["remote_rows"] == 2
        assert proof["manifest_rows"] == 2
        assert proof["source_watermark"] == 0
        assert proof["remote_watermark"] == 0
        assert proof["schema_sha256"] == expected_schema_hash
        assert proof["source_schema_sha256"] == expected_schema_hash

        # Now test that storage_policy.can_delete_local_table accepts this proof!
        allowed, reason = can_delete_local_table(
            conn,
            "users",
            remote_manifest=manifest,
            verification_report=report,
        )
        assert allowed is True
        assert "eligible for safe local space reclamation" in reason
    finally:
        conn.close()


def test_verify_detects_row_drift(sample_db: Path):
    conn = sqlite3.connect(sample_db)
    ddl = conn.execute("SELECT sql FROM sqlite_master WHERE name='users'").fetchone()[0]
    expected_schema_hash = compute_schema_hash(ddl)
    conn.close()

    manifest = {
        "snapshot_id": "snap-12345",
        "tables": [
            {
                "table": "users",
                "rows": 5,  # Manifest says 5, source has 2
                "change_watermark": 0,
                "content_sha256": "c" * 64,
                "schema_sha256": expected_schema_hash,
            }
        ],
    }
    conn = sqlite3.connect(sample_db)
    try:
        report = verify_full_archive(conn, manifest)
        assert report["status"] == "unverified_drift"
        proof = report["tables"]["users"]
        assert proof["source_rows"] == 2
        assert proof["remote_rows"] == 5
    finally:
        conn.close()


def test_verify_detects_schema_drift(sample_db: Path):
    manifest = {
        "snapshot_id": "snap-12345",
        "tables": [
            {
                "table": "users",
                "rows": 2,
                "change_watermark": 0,
                "content_sha256": "c" * 64,
                "schema_sha256": "0" * 64,  # Intentionally mismatched schema hash
            }
        ],
    }
    conn = sqlite3.connect(sample_db)
    try:
        report = verify_full_archive(conn, manifest)
        assert report["status"] == "unverified_drift"
        proof = report["tables"]["users"]
        assert proof["source_schema_sha256"] != proof["schema_sha256"]
    finally:
        conn.close()


def test_verify_with_load_part_detects_corrupt_remote_part(sample_db: Path):
    conn = sqlite3.connect(sample_db)
    ddl = conn.execute("SELECT sql FROM sqlite_master WHERE name='users'").fetchone()[0]
    expected_schema_hash = compute_schema_hash(ddl)
    conn.close()

    manifest = {
        "snapshot_id": "snap-12345",
        "tables": [
            {
                "table": "users",
                "rows": 2,
                "change_watermark": 0,
                "content_sha256": "c" * 64,
                "schema_sha256": expected_schema_hash,
                "parts": [
                    {
                        "key": "archive/snap-12345/tables/users/part-00000.parquet",
                        "rows": 2,
                        "bytes": 100,
                        "sha256": "bad" + "0" * 61,
                    }
                ],
            }
        ],
    }

    def fake_load_part(key: str) -> bytes:
        return b"actual content that hashes differently"

    conn = sqlite3.connect(sample_db)
    try:
        report = verify_full_archive(conn, manifest, load_part=fake_load_part)
        assert report["status"] == "unverified_drift"
        proof = report["tables"]["users"]
        assert proof["integrity_check"] == "remote_part_corrupt"
        assert proof["remote_sha256"] == "corrupt"
    finally:
        conn.close()


def test_verify_cli_generates_output_file(sample_db: Path, tmp_path: Path, monkeypatch):
    conn = sqlite3.connect(sample_db)
    ddl = conn.execute("SELECT sql FROM sqlite_master WHERE name='users'").fetchone()[0]
    expected_schema_hash = compute_schema_hash(ddl)
    conn.close()

    manifest = {
        "snapshot_id": "snap-12345",
        "tables": [
            {
                "table": "users",
                "rows": 2,
                "change_watermark": 0,
                "content_sha256": "c" * 64,
                "schema_sha256": expected_schema_hash,
            }
        ],
    }
    m_path = tmp_path / "manifest.json"
    m_path.write_text(json.dumps(manifest), encoding="utf-8")
    out_path = tmp_path / "proof_report.json"

    monkeypatch.setattr(
        "sys.argv",
        [
            "verify_archive_against_source.py",
            "--sqlite", str(sample_db),
            "--manifest", str(m_path),
            "--output", str(out_path),
        ],
    )
    assert main() == 0
    assert out_path.exists()
    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    assert loaded["status"] == "verified"
    assert loaded["snapshot_id"] == "snap-12345"
