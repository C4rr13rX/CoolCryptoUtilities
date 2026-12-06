from __future__ import annotations

import gzip
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import sqlite3

import pytest

from serverless.hybrid.archive_sqlite_store import archive
from serverless.hybrid.restore_sqlite_store import restore


class FakeStorageClient:
    """Mock storage adapter for GCS side-store archives."""

    is_gcs = True

    def __init__(self):
        self.objects: dict[str, bytes] = {}

    def put_object(self, *, Bucket: str, Key: str, Body: bytes, **kwargs) -> dict:
        self.objects[Key] = bytes(Body)
        return {"generation": 1, "size": len(Body)}

    def get_object(self, *, Bucket: str, Key: str, **kwargs) -> dict:
        if Key not in self.objects:
            raise KeyError(f"NoSuchKey: {Key}")
        return {"Body": BytesIO(self.objects[Key])}


@pytest.fixture
def sample_side_store(tmp_path: Path) -> Path:
    db_path = tmp_path / "side_test.sqlite3"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE crawled_urls (id INTEGER PRIMARY KEY, url TEXT NOT NULL, status INTEGER)")
    conn.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, val TEXT)")
    conn.executemany(
        "INSERT INTO crawled_urls VALUES (?, ?, ?)",
        [(1, "https://example.com/1", 200), (2, "https://example.com/2", 404), (3, "https://example.com/3", 200)],
    )
    conn.execute("INSERT INTO metadata VALUES ('crawler_name', 'spider-1')")
    conn.commit()
    conn.close()
    return db_path


def test_archive_dry_run_creates_snapshot_without_cloud_upload(sample_side_store: Path):
    initial_bytes = sample_side_store.read_bytes()
    manifest = archive(
        source=sample_side_store,
        dataset="crawler-alpha",
        snapshot_id="snap-20261114-01",
        upload=False,
        bucket="test-bucket",
        project="test-proj",
        max_source_bytes=10 * 1024 * 1024,
    )
    assert manifest["dry_run"] is True
    assert manifest["dataset"] == "crawler-alpha"
    assert manifest["snapshot_id"] == "snap-20261114-01"
    assert manifest["row_count"] == 4
    assert len(manifest["tables"]) == 2
    assert manifest["sqlite_bytes"] > 0
    assert len(manifest["sqlite_sha256"]) == 64
    assert len(manifest["schema_sha256"]) == 64
    # Ensure source was not touched or modified
    assert sample_side_store.read_bytes() == initial_bytes


def test_archive_enforces_source_byte_limit(sample_side_store: Path):
    with pytest.raises(ValueError, match="exceeding the safe archive limit"):
        archive(
            source=sample_side_store,
            dataset="crawler-alpha",
            snapshot_id="snap-01",
            upload=False,
            bucket="test-bucket",
            project="test-proj",
            max_source_bytes=100,  # 100 bytes is smaller than the database
        )


def test_archive_rejects_invalid_identifiers(sample_side_store: Path):
    with pytest.raises(ValueError, match="dataset must use lowercase letters"):
        archive(
            source=sample_side_store,
            dataset="INVALID DATASET NAME",
            snapshot_id="snap-01",
            upload=False,
            bucket="test-bucket",
            project="test-proj",
            max_source_bytes=10 * 1024 * 1024,
        )

    with pytest.raises(ValueError, match="snapshot ID may contain only letters"):
        archive(
            source=sample_side_store,
            dataset="crawler-alpha",
            snapshot_id="invalid snapshot!@#",
            upload=False,
            bucket="test-bucket",
            project="test-proj",
            max_source_bytes=10 * 1024 * 1024,
        )


def test_archive_and_restore_drill_end_to_end_with_test_double(
    sample_side_store: Path, monkeypatch
):
    monkeypatch.setenv("HYBRID_STORAGE_PROVIDER", "gcs")
    monkeypatch.setenv("HYBRID_BUCKET", "side-store-bucket")
    fake_client = FakeStorageClient()

    # Step 1: Archive to fake cloud storage
    manifest = archive(
        source=sample_side_store,
        dataset="crawler-alpha",
        snapshot_id="snap-20261114-02",
        upload=True,
        bucket="side-store-bucket",
        project="test-project-123",
        max_source_bytes=10 * 1024 * 1024,
        client_override=fake_client,
    )
    assert manifest.get("dry_run") is not True
    assert manifest["row_count"] == 4

    gz_key = "database/sqlite_stores/crawler-alpha/snap-20261114-02/database.sqlite3.gz"
    m_key = "database/sqlite_stores/crawler-alpha/snap-20261114-02/manifest.json"
    assert gz_key in fake_client.objects
    assert m_key in fake_client.objects

    # Step 2: In-memory / temporary restore drill (target=None)
    drill_result = restore(
        bucket="side-store-bucket",
        dataset="crawler-alpha",
        snapshot_id="snap-20261114-02",
        target=None,
        project="test-project-123",
        max_bytes=50 * 1024 * 1024,
        client_override=fake_client,
    )
    assert drill_result["verified"] is True
    assert drill_result["dataset"] == "crawler-alpha"
    assert drill_result["snapshot_id"] == "snap-20261114-02"
    assert drill_result["target"] is None
    assert drill_result["row_count"] == 4


def test_restore_to_target_path_atomically_creates_new_db(
    sample_side_store: Path, tmp_path: Path, monkeypatch
):
    monkeypatch.setenv("HYBRID_STORAGE_PROVIDER", "gcs")
    monkeypatch.setenv("HYBRID_BUCKET", "side-store-bucket")
    fake_client = FakeStorageClient()

    archive(
        source=sample_side_store,
        dataset="crawler-alpha",
        snapshot_id="snap-20261114-03",
        upload=True,
        bucket="side-store-bucket",
        project="test-project-123",
        max_source_bytes=10 * 1024 * 1024,
        client_override=fake_client,
    )

    target_path = tmp_path / "restored_side.sqlite3"
    assert not target_path.exists()

    restore_result = restore(
        bucket="side-store-bucket",
        dataset="crawler-alpha",
        snapshot_id="snap-20261114-03",
        target=target_path,
        project="test-project-123",
        max_bytes=50 * 1024 * 1024,
        client_override=fake_client,
    )
    assert restore_result["verified"] is True
    assert restore_result["target"] == str(target_path)
    assert target_path.exists()

    # Verify restored SQLite data fidelity
    conn = sqlite3.connect(target_path)
    integrity = [r[0] for r in conn.execute("PRAGMA integrity_check").fetchall()]
    assert integrity == ["ok"]
    c_count = conn.execute("SELECT COUNT(*) FROM crawled_urls").fetchone()[0]
    m_count = conn.execute("SELECT COUNT(*) FROM metadata").fetchone()[0]
    assert c_count == 3
    assert m_count == 1
    conn.close()

    # Re-restoring to an existing target must raise FileExistsError
    with pytest.raises(FileExistsError, match="refusing to overwrite existing restore target"):
        restore(
            bucket="side-store-bucket",
            dataset="crawler-alpha",
            snapshot_id="snap-20261114-03",
            target=target_path,
            project="test-project-123",
            max_bytes=50 * 1024 * 1024,
            client_override=fake_client,
        )


def test_restore_rejects_corrupted_payload(
    sample_side_store: Path, tmp_path: Path, monkeypatch
):
    monkeypatch.setenv("HYBRID_STORAGE_PROVIDER", "gcs")
    monkeypatch.setenv("HYBRID_BUCKET", "side-store-bucket")
    fake_client = FakeStorageClient()

    archive(
        source=sample_side_store,
        dataset="crawler-alpha",
        snapshot_id="snap-20261114-04",
        upload=True,
        bucket="side-store-bucket",
        project="test-project-123",
        max_source_bytes=10 * 1024 * 1024,
        client_override=fake_client,
    )

    gz_key = "database/sqlite_stores/crawler-alpha/snap-20261114-04/database.sqlite3.gz"
    # Tamper with the compressed blob
    fake_client.objects[gz_key] = b"corrupted bytes that do not decompress"

    with pytest.raises(IOError, match="downloaded compressed object size/hash does not match"):
        restore(
            bucket="side-store-bucket",
            dataset="crawler-alpha",
            snapshot_id="snap-20261114-04",
            target=None,
            project="test-project-123",
            max_bytes=50 * 1024 * 1024,
            client_override=fake_client,
        )
