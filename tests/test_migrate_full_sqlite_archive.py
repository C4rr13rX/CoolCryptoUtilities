from __future__ import annotations

import hashlib
from io import BytesIO
import sqlite3

import pytest
import pyarrow.parquet as pq

from serverless.hybrid.migrate_full_sqlite_archive import (
    export_table,
    is_missing_object_error,
    load_or_create_snapshot_schema,
)
from serverless.hybrid.replay_sqlite_change_log import initialize_from_archive


class NotFound(Exception):
    pass


class ObjectStoreError(Exception):
    def __init__(self, code: str, status: int):
        super().__init__(code)
        self.response = {
            "Error": {"Code": code},
            "ResponseMetadata": {"HTTPStatusCode": status},
        }


def test_missing_object_responses_allow_a_fresh_archive():
    assert is_missing_object_error(NotFound())
    assert is_missing_object_error(ObjectStoreError("NoSuchKey", 404))
    assert is_missing_object_error(ObjectStoreError("404", 404))


def test_auth_transient_and_bucket_errors_fail_closed():
    assert not is_missing_object_error(ObjectStoreError("AccessDenied", 403))
    assert not is_missing_object_error(ObjectStoreError("InternalError", 500))
    assert not is_missing_object_error(ObjectStoreError("NoSuchBucket", 404))
    assert not is_missing_object_error(ConnectionError("network unavailable"))


class FakeStorageClient:
    def __init__(self):
        self.objects = {}
        self.put_count = 0

    def get_object(self, *, Bucket, Key):
        if Key not in self.objects:
            raise ObjectStoreError("NoSuchKey", 404)
        return {"Body": BytesIO(self.objects[Key])}

    def put_object(self, *, Bucket, Key, Body, ContentType):
        self.put_count += 1
        self.objects[Key] = Body


class FakeStorage:
    bucket = "test-bucket"

    def __init__(self):
        self.client = FakeStorageClient()


def test_export_table_chunks_varied_sqlite_rows_and_resumes_without_rewrite():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("CREATE TABLE items (name TEXT NOT NULL, payload BLOB, score REAL)")
    conn.executemany(
        "INSERT INTO items VALUES (?, ?, ?)",
        [
            ("small", b"a", 0.0),
            ("unicode-λ", bytes(range(32)), 3.5),
            ("large", b"z" * 4096, -12.25),
        ],
    )
    conn.commit()
    storage = FakeStorage()
    try:
        manifest = export_table(
            conn, storage, "items", "fixture-snapshot", batch_size=2,
            max_batch_bytes=1024 * 1024,
        )
        assert manifest["rows"] == 3
        assert manifest["rowid_ordered"] is True
        assert len(manifest["parts"]) == 2
        assert len(manifest["content_sha256"]) == 64
        assert len(manifest["schema_sha256"]) == 64

        rows = []
        for part in manifest["parts"]:
            payload = storage.client.objects[part["key"]]
            assert hashlib.sha256(payload).hexdigest() == part["sha256"]
            rows.extend(pq.read_table(BytesIO(payload)).to_pylist())
        assert [row["name"] for row in rows] == ["small", "unicode-λ", "large"]
        assert [row["score"] for row in rows] == [0.0, 3.5, -12.25]
        assert rows[-1]["payload"] == b"z" * 4096

        writes_before_resume = storage.client.put_count
        resumed = export_table(
            conn, storage, "items", "fixture-snapshot", batch_size=2,
            max_batch_bytes=1024 * 1024,
        )
        assert resumed == manifest
        assert storage.client.put_count == writes_before_resume
    finally:
        conn.close()


class FakeArchiveCloud:
    bucket = "test-bucket"

    def __init__(self, manifest):
        self.manifest = manifest

    @property
    def client(self):
        return self

    def get_object(self, *, Bucket, Key):
        assert Bucket == self.bucket
        assert Key.endswith("/snapshot-test/_manifest.json")
        import json
        return {"Body": BytesIO(json.dumps(self.manifest).encode())}


def test_archive_replay_initialization_requires_complete_covered_baseline():
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE records (id TEXT PRIMARY KEY, value TEXT NOT NULL)")
    conn.execute("INSERT INTO records VALUES ('a', 'baseline')")
    conn.commit()
    manifest = {
        "snapshot_id": "snapshot-test",
        "tables": [{
            "table": "records",
            "columns": ["id", "value"],
            "rows": 1,
            "change_watermark": 17,
            "change_capture_covered": True,
        }],
    }
    cloud = FakeArchiveCloud(manifest)
    try:
        result = initialize_from_archive(conn, cloud, "snapshot-test")
        assert result["seeded_tables"] == 1
        assert conn.execute(
            "SELECT table_name,base_watermark,applied_watermark "
            "FROM _cloud_replay_table_state"
        ).fetchall() == [("records", 17, 17)]
    finally:
        conn.close()

    invalid_conn = sqlite3.connect(":memory:")
    invalid_conn.execute("CREATE TABLE records (id TEXT PRIMARY KEY, value TEXT NOT NULL)")
    invalid_conn.execute("INSERT INTO records VALUES ('a', 'baseline')")
    invalid_conn.commit()
    uncovered = FakeArchiveCloud({
        "snapshot_id": "snapshot-test",
        "tables": [{
            "table": "records", "columns": ["id", "value"], "rows": 1,
            "change_watermark": None, "change_capture_covered": False,
        }],
    })
    try:
        with pytest.raises(RuntimeError, match="no safe change-capture watermark"):
            initialize_from_archive(invalid_conn, uncovered, "snapshot-test")
        assert not invalid_conn.execute(
            "SELECT 1 FROM sqlite_master WHERE name='_cloud_replay_table_state'"
        ).fetchone()
    finally:
        invalid_conn.close()


def test_synthetic_archive_capture_sync_and_multitable_restore(tmp_path):
    from serverless.hybrid.replay_sqlite_change_log import replay
    from serverless.hybrid.sqlite_change_capture import install
    from serverless.hybrid.sync_sqlite_change_log import CHANGE_SEGMENT_FORMAT, sync_once

    source_path = tmp_path / "source.sqlite"
    source = sqlite3.connect(source_path)
    source.row_factory = sqlite3.Row
    source.execute("CREATE TABLE records (id TEXT PRIMARY KEY, value TEXT NOT NULL, payload BLOB)")
    source.execute("CREATE TABLE counters (id INTEGER PRIMARY KEY, value REAL NOT NULL)")
    source.execute("INSERT INTO records VALUES ('r1','baseline',?)", (b"\x00\xff",))
    source.execute("INSERT INTO counters VALUES (4,1.5)")
    source.commit()
    install(source, {"records", "counters"})

    storage = FakeStorage()
    descriptors = [
        export_table(source, storage, table, "snapshot-test", batch_size=10,
                     max_batch_bytes=1024 * 1024)
        for table in ("records", "counters")
    ]
    archive = {"snapshot_id": "snapshot-test", "tables": descriptors}

    target = sqlite3.connect(":memory:")
    for descriptor in descriptors:
        table = descriptor["table"]
        target.execute(descriptor["create_sql"])
        columns = descriptor["columns"]
        for part in descriptor["parts"]:
            rows = pq.read_table(BytesIO(storage.client.objects[part["key"]])).to_pylist()
            for row in rows:
                rowid = row.pop("__ccu_rowid__", None)
                insert_columns = (["rowid"] if rowid is not None else []) + columns
                values = ([rowid] if rowid is not None else []) + [row[column] for column in columns]
                quoted = ",".join('"' + name.replace('"', '""') + '"' for name in insert_columns)
                marks = ",".join("?" for _ in insert_columns)
                target.execute(f'INSERT INTO "{table}" ({quoted}) VALUES ({marks})', values)
    target.commit()
    seeded = initialize_from_archive(target, FakeArchiveCloud(archive), "snapshot-test")
    assert seeded["seeded_tables"] == 2

    source.execute("UPDATE records SET value='updated',payload=? WHERE id='r1'", (b"\x10\x00",))
    source.execute("DELETE FROM counters WHERE id=4")
    source.execute("INSERT INTO counters VALUES (8,-7.25)")
    source.commit()

    class FakeChangeLog:
        def __init__(self):
            self.manifest = {
                "format": CHANGE_SEGMENT_FORMAT,
                "high_watermark": 0,
                "segments": [],
                "baseline": {
                    "verified": True,
                    "snapshot_id": "snapshot-test",
                    "archive_manifest_key": "snapshot-test/_manifest.json",
                    "change_watermark": 0,
                    "tables": ["records", "counters"],
                },
            }
            self.generation = 0
            self.segments = {}

        def read_manifest(self):
            return self.manifest, self.generation

        def put_segment(self, changes, first_id, last_id):
            key = f"fixture/{first_id}-{last_id}"
            self.segments[key] = list(changes)
            return {"format": CHANGE_SEGMENT_FORMAT, "key": key,
                    "first_change_id": first_id, "last_change_id": last_id,
                    "changes": len(changes)}

        def commit_manifest(self, manifest, generation):
            assert generation == self.generation
            self.manifest = manifest
            self.generation += 1
            return self.generation

        def load_segment(self, descriptor):
            return self.segments[descriptor["key"]]

    cloud = FakeChangeLog()
    synced = sync_once(source_path, cloud, dry_run=False)
    assert synced["changes"] == 3
    assert synced["high_watermark"] > 0
    restored = replay(target, cloud.manifest, cloud.load_segment, apply=True)
    assert restored["changes_to_apply"] == 3
    assert target.execute("SELECT id,value,payload FROM records").fetchall() == [
        ("r1", "updated", b"\x10\x00")
    ]
    assert target.execute("SELECT id,value FROM counters ORDER BY id").fetchall() == [
        (8, -7.25)
    ]
    source.close()
    target.close()


def test_snapshot_schema_is_created_once_and_matching_resume_is_read_only():
    storage = FakeStorage()
    schema = {"sqlite_schema": [{"name": "items"}], "sqlite_sequence": []}

    load_or_create_snapshot_schema(storage, "snap/schema.json", schema)
    assert storage.client.put_count == 1

    load_or_create_snapshot_schema(storage, "snap/schema.json", schema)
    assert storage.client.put_count == 1


def test_snapshot_schema_rejects_changed_schema_and_refresh_on_existing_id():
    storage = FakeStorage()
    schema = {"sqlite_schema": [{"name": "items"}], "sqlite_sequence": []}
    load_or_create_snapshot_schema(storage, "snap/schema.json", schema)

    with pytest.raises(RuntimeError, match="different SQLite schema"):
        load_or_create_snapshot_schema(
            storage, "snap/schema.json",
            {"sqlite_schema": [{"name": "renamed"}], "sqlite_sequence": []},
        )
    with pytest.raises(RuntimeError, match="new --snapshot-id"):
        load_or_create_snapshot_schema(
            storage, "snap/schema.json", schema, refresh_existing=True,
        )
    assert storage.client.put_count == 1


def test_export_table_dry_run_plans_without_cloud_mutation():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("CREATE TABLE records (id INTEGER PRIMARY KEY, note TEXT)")
    conn.executemany("INSERT INTO records VALUES (?, ?)", [(i, f"note-{i}") for i in range(1, 26)])
    conn.commit()

    storage = FakeStorage()
    result = export_table(
        conn, storage, "records", "dry-run-snap", batch_size=10, max_batch_bytes=1024 * 1024, dry_run=True
    )
    assert result["dry_run"] is True
    assert result["rows"] == 25
    assert result["estimated_part_count"] == 3
    assert result["parts"] == []
    # Assert zero cloud writes occurred
    assert storage.client.put_count == 0


def test_migrate_main_refuses_live_export_without_cloud_sync_flag(monkeypatch, tmp_path):
    from serverless.hybrid.migrate_full_sqlite_archive import main
    db_path = tmp_path / "test.db"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE control_flags (key TEXT PRIMARY KEY, value TEXT, updated INTEGER)")
    conn.commit()
    conn.close()

    monkeypatch.setattr("sys.argv", ["migrate_full_sqlite_archive.py", "--sqlite", str(db_path)])
    with pytest.raises(SystemExit) as exc_info:
        main()
    assert exc_info.value.code != 0


def test_export_table_organism_snapshots_emits_columns_descriptor():
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE organism_snapshots (ts REAL PRIMARY KEY, payload TEXT NOT NULL)")
    conn.commit()

    storage = FakeStorage()
    result = export_table(conn, storage, "organism_snapshots", "snap-os", 10_000, 16 * 1024 * 1024, dry_run=True)
    assert result["table"] == "organism_snapshots"
    assert result["columns"] == ["ts", "payload"]
    assert result["parts"] == []
    assert result["rows"] == 0
    conn.close()

