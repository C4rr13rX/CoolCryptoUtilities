"""Small isolated dataset tests for the GCS-backed serverless record store."""
from __future__ import annotations

import pytest
import sqlite3
from pathlib import Path

from serverless.hybrid.gcs_s3_compat import GCSClientCompat
from serverless.hybrid.smart_storage import SmartStorage


class NotFound(Exception):
    pass


class PreconditionFailed(Exception):
    pass


class FakeBlob:
    def __init__(self, bucket, name):
        self.bucket = bucket
        self.name = name
        self.generation = None
        self.etag = None
        self.size = 0
        self.updated = None
        self.content_type = None
        self.content_encoding = None

    def reload(self):
        if self.name not in self.bucket.objects:
            raise NotFound(self.name)
        self.generation, data, self.content_type, self.content_encoding = self.bucket.objects[self.name]
        self.size = len(data)
        self.etag = f'"g{self.generation}"'

    def download_as_bytes(self, *, raw_download=False):
        self.reload()
        return self.bucket.objects[self.name][1]

    def upload_from_string(self, data, *, content_type=None, if_generation_match=None,
                           checksum=None):
        current = self.bucket.objects.get(self.name)
        actual = current[0] if current else 0
        if if_generation_match is not None and actual != if_generation_match:
            raise PreconditionFailed(self.name)
        generation = actual + 1
        self.bucket.objects[self.name] = (
            generation, bytes(data), content_type, self.content_encoding)
        self.reload()

    def delete(self, *, if_generation_match=None):
        self.reload()
        if if_generation_match is not None and self.generation != if_generation_match:
            raise PreconditionFailed(self.name)
        del self.bucket.objects[self.name]


class FakeBucket:
    def __init__(self):
        self.objects = {}

    def blob(self, name):
        return FakeBlob(self, name)


class FakeGCS:
    def __init__(self):
        self.buckets = {}

    def bucket(self, name):
        return self.buckets.setdefault(name, FakeBucket())

    def list_blobs(self, bucket, prefix=""):
        b = self.bucket(bucket)
        for name in sorted(b.objects):
            if name.startswith(prefix):
                blob = b.blob(name)
                blob.reload()
                yield blob


def test_gcs_adapter_roundtrips_bytes_and_metadata():
    fake = FakeGCS()
    client = GCSClientCompat(fake)
    client.put_object(Bucket="demo", Key="database/t/a.json", Body=b'{"x":1}',
                      ContentType="application/json")
    response = client.get_object(Bucket="demo", Key="database/t/a.json")
    assert response["Body"].read() == b'{"x":1}'
    assert response["Generation"] == 1
    assert response["ContentLength"] == 7


def test_generation_precondition_prevents_lost_update():
    fake = FakeGCS()
    client = GCSClientCompat(fake)
    client.put_object(Bucket="demo", Key="counter", Body=b"1",
                      IfGenerationMatch=0)
    with pytest.raises(PreconditionFailed):
        client.put_object(Bucket="demo", Key="counter", Body=b"2",
                          IfGenerationMatch=0)
    client.put_object(Bucket="demo", Key="counter", Body=b"2",
                      IfGenerationMatch=1)
    assert client.get_object(Bucket="demo", Key="counter")["Body"].read() == b"2"


def test_hybrid_store_uses_gcs_counter_and_variable_fake_rows(monkeypatch):
    import serverless.hybrid.gcs_s3_compat as adapter_module

    fake = FakeGCS()
    monkeypatch.setenv("HYBRID_STORAGE_PROVIDER", "gcs")
    monkeypatch.setattr(adapter_module, "GCSClientCompat",
                        lambda: GCSClientCompat(fake))
    store = SmartStorage(bucket="fake-dataset")

    first = store.insert_row("notes", {"title": "one", "labels": ["alpha"]})
    second = store.insert_row("notes", {"title": "two", "score": 2.5})
    assert (first["id"], second["id"]) == (1, 2)
    assert store.get_row("notes", 1)["labels"] == ["alpha"]
    assert store.get_row("notes", 2)["score"] == 2.5
    assert [row["id"] for row in store.list_table("notes")] == [1, 2]
    assert store.change_seq("notes") > 0


def test_change_capture_sync_and_replay_are_idempotent_on_fixture(tmp_path):
    from serverless.hybrid.replay_sqlite_change_log import replay
    from serverless.hybrid.sqlite_change_capture import install
    from serverless.hybrid.sync_sqlite_change_log import CHANGE_SEGMENT_FORMAT, sync_once

    schema = "CREATE TABLE records (id TEXT PRIMARY KEY, value TEXT NOT NULL, payload BLOB)"
    source_path = tmp_path / "source.sqlite"
    source = sqlite3.connect(source_path)
    source.execute(schema)
    baseline = [("keep", "before", b"\x00\x01"), ("remove", "old", None)]
    source.executemany("INSERT INTO records VALUES (?,?,?)", baseline)
    source.commit()
    install(source, {"records"})

    target = sqlite3.connect(":memory:")
    target.execute(schema)
    target.executemany("INSERT INTO records VALUES (?,?,?)", baseline)
    target.execute("""CREATE TABLE _cloud_replay_table_state (
        table_name TEXT PRIMARY KEY,
        base_watermark INTEGER NOT NULL,
        applied_watermark INTEGER NOT NULL
    )""")
    target.execute("INSERT INTO _cloud_replay_table_state VALUES ('records',0,0)")
    target.commit()

    source.execute("UPDATE records SET value='after' WHERE id='keep'")
    source.execute("UPDATE records SET id='renamed' WHERE id='keep'")
    source.execute("INSERT INTO records VALUES (?,?,?)", ("binary", "new", b"\x00\xff"))
    source.execute("DELETE FROM records WHERE id='remove'")
    source.execute("UPDATE records SET value=value WHERE id='binary'")
    source.commit()

    class FakeChangeLog:
        def __init__(self):
            self.manifest = {
                "format": CHANGE_SEGMENT_FORMAT,
                "high_watermark": 0,
                "segments": [],
                "baseline": {
                    "verified": True,
                    "snapshot_id": "fixture-snapshot",
                    "archive_manifest_key": "fixture/snapshot/_manifest.json",
                    "change_watermark": 0,
                    "tables": ["records"],
                },
            }
            self.generation = 0
            self.segments = {}

        def read_manifest(self):
            return self.manifest, self.generation

        def put_segment(self, changes, first_id, last_id):
            key = f"fake/{first_id}-{last_id}"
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
    result = sync_once(source_path, cloud, dry_run=False)
    assert result["changes"] == 4  # old-key delete, renamed-row upsert, inserted-row upsert, deleted-row delete
    assert result["pruned_journal_rows"] > 0
    assert source.execute("SELECT count(*) FROM _cloud_change_log").fetchone()[0] == 0

    replayed = replay(target, cloud.manifest, cloud.load_segment, apply=True)
    assert replayed["applied"] is True
    rows = target.execute("SELECT id,value,payload FROM records ORDER BY id").fetchall()
    assert rows == [("binary", "new", b"\x00\xff"), ("renamed", "after", b"\x00\x01")]

    again = replay(target, cloud.manifest, cloud.load_segment, apply=True)
    assert again["changes_to_apply"] == 0
    assert target.execute("SELECT id,value,payload FROM records ORDER BY id").fetchall() == rows
    source.close()
    target.close()


def test_replay_applies_changes_across_multiple_tables():
    from serverless.hybrid.replay_sqlite_change_log import replay
    from serverless.hybrid.sync_sqlite_change_log import CHANGE_SEGMENT_FORMAT

    target = sqlite3.connect(":memory:")
    target.execute("CREATE TABLE records (id TEXT PRIMARY KEY, value TEXT NOT NULL)")
    target.execute("CREATE TABLE counters (id INTEGER PRIMARY KEY, value REAL NOT NULL)")
    target.execute("INSERT INTO records VALUES ('r1','baseline')")
    target.execute("INSERT INTO counters VALUES (4,1.5)")
    target.execute("""CREATE TABLE _cloud_replay_table_state (
        table_name TEXT PRIMARY KEY,
        base_watermark INTEGER NOT NULL,
        applied_watermark INTEGER NOT NULL
    )""")
    target.executemany("INSERT INTO _cloud_replay_table_state VALUES (?,?,?)", [
        ("records", 0, 0), ("counters", 0, 0),
    ])
    target.commit()
    changes = [
        {"change_id": 1, "table": "records", "pk": {"id": "r1"},
         "operation": "upsert", "row": {"id": "r1", "value": "updated"}},
        {"change_id": 2, "table": "counters", "pk": {"id": 4},
         "operation": "upsert", "row": {"id": 4, "value": 9.25}},
    ]
    manifest = {
        "format": CHANGE_SEGMENT_FORMAT,
        "high_watermark": 2,
        "segments": [{"format": CHANGE_SEGMENT_FORMAT, "key": "fixture/1-2",
                      "first_change_id": 1, "last_change_id": 2}],
    }
    try:
        result = replay(target, manifest, lambda _item: changes, apply=True)
        assert result["changes_to_apply"] == 2
        assert target.execute("SELECT * FROM records").fetchall() == [("r1", "updated")]
        assert target.execute("SELECT * FROM counters").fetchall() == [(4, 9.25)]
        assert target.execute(
            "SELECT table_name,applied_watermark FROM _cloud_replay_table_state ORDER BY table_name"
        ).fetchall() == [("counters", 2), ("records", 2)]
    finally:
        target.close()


def test_replay_rolls_back_if_segment_references_unrestored_table():
    from serverless.hybrid.replay_sqlite_change_log import replay
    from serverless.hybrid.sync_sqlite_change_log import CHANGE_SEGMENT_FORMAT

    target = sqlite3.connect(":memory:")
    target.execute("CREATE TABLE records (id TEXT PRIMARY KEY, value TEXT NOT NULL)")
    target.execute("INSERT INTO records VALUES ('r1','baseline')")
    target.execute("""CREATE TABLE _cloud_replay_table_state (
        table_name TEXT PRIMARY KEY,
        base_watermark INTEGER NOT NULL,
        applied_watermark INTEGER NOT NULL
    )""")
    target.execute("INSERT INTO _cloud_replay_table_state VALUES ('records',0,0)")
    target.commit()
    changes = [
        {"change_id": 1, "table": "records", "pk": {"id": "r1"},
         "operation": "upsert", "row": {"id": "r1", "value": "must roll back"}},
        {"change_id": 2, "table": "not_in_snapshot", "pk": {"id": "x"},
         "operation": "delete"},
    ]
    manifest = {
        "format": CHANGE_SEGMENT_FORMAT,
        "high_watermark": 2,
        "segments": [{"format": CHANGE_SEGMENT_FORMAT, "key": "fixture/1-2",
                      "first_change_id": 1, "last_change_id": 2}],
    }
    try:
        with pytest.raises(RuntimeError, match="outside the restored snapshot"):
            replay(target, manifest, lambda _item: changes, apply=True)
        assert target.execute("SELECT * FROM records").fetchall() == [("r1", "baseline")]
        assert target.execute(
            "SELECT applied_watermark FROM _cloud_replay_table_state WHERE table_name='records'"
        ).fetchone() == (0,)
    finally:
        target.close()


def test_replay_rejects_truncated_segment_before_advancing_watermark():
    from serverless.hybrid.replay_sqlite_change_log import replay
    from serverless.hybrid.sync_sqlite_change_log import CHANGE_SEGMENT_FORMAT

    target = sqlite3.connect(":memory:")
    target.execute("CREATE TABLE records (id TEXT PRIMARY KEY, value TEXT NOT NULL)")
    target.execute("INSERT INTO records VALUES ('r1','baseline')")
    target.execute("""CREATE TABLE _cloud_replay_table_state (
        table_name TEXT PRIMARY KEY,
        base_watermark INTEGER NOT NULL,
        applied_watermark INTEGER NOT NULL
    )""")
    target.execute("INSERT INTO _cloud_replay_table_state VALUES ('records',0,0)")
    target.commit()
    # The manifest says this segment reaches ID 3, but its payload ends at 2.
    # Replaying it must not falsely mark the target current through ID 3.
    changes = [{
        "change_id": 1, "table": "records", "pk": {"id": "r1"},
        "operation": "upsert", "row": {"id": "r1", "value": "updated"},
    }, {
        "change_id": 2, "table": "records", "pk": {"id": "r1"},
        "operation": "upsert", "row": {"id": "r1", "value": "latest"},
    }]
    manifest = {
        "format": CHANGE_SEGMENT_FORMAT,
        "high_watermark": 3,
        "segments": [{"format": CHANGE_SEGMENT_FORMAT, "key": "fixture/1-3",
                      "first_change_id": 1, "last_change_id": 3, "changes": 2}],
    }
    try:
        with pytest.raises(RuntimeError, match="missing, duplicate, unordered"):
            replay(target, manifest, lambda _item: changes, apply=True)
        assert target.execute("SELECT * FROM records").fetchall() == [("r1", "baseline")]
        assert target.execute(
            "SELECT applied_watermark FROM _cloud_replay_table_state WHERE table_name='records'"
        ).fetchone() == (0,)
    finally:
        target.close()


def test_replay_accepts_sparse_ids_from_coalesced_segment():
    from serverless.hybrid.replay_sqlite_change_log import replay
    from serverless.hybrid.sync_sqlite_change_log import CHANGE_SEGMENT_FORMAT

    target = sqlite3.connect(":memory:")
    target.execute("CREATE TABLE records (id TEXT PRIMARY KEY, value TEXT NOT NULL)")
    target.executemany("INSERT INTO records VALUES (?,?)", [("a", "old"), ("b", "old")])
    target.execute("""CREATE TABLE _cloud_replay_table_state (
        table_name TEXT PRIMARY KEY,
        base_watermark INTEGER NOT NULL,
        applied_watermark INTEGER NOT NULL
    )""")
    target.execute("INSERT INTO _cloud_replay_table_state VALUES ('records',0,0)")
    target.commit()
    # IDs 4 and 5 were coalesced away by the sync writer; sparse interior IDs
    # are expected as long as segment boundaries and ordering remain sound.
    changes = [{
        "change_id": 3, "table": "records", "pk": {"id": "a"},
        "operation": "upsert", "row": {"id": "a", "value": "new-a"},
    }, {
        "change_id": 6, "table": "records", "pk": {"id": "b"},
        "operation": "upsert", "row": {"id": "b", "value": "new-b"},
    }]
    manifest = {
        "format": CHANGE_SEGMENT_FORMAT,
        "high_watermark": 6,
        "segments": [{"format": CHANGE_SEGMENT_FORMAT, "key": "fixture/3-6",
                      "first_change_id": 3, "last_change_id": 6, "changes": 2}],
    }
    try:
        result = replay(target, manifest, lambda _item: changes, apply=True)
        assert result["changes_to_apply"] == 2
        assert target.execute("SELECT * FROM records ORDER BY id").fetchall() == [
            ("a", "new-a"), ("b", "new-b"),
        ]
        assert target.execute(
            "SELECT applied_watermark FROM _cloud_replay_table_state WHERE table_name='records'"
        ).fetchone() == (6,)
    finally:
        target.close()
