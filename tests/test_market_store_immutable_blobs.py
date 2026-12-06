from __future__ import annotations

import gzip
import hashlib
import io

import pytest

from serverless.hybrid.market_store import MarketStore


class _Error(Exception):
    code = 412


class _Missing(Exception):
    code = 404


class _Stats:
    def __init__(self):
        self.s3_puts = 0
        self.s3_gets = 0
        self.bytes_up = 0
        self.bytes_down = 0


class _Client:
    is_gcs = True

    def __init__(self):
        self.objects = {}

    def put_object(self, *, Bucket, Key, Body, IfGenerationMatch=None, **kwargs):
        if IfGenerationMatch == 0 and Key in self.objects:
            raise _Error("already exists")
        self.objects[Key] = bytes(Body)
        return {"Generation": 1}

    def get_object(self, *, Bucket, Key):
        if Key not in self.objects:
            raise _Missing("not found")
        value = self.objects[Key]
        if isinstance(value, tuple):
            body, generation = value
        else:
            body, generation = value, 1
        return {"Body": io.BytesIO(body), "Generation": generation}


class _Storage:
    bucket = "unit-test"

    def __init__(self):
        self.client = _Client()
        self.stats = _Stats()


def test_immutable_blobs_are_content_addressed_and_reused_without_overwrite():
    storage = _Storage()
    store = MarketStore(storage)
    first = b'{"value":"alpha"}'
    second = b'{"value":"bravo"}'

    size1, digest1 = store.write_blob_immutable("organism_snapshots", first)
    key1 = store.immutable_blob_key("organism_snapshots", digest1)
    original = storage.client.objects[key1]
    reused_size, reused_digest = store.write_blob_immutable("organism_snapshots", first)
    size2, digest2 = store.write_blob_immutable("organism_snapshots", second)

    assert digest1 == hashlib.sha256(first).hexdigest()
    assert digest2 == hashlib.sha256(second).hexdigest()
    assert digest1 != digest2
    assert size1 == reused_size
    assert reused_digest == digest1
    assert len(storage.client.objects) == 2
    assert storage.client.objects[key1] == original
    assert gzip.decompress(storage.client.objects[key1]) == first
    assert gzip.decompress(storage.client.objects[store.immutable_blob_key("organism_snapshots", digest2)]) == second
    assert store.read_blob("organism_snapshots", "11", sha256=digest1) == {"value": "alpha"}


def test_digest_reader_rejects_corrupted_content_but_legacy_id_read_still_works():
    storage = _Storage()
    store = MarketStore(storage)
    payload = b'{"ok":true}'
    _, digest = store.write_blob_immutable("organism_snapshots", payload)
    key = store.immutable_blob_key("organism_snapshots", digest)
    storage.client.objects[key] = gzip.compress(b'{"ok":false}', mtime=0)

    with pytest.raises(RuntimeError, match="digest verification"):
        store.read_blob("organism_snapshots", "11", sha256=digest)

    store.write_blob("organism_snapshots", "11", payload)
    assert store.read_blob("organism_snapshots", "11") == {"ok": True}


def test_versioned_blob_index_treats_only_missing_index_as_empty():
    store = MarketStore(_Storage())
    assert store.read_blob_index_versioned("organism_snapshots") == ([], 0)


def test_versioned_blob_index_propagates_non_missing_errors():
    storage = _Storage()

    def denied(**kwargs):
        raise PermissionError("access denied")

    storage.client.get_object = denied
    store = MarketStore(storage)
    with pytest.raises(PermissionError, match="access denied"):
        store.read_blob_index_versioned("organism_snapshots")
