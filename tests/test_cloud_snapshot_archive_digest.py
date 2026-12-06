from services.cloud_snapshot_archive import CloudSnapshotArchive


class _Store:
    def __init__(self, rows):
        self.rows = rows
        self.reads = []

    def read_blob_index(self, _table):
        return self.rows

    def read_blob(self, table, ident, *, sha256=None):
        self.reads.append((table, ident, sha256))
        return {"snapshot": ident, "sha256": sha256}


def test_archive_resolves_digest_from_index_for_on_demand_read():
    digest = "b" * 64
    store = _Store([{"id": "17", "ts": 1700.0, "blob_sha256": digest}])
    archive = CloudSnapshotArchive(store=store, payload_cache_size=0)

    result = archive.at_or_before(1800.0)

    assert result == {
        "ts": 1700.0,
        "payload": {"snapshot": "17", "sha256": digest},
    }
    assert store.reads == [("organism_snapshots", "17", digest)]
