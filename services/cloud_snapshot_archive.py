"""Opt-in, local-first read-through for cold organism snapshots in GCS.

This is a read path only. It does not change the local SQLite writer, sync
state, or deletion policy. The caller must explicitly enable it and configure
``HYBRID_STORAGE_PROVIDER=gcs`` plus ``HYBRID_BUCKET``. The database integration
uses the persistent ``hybrid_cloud_snapshot_reads_enabled`` control flag.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Optional

logger = logging.getLogger(__name__)


class CloudSnapshotArchive:
    """Fetch indexed snapshot payloads only when a local query needs them."""

    def __init__(self, store=None, *, index_ttl_seconds: int = 300,
                 payload_cache_size: int = 64) -> None:
        if store is None:
            from serverless.hybrid.market_store import MarketStore
            from serverless.hybrid.smart_storage import SmartStorage

            storage = SmartStorage()
            store = MarketStore(storage)
        self.store = store
        self.index_ttl_seconds = max(0, int(index_ttl_seconds))
        self.payload_cache_size = max(0, int(payload_cache_size))
        self._lock = threading.RLock()
        self._index: list[dict] = []
        self._index_loaded_at = 0.0
        self._index_has_loaded = False
        self._payloads: OrderedDict[str, Any] = OrderedDict()

    @classmethod
    def from_environment(cls, *, enabled: Optional[bool] = None) -> Optional["CloudSnapshotArchive"]:
        if enabled is None:
            enabled = os.getenv("TRADING_SNAPSHOT_CLOUD_READ", "0").strip().lower() in {
                "1", "true", "yes", "on",
            }
        if not enabled:
            return None
        provider = os.getenv("HYBRID_STORAGE_PROVIDER", "").strip().lower()
        bucket = os.getenv("HYBRID_BUCKET", "").strip()
        if provider != "gcs" or not bucket:
            logger.warning(
                "cloud snapshot reads enabled but GCS provider/bucket is not configured"
            )
            return None
        try:
            return cls(
                index_ttl_seconds=int(os.getenv("TRADING_SNAPSHOT_INDEX_TTL", "300")),
                payload_cache_size=int(os.getenv("TRADING_SNAPSHOT_CACHE_ITEMS", "64")),
            )
        except Exception:  # noqa: BLE001
            logger.exception("could not initialize cloud snapshot archive")
            return None

    def _index_rows(self) -> list[dict]:
        now = time.monotonic()
        with self._lock:
            if (self._index_has_loaded
                    and now - self._index_loaded_at < self.index_ttl_seconds):
                return self._index
        rows = self.store.read_blob_index("organism_snapshots")
        rows = sorted(
            (row for row in rows if row.get("ts") is not None and row.get("id") is not None),
            key=lambda row: (float(row["ts"]), str(row["id"])),
        )
        with self._lock:
            self._index = rows
            self._index_loaded_at = now
            self._index_has_loaded = True
        return rows

    def latest_timestamp(self) -> Optional[float]:
        try:
            rows = self._index_rows()
            return float(rows[-1]["ts"]) if rows else None
        except Exception:  # noqa: BLE001
            logger.exception("could not read organism snapshot index")
            return None

    def _read(self, ident: Any, digest: str | None = None) -> Any | None:
        key = f"{ident}:{digest or 'legacy'}"
        with self._lock:
            if key in self._payloads:
                self._payloads.move_to_end(key)
                return self._payloads[key]
        try:
            value = self.store.read_blob("organism_snapshots", ident, sha256=digest)
        except Exception:  # noqa: BLE001
            logger.exception("cloud snapshot read failed id=%s", key)
            return None
        if value is None:
            return None
        with self._lock:
            if self.payload_cache_size:
                self._payloads[key] = value
                self._payloads.move_to_end(key)
                while len(self._payloads) > self.payload_cache_size:
                    self._payloads.popitem(last=False)
        return value

    def at_or_before(self, ts: float, *, after_ts: Optional[float] = None) -> Optional[dict]:
        """Return newest archived snapshot <= ts, optionally newer than after_ts."""
        try:
            limit = float(ts)
            for row in reversed(self._index_rows()):
                stamp = float(row["ts"])
                if stamp > limit:
                    continue
                if after_ts is not None and stamp <= float(after_ts):
                    return None
                payload = self._read(row["id"], row.get("blob_sha256"))
                if payload is not None:
                    return {"ts": stamp, "payload": payload}
        except Exception:  # noqa: BLE001
            logger.exception("could not look up archived organism snapshot")
        return None

    def history(self, *, start_ts: Optional[float], end_ts: Optional[float],
                exclude_ts: set[float], limit: int) -> list[dict]:
        """Return missing archived rows in newest-first order, bounded by limit."""
        results: list[dict] = []
        try:
            wanted = max(0, int(limit))
            if not wanted:
                return results
            candidates = []
            for row in reversed(self._index_rows()):
                stamp = float(row["ts"])
                if end_ts is not None and stamp > float(end_ts):
                    continue
                if start_ts is not None and stamp < float(start_ts):
                    break
                if stamp in exclude_ts:
                    continue
                candidates.append(row)
                if len(candidates) >= wanted:
                    break
            workers = max(1, min(16, int(os.getenv("TRADING_SNAPSHOT_READ_WORKERS", "8"))))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                payloads = list(pool.map(
                    lambda row: self._read(row["id"], row.get("blob_sha256")), candidates
                ))
            for row, payload in zip(candidates, payloads):
                if payload is not None:
                    results.append({"ts": float(row["ts"]), "payload": payload})
        except Exception:  # noqa: BLE001
            logger.exception("could not read archived organism snapshot history")
        return results


_instance: Optional[CloudSnapshotArchive] = None
_instance_lock = threading.Lock()


def reset_cloud_snapshot_archive() -> None:
    """Reset the cached singleton instance (e.g. on mode switch, disable, or in tests)."""
    global _instance
    with _instance_lock:
        _instance = None


def get_cloud_snapshot_archive(*, enabled: Optional[bool] = None) -> Optional[CloudSnapshotArchive]:
    """Return one lazy process-local reader when explicitly enabled."""
    global _instance
    if enabled is False:
        reset_cloud_snapshot_archive()
        return None
    with _instance_lock:
        if _instance is None:
            _instance = CloudSnapshotArchive.from_environment(enabled=enabled)
        return _instance
