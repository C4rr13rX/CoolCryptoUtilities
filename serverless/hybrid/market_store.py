"""
Shared market-data store: Parquet partitions in cloud object storage, searched locally.

Market data is *shared* -- one copy serves every account, because the price of
WETH at a given second is not per-user. That is why it lives under its own
prefix with no owner column, and why the browser can cache it aggressively:
there is nothing account-specific to leak between sessions.

Why this is a different shape from ``smart_storage``
----------------------------------------------------
The per-row ``<table>/<id>.json`` layout is right for ~1,400 rows of config
and admin data. It is catastrophically wrong for 3.4M rows of time series:

* 3.4M PUTs to write (~$17) and, far worse, 3.4M GETs on every sync;
* per-object overhead dwarfs a 142-byte metrics row;
* no way to fetch "last 7 days" without reading everything.

So market data is written as **Parquet, partitioned by month**:

    database/market/<table>/<YYYY-MM>.parquet
    database/market/<table>/_manifest.json

That turns 3.4M objects into ~40. Parquet is columnar, so a chart that needs
``ts`` and ``price`` never transfers ``raw``; it is compressed (~7x here); and
``hyparquet`` reads it directly in the browser, where AllezORM does the actual
searching. The manifest lists partitions with row counts and time ranges so a
client can decide what to fetch without a LIST call.

The one exception: ``organism_snapshots``
------------------------------------------
The migrated snapshot contains 506,046 payloads and occupies 11.9 GiB as
gzipped objects (measured during transfer). Payloads are opaque, so columnar
storage buys little. Each payload is an individually gzipped object plus a
lightweight timestamp index. The browser mirrors only the index and fetches
each body on demand; mirroring all bodies would exceed browser storage quotas.
The live application still reads local SQLite until the GCS route and cache
policy are connected and validated.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import logging
import os
from dataclasses import dataclass
from typing import Any, Iterable, Iterator

logger = logging.getLogger("serverless.hybrid.market_store")

MARKET_PREFIX = os.getenv("HYBRID_MARKET_PREFIX", "database/market")

# Tables that are shared across all accounts and partitioned by month.
# `ts_column` is the epoch-seconds column the partitioning keys on.
PARTITIONED_TABLES: dict[str, str] = {
    "market_stream": "ts",
    "metrics": "ts",
    "feedback_events": "ts",
    "trade_fills": "ts",
    "trading_ops": "ts",
    "prices": "ts",
    "trade_outcomes": "ts",
    "advisories": "ts",
}

# Stored one-object-per-row, gzipped, with a separate index. See the docstring.
BLOB_TABLES: dict[str, str] = {
    "organism_snapshots": "ts",
}


def _is_missing_object(exc: Exception) -> bool:
    if getattr(exc, "code", None) == 404:
        return True
    response = getattr(exc, "response", None)
    if isinstance(response, dict):
        return response.get("Error", {}).get("Code") in {
            "NoSuchKey", "404", "NotFound",
        }
    return type(exc).__name__ in {"NotFound", "NoSuchKey"}


@dataclass
class Partition:
    """One month of one table."""

    key: str          # e.g. "2026-07"
    rows: int
    min_ts: float
    max_ts: float
    bytes: int

    def as_dict(self) -> dict:
        return {
            "key": self.key, "rows": self.rows,
            "min_ts": self.min_ts, "max_ts": self.max_ts, "bytes": self.bytes,
        }


def month_of(ts: float) -> str:
    """Partition key for an epoch-seconds timestamp."""
    import datetime as dt

    return dt.datetime.fromtimestamp(ts, dt.timezone.utc).strftime("%Y-%m")


class MarketStore:
    """Reader/writer for the shared market-data prefix."""

    def __init__(self, storage) -> None:
        # Reuses SmartStorage purely for its S3 client and bucket; the key
        # layout here is entirely different.
        self.storage = storage

    # -- keys -------------------------------------------------------------
    def partition_key(self, table: str, month: str) -> str:
        return f"{MARKET_PREFIX}/{table}/{month}.parquet"

    def manifest_key(self, table: str) -> str:
        return f"{MARKET_PREFIX}/{table}/_manifest.json"

    def blob_key(self, table: str, ident: Any) -> str:
        return f"{MARKET_PREFIX}/{table}/blobs/{ident}.json.gz"

    def immutable_blob_key(self, table: str, digest: str) -> str:
        """Return a payload-addressed key; its content must never be overwritten."""
        if not isinstance(digest, str) or len(digest) != 64 or any(
            ch not in "0123456789abcdef" for ch in digest
        ):
            raise ValueError("blob digest must be a lowercase SHA-256 hex string")
        return f"{MARKET_PREFIX}/{table}/blobs/sha256/{digest}.json.gz"

    def blob_index_key(self, table: str) -> str:
        return f"{MARKET_PREFIX}/{table}/_index.parquet"

    # -- manifest ---------------------------------------------------------
    def read_manifest(self, table: str) -> dict:
        return self.storage.get_json(self.manifest_key(table)) or {
            "table": table, "partitions": [], "rows": 0,
        }

    def write_manifest(self, table: str, partitions: list[Partition]) -> dict:
        manifest = {
            "table": table,
            "partitions": [p.as_dict() for p in sorted(partitions, key=lambda x: x.key)],
            "rows": sum(p.rows for p in partitions),
            "bytes": sum(p.bytes for p in partitions),
            # Shared data: state this explicitly so a client never attaches an
            # account filter to it and silently gets nothing back.
            "shared": True,
        }
        self.storage.put_json(self.manifest_key(table), manifest)
        return manifest

    # -- parquet ----------------------------------------------------------
    def write_partition(self, table: str, month: str, rows: list[dict]) -> Partition:
        """Write one month as a Parquet object and return its descriptor."""
        import pyarrow as pa
        import pyarrow.parquet as pq

        ts_col = PARTITIONED_TABLES.get(table, "ts")
        buf = io.BytesIO()
        arrow = pa.Table.from_pylist(rows)
        pq.write_table(
            arrow, buf,
            # zstd beats snappy on this data and hyparquet reads both; the
            # transfer size is what the browser actually pays for.
            compression="zstd", compression_level=6,
        )
        body = buf.getvalue()

        self.storage.client.put_object(
            Bucket=self.storage.bucket,
            Key=self.partition_key(table, month),
            Body=body,
            ContentType="application/vnd.apache.parquet",
        )
        self.storage.stats.s3_puts += 1
        self.storage.stats.bytes_up += len(body)

        stamps = [float(r.get(ts_col) or 0) for r in rows]
        return Partition(
            key=month, rows=len(rows), bytes=len(body),
            min_ts=min(stamps) if stamps else 0.0,
            max_ts=max(stamps) if stamps else 0.0,
        )

    def read_partition(self, table: str, month: str) -> list[dict]:
        """
        Read one month back as row dicts.

        Migration/verification only. The Lambda bundle ships without pyarrow
        (136 MB, and the request path does not need it) -- the handler
        presigns partition URLs and the browser parses them with hyparquet.
        """
        import pyarrow.parquet as pq

        try:
            resp = self.storage.client.get_object(
                Bucket=self.storage.bucket, Key=self.partition_key(table, month)
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("partition missing %s/%s: %s", table, month, exc)
            return []
        raw = resp["Body"].read()
        self.storage.stats.s3_gets += 1
        self.storage.stats.bytes_down += len(raw)
        return pq.read_table(io.BytesIO(raw)).to_pylist()

    # -- blobs ------------------------------------------------------------
    def write_blob(self, table: str, ident: Any, payload: str | bytes) -> int:
        """Store one large opaque payload, gzipped. Returns bytes written."""
        data = payload.encode("utf-8") if isinstance(payload, str) else payload
        body = gzip.compress(data, 6)
        self.storage.client.put_object(
            Bucket=self.storage.bucket,
            Key=self.blob_key(table, ident),
            Body=body,
            ContentType="application/json",
            ContentEncoding="gzip",
        )
        self.storage.stats.s3_puts += 1
        self.storage.stats.bytes_up += len(body)
        return len(body)

    def write_blob_immutable(self, table: str, payload: str | bytes) -> tuple[int, str]:
        """Create a content-addressed gzip object once, never replacing its bytes.

        Returns ``(compressed_bytes, sha256_of_uncompressed_payload)``. If the
        object already exists, its decompressed content is verified before it
        is reused. Concurrent identical writers therefore converge; different
        payloads necessarily use different immutable keys.
        """
        data = payload.encode("utf-8") if isinstance(payload, str) else payload
        digest = hashlib.sha256(data).hexdigest()
        key = self.immutable_blob_key(table, digest)
        body = gzip.compress(data, compresslevel=6, mtime=0)
        try:
            kwargs = {
                "Bucket": self.storage.bucket, "Key": key, "Body": body,
                "ContentType": "application/json", "ContentEncoding": "gzip",
            }
            if getattr(self.storage.client, "is_gcs", False):
                kwargs["IfGenerationMatch"] = 0
            else:
                kwargs["IfNoneMatch"] = "*"
            self.storage.client.put_object(**kwargs)
            self.storage.stats.s3_puts += 1
            self.storage.stats.bytes_up += len(body)
        except Exception as exc:  # noqa: BLE001
            if getattr(exc, "code", None) != 412:
                raise
            # A pre-existing object under this digest must contain exactly the
            # addressed bytes; a mismatch indicates corruption or a bad adapter.
            response = self.storage.client.get_object(
                Bucket=self.storage.bucket, Key=key
            )
            existing = response["Body"].read()
            raw = gzip.decompress(existing) if existing[:2] == b"\x1f\x8b" else existing
            if hashlib.sha256(raw).hexdigest() != digest or raw != data:
                raise RuntimeError("content-addressed snapshot blob failed digest verification") from exc
            self.storage.stats.s3_gets += 1
            return len(existing), digest
        return len(body), digest

    def write_blob_if_absent(self, table: str, ident: Any,
                             payload: str | bytes) -> tuple[int, bool]:
        """Create a blob once; useful for resumable append-only sync jobs."""
        data = payload.encode("utf-8") if isinstance(payload, str) else payload
        body = gzip.compress(data, 6)
        try:
            self.storage.client.put_object(
                Bucket=self.storage.bucket,
                Key=self.blob_key(table, ident),
                Body=body,
                ContentType="application/json",
                ContentEncoding="gzip",
                IfNoneMatch="*",
            )
        except Exception as exc:  # noqa: BLE001
            # GCS maps IfGenerationMatch=0 conflicts to HTTP 412. Inspect the
            # existing object's metadata without downloading its contents.
            if getattr(exc, "code", None) != 412:
                raise
            client = getattr(self.storage.client, "client", None)
            if client is None or not getattr(self.storage.client, "is_gcs", False):
                raise
            blob = client.bucket(self.storage.bucket).blob(self.blob_key(table, ident))
            blob.reload()
            self.storage.stats.s3_gets += 1
            return int(blob.size or 0), False
        self.storage.stats.s3_puts += 1
        self.storage.stats.bytes_up += len(body)
        return len(body), True

    def read_blob(self, table: str, ident: Any, *, sha256: str | None = None) -> Any | None:
        key = self.blob_key(table, ident) if sha256 is None else self.immutable_blob_key(table, sha256)
        try:
            resp = self.storage.client.get_object(
                Bucket=self.storage.bucket, Key=key
            )
        except Exception:  # noqa: BLE001
            return None
        raw = resp["Body"].read()
        self.storage.stats.s3_gets += 1
        # boto3 does not transparently gunzip a stored ContentEncoding, and a
        # caller that assumed it would get bytes back instead of JSON.
        if raw[:2] == b"\x1f\x8b":
            raw = gzip.decompress(raw)
        if sha256 is not None and hashlib.sha256(raw).hexdigest() != sha256:
            raise RuntimeError("content-addressed snapshot blob failed digest verification")
        return json.loads(raw.decode("utf-8"))

    def read_blob_index(self, table: str) -> list[dict]:
        """Read the compact Parquet index for an on-demand blob table."""
        import pyarrow.parquet as pq

        try:
            resp = self.storage.client.get_object(
                Bucket=self.storage.bucket, Key=self.blob_index_key(table)
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("blob index unavailable %s: %s", table, exc)
            return []
        raw = resp["Body"].read()
        self.storage.stats.s3_gets += 1
        self.storage.stats.bytes_down += len(raw)
        return pq.read_table(io.BytesIO(raw)).to_pylist()

    def read_blob_index_versioned(self, table: str) -> tuple[list[dict], int]:
        """Read the blob index and its object generation for compare-and-swap."""
        import pyarrow.parquet as pq

        try:
            resp = self.storage.client.get_object(
                Bucket=self.storage.bucket, Key=self.blob_index_key(table)
            )
        except Exception as exc:  # noqa: BLE001
            if _is_missing_object(exc):
                return [], 0
            raise
        raw = resp["Body"].read()
        self.storage.stats.s3_gets += 1
        self.storage.stats.bytes_down += len(raw)
        return pq.read_table(io.BytesIO(raw)).to_pylist(), int(resp["Generation"])

    def write_blob_index(self, table: str, entries: list[dict], *,
                         expected_generation: int | None = None) -> int:
        """
        Write the lightweight index the browser mirrors.

        Holds only the key and timestamp of each blob -- the whole point is
        that it is small enough for IndexedDB while the 22 GB of payloads stay
        in S3, fetched on demand.
        """
        if table == "organism_snapshots" and expected_generation is None:
            raise RuntimeError(
                "organism snapshot index updates require a generation precondition"
            )
        import pyarrow as pa
        import pyarrow.parquet as pq

        buf = io.BytesIO()
        pq.write_table(
            pa.Table.from_pylist(entries), buf,
            compression="zstd", compression_level=6,
        )
        body = buf.getvalue()
        kwargs = {
            "Bucket": self.storage.bucket,
            "Key": self.blob_index_key(table),
            "Body": body,
            "ContentType": "application/vnd.apache.parquet",
        }
        if expected_generation is not None:
            kwargs["IfGenerationMatch"] = expected_generation
        self.storage.client.put_object(**kwargs)
        self.storage.stats.s3_puts += 1
        return len(body)


def batched(rows: Iterable[dict], size: int) -> Iterator[list[dict]]:
    """Yield fixed-size chunks so a migration never holds a whole table."""
    chunk: list[dict] = []
    for row in rows:
        chunk.append(row)
        if len(chunk) >= size:
            yield chunk
            chunk = []
    if chunk:
        yield chunk
