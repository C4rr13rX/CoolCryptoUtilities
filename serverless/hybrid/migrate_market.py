#!/usr/bin/env python3
"""
Migrate the shared market data into the cloud store.

Complements ``migrate_to_s3.py``, which moved the per-account application
tables.  This handles the volume: ~3.4M time-series rows plus 22 GB of
organism snapshots, all of it *shared* -- one copy serves every account.

Strategy per table (see ``market_store`` for the reasoning):

* **Partitioned tables** -> monthly Parquet, streamed from SQLite so peak
  memory stays at one month rather than one table.
* **Blob tables** -> one gzipped object per row plus a small Parquet index
  that the browser mirrors instead of the payloads.

Both are resumable: a partition already present with the same row count is
skipped, so an interrupted run can simply be re-run.

Usage::

    python -m serverless.hybrid.migrate_market --dry-run
    python -m serverless.hybrid.migrate_market --tables market_stream,metrics
    python -m serverless.hybrid.migrate_market            # everything
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import datetime as dt
import math
import os
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "web")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from serverless.hybrid.market_store import (  # noqa: E402
    BLOB_TABLES,
    PARTITIONED_TABLES,
    MarketStore,
    Partition,
    month_of,
)
from serverless.hybrid.smart_storage import SmartStorage  # noqa: E402


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if abs(n) < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def migrate_partitioned(store: MarketStore, conn, table: str, dry: bool,
                        resume: bool) -> dict:
    ts_col = PARTITIONED_TABLES[table]
    conn.row_factory = sqlite3.Row

    total, non_null, min_ts, max_ts = conn.execute(
        f'SELECT COUNT(*), COUNT("{ts_col}"), MIN("{ts_col}"), MAX("{ts_col}") '
        f'FROM "{table}"'
    ).fetchone()
    if not non_null:
        print(f"  - {table}: empty")
        return {"rows": 0, "partitions": 0, "bytes": 0}

    existing = {p["key"]: p for p in store.read_manifest(table)["partitions"]}
    first_month = dt.datetime.fromtimestamp(float(min_ts), dt.timezone.utc).replace(
        day=1, hour=0, minute=0, second=0, microsecond=0)
    last_month = dt.datetime.fromtimestamp(float(max_ts), dt.timezone.utc).replace(
        day=1, hour=0, minute=0, second=0, microsecond=0)
    month_starts = []
    month_start = first_month
    while month_start <= last_month:
        month_starts.append(month_start)
        if month_start.month == 12:
            month_start = month_start.replace(year=month_start.year + 1, month=1)
        else:
            month_start = month_start.replace(month=month_start.month + 1)

    print(f"  Â· {table}: {total:,} rows, {len(month_starts)} monthly slices...")
    partitions: list[Partition] = []
    written = skipped = 0
    observed = 0
    active_month = month_of(time.time())
    for start in month_starts:
        month = start.strftime("%Y-%m")
        end = (start.replace(year=start.year + 1, month=1) if start.month == 12
               else start.replace(month=start.month + 1))
        lower, upper = start.timestamp(), end.timestamp()
        count = conn.execute(
            f'SELECT COUNT(*) FROM "{table}" '
            f'WHERE "{ts_col}" >= ? AND "{ts_col}" < ?',
            (lower, upper),
        ).fetchone()[0]
        if not count:
            continue
        prior = existing.get(month)
        if (resume and month != active_month and prior
                and prior.get("rows") == count):
            # Closed months are immutable in the usual append-only source.
            # The active month is always refreshed so new rows cannot be
            # hidden by an unchanged count.
            partitions.append(Partition(
                key=month, rows=prior["rows"], bytes=prior.get("bytes", 0),
                min_ts=prior.get("min_ts", 0), max_ts=prior.get("max_ts", 0),
            ))
            skipped += 1
            continue

        # Read one indexed month at a time. Close the SQLite cursor before the
        # network upload so a GCS delay cannot pin the database WAL snapshot.
        if dry:
            print(f"    {month}: {count:,} rows (would write)")
            observed += count
            partitions.append(Partition(month, count, 0.0, 0.0, 0))
        else:
            rows = [
                _normalise(dict(row))
                for row in conn.execute(
                    f'SELECT * FROM "{table}" '
                    f'WHERE "{ts_col}" >= ? AND "{ts_col}" < ? '
                    f'ORDER BY "{ts_col}"',
                    (lower, upper),
                )
            ]
            observed += len(rows)
            part = store.write_partition(table, month, rows)
            partitions.append(part)
            written += 1
            print(f"    {month}: {part.rows:,} rows -> {human(part.bytes)}")

    if not dry:
        store.write_manifest(table, partitions)

    size = sum(p.bytes for p in partitions)
    print(f"  + {table}: {observed:,} source rows in {len(partitions)} partitions "
          f"({human(size)}; {written} written, {skipped} already present)")
    if total != non_null:
        print(f"    ! {total - non_null:,} rows have no {ts_col} and were not partitioned")
    return {"rows": observed, "partitions": len(partitions), "bytes": size}


def _normalise(rec: dict) -> dict:
    """
    Coerce SQLite values into Arrow-friendly Python types.

    Arrow infers a column type from the first non-null value and then rejects
    anything inconsistent, so a column that is usually int but occasionally
    str would abort the whole partition. Stringifying the loose ones keeps the
    schema stable.
    """
    out = {}
    for key, value in rec.items():
        if isinstance(value, (bytes, bytearray)):
            out[key] = value.decode("utf-8", errors="replace")
        elif isinstance(value, (int, float, str)) or value is None:
            out[key] = value
        else:
            out[key] = str(value)
    return out


def migrate_blobs(store: MarketStore, conn, table: str, dry: bool,
                  resume: bool, limit: int = 0, batch_size: int = 100,
                  workers: int = 16) -> dict:
    ts_col = BLOB_TABLES[table]
    conn.row_factory = sqlite3.Row

    if table == "organism_snapshots":
        return _migrate_snapshot_baseline(
            store, conn, dry=dry, limit=limit, batch_size=batch_size,
            workers=workers,
        )

    total, max_rowid = conn.execute(
        f'SELECT COUNT(*), MAX(rowid) FROM "{table}"').fetchone()
    if not total:
        print(f"  - {table}: empty")
        return {"rows": 0, "bytes": 0}

    print(f"  · {table}: {total:,} rows (chunked cloud-object upload)")
    if dry:
        print("    payload bytes omitted to avoid scanning every large blob")
        return {"rows": total, "bytes": 0}

    prefix = store.blob_key(table, "")[:-8]
    existing_sizes: dict[str, int] = {}
    if resume:
        paginator = store.storage.client.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=store.storage.bucket, Prefix=prefix):
            for item in page.get("Contents", []):
                key = item.get("Key", "")
                if key.startswith(prefix) and key.endswith(".json.gz"):
                    existing_sizes[key[len(prefix):-8]] = int(item.get("Size") or 0)

    index: list[dict] = []
    uploaded = written_bytes = 0
    started = time.time()
    source_limit = min(total, limit) if limit else total
    last_rowid = 0
    # Initialize before starting worker threads to avoid duplicate clients.
    store.storage.client
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        while uploaded < source_limit:
            batch = conn.execute(
                f'SELECT rowid, * FROM "{table}" '
                f'WHERE rowid > ? AND rowid <= ? ORDER BY rowid LIMIT ?',
                (last_rowid, max_rowid, min(batch_size, source_limit - uploaded)),
            ).fetchall()
            if not batch:
                break
            last_rowid = int(batch[-1]["rowid"])

            jobs = []
            entries = []
            for row in batch:
                rec = dict(row)
                ident = str(rec.get("id") or rec.get("rowid"))
                payload = rec.get("payload") or ""
                raw = payload.encode("utf-8") if isinstance(payload, str) else payload
                size = existing_sizes.get(ident)
                if size is None:
                    jobs.append((ident, payload))
                entries.append({
                    "id": ident,
                    "ts": float(rec.get(ts_col) or 0),
                    "bytes": size,
                    "raw_bytes": len(raw),
                })

            sizes = iter(pool.map(lambda pair: store.write_blob(table, *pair), jobs))
            for entry in entries:
                if entry["bytes"] is None:
                    entry["bytes"] = next(sizes)
                    written_bytes += entry["bytes"]
                index.append(entry)
            uploaded += len(batch)
            if uploaded % 5000 == 0 or uploaded >= source_limit:
                rate = uploaded / max(time.time() - started, 1e-6)
                print(f"    {uploaded:,}/{source_limit:,} ({human(written_bytes)}, "
                      f"{rate:.0f} rows/s)", flush=True)

    index.sort(key=lambda entry: (entry["ts"], entry["id"]))
    idx_bytes = store.write_blob_index(table, index)
    newer_rows = conn.execute(
        f'SELECT COUNT(*) FROM "{table}" WHERE rowid > ?', (max_rowid,)
    ).fetchone()[0]
    print(f"  + {uploaded:,} blobs indexed ({human(written_bytes)} newly uploaded; "
          f"index {human(idx_bytes)})")
    if newer_rows:
        print(f"    ! {newer_rows:,} rows arrived after the snapshot; rerun to catch up")
    return {"rows": uploaded, "bytes": written_bytes}


def _migrate_snapshot_baseline(store: MarketStore, conn, *, dry: bool,
                               limit: int, batch_size: int,
                               workers: int) -> dict:
    """Create a first snapshot index only; never overwrite an existing index.

    This is a one-time baseline path. Incremental changes belong to
    ``sync_organism_snapshots``. Immutable blobs uploaded before an index CAS
    conflict are harmless unreachable objects; no existing index is replaced.
    """
    if batch_size <= 0 or workers <= 0:
        raise ValueError("batch_size and workers must be positive")
    if limit:
        raise RuntimeError("partial organism snapshot baselines are not supported")

    started_transaction = not conn.in_transaction
    if started_transaction:
        conn.execute("BEGIN")
    try:
        total, max_rowid, min_rowid = conn.execute(
            "SELECT COUNT(*), MAX(rowid), MIN(rowid) FROM organism_snapshots"
        ).fetchone()
        if not total:
            print("  - organism_snapshots: empty")
            return {"rows": 0, "bytes": 0}
        if dry:
            print(f"  · organism_snapshots: {total:,} rows (dry run; no payload scan)")
            return {"rows": total, "bytes": 0}
        if min_rowid is None or min_rowid <= 0:
            raise RuntimeError("snapshot baseline requires positive SQLite rowids")
        if not getattr(store.storage.client, "is_gcs", False):
            raise RuntimeError(
                "snapshot baseline requires a GCS client with generation preconditions"
            )

        remote_index, generation = store.read_blob_index_versioned("organism_snapshots")
        if generation != 0 or remote_index:
            raise RuntimeError(
                "organism snapshot baseline refused: an index already exists; "
                "use the guarded delta-sync path instead"
            )

        index: list[dict] = []
        uploaded_bytes = uploaded = 0
        last_rowid = 0
        store.storage.client  # initialize client before worker threads
        with ThreadPoolExecutor(max_workers=workers) as pool:
            while uploaded < total:
                rows = conn.execute(
                    "SELECT rowid, * FROM organism_snapshots "
                    "WHERE rowid > ? AND rowid <= ? ORDER BY rowid LIMIT ?",
                    (last_rowid, max_rowid, min(batch_size, total - uploaded)),
                ).fetchall()
                if not rows:
                    raise RuntimeError("snapshot source changed during baseline read")
                last_rowid = int(rows[-1]["rowid"])
                work = []
                for raw_row in rows:
                    row = dict(raw_row)
                    ident = str(row.get("id") or row["rowid"])
                    payload = row.get("payload")
                    if payload is None:
                        raise RuntimeError(f"snapshot {ident} has no payload")
                    work.append((ident, float(row.get("ts") or 0), payload))
                payload_results = list(pool.map(
                    lambda item: store.write_blob_immutable("organism_snapshots", item[2]),
                    work,
                ))
                for (ident, ts, payload), (compressed_size, digest) in zip(
                    work, payload_results, strict=True
                ):
                    raw_size = len(payload.encode("utf-8") if isinstance(payload, str) else payload)
                    index.append({
                        "id": ident, "ts": ts, "bytes": compressed_size,
                        "raw_bytes": raw_size, "blob_sha256": digest,
                    })
                    uploaded_bytes += compressed_size
                uploaded += len(rows)
                print(f"    prepared {uploaded:,}/{total:,} immutable snapshot blobs", flush=True)

        index.sort(key=lambda item: (item["ts"], item["id"]))
        store.write_blob_index(
            "organism_snapshots", index, expected_generation=generation
        )
        committed, committed_generation = store.read_blob_index_versioned(
            "organism_snapshots"
        )
        def canonical(rows):
            values = []
            seen_ids = set()
            for row in rows:
                ident = str(row.get("id", ""))
                try:
                    stamp = float(row["ts"])
                except (KeyError, TypeError, ValueError) as exc:
                    raise RuntimeError("snapshot baseline index readback has an invalid timestamp") from exc
                if not ident or ident in seen_ids or not math.isfinite(stamp):
                    raise RuntimeError(
                        "snapshot baseline index readback has an invalid or duplicate key"
                    )
                seen_ids.add(ident)
                sizes = (row.get("bytes"), row.get("raw_bytes"))
                if any(type(size) is not int or size < 0 for size in sizes):
                    raise RuntimeError("snapshot baseline index readback has invalid byte sizes")
                digest = row.get("blob_sha256")
                if (not isinstance(digest, str) or len(digest) != 64
                        or any(ch not in "0123456789abcdef" for ch in digest)):
                    raise RuntimeError("snapshot baseline index readback has an invalid digest")
                values.append((ident, stamp,
                               sizes[0], sizes[1], digest))
            return tuple(sorted(values))

        expected = canonical(index)
        actual = canonical(committed)
        if committed_generation <= generation or actual != expected:
            raise RuntimeError("snapshot baseline index readback did not match the commit")
        print(f"  + {uploaded:,} immutable blobs indexed ({human(uploaded_bytes)})")
        return {"rows": uploaded, "bytes": uploaded_bytes}
    finally:
        if started_transaction and conn.in_transaction:
            conn.rollback()

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sqlite", default=str(ROOT / "storage" / "trading_cache.db"))
    ap.add_argument("--bucket", default=os.getenv("HYBRID_BUCKET", "coolcrypto-hybrid"))
    ap.add_argument("--endpoint",
                    default=os.getenv("AWS_S3_ENDPOINT_URL", "http://localhost:9000"))
    ap.add_argument("--tables", default="",
                    help="comma-separated subset; default is all")
    ap.add_argument("--blob-limit", type=int, default=0,
                    help="cap blobs per table (for a quick trial run)")
    ap.add_argument("--blob-batch-size", type=int, default=100,
                    help="SQLite rows per bounded blob read batch")
    ap.add_argument("--blob-workers", type=int, default=16,
                    help="parallel cloud-object uploads")
    ap.add_argument("--skip-blobs", action="store_true")
    ap.add_argument("--no-resume", action="store_true",
                    help="re-upload partitions even if already present")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    src = Path(args.sqlite)
    if not src.exists():
        print(f"source database not found: {src}")
        return 1

    wanted = {t.strip() for t in args.tables.split(",") if t.strip()}
    parted = [t for t in PARTITIONED_TABLES if not wanted or t in wanted]
    blobs = [t for t in BLOB_TABLES if not wanted or t in wanted]
    if args.skip_blobs:
        blobs = []

    print(f"source : {src}")
    print(f"target : s3://{args.bucket}/database/market  ({args.endpoint})")
    print(f"mode   : {'DRY RUN' if args.dry_run else 'WRITE'}")
    print("note   : this data is SHARED across all accounts\n")

    storage = SmartStorage(bucket=args.bucket, endpoint_url=args.endpoint)
    store = MarketStore(storage)
    conn = sqlite3.connect(f"file:{src}?mode=ro", uri=True)

    print("[1] partitioned time series -> monthly Parquet")
    rows = size = 0
    failures: list[str] = []
    for table in parted:
        try:
            res = migrate_partitioned(store, conn, table, args.dry_run,
                                      resume=not args.no_resume)
            rows += res["rows"]
            size += res["bytes"]
        except Exception as exc:  # noqa: BLE001
            # One bad table must not abandon the rest of a long migration.
            print(f"  ! {table} failed: {exc}")
            failures.append(table)

    print("\n[2] large blobs -> gzipped objects + local index")
    for table in blobs:
        try:
            res = migrate_blobs(store, conn, table, args.dry_run,
                                resume=not args.no_resume, limit=args.blob_limit,
                                batch_size=args.blob_batch_size,
                                workers=args.blob_workers)
            rows += res["rows"]
            size += res["bytes"]
        except Exception as exc:  # noqa: BLE001
            print(f"  ! {table} failed: {exc}")
            failures.append(table)

    print(f"\nmigrated {rows:,} rows, {human(size)} in S3")
    print(f"S3 objects written: ~{storage.stats.s3_puts:,}")
    if failures:
        print(f"migration failed for {', '.join(failures)}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
