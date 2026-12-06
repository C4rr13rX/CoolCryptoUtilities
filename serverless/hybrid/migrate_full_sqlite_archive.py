"""Stream a live SQLite database into private GCS Parquet table parts.

This is an archive/export path, not a SQLite-over-GCS filesystem. It reads one
table at a time in bounded batches, records each table's schema and row count,
and leaves the source database untouched. ``organism_snapshots`` payloads are
already stored under the market blob layout, so its schema and pointer are
included without duplicating those large payloads.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serverless.hybrid.storage_policy import FLAG_CLOUD_SYNC_ENABLED, local_flag
ARCHIVE_PREFIX = "database/trading_cache/archive"
EXTERNAL_SNAPSHOT_PREFIX = "database/market/organism_snapshots"
CDC_INTERNAL_TABLES = {"_cloud_change_log", "_cloud_change_capture_meta"}
CDC_TRIGGER_PREFIX = "_cloud_capture_%"


def ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def is_missing_object_error(exc: Exception) -> bool:
    """Return true only when the object-store response means the key is absent.

    A permission, authentication, or transient network error must not be treated
    like an absent manifest: doing so could make a retry overwrite partial
    archive objects under the same snapshot ID.
    """
    response = getattr(exc, "response", None)
    if isinstance(response, dict):
        code = str(response.get("Error", {}).get("Code", ""))
        status = response.get("ResponseMetadata", {}).get("HTTPStatusCode")
        if code == "NoSuchBucket":
            return False
        if code in {"NoSuchKey", "404", "NotFound"} or status == 404:
            return True
    if getattr(response, "status_code", None) == 404:
        return True
    if getattr(exc, "code", None) == 404:
        return True
    return type(exc).__name__ in {"NoSuchKey", "NotFound"}


def json_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()


def load_or_create_snapshot_schema(storage, key: str, schema: dict[str, Any],
                                   refresh_existing: bool = False) -> None:
    """Keep a snapshot ID bound to one immutable schema across resumptions.

    Refreshing objects under an existing snapshot ID can replace part files
    while old manifests still point at them. A refresh therefore requires a
    new snapshot ID; normal resume is allowed only when the schema matches.
    """
    try:
        response = storage.client.get_object(Bucket=storage.bucket, Key=key)
    except Exception as exc:
        if not is_missing_object_error(exc):
            raise
        storage.client.put_object(
            Bucket=storage.bucket, Key=key, Body=json_bytes(schema),
            ContentType="application/json",
        )
        return

    existing = json.loads(response["Body"].read().decode("utf-8"))
    if refresh_existing:
        raise RuntimeError(
            "--refresh-existing cannot rewrite a snapshot ID that already has "
            "a schema; choose a new --snapshot-id to keep archive objects immutable"
        )
    if existing != schema:
        raise RuntimeError(
            "snapshot ID already exists with a different SQLite schema; "
            "choose a new --snapshot-id"
        )


def rows_to_parquet(rows: list[dict[str, Any]]) -> bytes:
    table = pa.Table.from_pylist(rows)
    sink = pa.BufferOutputStream()
    pq.write_table(table, sink, compression="zstd", compression_level=6)
    return sink.getvalue().to_pybytes()


def estimated_row_bytes(row: sqlite3.Row) -> int:
    """Approximate serialized size before building a second Arrow copy."""
    size = 64
    for value in row:
        if isinstance(value, (bytes, bytearray, memoryview)):
            size += len(value)
        elif isinstance(value, str):
            size += len(value.encode("utf-8", errors="replace"))
        else:
            size += 24
    return size


def schema_for(conn: sqlite3.Connection, tables: Iterable[str] | None = None) -> dict[str, Any]:
    query = (
        "SELECT type,name,tbl_name,sql FROM sqlite_master "
        "WHERE name NOT LIKE 'sqlite_%' "
        "AND name NOT IN (?,?) "
        "AND tbl_name NOT IN (?,?) "
        "AND NOT (type='trigger' AND name LIKE ?) "
    )
    params: list[Any] = [*sorted(CDC_INTERNAL_TABLES), *sorted(CDC_INTERNAL_TABLES), CDC_TRIGGER_PREFIX]
    if tables is not None:
        table_list = list(tables)
        if table_list:
            placeholders = ",".join("?" for _ in table_list)
            query += f"AND (tbl_name IN ({placeholders}) OR (type='table' AND name IN ({placeholders}))) "
            params.extend(table_list)
            params.extend(table_list)
        else:
            query += "AND 1=0 "
    query += "ORDER BY type,name"
    objects = conn.execute(query, tuple(params)).fetchall()
    return {
        "sqlite_schema": [
            {"type": row[0], "name": row[1], "table": row[2], "sql": row[3]}
            for row in objects
        ],
        "sqlite_sequence": (
            [dict(row) for row in conn.execute(
                "SELECT name,seq FROM sqlite_sequence WHERE name NOT IN (?,?)",
                tuple(sorted(CDC_INTERNAL_TABLES)),
            )]
            if conn.execute("SELECT 1 FROM sqlite_master WHERE name='sqlite_sequence'").fetchone()
            else []
        ),
    }


def application_tables(conn: sqlite3.Connection) -> list[str]:
    return [r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' "
        "AND name NOT LIKE 'sqlite_%' "
        "AND name NOT IN (?,?) ORDER BY name",
        tuple(sorted(CDC_INTERNAL_TABLES)),
    )]


def export_table(conn: sqlite3.Connection, storage, table: str,
                 snapshot_id: str, batch_size: int,
                 max_batch_bytes: int,
                 refresh_existing: bool = False,
                 dry_run: bool = False) -> dict[str, Any]:
    table_q = ident(table)
    ddl_row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (table,)
    ).fetchone()
    columns = [r[1] for r in conn.execute(f"PRAGMA table_info({table_q})")]
    if table == "organism_snapshots":
        count = int(conn.execute(f"SELECT COUNT(*) FROM {table_q}").fetchone()[0])
        schema_sha256 = hashlib.sha256((ddl_row[0] if ddl_row else "").strip().encode("utf-8")).hexdigest()
        return {
            "table": table,
            "columns": columns,
            "rows": count,
            "create_sql": ddl_row[0] if ddl_row else None,
            "schema_sha256": schema_sha256,
            "external_payload_prefix": f"{EXTERNAL_SNAPSHOT_PREFIX}/blobs/",
            "external_index": f"{EXTERNAL_SNAPSHOT_PREFIX}/_index.parquet",
            "row_format": "rowid-keyed gzipped JSON payload objects",
            "parts": [],
            "change_watermark": None,
            "change_capture_covered": False,
            "delta_sync": "managed by sync_organism_snapshots.py",
            "dry_run": dry_run,
        }

    manifest_key = f"{ARCHIVE_PREFIX}/{snapshot_id}/tables/{table}/_manifest.json"
    # A completed table can be skipped safely on a resumable rerun.
    if not refresh_existing and not dry_run and storage is not None:
        try:
            response = storage.client.get_object(Bucket=storage.bucket, Key=manifest_key)
            existing = json.loads(response["Body"].read().decode("utf-8"))
            if existing.get("table") == table and existing.get("snapshot_id") == snapshot_id:
                return existing
        except Exception as exc:
            if not is_missing_object_error(exc):
                raise

    started = time.time()
    parts: list[dict[str, Any]] = []
    total = 0
    conn.execute("BEGIN")  # stable per-table SQLite read snapshot
    try:
        change_watermark = None
        journal_exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' "
            "AND name='_cloud_change_log'"
        ).fetchone()
        capture_triggers = conn.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='trigger' "
            "AND tbl_name=? AND name LIKE '_cloud_capture_%'", (table,)
        ).fetchone()[0]
        if journal_exists and int(capture_triggers) >= 3:
            pending_watermark = int(conn.execute(
                "SELECT COALESCE(MAX(change_id), 0) FROM _cloud_change_log"
            ).fetchone()[0])
            synced_row = conn.execute(
                "SELECT value FROM _cloud_change_capture_meta "
                "WHERE key='synced_high_watermark'"
            ).fetchone()
            synced_watermark = int(synced_row[0]) if synced_row else 0
            change_watermark = max(pending_watermark, synced_watermark)

        try:
            cur = conn.execute(f"SELECT rowid FROM {table_q} LIMIT 0")
            has_rowid = cur.description is not None
        except sqlite3.Error:
            has_rowid = False

        if dry_run:
            count_cur = conn.execute(f"SELECT COUNT(*) FROM {table_q}")
            total = int(count_cur.fetchone()[0])
            estimated_parts = (total + batch_size - 1) // batch_size if total > 0 else 0
            conn.execute("COMMIT")
            schema_sha256 = hashlib.sha256((ddl_row[0] if ddl_row else "").strip().encode("utf-8")).hexdigest()
            return {
                "table": table,
                "snapshot_id": snapshot_id,
                "rows": total,
                "columns": columns,
                "create_sql": ddl_row[0] if ddl_row else None,
                "schema_sha256": schema_sha256,
                "rowid_ordered": has_rowid,
                "parts": [],
                "estimated_part_count": estimated_parts,
                "elapsed_seconds": round(time.time() - started, 3),
                "consistency": "dry-run plan; no data exported",
                "change_watermark": change_watermark,
                "change_capture_covered": change_watermark is not None,
                "dry_run": True,
            }

        select = f"SELECT rowid AS __ccu_rowid__, * FROM {table_q}" if has_rowid else f"SELECT * FROM {table_q}"
        if has_rowid:
            select += " ORDER BY rowid"
        cur = conn.execute(select)
        part_no = 0
        while True:
            raw_rows = []
            batch_bytes = 0
            while len(raw_rows) < batch_size and batch_bytes < max_batch_bytes:
                row = cur.fetchone()
                if row is None:
                    break
                raw_rows.append(row)
                batch_bytes += estimated_row_bytes(row)
            if not raw_rows:
                break
            col_names = [d[0] for d in cur.description] if cur.description else []
            batch = [dict(row) if isinstance(row, sqlite3.Row) else dict(zip(col_names, row)) for row in raw_rows]
            payload = rows_to_parquet(batch)
            digest = hashlib.sha256(payload).hexdigest()
            key = f"{ARCHIVE_PREFIX}/{snapshot_id}/tables/{table}/part-{part_no:05d}.parquet"
            storage.client.put_object(
                Bucket=storage.bucket,
                Key=key,
                Body=payload,
                ContentType="application/vnd.apache.parquet",
            )
            parts.append({"key": key, "rows": len(batch), "bytes": len(payload),
                          "sha256": digest,
                          "first_rowid": batch[0].get("__ccu_rowid__"),
                          "last_rowid": batch[-1].get("__ccu_rowid__")})
            total += len(batch)
            part_no += 1
        conn.execute("COMMIT")
    except BaseException:
        conn.execute("ROLLBACK")
        raise

    content_sha256 = (
        hashlib.sha256("".join(p["sha256"] for p in parts).encode("utf-8")).hexdigest()
        if parts
        else hashlib.sha256(b"").hexdigest()
    )
    schema_sha256 = hashlib.sha256((ddl_row[0] if ddl_row else "").strip().encode("utf-8")).hexdigest()

    result = {
        "table": table,
        "snapshot_id": snapshot_id,
        "rows": total,
        "columns": columns,
        "create_sql": ddl_row[0] if ddl_row else None,
        "content_sha256": content_sha256,
        "schema_sha256": schema_sha256,
        "rowid_ordered": has_rowid,
        "parts": parts,
        "elapsed_seconds": round(time.time() - started, 3),
        "consistency": "point-in-time snapshot for this table; source remained live",
        "change_watermark": change_watermark,
        "change_capture_covered": change_watermark is not None,
        "dry_run": False,
    }
    storage.client.put_object(
        Bucket=storage.bucket, Key=manifest_key, Body=json_bytes(result),
        ContentType="application/json",
    )
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sqlite", default=str(ROOT / "storage" / "trading_cache.db"))
    ap.add_argument("--snapshot-id", default=dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    ap.add_argument("--batch-size", type=int, default=10000,
                    help="maximum rows per Parquet part")
    ap.add_argument("--batch-bytes", type=int, default=16 * 1024 * 1024,
                    help="soft memory bound for estimated uncompressed row data")
    ap.add_argument("--tables", default="", help="comma-separated table subset; default exports all")
    ap.add_argument("--refresh-existing", action="store_true",
                    help="rewrite selected tables even if their manifest already exists")
    ap.add_argument("--dry-run", action="store_true", default=False,
                    help="plan and estimate export without writing objects to cloud storage")
    args = ap.parse_args()
    if not args.snapshot_id.replace("-", "").replace("_", "").isalnum():
        ap.error("snapshot-id may contain only letters, numbers, hyphens, and underscores")
    if args.batch_size < 1 or args.batch_size > 50000:
        ap.error("batch-size must be between 1 and 50000")
    if args.batch_bytes < 1024 * 1024 or args.batch_bytes > 64 * 1024 * 1024:
        ap.error("batch-bytes must be between 1 and 64 MiB")
    src = Path(args.sqlite)
    if not src.exists():
        ap.error(f"source database not found: {src}")

    if not args.dry_run and not local_flag(src, FLAG_CLOUD_SYNC_ENABLED):
        ap.error("enable Cloud sync in the app's Storage Settings before exporting to cloud storage")

    if args.dry_run:
        storage = None
        bucket_name = os.getenv("HYBRID_BUCKET", "dry-run-bucket")
    else:
        from serverless.hybrid.smart_storage import get_storage
        storage = get_storage()
        bucket_name = storage.bucket

    conn = sqlite3.connect(f"file:{src.as_posix()}?mode=ro", uri=True, timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        all_tables = application_tables(conn)
        requested = {name.strip() for name in args.tables.split(",") if name.strip()}
        if requested:
            unknown = requested - set(all_tables)
            if unknown:
                ap.error(f"unknown table(s): {', '.join(sorted(unknown))}")
            tables = sorted(requested)
        else:
            tables = all_tables

        schema = schema_for(conn)
        schema_key = f"{ARCHIVE_PREFIX}/{args.snapshot_id}/schema.json"
        if not args.dry_run:
            load_or_create_snapshot_schema(
                storage, schema_key, schema,
                refresh_existing=args.refresh_existing,
            )
        mode_label = "DRY-RUN (planning only)" if args.dry_run else "LIVE EXPORT"
        print(f"[{mode_label}] source={src} bucket={bucket_name} snapshot={args.snapshot_id}", flush=True)
        print(f"tables={len(tables)} max_rows={args.batch_size} "
              f"max_estimated_bytes={args.batch_bytes:,}; source remains read-only", flush=True)
        global_key = f"{ARCHIVE_PREFIX}/{args.snapshot_id}/_manifest.json"
        prior_tables: dict[str, dict[str, Any]] = {}
        if not args.dry_run:
            try:
                previous = json.loads(storage.client.get_object(
                    Bucket=storage.bucket, Key=global_key)["Body"].read().decode("utf-8"))
                prior_tables = {item["table"]: item for item in previous.get("tables", [])}
            except Exception as exc:
                if not is_missing_object_error(exc):
                    raise
                previous = {}
        table_results = dict(prior_tables)
        for i, table in enumerate(tables, 1):
            result = export_table(conn, storage, table, args.snapshot_id,
                                  args.batch_size, args.batch_bytes,
                                  refresh_existing=args.refresh_existing,
                                  dry_run=args.dry_run)
            table_results[table] = result
            parts_info = (
                f"{result.get('estimated_part_count', 0)} estimated parts (dry-run)"
                if args.dry_run else f"{len(result.get('parts', []))} parts"
            )
            print(f"[{i}/{len(tables)}] {table}: {result['rows']:,} rows, {parts_info}", flush=True)

        merged_tables = [table_results[name] for name in sorted(table_results)]
        overall = {
            "snapshot_id": args.snapshot_id,
            "source_name": src.name,
            "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "tables": merged_tables,
            "table_count": len(merged_tables),
            "row_count_including_external_snapshots": sum(r["rows"] for r in merged_tables),
            "snapshot_payloads": {
                "prefix": f"{EXTERNAL_SNAPSHOT_PREFIX}/blobs/",
                "index": f"{EXTERNAL_SNAPSHOT_PREFIX}/_index.parquet",
                "separate_verified_migration": True,
            },
            "database_file_bytes_at_start": src.stat().st_size,
            "source_deleted": False,
            "note": "Per-table consistent exports; active writes after each table snapshot require a follow-up delta before cutover.",
        }
        if not args.dry_run:
            storage.client.put_object(Bucket=storage.bucket, Key=global_key,
                                      Body=json_bytes(overall), ContentType="application/json")
            print(f"COMPLETE rows={overall['row_count_including_external_snapshots']:,} "
                  f"tables={len(merged_tables)} manifest=gs://{storage.bucket}/{global_key}", flush=True)
        else:
            print(f"DRY-RUN COMPLETE: planned {overall['row_count_including_external_snapshots']:,} rows "
                  f"across {len(merged_tables)} tables; zero cloud objects written.", flush=True)
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
