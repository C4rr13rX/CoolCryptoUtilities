"""Rebuild a new SQLite recovery target from a full Parquet archive.

This complements ``migrate_full_sqlite_archive.py`` and the CDC replay tool.
It restores ordinary tables from verified Parquet parts, while the large
``organism_snapshots`` payloads remain in their separately indexed GCS object
store and are validated by count. The target is create-only and the source is
never opened for writing.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sqlite3
import tempfile
from pathlib import Path
from typing import Any, Callable

import pyarrow.parquet as pq

from serverless.hybrid.migrate_full_sqlite_archive import (
    ARCHIVE_PREFIX,
    EXTERNAL_SNAPSHOT_PREFIX,
)

SNAPSHOT_SPECIAL = "organism_snapshots"


def quote_ident(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def _schema_objects(schema: dict[str, Any]) -> list[dict[str, Any]]:
    objects = schema.get("sqlite_schema")
    if not isinstance(objects, list):
        raise ValueError("archive schema has no sqlite_schema object list")
    valid_types = {"table", "index", "trigger", "view"}
    for item in objects:
        if not isinstance(item, dict) or item.get("type") not in valid_types:
            raise ValueError("archive schema contains an invalid SQLite object")
        sql = item.get("sql")
        complete_sql = sql.rstrip() if isinstance(sql, str) else ""
        if complete_sql and not complete_sql.endswith(";"):
            complete_sql += ";"
        if sql is not None and (not isinstance(sql, str)
                                or not sql.lstrip().upper().startswith("CREATE ")
                                or not sqlite3.complete_statement(complete_sql)):
            raise ValueError("archive schema has invalid CREATE SQL")
    return objects


def restore_into_connection(conn: sqlite3.Connection, archive: dict[str, Any],
                            schema: dict[str, Any],
                            load_part: Callable[[str], bytes], *,
                            external_snapshot_index_rows: int | None,
                            max_archive_bytes: int,
                            change_log=None) -> dict[str, Any]:
    """Restore verified archive parts into an empty connection transactionally."""
    descriptors = archive.get("tables")
    if not isinstance(descriptors, list) or not descriptors:
        raise ValueError("archive manifest has no table descriptors")
    names = [str(item.get("table", "")) for item in descriptors]
    if len(set(names)) != len(names) or any(not name for name in names):
        raise ValueError("archive manifest has duplicate or empty table names")
    objects = _schema_objects(schema)
    table_sql = {
        str(item["name"]): item.get("sql") for item in objects
        if item["type"] == "table"
    }
    if set(names) != set(table_sql):
        raise ValueError("archive table list does not match its schema")
    if conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' LIMIT 1"
    ).fetchone():
        raise RuntimeError("restore target is not empty; refusing to overwrite it")
    expected_snapshot_rows = int(next(
        (item.get("rows", 0) for item in descriptors
         if item["table"] == SNAPSHOT_SPECIAL), 0
    ))
    if (expected_snapshot_rows and external_snapshot_index_rows is None):
        raise ValueError("external snapshot index must be verified before restore")
    if (external_snapshot_index_rows is not None
            and int(external_snapshot_index_rows) != expected_snapshot_rows):
        raise IOError("external snapshot index row count differs from the archive")

    part_bytes = sum(
        int(part.get("bytes", -1))
        for item in descriptors for part in item.get("parts", [])
    )
    if part_bytes < 0 or part_bytes > int(max_archive_bytes):
        raise ValueError(
            f"archive parts total {part_bytes:,} bytes, exceeding the configured "
            f"restore limit of {int(max_archive_bytes):,} bytes"
        )

    conn.execute("PRAGMA foreign_keys=OFF")
    conn.execute("BEGIN IMMEDIATE")
    try:
        # Create only table definitions first. Indexes, triggers and views are
        # installed after data so they cannot affect the bulk restore.
        for name in sorted(table_sql):
            sql = table_sql[name]
            if not sql:
                raise ValueError(f"table {name!r} has no CREATE SQL")
            conn.execute(sql)

        restored_counts: dict[str, int] = {}
        for descriptor in descriptors:
            table = str(descriptor["table"])
            expected_rows = int(descriptor.get("rows", -1))
            if expected_rows < 0:
                raise ValueError(f"table {table!r} has an invalid row count")
            has_explicit_columns = "columns" in descriptor and descriptor["columns"] is not None
            columns = list(descriptor.get("columns") or [])
            actual_columns = [row[1] for row in conn.execute(
                f"PRAGMA table_info({quote_ident(table)})"
            )]
            if not has_explicit_columns and table == SNAPSHOT_SPECIAL:
                columns = actual_columns
            elif columns != actual_columns:
                raise ValueError(f"table {table!r} column order differs from archive schema")

            inserted = 0
            if table != SNAPSHOT_SPECIAL:
                for part in descriptor.get("parts", []):
                    key = str(part.get("key", ""))
                    expected_bytes = int(part.get("bytes", -1))
                    expected_hash = str(part.get("sha256", ""))
                    if not key or expected_bytes < 0 or len(expected_hash) != 64:
                        raise ValueError(f"table {table!r} has invalid part metadata")
                    body = load_part(key)
                    if len(body) != expected_bytes:
                        raise IOError(f"archive part size mismatch: {key}")
                    if hashlib.sha256(body).hexdigest() != expected_hash:
                        raise IOError(f"archive part SHA-256 mismatch: {key}")
                    records = pq.read_table(io.BytesIO(body)).to_pylist()
                    if len(records) != int(part.get("rows", -1)):
                        raise IOError(f"archive part row count mismatch: {key}")
                    rowid_field = "__ccu_rowid__"
                    has_rowid = bool(records and rowid_field in records[0])
                    insert_columns = (["rowid"] if has_rowid else []) + columns
                    placeholders = ",".join("?" for _ in insert_columns)
                    sql = (f"INSERT INTO {quote_ident(table)} "
                           f"({','.join(quote_ident(name) for name in insert_columns)}) "
                           f"VALUES ({placeholders})")
                    values = []
                    for record in records:
                        if set(record) != set(columns) | ({rowid_field} if has_rowid else set()):
                            raise IOError(f"archive part columns mismatch: {key}")
                        values.append(
                            ([record[rowid_field]] if has_rowid else [])
                            + [record[name] for name in columns]
                        )
                    if values:
                        conn.executemany(sql, values)
                    inserted += len(records)
            if inserted != expected_rows and table != SNAPSHOT_SPECIAL:
                raise IOError(
                    f"table {table!r} restored {inserted:,} rows; archive reports {expected_rows:,}"
                )
            # The special payload rows remain in GCS. The local SQL table is
            # intentionally empty; the application reads those payloads by ID.
            restored_counts[table] = inserted

        for sequence in schema.get("sqlite_sequence", []):
            name = str(sequence.get("name", ""))
            value = int(sequence.get("seq", 0))
            if name not in table_sql or name == SNAPSHOT_SPECIAL:
                continue
            has_sequence = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='sqlite_sequence'"
            ).fetchone()
            if has_sequence:
                conn.execute("DELETE FROM sqlite_sequence WHERE name=?", (name,))
                conn.execute("INSERT INTO sqlite_sequence(name,seq) VALUES(?,?)",
                             (name, value))

        for item in objects:
            if item["type"] == "table" or item.get("sql") is None:
                continue
            tbl = str(item.get("table", ""))
            if tbl and tbl not in table_sql:
                continue
            conn.execute(item["sql"])

        # Validate the whole archive before committing the restored target.
        # Keeping this inside the transaction means a manifest total mismatch
        # cannot leave a populated database behind after reporting failure.
        local_rows = sum(restored_counts.values())
        if local_rows + expected_snapshot_rows != int(
                archive.get("row_count_including_external_snapshots", -1)):
            raise IOError("restored local plus external row count differs from archive total")

        conn.commit()
        replay_report = None
        if change_log is not None:
            from serverless.hybrid.replay_sqlite_change_log import (
                REPLAY_STATE,
                _load_segment,
                initialize_from_archive,
                replay,
            )

            initialize_from_archive(
                conn, change_log, str(archive.get("snapshot_id") or ""), archive=archive
            )
            change_manifest, _ = change_log.read_manifest()
            segment_loader = (
                change_log.load_segment
                if hasattr(change_log, "load_segment")
                else lambda descriptor: _load_segment(change_log, descriptor)
            )
            replay_report = replay(
                conn, change_manifest,
                segment_loader,
                apply=True,
            )
        integrity = [row[0] for row in conn.execute("PRAGMA integrity_check")]
        if integrity != ["ok"]:
            raise IOError(f"restored SQLite integrity check failed: {integrity[:5]}")
        conn.commit()
    except BaseException:
        conn.rollback()
        # If baseline tables were committed before a failure in replay or
        # integrity check, clean them up so a failed restore cannot leave an
        # inconsistent, partially recovered database behind in the connection.
        for name in sorted(table_sql, reverse=True):
            try:
                conn.execute(f"DROP TABLE IF EXISTS {quote_ident(name)}")
            except sqlite3.Error:
                pass
        try:
            conn.execute("DROP TABLE IF EXISTS \"_cloud_replay_table_state\"")
        except sqlite3.Error:
            pass
        try:
            conn.commit()
        except sqlite3.Error:
            pass
        raise

    return {
        "snapshot_id": archive.get("snapshot_id"),
        "local_rows": local_rows,
        "external_snapshot_rows": expected_snapshot_rows,
        "table_count": len(restored_counts),
        "restored_counts": restored_counts,
        "parts_verified": sum(len(item.get("parts", [])) for item in descriptors),
        "change_replay": replay_report,
        "integrity": "ok",
    }


def restore_to_path(target: Path, archive: dict[str, Any], schema: dict[str, Any],
                    load_part: Callable[[str], bytes], *,
                    external_snapshot_index_rows: int | None,
                    max_archive_bytes: int,
                    change_log=None) -> dict[str, Any]:
    """Build a temporary restore beside `target`, then publish it create-only."""
    target = target.expanduser().absolute()
    if target.exists():
        raise FileExistsError(f"refusing to replace existing restore target: {target}")
    if not target.parent.is_dir():
        raise FileNotFoundError(f"restore parent directory does not exist: {target.parent}")
    handle, temp_name = tempfile.mkstemp(
        prefix=f".{target.name}.restore-", suffix=".sqlite", dir=target.parent
    )
    os.close(handle)
    temp_path = Path(temp_name)
    try:
        conn = sqlite3.connect(str(temp_path), timeout=30)
        try:
            report = restore_into_connection(
                conn, archive, schema, load_part,
                external_snapshot_index_rows=external_snapshot_index_rows,
                max_archive_bytes=max_archive_bytes,
                change_log=change_log,
            )
        finally:
            conn.close()
        # A hard link is atomic and create-only on the same volume. If another
        # process created target, this fails without replacing it.
        os.link(temp_path, target)
        return {**report, "target": str(target)}
    finally:
        try:
            temp_path.unlink()
        except FileNotFoundError:
            pass


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot-id", required=True)
    parser.add_argument("--bucket", default=os.getenv("HYBRID_BUCKET", ""))
    parser.add_argument("--target", default="",
                        help="new SQLite target; existing paths are refused. If omitted, runs in-memory drill")
    parser.add_argument("--in-memory", action="store_true", default=False,
                        help="run verification drill inside an in-memory database without disk allocation")
    parser.add_argument("--record-verified-to", default="",
                        help="optional database path where hybrid_restore_drill_verified will be set on success")
    parser.add_argument("--max-archive-mib", type=int, default=512)
    args = parser.parse_args()
    if args.max_archive_mib < 1:
        parser.error("--max-archive-mib must be positive")
    if os.getenv("HYBRID_STORAGE_PROVIDER", "").strip().lower() != "gcs":
        parser.error("set HYBRID_STORAGE_PROVIDER=gcs")
    if not args.bucket or os.getenv("HYBRID_BUCKET", "") != args.bucket:
        parser.error("--bucket must match HYBRID_BUCKET")
    if not args.in_memory and not args.target:
        parser.error("either --target <PATH> or --in-memory is required")

    from serverless.hybrid.market_store import MarketStore
    from serverless.hybrid.smart_storage import SmartStorage
    from serverless.hybrid.sync_sqlite_change_log import GCSChangeLog

    store = SmartStorage(bucket=args.bucket)
    client = store.client
    base = f"{ARCHIVE_PREFIX}/{args.snapshot_id}"
    archive = json.loads(client.get_object(
        Bucket=args.bucket, Key=f"{base}/_manifest.json"
    )["Body"].read().decode("utf-8"))
    schema = json.loads(client.get_object(
        Bucket=args.bucket, Key=f"{base}/schema.json"
    )["Body"].read().decode("utf-8"))
    if archive.get("snapshot_id") != args.snapshot_id:
        parser.error("archive manifest identity does not match snapshot ID")
    snapshots = MarketStore(store).read_blob_index(SNAPSHOT_SPECIAL)

    try:
        if args.in_memory or not args.target:
            mem_conn = sqlite3.connect(":memory:")
            try:
                report = restore_into_connection(
                    mem_conn, archive, schema,
                    lambda key: client.get_object(Bucket=args.bucket, Key=key)["Body"].read(),
                    external_snapshot_index_rows=len(snapshots),
                    max_archive_bytes=args.max_archive_mib * 1024 * 1024,
                    change_log=GCSChangeLog(store),
                )
                report["mode"] = "in-memory-drill"
            finally:
                mem_conn.close()
        else:
            target = Path(args.target)
            report = restore_to_path(
                target, archive, schema,
                lambda key: client.get_object(Bucket=args.bucket, Key=key)["Body"].read(),
                external_snapshot_index_rows=len(snapshots),
                max_archive_bytes=args.max_archive_mib * 1024 * 1024,
                change_log=GCSChangeLog(store),
            )
            report["mode"] = "file-restore"

        if args.record_verified_to:
            rec_path = Path(args.record_verified_to)
            if not rec_path.exists():
                parser.error(f"--record-verified-to database not found: {rec_path}")
            from serverless.hybrid.storage_policy import FLAG_RESTORE_DRILL_VERIFIED, set_control_flag
            with sqlite3.connect(f"file:{rec_path.resolve().as_posix()}?mode=rw", uri=True) as rec_conn:
                set_control_flag(rec_conn, FLAG_RESTORE_DRILL_VERIFIED, "1")
            report["recorded_verified_to"] = str(rec_path)

    except (OSError, RuntimeError, ValueError, KeyError, sqlite3.Error) as exc:
        parser.error(str(exc))

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
