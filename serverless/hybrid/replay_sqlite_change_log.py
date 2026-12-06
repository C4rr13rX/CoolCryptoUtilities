"""Replay committed GCS change-log segments into a separately restored SQLite DB.

Dry-run is the default. The target must already contain the archived schema and
``_cloud_replay_table_state`` rows carrying a safe per-table snapshot watermark.
This does not build or replace a database and must never target the live source.
"""
from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
import os
import sqlite3
import sys
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serverless.hybrid.sync_sqlite_change_log import CHANGE_SEGMENT_FORMAT, GCSChangeLog

ARCHIVE_PREFIX = "database/trading_cache/archive"
REPLAY_STATE = "_cloud_replay_table_state"
SNAPSHOT_SPECIAL = "organism_snapshots"


def qident(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def decode_value(value: Any) -> Any:
    if isinstance(value, dict):
        if set(value) == {"$binary_base64"}:
            return base64.b64decode(value["$binary_base64"], validate=True)
        return {key: decode_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [decode_value(item) for item in value]
    return value


def _load_segment(cloud: GCSChangeLog, descriptor: dict) -> list[dict]:
    if int(descriptor.get("format", 0)) != CHANGE_SEGMENT_FORMAT:
        raise ValueError(f"unsupported change segment format for {descriptor.get('key')}")
    response = cloud.client.get_object(Bucket=cloud.bucket, Key=descriptor["key"])
    compressed = response["Body"].read()
    digest = hashlib.sha256(compressed).hexdigest()
    if digest != descriptor.get("sha256"):
        raise IOError(f"SHA-256 mismatch for GCS segment {descriptor['key']}")
    raw = gzip.decompress(compressed)
    changes = [json.loads(line) for line in raw.splitlines() if line]
    if len(changes) != int(descriptor.get("changes", -1)):
        raise IOError(f"row count mismatch for GCS segment {descriptor['key']}")
    return changes


def initialize_from_archive(conn: sqlite3.Connection, cloud: Any = None,
                            snapshot_id: str = "", *,
                            archive: dict[str, Any] | None = None) -> dict:
    """Seed replay boundaries only when target rows match a covered archive."""
    if archive is None:
        if cloud is None or not snapshot_id:
            raise ValueError("either archive or both cloud and snapshot_id must be provided")
        key = f"{ARCHIVE_PREFIX}/{snapshot_id}/_manifest.json"
        response = cloud.client.get_object(Bucket=cloud.bucket, Key=key)
        archive = json.loads(response["Body"].read().decode("utf-8"))
    snapshot_id = str(archive.get("snapshot_id") or snapshot_id)
    if conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (REPLAY_STATE,)
    ).fetchone():
        raise RuntimeError(f"{REPLAY_STATE} already exists; refusing to overwrite replay progress")
    descriptors = {str(item["table"]): item for item in archive.get("tables", [])}
    all_target_tables = {str(row[0]) for row in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' "
        "AND name NOT LIKE 'sqlite_%' AND name NOT LIKE '_cloud_%'"
    )}
    if SNAPSHOT_SPECIAL in descriptors and SNAPSHOT_SPECIAL not in all_target_tables:
        raise RuntimeError("restored target is missing the externally indexed snapshot table")
    actual = all_target_tables - {SNAPSHOT_SPECIAL}
    expected = set(descriptors) - {SNAPSHOT_SPECIAL}
    if actual != expected:
        raise RuntimeError(
            f"restored table inventory differs from archive; missing={sorted(expected-actual)}, "
            f"extra={sorted(actual-expected)}"
        )
    states = []
    for table in sorted(expected):
        descriptor = descriptors[table]
        watermark = descriptor.get("change_watermark")
        if not descriptor.get("change_capture_covered") or watermark is None:
            raise RuntimeError(
                f"archive table {table!r} has no safe change-capture watermark; "
                "create a new archive after capture is installed"
            )
        target_columns = _table_columns(conn, table)
        if target_columns != list(descriptor.get("columns") or []):
            raise RuntimeError(f"restored schema columns do not match archive table {table!r}")
        row_count = int(conn.execute(f"SELECT COUNT(*) FROM {qident(table)}").fetchone()[0])
        if row_count != int(descriptor.get("rows", -1)):
            raise RuntimeError(
                f"restored row count for {table!r} is {row_count}, "
                f"archive reports {descriptor.get('rows')}"
            )
        states.append((table, int(watermark), int(watermark)))
    conn.execute("BEGIN IMMEDIATE")
    try:
        conn.execute(f"""CREATE TABLE {qident(REPLAY_STATE)} (
            table_name TEXT PRIMARY KEY,
            base_watermark INTEGER NOT NULL CHECK(base_watermark >= 0),
            applied_watermark INTEGER NOT NULL CHECK(applied_watermark >= base_watermark)
        )""")
        conn.executemany(
            f"INSERT INTO {qident(REPLAY_STATE)} VALUES (?,?,?)", states
        )
        conn.commit()
    except BaseException:
        conn.rollback()
        raise
    return {"snapshot_id": snapshot_id, "seeded_tables": len(states),
            "external_snapshot_table": SNAPSHOT_SPECIAL}


def _table_columns(conn: sqlite3.Connection, table: str) -> list[str]:
    if not conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
    ).fetchone():
        raise ValueError(f"target database is missing table {table!r}")
    return [row[1] for row in conn.execute(f"PRAGMA table_info({qident(table)})")]


def _pk_columns(conn: sqlite3.Connection, table: str) -> list[str]:
    cols = list(conn.execute(f"PRAGMA table_info({qident(table)})"))
    return [row[1] for row in sorted(cols, key=lambda row: row[5]) if row[5]]


def _validate_manifest(manifest: dict) -> list[dict]:
    if int(manifest.get("format", 0)) != CHANGE_SEGMENT_FORMAT:
        raise RuntimeError("unsupported change manifest format; refusing replay")
    high = int(manifest.get("high_watermark", -1))
    if high < 0:
        raise RuntimeError("change manifest has an invalid high watermark")
    segments = list(manifest.get("segments", []))
    previous_last = -1
    keys: set[str] = set()
    for segment in segments:
        first = int(segment.get("first_change_id", -1))
        last = int(segment.get("last_change_id", -1))
        key = str(segment.get("key", ""))
        if (int(segment.get("format", 0)) != CHANGE_SEGMENT_FORMAT
                or first <= 0 or last < first or last > high
                or first <= previous_last or not key or key in keys):
            raise RuntimeError(f"change manifest has invalid segment metadata: {key or '(no key)'}")
        previous_last = last
        keys.add(key)
    baseline_watermark = -1
    if isinstance(manifest.get("baseline"), dict):
        baseline_watermark = int(manifest["baseline"].get("change_watermark", -1))
    has_zero_segment_baseline = (not segments and high > 0 and high == baseline_watermark)
    if not has_zero_segment_baseline:
        if (high == 0 and segments) or (high > 0 and (not segments or previous_last != high)):
            raise RuntimeError("change manifest segments do not reach its declared high watermark")
    return segments


def _apply_one(conn: sqlite3.Connection, change: dict) -> None:
    table = str(change["table"])
    if table == SNAPSHOT_SPECIAL:
        # Large snapshot payloads have a separate append-only sync path.
        return
    info = list(conn.execute(f"PRAGMA table_info({qident(table)})"))
    columns = [row[1] for row in info]
    primary_key = [row[1] for row in sorted(info, key=lambda row: row[5]) if row[5]]
    pk = decode_value(change.get("pk"))
    if not primary_key or not isinstance(pk, dict) or set(pk) != set(primary_key):
        raise ValueError(f"primary-key shape mismatch for {table!r}")
    operation = change.get("operation")
    if operation == "delete":
        where = " AND ".join(f"{qident(key)} IS ?" for key in primary_key)
        conn.execute(f"DELETE FROM {qident(table)} WHERE {where}",
                     [pk[key] for key in primary_key])
        return
    if operation != "upsert":
        raise ValueError(f"unknown change operation {operation!r}")
    row = decode_value(change.get("row"))
    if not isinstance(row, dict):
        raise ValueError(f"upsert has no row for {table!r}")
    # The archive uses this synthetic field to retain SQLite rowids. It is
    # applied to the actual rowid pseudo-column, never as a declared column.
    rowid_field = str(change.get("rowid_field", ""))
    rowid = row.pop(rowid_field, None) if rowid_field else None
    unknown = set(row) - set(columns)
    if unknown:
        raise ValueError(f"unexpected columns for {table!r}: {sorted(unknown)}")
    if set(row) != set(columns):
        raise ValueError(f"incomplete row image for {table!r}")
    if any(row[key] != pk[key] for key in primary_key):
        raise ValueError(f"row image primary key does not match journal key for {table!r}")
    insert_columns = list(columns)
    values = [row[column] for column in insert_columns]
    has_hidden_rowid = False
    hidden_rowid = next((name for name in ("rowid", "_rowid_", "oid")
                         if name not in columns), None)
    if rowid is not None and hidden_rowid:
        insert_columns.insert(0, hidden_rowid)
        values.insert(0, rowid)
        has_hidden_rowid = True
    col_sql = ",".join(qident(column) for column in insert_columns)
    marks = ",".join("?" for _ in insert_columns)
    conflict = ",".join(qident(column) for column in primary_key)
    updates = [column for column in columns if column not in primary_key]
    if has_hidden_rowid:
        updates.append(hidden_rowid)
    if updates:
        action = "DO UPDATE SET " + ",".join(
            f"{qident(column)}=excluded.{qident(column)}" for column in updates
        )
    else:
        action = "DO NOTHING"
    conn.execute(
        f"INSERT INTO {qident(table)} ({col_sql}) VALUES ({marks}) "
        f"ON CONFLICT ({conflict}) {action}", values,
    )


def replay(conn: sqlite3.Connection, manifest: dict,
           load_segment: Callable[[dict], list[dict]], *, apply: bool = False,
           require_full_coverage: bool = True) -> dict:
    """Plan or transactionally apply the latest committed overlay to target."""
    all_segments = _validate_manifest(manifest)
    exists = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (REPLAY_STATE,)
    ).fetchone()
    if not exists:
        raise RuntimeError(
            f"target must be seeded with {REPLAY_STATE} before replay"
        )
    rows = list(conn.execute(
        f"SELECT table_name,base_watermark,applied_watermark FROM {qident(REPLAY_STATE)}"
    ))
    state = {str(r[0]): (int(r[1]), int(r[2])) for r in rows}
    if not state:
        raise RuntimeError("replay state has no per-table baseline watermarks")
    target_tables = {str(row[0]) for row in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' "
        "AND name NOT LIKE 'sqlite_%' AND name NOT LIKE '_cloud_%'"
    )}
    required = target_tables - {SNAPSHOT_SPECIAL}
    missing_state = sorted(required - set(state))
    extra_state = sorted(set(state) - target_tables)
    if missing_state or extra_state:
        raise RuntimeError(
            f"replay-state/table inventory mismatch; missing={missing_state}, extra={extra_state}"
        )
    high = int(manifest.get("high_watermark", 0))
    uncovered = sorted(name for name, (base, _) in state.items() if base < 0)
    if uncovered and require_full_coverage:
        raise RuntimeError(f"tables lack safe snapshot watermarks: {', '.join(uncovered)}")
    ahead = sorted(name for name, (base, applied) in state.items()
                   if max(base, applied) > high)
    if ahead:
        raise RuntimeError(
            f"change-log manifest is behind target baseline for: {', '.join(ahead)}"
        )
    minimum_applied = min((applied for _, applied in state.values()), default=high)
    descriptors = [item for item in all_segments
                   if int(item.get("last_change_id", 0)) > minimum_applied]
    selected: list[dict] = []
    for descriptor in descriptors:
        changes = load_segment(descriptor)
        change_ids = [int(change.get("change_id", 0)) for change in changes]
        first_id = int(descriptor["first_change_id"])
        last_id = int(descriptor["last_change_id"])
        # Segments intentionally coalesce repeated writes to the same key, so
        # IDs inside their range can have gaps. The endpoints, ordering, and
        # uniqueness must still agree with the manifest before advancing any
        # replay watermark; otherwise a truncated segment could be accepted.
        if (not change_ids or change_ids != sorted(set(change_ids))
                or change_ids[0] != first_id or change_ids[-1] != last_id
                or any(change_id < first_id or change_id > last_id
                       or change_id > high for change_id in change_ids)):
            raise RuntimeError(
                f"change segment {descriptor.get('key', '(unknown)')} has "
                "missing, duplicate, unordered, or out-of-range change IDs"
            )
        declared_count = descriptor.get("changes")
        if declared_count is not None and int(declared_count) != len(changes):
            raise RuntimeError(
                f"change segment {descriptor.get('key', '(unknown)')} row count "
                "does not match its manifest"
            )
        for change in changes:
            table = str(change.get("table", ""))
            if table == SNAPSHOT_SPECIAL:
                continue
            if table not in state:
                raise RuntimeError(
                    f"change-log segment references table {table!r} outside the restored snapshot; "
                    "refusing to silently skip it"
                )
            base, applied = state[table]
            change_id = int(change.get("change_id", 0))
            if change_id > max(base, applied) and change_id <= high:
                selected.append(change)
    selected.sort(key=lambda item: int(item["change_id"]))
    if apply:
        conn.execute("BEGIN IMMEDIATE")
        try:
            for change in selected:
                _apply_one(conn, change)
            conn.execute(
                f"UPDATE {qident(REPLAY_STATE)} SET applied_watermark=? "
                "WHERE base_watermark >= 0", (high,)
            )
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
    return {
        "target_tables": len(state), "uncovered_tables": uncovered,
        "manifest_high_watermark": high,
        "segments_read": len(descriptors), "changes_to_apply": len(selected),
        "applied": bool(apply),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sqlite", required=True,
                        help="path to a separately restored target DB, never the live source")
    parser.add_argument("--apply", action="store_true",
                        help="apply changes; default only validates and reports a plan")
    parser.add_argument("--initialize-from-archive", metavar="SNAPSHOT_ID",
                        help="explicitly seed replay watermarks after restoring that archive")
    args = parser.parse_args()
    path = Path(args.sqlite).resolve()
    if not path.is_file():
        parser.error(f"target database not found: {path}")
    live_paths = {(ROOT / "storage" / "trading_cache.db").resolve()}
    if os.getenv("TRADING_DB_PATH"):
        live_paths.add(Path(os.environ["TRADING_DB_PATH"]).resolve())
    if path in live_paths:
        parser.error("refusing to operate on the live source database")
    if args.apply and args.initialize_from_archive:
        parser.error("choose either --apply or --initialize-from-archive")
    if os.getenv("HYBRID_STORAGE_PROVIDER", "").strip().lower() != "gcs":
        parser.error("set HYBRID_STORAGE_PROVIDER=gcs")
    cloud = GCSChangeLog()
    manifest, _generation = cloud.read_manifest()
    conn = sqlite3.connect(
        f"file:{path.as_posix()}?mode={'rw' if args.apply or args.initialize_from_archive else 'ro'}",
        uri=True, timeout=30,
    )
    try:
        if args.initialize_from_archive:
            result = initialize_from_archive(conn, cloud, args.initialize_from_archive)
        else:
            result = replay(conn, manifest, lambda item: _load_segment(cloud, item),
                            apply=args.apply)
        print(json.dumps(result, sort_keys=True))
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
