"""Ship SQLite change-journal batches to private GCS as compressed segments.

Default mode is read-only dry-run. ``--sync`` uploads one bounded JSONL batch,
verifies the stored object checksum, compare-and-swaps the manifest, then prunes
only journal entries covered by that committed manifest. It is not a query
engine; restoring a table still requires replaying the baseline plus segments.
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import gzip
import hashlib
import json
import os
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serverless.hybrid.smart_storage import SmartStorage
from serverless.hybrid.storage_policy import local_flag
from serverless.hybrid.migrate_full_sqlite_archive import is_missing_object_error

MANIFEST_KEY = "database/trading_cache/change_log/_manifest.json"
SEGMENT_PREFIX = "database/trading_cache/change_log/segments"
EXCLUDED_TABLES = {"_cloud_change_log", "_cloud_change_capture_meta"}
SNAPSHOT_TABLE = "organism_snapshots"
CHANGE_SEGMENT_FORMAT = 2


def _write_sync_phase(progress_log: Path | None, phase: str, **metrics: int | float | bool | str) -> None:
    """Persist sanitized phase names and scalar counters, never row or credential data."""
    if progress_log is None:
        return
    event = {
        "at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "phase": phase,
        **metrics,
    }
    try:
        progress_log.parent.mkdir(parents=True, exist_ok=True)
        with progress_log.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, separators=(",", ":")) + "\n")
            stream.flush()
    except OSError:
        # Diagnostics must not change whether an upload is attempted or committed.
        pass


def quote_ident(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def _json_value(value: Any) -> Any:
    if isinstance(value, bytes):
        return {"$binary_base64": base64.b64encode(value).decode("ascii")}
    return value


def _row_as_json(row: sqlite3.Row) -> dict:
    return {key: _json_value(row[key]) for key in row.keys()}


def _db_connect(path: Path, *, read_only: bool = False) -> sqlite3.Connection:
    uri = f"file:{path.resolve().as_posix()}?mode={'ro' if read_only else 'rw'}"
    conn = sqlite3.connect(uri, uri=True, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=30000")
    return conn


def _read_batch(path: Path, after_id: int, row_limit: int,
                byte_limit: int) -> tuple[list[dict], int, int]:
    """Read a consistent snapshot of journal changes and current row values."""
    conn = _db_connect(path, read_only=True)
    try:
        conn.execute("BEGIN")
        exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
            ("_cloud_change_log",),
        ).fetchone()
        if not exists:
            raise RuntimeError("change journal is not installed; run the installer after review")
        cursor = conn.execute(
            "SELECT change_id, table_name, pk_json, operation FROM _cloud_change_log "
            "WHERE change_id > ? ORDER BY change_id LIMIT ?",
            (int(after_id), int(row_limit)),
        )
        latest: dict[tuple[str, str], dict] = {}
        encoded_sizes: dict[tuple[str, str], int] = {}
        schema_cache: dict[str, set[str]] = {}
        byte_count = 0
        rows_seen = 0
        last_id = int(after_id)
        while rows_seen < row_limit:
            event = cursor.fetchone()
            if event is None:
                break
            event = dict(event)
            table, pk_raw = event["table_name"], event["pk_json"]
            if table in EXCLUDED_TABLES:
                last_id = int(event["change_id"])
                rows_seen += 1
                continue
            columns = schema_cache.get(table)
            if columns is None:
                columns = {row[1] for row in conn.execute(
                    f"PRAGMA table_info({quote_ident(table)})"
                )}
                if not columns:
                    raise RuntimeError(f"journal references missing table {table!r}")
                schema_cache[table] = columns
            pk = json.loads(pk_raw)
            if not isinstance(pk, dict) or not pk:
                raise RuntimeError(f"invalid primary-key record for {table!r}")
            predicates = " AND ".join(f"{quote_ident(k)} IS ?" for k in pk)
            if table == SNAPSHOT_TABLE:
                # Snapshot payloads are stored separately as gzipped blobs.
                # Keep only the key and current operation in this generic
                # journal segment; selecting `*` here would materialize a
                # potentially very large payload that replay intentionally
                # skips. The dedicated snapshot sync consumes the retained
                # local journal rows and writes the current payload once.
                current = conn.execute(
                    f"SELECT 1 FROM {quote_ident(table)} "
                    f"WHERE {predicates} LIMIT 1",
                    list(pk.values()),
                ).fetchone()
                change = {
                    "change_id": int(event["change_id"]),
                    "table": table,
                    "pk": pk,
                    "operation": "upsert" if current else "delete",
                    "rowid_field": "",
                    "row": None,
                }
                key = (table, pk_raw)
                size = len(json.dumps(
                    change, ensure_ascii=False, separators=(",", ":"), default=str
                ).encode("utf-8"))
                old_size = encoded_sizes.get(key, 0)
                if latest and byte_count - old_size + size > byte_limit:
                    break
                latest[key] = change
                encoded_sizes[key] = size
                byte_count += size - old_size
                last_id = int(event["change_id"])
                rows_seen += 1
                continue
            rowid_field = "__ccu_rowid__"
            while rowid_field in columns:
                rowid_field += "_"
            rowid_alias = next((name for name in ("rowid", "_rowid_", "oid")
                                if name not in columns), None)
            if rowid_alias:
                try:
                    current = conn.execute(
                        f"SELECT {quote_ident(rowid_alias)} AS {quote_ident(rowid_field)}, * "
                        f"FROM {quote_ident(table)} WHERE {predicates} LIMIT 1",
                        list(pk.values()),
                    ).fetchone()
                except sqlite3.OperationalError as exc:
                    if "rowid" not in str(exc).lower():
                        raise
                    current = conn.execute(
                        f"SELECT * FROM {quote_ident(table)} WHERE {predicates} LIMIT 1",
                        list(pk.values()),
                    ).fetchone()
                    rowid_field = ""
            else:
                current = conn.execute(
                    f"SELECT * FROM {quote_ident(table)} WHERE {predicates} LIMIT 1",
                    list(pk.values()),
                ).fetchone()
                rowid_field = ""
            operation = "upsert" if current else "delete"
            change = {
                "change_id": int(event["change_id"]),
                "table": table,
                "pk": pk,
                "operation": operation,
                "rowid_field": rowid_field,
                "row": _row_as_json(current) if current else None,
            }
            key = (table, pk_raw)
            size = len(json.dumps(
                change, ensure_ascii=False, separators=(",", ":"), default=str
            ).encode("utf-8"))
            old_size = encoded_sizes.get(key, 0)
            if latest and byte_count - old_size + size > byte_limit:
                break
            latest[key] = change
            encoded_sizes[key] = size
            byte_count += size - old_size
            last_id = int(event["change_id"])
            rows_seen += 1
        changes = sorted(latest.values(), key=lambda item: int(item["change_id"]))
        return changes, last_id, byte_count
    finally:
        try:
            conn.rollback()
        except sqlite3.Error:
            pass
        conn.close()


class GCSChangeLog:
    def __init__(self, storage=None):
        self.storage = storage or SmartStorage()
        self.client = self.storage.client
        if not getattr(self.client, "is_gcs", False):
            raise RuntimeError("change-log sync requires HYBRID_STORAGE_PROVIDER=gcs")
        self.bucket = self.storage.bucket
        if not self.bucket:
            raise RuntimeError("HYBRID_BUCKET is required")

    def read_manifest(self) -> tuple[dict, int]:
        try:
            response = self.client.get_object(Bucket=self.bucket, Key=MANIFEST_KEY)
        except Exception as exc:  # noqa: BLE001
            if is_missing_object_error(exc):
                return {"format": CHANGE_SEGMENT_FORMAT,
                        "high_watermark": 0, "segments": []}, 0
            raise
        raw = response["Body"].read()
        value = json.loads(raw.decode("utf-8"))
        return value, int(response["Generation"])

    def put_segment(self, changes: list[dict], first_id: int, last_id: int,
                    progress_log: Path | None = None) -> dict:
        phase_started = time.monotonic()
        _write_sync_phase(progress_log, "segment_serialize_started", changes=len(changes))
        body = b"".join(
            (json.dumps(item, ensure_ascii=False, separators=(",", ":"), default=str) + "\n").encode("utf-8")
            for item in changes
        )
        _write_sync_phase(
            progress_log, "segment_serialize_done", changes=len(changes),
            payload_bytes=len(body), elapsed_s=round(time.monotonic() - phase_started, 3),
        )
        phase_started = time.monotonic()
        _write_sync_phase(progress_log, "segment_compress_started", payload_bytes=len(body))
        compressed = gzip.compress(body, compresslevel=6)
        _write_sync_phase(
            progress_log, "segment_compress_done", payload_bytes=len(body),
            compressed_bytes=len(compressed), elapsed_s=round(time.monotonic() - phase_started, 3),
        )
        digest = hashlib.sha256(compressed).hexdigest()
        key = f"{SEGMENT_PREFIX}/{first_id:020d}-{last_id:020d}-{digest[:16]}.jsonl.gz"
        phase_started = time.monotonic()
        _write_sync_phase(progress_log, "segment_put_started", compressed_bytes=len(compressed))
        try:
            self.client.put_object(
                Bucket=self.bucket, Key=key, Body=compressed,
                ContentType="application/x-ndjson", ContentEncoding="gzip",
                IfNoneMatch="*",
            )
        except Exception as exc:  # noqa: BLE001
            if getattr(exc, "code", None) != 412:
                raise
        _write_sync_phase(
            progress_log, "segment_put_done", compressed_bytes=len(compressed),
            elapsed_s=round(time.monotonic() - phase_started, 3),
        )
        generation = 1
        if hasattr(self.client, "client") and hasattr(self.client.client, "bucket"):
            phase_started = time.monotonic()
            _write_sync_phase(progress_log, "segment_verify_started", compressed_bytes=len(compressed))
            native = self.client.client.bucket(self.bucket).blob(key)
            native.reload()
            expected_md5 = base64.b64encode(hashlib.md5(compressed).digest()).decode("ascii")
            if int(native.size or -1) != len(compressed) or native.md5_hash != expected_md5:
                raise IOError(f"GCS segment checksum verification failed for {key}")
            generation = int(native.generation)
            _write_sync_phase(
                progress_log, "segment_verify_done", compressed_bytes=len(compressed),
                elapsed_s=round(time.monotonic() - phase_started, 3),
            )
        if hasattr(self.storage, "stats") and self.storage.stats is not None:
            self.storage.stats.s3_puts += 1
            self.storage.stats.bytes_up += len(compressed)
            self.storage.stats.s3_gets += 1
        return {
            "format": CHANGE_SEGMENT_FORMAT,
            "key": key, "first_change_id": first_id, "last_change_id": last_id,
            "changes": len(changes), "bytes": len(compressed),
            "sha256": digest, "generation": generation,
        }

    def commit_manifest(self, manifest: dict, generation: int) -> int:
        body = json.dumps(manifest, separators=(",", ":"), sort_keys=True).encode("utf-8")
        response = self.client.put_object(
            Bucket=self.bucket, Key=MANIFEST_KEY, Body=body,
            ContentType="application/json", IfGenerationMatch=generation,
        )
        return int(response["Generation"])


def _prune_journal(path: Path, high_watermark: int) -> int:
    conn = _db_connect(path)
    try:
        conn.execute("BEGIN IMMEDIATE")
        cur = conn.execute(
            "DELETE FROM _cloud_change_log WHERE change_id <= ? "
            "AND table_name != ?",
            (int(high_watermark), SNAPSHOT_TABLE),
        )
        count = int(cur.rowcount or 0)
        meta_exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' "
            "AND name='_cloud_change_capture_meta'"
        ).fetchone()
        if meta_exists:
            conn.execute(
                "INSERT INTO _cloud_change_capture_meta(key,value) VALUES "
                "('synced_high_watermark',?) ON CONFLICT(key) DO UPDATE SET "
                "value=CAST(MAX(CAST(value AS INTEGER),CAST(excluded.value AS INTEGER)) AS TEXT)",
                (str(int(high_watermark)),),
            )
        conn.commit()
        return count
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _capture_coverage(path: Path) -> set[str]:
    """Return application tables with the complete insert/update/delete trigger set."""
    conn = _db_connect(path, read_only=True)
    try:
        tables = {
            row[0] for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' "
                "AND name NOT LIKE 'sqlite_%' AND name NOT IN (?,?)",
                ("_cloud_change_log", "_cloud_change_capture_meta"),
            )
        }
        triggers = {
            (row[0], row[1]) for row in conn.execute(
                "SELECT tbl_name, name FROM sqlite_master WHERE type='trigger' "
                "AND name LIKE '_cloud_capture_%'"
            )
        }
        covered = set()
        for table in tables:
            digest = hashlib.sha1(table.encode("utf-8")).hexdigest()[:12]
            stem = f"_cloud_capture_{digest}"
            if all((table, stem + suffix) in triggers for suffix in ("_ai", "_au", "_ad")):
                covered.add(table)
        return covered
    finally:
        conn.close()


def _require_verified_baseline(manifest: dict, covered_tables: set[str]) -> None:
    """Refuse journal uploads/pruning until a complete baseline is explicitly checkpointed."""
    baseline = manifest.get("baseline")
    if not isinstance(baseline, dict) or baseline.get("verified") is not True:
        raise RuntimeError(
            "refusing cloud sync: a complete, restore-verified baseline checkpoint is required"
        )
    snapshot_id = baseline.get("snapshot_id")
    archive_key = baseline.get("archive_manifest_key")
    watermark = baseline.get("change_watermark")
    tables = baseline.get("tables")
    if (not isinstance(snapshot_id, str) or not snapshot_id.strip()
            or not isinstance(archive_key, str) or not archive_key.strip()
            or not isinstance(watermark, int) or watermark < 0
            or not isinstance(tables, list)):
        raise RuntimeError(
            "refusing cloud sync: baseline checkpoint metadata is incomplete"
        )
    baseline_tables = set(tables)
    if baseline_tables != covered_tables:
        missing_capture = sorted(baseline_tables - covered_tables)
        missing_baseline = sorted(covered_tables - baseline_tables)
        raise RuntimeError(
            "refusing cloud sync: baseline table set and live capture coverage differ "
            f"(uncaptured={missing_capture[:8]}, absent_from_baseline={missing_baseline[:8]})"
        )
    if int(manifest.get("high_watermark", -1)) < watermark:
        raise RuntimeError(
            "refusing cloud sync: change-log manifest precedes the baseline watermark"
        )


def checkpoint_baseline(
    cloud: Any,
    archive_manifest: dict[str, Any],
    archive_manifest_key: str,
    *,
    verified: bool = False,
    retries: int = 5,
) -> dict[str, Any]:
    """Register or update a verified baseline checkpoint inside the change-log manifest."""
    snapshot_id = archive_manifest.get("snapshot_id")
    if not isinstance(snapshot_id, str) or not snapshot_id.strip():
        raise ValueError("archive manifest missing valid snapshot_id")

    tables = archive_manifest.get("tables", [])
    if not isinstance(tables, list) or not tables:
        raise ValueError("archive manifest has no tables")

    table_names: list[str] = []
    watermarks: list[int] = []

    for t in tables:
        if not isinstance(t, dict):
            raise ValueError("archive manifest contains malformed table descriptor")
        name = t.get("table")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("table descriptor missing valid table name")
        table_names.append(name)

        if name == SNAPSHOT_TABLE:
            # Explicit organism_snapshots special handling: do not invent a watermark for it
            continue

        if t.get("change_capture_covered") is not True:
            raise ValueError(f"table {name!r} is not change_capture_covered")

        watermark = t.get("change_watermark")
        if watermark is None or not isinstance(watermark, int) or isinstance(watermark, bool) or watermark < 0:
            raise ValueError(f"table {name!r} missing valid change_watermark (got {watermark!r})")

        watermarks.append(watermark)

    if len(set(table_names)) != len(table_names):
        raise ValueError("archive manifest has duplicate table names")

    if verified and not table_names:
        raise ValueError("cannot mark empty baseline as verified")

    max_watermark = max(watermarks) if watermarks else 0

    for attempt in range(1, retries + 1):
        manifest, generation = cloud.read_manifest()
        baseline_record = {
            "snapshot_id": snapshot_id,
            "archive_manifest_key": str(archive_manifest_key),
            "change_watermark": max_watermark,
            "tables": sorted(table_names),
            "verified": bool(verified),
            "checkpointed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        manifest["baseline"] = baseline_record
        if int(manifest.get("high_watermark", 0)) < max_watermark:
            manifest["high_watermark"] = max_watermark
        try:
            new_generation = cloud.commit_manifest(manifest, generation)
            return {
                "status": "checkpointed",
                "generation": new_generation,
                "baseline": baseline_record,
            }
        except Exception as exc:  # noqa: BLE001
            if getattr(exc, "code", None) == 412 and attempt < retries:
                time.sleep(0.1 * attempt)
                continue
            raise
    raise RuntimeError("could not commit baseline checkpoint to manifest after retries")


def sync_once(path: Path, cloud: GCSChangeLog, *, dry_run: bool,
              max_rows: int = 10_000, batch_bytes: int = 16 * 1024 * 1024,
              retries: int = 5, progress_log: Path | None = None) -> dict:
    started = time.monotonic()
    for attempt in range(1, retries + 1):
        phase = time.monotonic()
        _write_sync_phase(progress_log, "read_manifest_started", attempt=attempt)
        print("sync_phase=read_manifest", flush=True)
        manifest, generation = cloud.read_manifest()
        _write_sync_phase(
            progress_log, "read_manifest_done", attempt=attempt,
            generation=generation,
            high_watermark=int(manifest.get("high_watermark", 0)),
            elapsed_s=round(time.monotonic() - phase, 3),
        )
        print(f"sync_phase=read_manifest_done elapsed_s={time.monotonic() - phase:.3f} generation={generation} high_watermark={int(manifest.get('high_watermark', 0))}", flush=True)
        if int(manifest.get("format", 0)) != CHANGE_SEGMENT_FORMAT or any(
            int(item.get("format", 0)) != CHANGE_SEGMENT_FORMAT
            for item in manifest.get("segments", [])
        ):
            raise RuntimeError(
                "change-log manifest contains an incompatible segment format; "
                "refusing to append mixed-format history"
            )
        if not dry_run:
            _require_verified_baseline(manifest, _capture_coverage(path))
        after = int(manifest.get("high_watermark", 0))
        phase = time.monotonic()
        _write_sync_phase(progress_log, "read_batch_started", attempt=attempt)
        print("sync_phase=read_batch", flush=True)
        changes, last_id, journal_bytes = _read_batch(path, after, max_rows, batch_bytes)
        _write_sync_phase(
            progress_log, "read_batch_done", attempt=attempt,
            changes=len(changes), last_change_id=last_id,
            payload_bytes=journal_bytes,
            elapsed_s=round(time.monotonic() - phase, 3),
        )
        print(f"sync_phase=read_batch_done elapsed_s={time.monotonic() - phase:.3f} changes={len(changes)} last_change_id={last_id} payload_bytes={journal_bytes}", flush=True)
        if not changes:
            phase = time.monotonic()
            print(f"sync_phase=prune_acknowledged_journal high_watermark={after}", flush=True)
            pruned = _prune_journal(path, after) if not dry_run else 0
            if not dry_run:
                print(f"sync_phase=prune_acknowledged_journal_done elapsed_s={time.monotonic() - phase:.3f} rows={pruned}", flush=True)
            print(f"sync_phase=complete elapsed_s={time.monotonic() - started:.3f} dry_run={dry_run}", flush=True)
            return {"changes": 0, "high_watermark": after,
                    "pruned_journal_rows": pruned, "dry_run": dry_run}
        first_id = min(item["change_id"] for item in changes)
        print(f"Prepared {len(changes):,} coalesced changes from journal IDs {first_id:,}-{last_id:,}.", flush=True)
        if dry_run:
            print(f"sync_phase=complete elapsed_s={time.monotonic() - started:.3f} dry_run=true", flush=True)
            return {"changes": len(changes), "high_watermark": last_id,
                    "journal_bytes": journal_bytes, "dry_run": True}
        phase = time.monotonic()
        _write_sync_phase(progress_log, "segment_upload_started", attempt=attempt)
        print("sync_phase=upload_and_verify_segment", flush=True)
        if progress_log is None:
            segment = cloud.put_segment(changes, first_id, last_id)
        else:
            segment = cloud.put_segment(changes, first_id, last_id, progress_log)
        _write_sync_phase(
            progress_log, "segment_upload_verified", attempt=attempt,
            bytes=int(segment.get("bytes", 0)),
            first_change_id=first_id, last_change_id=last_id,
            elapsed_s=round(time.monotonic() - phase, 3),
        )
        print(f"sync_phase=upload_and_verify_segment_done elapsed_s={time.monotonic() - phase:.3f} bytes={segment.get('bytes')} first_change_id={first_id} last_change_id={last_id}", flush=True)
        updated = {
            **manifest,
            "format": CHANGE_SEGMENT_FORMAT,
            "high_watermark": last_id,
            "updated_at": int(time.time()),
            "segments": [*manifest.get("segments", []), segment],
        }
        try:
            phase = time.monotonic()
            _write_sync_phase(progress_log, "manifest_commit_started", attempt=attempt)
            print("sync_phase=commit_manifest", flush=True)
            committed_generation = cloud.commit_manifest(updated, generation)
            _write_sync_phase(
                progress_log, "manifest_commit_done", attempt=attempt,
                generation=committed_generation,
                high_watermark=last_id,
                elapsed_s=round(time.monotonic() - phase, 3),
            )
            print(f"sync_phase=commit_manifest_done elapsed_s={time.monotonic() - phase:.3f}", flush=True)
            phase = time.monotonic()
            _write_sync_phase(
                progress_log, "journal_prune_started", attempt=attempt,
                high_watermark=last_id,
            )
            print(f"sync_phase=prune_acknowledged_journal high_watermark={last_id}", flush=True)
            pruned = _prune_journal(path, last_id)
            _write_sync_phase(
                progress_log, "journal_prune_done", attempt=attempt,
                rows=pruned, high_watermark=last_id,
                elapsed_s=round(time.monotonic() - phase, 3),
            )
            print(f"sync_phase=prune_acknowledged_journal_done elapsed_s={time.monotonic() - phase:.3f} rows={pruned}", flush=True)
            print(f"sync_phase=complete elapsed_s={time.monotonic() - started:.3f} dry_run=false", flush=True)
            return {"changes": len(changes), "high_watermark": last_id,
                    "segment": segment["key"], "pruned_journal_rows": pruned}
        except Exception as exc:  # noqa: BLE001
            if getattr(exc, "code", None) != 412 or attempt >= retries:
                raise
            print(f"Manifest changed concurrently; retrying from its new watermark ({attempt}/{retries}).")
    raise RuntimeError("could not commit change manifest after retries")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sqlite", default=os.getenv(
        "TRADING_DB_PATH", str(ROOT / "storage" / "trading_cache.db")
    ))
    parser.add_argument("--sync", action="store_true",
                        help="upload and commit a batch; default is read-only dry-run")
    parser.add_argument("--max-rows", type=int, default=10_000)
    parser.add_argument("--batch-bytes", type=int, default=16 * 1024 * 1024)
    parser.add_argument(
        "--progress-log", default=os.getenv("HYBRID_SYNC_PROGRESS_LOG", ""),
        help="optional local JSONL file for sanitized sync phase timings",
    )
    parser.add_argument("--checkpoint-baseline", metavar="SNAPSHOT_ID", default="",
                        help="register an archive snapshot as the change-log baseline")
    parser.add_argument("--archive-key", metavar="KEY", default="",
                        help="optional custom GCS key for the archive manifest")
    parser.add_argument("--mark-verified", action="store_true", default=False,
                        help="mark the baseline checkpoint as restore-verified")
    args = parser.parse_args()
    requires_gcs = bool(args.sync or args.checkpoint_baseline)
    provider = os.getenv("HYBRID_STORAGE_PROVIDER", "").strip().lower()
    if requires_gcs and provider != "gcs":
        parser.error("set HYBRID_STORAGE_PROVIDER=gcs before uploading or checkpointing")
    if not Path(args.sqlite).exists():
        parser.error(f"SQLite database not found: {args.sqlite}")
    if args.max_rows <= 0 or args.batch_bytes <= 0:
        parser.error("--max-rows and --batch-bytes must be positive")

    if not requires_gcs and provider != "gcs":
        changes, last_id, journal_bytes = _read_batch(Path(args.sqlite), 0, args.max_rows, args.batch_bytes)
        print(f"OFFLINE DRY RUN: found {len(changes):,} pending journal changes up to change_id {last_id:,} ({journal_bytes:,} bytes).")
        print("To upload, set HYBRID_STORAGE_PROVIDER=gcs, enable Cloud sync in Storage Settings, and pass --sync.")
        return 0

    cloud = GCSChangeLog()
    if args.checkpoint_baseline:
        if args.mark_verified and not local_flag(args.sqlite, "hybrid_restore_drill_verified"):
            parser.error("restore drill has not been verified locally (hybrid_restore_drill_verified=0); cannot mark baseline verified")
        archive_key = args.archive_key or f"database/trading_cache/archive/{args.checkpoint_baseline}/_manifest.json"
        response = cloud.client.get_object(Bucket=cloud.bucket, Key=archive_key)
        archive_manifest = json.loads(response["Body"].read().decode("utf-8"))
        res = checkpoint_baseline(cloud, archive_manifest, archive_key, verified=args.mark_verified)
        print(json.dumps(res, indent=2))
        return 0

    if args.sync and not local_flag(args.sqlite, "hybrid_cloud_sync_enabled"):
        parser.error("enable Cloud sync in the app's Storage Settings before uploading")
    progress_log = Path(args.progress_log) if args.progress_log else None
    if progress_log is None and os.getenv("LOCALAPPDATA"):
        progress_log = (
            Path(os.environ["LOCALAPPDATA"])
            / "CoolCryptoUtilities" / "hybrid-sync" / "sync-progress.jsonl"
        )
    print(sync_once(Path(args.sqlite), cloud, dry_run=not args.sync,
                    max_rows=args.max_rows, batch_bytes=args.batch_bytes,
                    progress_log=progress_log))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
