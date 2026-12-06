"""Create and verify a private GCS archive of one small SQLite store.

This is a backup primitive for durable side databases, not a live SQLite-over-
GCS mount. It takes a transactionally consistent SQLite online backup, checks
the snapshot locally, uploads a compressed object create-only, reads it back,
and publishes its manifest only after full verification. The source is never
modified or removed.
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import hashlib
import json
import os
import re
import sqlite3
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DATASET_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
SNAPSHOT_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
ARCHIVE_PREFIX = "database/sqlite_stores"


def _inventory(conn: sqlite3.Connection) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    schema = [
        {"type": row[0], "name": row[1], "table": row[2], "sql": row[3]}
        for row in conn.execute(
            "SELECT type,name,tbl_name,sql FROM sqlite_master "
            "WHERE name NOT LIKE 'sqlite_%' ORDER BY type,name"
        )
    ]
    counts = []
    for item in schema:
        if item["type"] != "table":
            continue
        name = '"' + item["name"].replace('"', '""') + '"'
        count = int(conn.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0])
        counts.append({"table": item["name"], "rows": count})
    return schema, counts


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _connect_readonly(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro", uri=True,
                           timeout=30)
    conn.execute("PRAGMA busy_timeout=30000")
    return conn


def _make_snapshot(source: Path, target: Path) -> dict[str, Any]:
    src = _connect_readonly(source)
    dst = sqlite3.connect(str(target), timeout=30)
    try:
        src.backup(dst, pages=1024, sleep=0.05)
        integrity = [row[0] for row in dst.execute("PRAGMA integrity_check")]
        if integrity != ["ok"]:
            raise RuntimeError(f"SQLite backup integrity check failed: {integrity[:5]}")
        schema, counts = _inventory(dst)
        dst.commit()
    finally:
        dst.close()
        src.close()
    raw = target.read_bytes()
    return {
        "sqlite_bytes": len(raw),
        "sqlite_sha256": _sha256(raw),
        "schema_sha256": _sha256(json.dumps(
            schema, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode()),
        "schema": schema,
        "tables": counts,
        "row_count": sum(item["rows"] for item in counts),
    }


def archive(source: Path, dataset: str, snapshot_id: str, *, upload: bool,
            bucket: str, project: str, max_source_bytes: int,
            client_override=None) -> dict[str, Any]:
    if not DATASET_RE.fullmatch(dataset):
        raise ValueError("dataset must use lowercase letters, digits, hyphens, or underscores")
    if not SNAPSHOT_RE.fullmatch(snapshot_id):
        raise ValueError("snapshot ID may contain only letters, digits, hyphens, and underscores")
    if not source.is_file() or source.stat().st_size <= 0:
        raise ValueError(f"source SQLite file is missing or empty: {source}")
    if source.stat().st_size > max_source_bytes:
        raise ValueError(
            f"source is {source.stat().st_size:,} bytes, exceeding the safe archive limit "
            f"of {max_source_bytes:,} bytes"
        )

    with tempfile.TemporaryDirectory(prefix="ccu-sqlite-archive-") as temp_dir:
        snapshot = Path(temp_dir) / "snapshot.sqlite3"
        details = _make_snapshot(source, snapshot)
        raw = snapshot.read_bytes()
        compressed = gzip.compress(raw, compresslevel=6, mtime=0)
        compressed_hash = _sha256(compressed)
        object_key = f"{ARCHIVE_PREFIX}/{dataset}/{snapshot_id}/database.sqlite3.gz"
        manifest_key = f"{ARCHIVE_PREFIX}/{dataset}/{snapshot_id}/manifest.json"
        manifest = {
            "format": 1,
            "dataset": dataset,
            "snapshot_id": snapshot_id,
            "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "source_basename": source.name,
            "source_bytes_at_start": source.stat().st_size,
            "source_removed": False,
            "snapshot_object": object_key,
            "compressed_bytes": len(compressed),
            "compressed_sha256": compressed_hash,
            **details,
            "consistency": "SQLite online-backup snapshot; source left unchanged",
        }
        if not upload:
            return {"dry_run": True, **manifest}
        if not bucket or not project:
            raise ValueError("bucket and Google Cloud project are required for upload")
        if os.getenv("HYBRID_STORAGE_PROVIDER", "").strip().lower() != "gcs":
            raise ValueError("set HYBRID_STORAGE_PROVIDER=gcs before upload")
        if os.getenv("HYBRID_BUCKET", "") != bucket:
            raise ValueError("HYBRID_BUCKET must match the requested bucket")

        from serverless.hybrid.smart_storage import SmartStorage

        store = SmartStorage(bucket=bucket)
        client = client_override or store.client
        if not getattr(client, "is_gcs", False):
            raise RuntimeError("archive upload requires the Google Cloud Storage adapter")
        # Write once. A same-ID retry will verify the existing object instead of
        # overwriting it, preserving versioning-off and no-replacement intent.
        try:
            client.put_object(
                Bucket=bucket, Key=object_key, Body=compressed,
                ContentType="application/vnd.sqlite3", ContentEncoding="gzip",
                IfNoneMatch="*",
            )
        except Exception as exc:  # noqa: BLE001
            if getattr(exc, "code", None) != 412:
                raise
        downloaded = client.get_object(Bucket=bucket, Key=object_key)["Body"].read()
        if _sha256(downloaded) != compressed_hash:
            raise IOError("GCS object read-back checksum does not match the local SQLite snapshot")
        try:
            restored_bytes = gzip.decompress(downloaded)
        except OSError as exc:
            raise IOError("GCS read-back object is not a valid gzip SQLite snapshot") from exc
        if _sha256(restored_bytes) != details["sqlite_sha256"]:
            raise IOError("decompressed SQLite snapshot checksum does not match")
        verify_path = Path(temp_dir) / "readback.sqlite3"
        verify_path.write_bytes(restored_bytes)
        verify = sqlite3.connect(f"file:{verify_path.as_posix()}?mode=ro", uri=True)
        try:
            check = [row[0] for row in verify.execute("PRAGMA integrity_check")]
            schema, counts = _inventory(verify)
        finally:
            verify.close()
        schema_hash = _sha256(json.dumps(
            schema, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode())
        if check != ["ok"] or schema_hash != details["schema_sha256"] or counts != details["tables"]:
            raise IOError("GCS SQLite read-back failed integrity/schema/row-count validation")
        manifest_bytes = json.dumps(
            manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode()
        try:
            client.put_object(
                Bucket=bucket, Key=manifest_key, Body=manifest_bytes,
                ContentType="application/json", IfNoneMatch="*",
            )
        except Exception as exc:  # noqa: BLE001
            if getattr(exc, "code", None) != 412:
                raise
            existing = client.get_object(Bucket=bucket, Key=manifest_key)["Body"].read()
            try:
                existing_manifest = json.loads(existing.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as parse_exc:
                raise RuntimeError("snapshot ID has an unreadable manifest; refusing overwrite") from parse_exc
            if any(existing_manifest.get(key) != manifest.get(key) for key in (
                    "format", "dataset", "snapshot_id", "snapshot_object",
                    "compressed_sha256", "sqlite_sha256", "schema_sha256", "tables")):
                raise RuntimeError("snapshot ID already has different content; refusing overwrite")
            manifest = existing_manifest
        manifest["verified"] = True
        manifest["manifest_object"] = manifest_key
        return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sqlite", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--snapshot-id", default=dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    parser.add_argument("--bucket", default=os.getenv("HYBRID_BUCKET", ""))
    parser.add_argument("--project", default=os.getenv("GOOGLE_CLOUD_PROJECT", ""))
    parser.add_argument("--max-source-mib", type=int, default=512,
                        help="refuse to snapshot a larger DB until its impact is reviewed")
    parser.add_argument("--upload", action="store_true",
                        help="upload create-only, read back, and validate; default only snapshots locally")
    args = parser.parse_args()
    if args.max_source_mib < 1:
        parser.error("--max-source-mib must be positive")
    try:
        result = archive(
            Path(args.sqlite), args.dataset, args.snapshot_id,
            upload=args.upload, bucket=args.bucket, project=args.project,
            max_source_bytes=args.max_source_mib * 1024 * 1024,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))
    summary_keys = (
        "dry_run", "dataset", "snapshot_id", "verified", "snapshot_object",
        "manifest_object", "sqlite_bytes", "compressed_bytes", "row_count",
        "tables", "sqlite_sha256", "compressed_sha256", "source_removed",
    )
    print(json.dumps(
        {key: result[key] for key in summary_keys if key in result},
        ensure_ascii=False, indent=2,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
