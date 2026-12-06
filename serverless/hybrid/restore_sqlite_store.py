"""Verify or safely restore one archived SQLite side store from private GCS.

Default mode performs a full temporary download, checksum, decompression,
SQLite integrity, schema, and row-count drill, then removes only its own temp
files. Supplying --target atomically creates a new file and refuses to replace
an existing path. The live source database is never opened or changed.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sqlite3
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serverless.hybrid.archive_sqlite_store import ARCHIVE_PREFIX, DATASET_RE, SNAPSHOT_RE, _inventory
from serverless.hybrid.smart_storage import SmartStorage


def _hash_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
            size += len(block)
    return digest.hexdigest(), size


def _verify_sqlite(path: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    conn = sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro", uri=True,
                           timeout=30)
    try:
        integrity = [row[0] for row in conn.execute("PRAGMA integrity_check")]
        if integrity != ["ok"]:
            raise RuntimeError(f"restored SQLite integrity check failed: {integrity[:5]}")
        schema, counts = _inventory(conn)
        schema_hash = hashlib.sha256(json.dumps(
            schema, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode()).hexdigest()
        if schema_hash != manifest.get("schema_sha256"):
            raise RuntimeError("restored SQLite schema hash does not match the archive manifest")
        if counts != manifest.get("tables"):
            raise RuntimeError("restored SQLite table counts do not match the archive manifest")
        if sum(item["rows"] for item in counts) != int(manifest.get("row_count", -1)):
            raise RuntimeError("restored SQLite total row count does not match the archive manifest")
        return {"tables": counts, "row_count": sum(item["rows"] for item in counts)}
    finally:
        conn.close()


def restore(bucket: str, dataset: str, snapshot_id: str, *, target: Path | None,
            project: str, max_bytes: int, client_override=None) -> dict[str, Any]:
    if not DATASET_RE.fullmatch(dataset) or not SNAPSHOT_RE.fullmatch(snapshot_id):
        raise ValueError("invalid dataset or snapshot identifier")
    if not bucket or not project:
        raise ValueError("bucket and Google Cloud project are required")
    if os.getenv("HYBRID_STORAGE_PROVIDER", "").strip().lower() != "gcs":
        raise ValueError("set HYBRID_STORAGE_PROVIDER=gcs")
    if os.getenv("HYBRID_BUCKET", "") != bucket:
        raise ValueError("HYBRID_BUCKET must match the requested bucket")

    store = SmartStorage(bucket=bucket)
    client = client_override or store.client
    if not getattr(client, "is_gcs", False):
        raise RuntimeError("restore requires the Google Cloud Storage adapter")
    base = f"{ARCHIVE_PREFIX}/{dataset}/{snapshot_id}"
    manifest_key = f"{base}/manifest.json"
    manifest = json.loads(client.get_object(Bucket=bucket, Key=manifest_key)["Body"].read())
    if manifest.get("dataset") != dataset or manifest.get("snapshot_id") != snapshot_id:
        raise RuntimeError("archive manifest identity does not match the requested dataset/snapshot")
    object_key = f"{base}/database.sqlite3.gz"
    if manifest.get("snapshot_object") != object_key:
        raise RuntimeError("archive manifest points outside the expected dataset prefix")
    declared_bytes = int(manifest.get("compressed_bytes", -1))
    declared_sqlite_bytes = int(manifest.get("sqlite_bytes", -1))
    if declared_bytes < 0 or declared_sqlite_bytes < 0 or declared_sqlite_bytes > max_bytes:
        raise ValueError("archive is incomplete or exceeds --max-restore-mib")

    if target is not None:
        target = target.expanduser().absolute()
        if target.exists():
            raise FileExistsError(f"refusing to overwrite existing restore target: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        temp_parent = target.parent
    else:
        temp_parent = None

    with tempfile.TemporaryDirectory(prefix="ccu-sqlite-restore-", dir=temp_parent) as td:
        temp_root = Path(td)
        compressed_path = temp_root / "snapshot.sqlite3.gz"
        snapshot_path = temp_root / "snapshot.sqlite3"
        if hasattr(client, "client") and hasattr(client.client, "bucket"):
            native_bucket = client.client.bucket(bucket)
            native_blob = native_bucket.blob(object_key)
            native_blob.download_to_filename(str(compressed_path), raw_download=True)
        else:
            resp = client.get_object(Bucket=bucket, Key=object_key)
            compressed_path.write_bytes(resp["Body"].read())
        compressed_hash, compressed_size = _hash_file(compressed_path)
        if compressed_size != declared_bytes or compressed_hash != manifest.get("compressed_sha256"):
            raise IOError("downloaded compressed object size/hash does not match the manifest")
        raw_hash = hashlib.sha256()
        raw_size = 0
        try:
            with gzip.open(compressed_path, "rb") as source, snapshot_path.open("wb") as output:
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    output.write(block)
                    raw_hash.update(block)
                    raw_size += len(block)
                output.flush()
                os.fsync(output.fileno())
        except (OSError, EOFError) as exc:
            raise IOError("downloaded object is not a valid compressed SQLite snapshot") from exc
        if raw_size != declared_sqlite_bytes or raw_hash.hexdigest() != manifest.get("sqlite_sha256"):
            raise IOError("decompressed SQLite size/hash does not match the manifest")
        validation = _verify_sqlite(snapshot_path, manifest)
        if target is not None:
            # Same-directory hard-link creation is atomic and create-only. It
            # fails if another process created the target after our first check.
            os.link(snapshot_path, target)
        return {
            "verified": True,
            "dataset": dataset,
            "snapshot_id": snapshot_id,
            "target": str(target) if target else None,
            "restored_bytes": raw_size,
            "compressed_bytes": compressed_size,
            **validation,
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--snapshot-id", required=True)
    parser.add_argument("--bucket", default=os.getenv("HYBRID_BUCKET", ""))
    parser.add_argument("--project", default=os.getenv("GOOGLE_CLOUD_PROJECT", ""))
    parser.add_argument("--target", help="optional new local restore path; existing paths are refused")
    parser.add_argument("--max-restore-mib", type=int, default=512)
    args = parser.parse_args()
    if args.max_restore_mib < 1:
        parser.error("--max-restore-mib must be positive")
    try:
        result = restore(
            args.bucket, args.dataset, args.snapshot_id,
            target=Path(args.target) if args.target else None,
            project=args.project,
            max_bytes=args.max_restore_mib * 1024 * 1024,
        )
    except (OSError, RuntimeError, ValueError, KeyError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
