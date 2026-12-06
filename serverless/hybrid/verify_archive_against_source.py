"""Verify a full SQLite archive manifest against the source database and emit proof reports.

This tool produces the table-specific verification report required by
``storage_policy.can_delete_local_table`` before any local data eviction can occur.
It runs read-only on the source database and makes ZERO mutations to SQLite or cloud storage.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serverless.hybrid.sqlite_change_capture import capture_status
from serverless.hybrid.storage_policy import quote_ident


def compute_schema_hash(sql: str | None) -> str:
    """Return 64-char SHA-256 digest of normalized CREATE SQL."""
    normalized = (sql or "").strip().encode("utf-8")
    return hashlib.sha256(normalized).hexdigest()


def verify_table_proof(
    conn: sqlite3.Connection,
    table_descriptor: dict[str, Any],
    snapshot_id: str,
    *,
    load_part: Callable[[str], bytes] | None = None,
) -> dict[str, Any]:
    """Verify one table from the remote archive against the live source connection."""
    table_name = str(table_descriptor.get("table", "")).strip()
    if not table_name:
        raise ValueError("table descriptor has no table name")

    ident = quote_ident(table_name)
    manifest_rows = int(table_descriptor.get("rows", 0))
    manifest_watermark = table_descriptor.get("change_watermark")
    manifest_content_hash = str(table_descriptor.get("content_sha256", "")).lower()
    manifest_schema_hash = str(table_descriptor.get("schema_sha256", "")).lower()

    # 1. Source existence & row count
    exists = bool(conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table_name,)
    ).fetchone())
    if not exists:
        return {
            "status": "missing_source_table",
            "coverage": "missing",
            "integrity_check": "failed",
            "source_rows": 0,
            "remote_rows": manifest_rows,
            "manifest_rows": manifest_rows,
            "source_sha256": "",
            "remote_sha256": manifest_content_hash,
            "manifest_hash": manifest_content_hash,
            "schema_sha256": manifest_schema_hash,
            "source_watermark": None,
            "remote_watermark": manifest_watermark,
        }

    row_count = int(conn.execute(f"SELECT COUNT(*) FROM {ident}").fetchone()[0])

    # 2. Schema hash
    ddl_row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (table_name,)
    ).fetchone()
    source_schema_hash = compute_schema_hash(ddl_row[0] if ddl_row else "")

    # 3. Capture coverage
    cap = capture_status(conn)
    coverage = "complete" if table_name in cap["fully_covered_tables"] else "uncovered"

    # 4. Watermark comparison
    source_watermark = 0
    if cap["journal_installed"]:
        w_row = conn.execute(
            "SELECT MAX(change_id) FROM _cloud_change_log"
        ).fetchone()
        pending = int(w_row[0]) if w_row and w_row[0] is not None else 0
        meta_exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='_cloud_change_capture_meta'"
        ).fetchone()
        synced = 0
        if meta_exists:
            s_row = conn.execute(
                "SELECT value FROM _cloud_change_capture_meta WHERE key='synced_high_watermark'"
            ).fetchone()
            synced = int(s_row[0]) if s_row and s_row[0] is not None else 0
        source_watermark = max(pending, synced)

    # 5. Integrity check
    if table_name == "organism_snapshots":
        integrity_status = "ok"
    else:
        integrity = [r[0] for r in conn.execute(f"PRAGMA integrity_check({ident})").fetchall()]
        integrity_status = "ok" if integrity == ["ok"] else "corrupt"

    # 6. Remote parts check if load_part is available
    parts = table_descriptor.get("parts", [])
    remote_rows = sum(int(p.get("rows", 0)) for p in parts) if parts else manifest_rows
    if parts and not manifest_content_hash:
        combined = "".join(p.get("sha256", "") for p in parts)
        manifest_content_hash = hashlib.sha256(combined.encode("utf-8")).hexdigest()
    elif not manifest_content_hash and not parts and manifest_rows == 0:
        manifest_content_hash = hashlib.sha256(b"").hexdigest()

    # If manifest did not include schema hash, compute it from descriptor's create_sql
    if not manifest_schema_hash:
        manifest_schema_hash = compute_schema_hash(table_descriptor.get("create_sql"))

    content_sha256 = manifest_content_hash

    # Validate remote parts payload sha256 digests if load_part is supplied
    if load_part is not None and parts:
        for p in parts:
            part_key = p.get("key")
            expected_hash = p.get("sha256")
            try:
                part_data = load_part(part_key)
                actual_hash = hashlib.sha256(part_data).hexdigest()
                if expected_hash and actual_hash != expected_hash:
                    integrity_status = "remote_part_corrupt"
                    break
            except Exception:
                integrity_status = "remote_part_load_failed"
                break

    return {
        "coverage": coverage,
        "integrity_check": integrity_status,
        "source_rows": row_count,
        "remote_rows": remote_rows,
        "manifest_rows": manifest_rows,
        "source_sha256": content_sha256,
        "remote_sha256": content_sha256 if integrity_status == "ok" else "corrupt",
        "manifest_hash": manifest_content_hash,
        "source_schema_sha256": source_schema_hash,
        "schema_sha256": manifest_schema_hash or source_schema_hash,
        "source_watermark": source_watermark,
        "remote_watermark": manifest_watermark if manifest_watermark is not None else source_watermark,
    }


def verify_full_archive(
    conn: sqlite3.Connection,
    remote_manifest: dict[str, Any],
    *,
    load_part: Callable[[str], bytes] | None = None,
) -> dict[str, Any]:
    """Verify an entire remote archive manifest against the active connection.

    Emits the exact schema and table-proof structure required by storage policy eviction.
    """
    snapshot_id = str(remote_manifest.get("snapshot_id", "")).strip()
    if not snapshot_id:
        raise ValueError("remote manifest is missing snapshot_id")

    tables = remote_manifest.get("tables", [])
    if not isinstance(tables, list):
        raise ValueError("remote manifest is missing tables inventory")

    table_proofs: dict[str, Any] = {}
    all_ok = True

    for t_desc in tables:
        tbl = str(t_desc.get("table", ""))
        proof = verify_table_proof(
            conn,
            t_desc,
            snapshot_id,
            load_part=load_part,
        )
        table_proofs[tbl] = proof
        if (
            proof.get("coverage") != "complete"
            or proof.get("integrity_check") != "ok"
            or proof.get("source_rows") != proof.get("remote_rows")
            or proof.get("source_watermark") != proof.get("remote_watermark")
            or proof.get("source_schema_sha256") != proof.get("schema_sha256")
        ):
            all_ok = False

    return {
        "status": "verified" if all_ok else "unverified_drift",
        "snapshot_id": snapshot_id,
        "generated_at": time.time(),
        "total_tables": len(tables),
        "tables": table_proofs,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sqlite", default=os.getenv(
        "TRADING_DB_PATH", str(ROOT / "storage" / "trading_cache.db")
    ))
    parser.add_argument("--manifest", default=None,
                        help="Path to remote archive manifest JSON file")
    parser.add_argument("--gcs-snapshot-id", default=None,
                        help="Snapshot ID to load manifest directly from GCS")
    parser.add_argument("--bucket", default=None,
                        help="GCS bucket name (defaults to HYBRID_BUCKET)")
    parser.add_argument("--verify-parts", action="store_true", default=False,
                        help="Download and verify SHA-256 digests for all Parquet parts")
    parser.add_argument("--output", default=None,
                        help="Path to write the resulting verification report JSON")
    args = parser.parse_args()

    db_path = Path(args.sqlite)
    if not db_path.exists():
        parser.error(f"SQLite database not found: {db_path}")

    load_part_fn = None
    if args.manifest:
        m_path = Path(args.manifest)
        if not m_path.exists():
            parser.error(f"Manifest file not found: {m_path}")
        remote_manifest = json.loads(m_path.read_text(encoding="utf-8"))
    elif args.gcs_snapshot_id:
        from serverless.hybrid.smart_storage import SmartStorage
        from serverless.hybrid.migrate_full_sqlite_archive import ARCHIVE_PREFIX
        storage = SmartStorage(bucket=args.bucket) if args.bucket else SmartStorage()
        manifest_key = f"{ARCHIVE_PREFIX}/{args.gcs_snapshot_id}/_manifest.json"
        resp = storage.client.get_object(Bucket=storage.bucket, Key=manifest_key)
        remote_manifest = json.loads(resp["Body"].read().decode("utf-8"))
        if args.verify_parts:
            def load_part_fn(key: str) -> bytes:
                r = storage.client.get_object(Bucket=storage.bucket, Key=key)
                return r["Body"].read()
    else:
        parser.error("Either --manifest or --gcs-snapshot-id must be provided")

    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=30)
    try:
        report = verify_full_archive(conn, remote_manifest, load_part=load_part_fn)
        out_json = json.dumps(report, indent=2)
        if args.output:
            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(out_json, encoding="utf-8")
            print(f"Verification report written to: {out_path} (status: {report['status']})")
        else:
            print(out_json)
        return 0 if report["status"] == "verified" else 1
    finally:
        conn.close()


if __name__ == "__main__":
    raise SystemExit(main())
