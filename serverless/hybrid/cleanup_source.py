#!/usr/bin/env python3
"""Safely reclaim local SQLite storage after cloud migration and verification.

Irreversible, so it is deliberately hard to run by accident:

1. It requires an explicit ``--yes`` flag (defaults to ``--dry-run``).
2. It enforces all storage policy gates:
   - ``hybrid_cloud_sync_enabled`` must be 1.
   - ``hybrid_restore_drill_verified`` must be 1.
   - ``hybrid_delete_local_after_verify`` must be 1.
   - ``hybrid_storage_mode`` must NOT be ``local`` (must be ``cloud`` or ``hybrid``).
   - Remote archive manifest and restore verification report must match exactly.
3. It keeps all table schemas, indexes, and control flags intact (never raw DROP TABLE).
4. VACUUM is disabled by default and strictly checks disk headroom (db_size + 1 GiB)
   before running, preventing fatal disk exhaustion on low-headroom drives.
5. It writes an auditable deletion manifest and records each eviction in ``control_flags``.

Usage::

    python -m serverless.hybrid.cleanup_source --dry-run
    python -m serverless.hybrid.cleanup_source --yes --manifest storage/archive_manifest.json --verification-report storage/verify_report.json
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "web")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from serverless.hybrid.storage_policy import (  # noqa: E402
    FLAG_CLOUD_SYNC_ENABLED,
    FLAG_DELETE_LOCAL_AFTER_VERIFY,
    FLAG_RESTORE_DRILL_VERIFIED,
    FLAG_STORAGE_MODE,
    PROTECTED_TABLES,
    STORAGE_MODE_LOCAL,
    cleanup_local_tables,
    get_storage_mode,
    local_flag,
)


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if abs(n) < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def safe_vacuum(db: Path, dry_run: bool = True) -> bool:
    """Safely vacuum SQLite database only if disk has sufficient headroom."""
    if not db.exists():
        return False
    db_size = db.stat().st_size
    disk_free = shutil.disk_usage(db.parent).free
    needed = db_size + (1024 * 1024 * 1024)  # DB size + 1 GiB safety buffer
    if disk_free < needed:
        raise RuntimeError(
            f"VACUUM aborted: Insufficient disk space on {db.parent}. "
            f"Database size is {human(db_size)}, free space is {human(disk_free)}, "
            f"but at least {human(needed)} is required for a safe SQLite VACUUM."
        )
    if dry_run:
        print(f"    [VACUUM dry run] Disk headroom verified ({human(disk_free)} free >= {human(needed)} needed).")
        return True

    print(f"    VACUUM (rebuilding {human(db_size)} database with {human(disk_free)} free)...")
    started = time.time()
    conn = sqlite3.connect(db)
    try:
        conn.execute("VACUUM")
    finally:
        conn.close()
    print(f"    VACUUM completed in {time.time() - started:.1f}s")
    return True


def evict_tables(
    db: Path,
    tables: list[str] | None = None,
    *,
    remote_manifest: dict[str, Any] | None = None,
    verification_report: dict[str, Any] | None = None,
    dry_run: bool = True,
) -> dict[str, int]:
    """Safely evict a table batch atomically, preserving schemas and CDC."""
    conn = sqlite3.connect(db)
    try:
        all_tables = [
            r[0] for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            )
        ]
        target_tables = tables if tables is not None else [
            t for t in all_tables if t not in PROTECTED_TABLES and not t.startswith("_cloud_")
        ]

        target_tables = [table for table in target_tables if table in all_tables]
        if not target_tables:
            return {}

        # One write reservation covers validation and every selected eviction.
        # cleanup_local_tables validates the entire request before changing any
        # rows and rolls back the batch if any proof is stale or incomplete.
        results = cleanup_local_tables(
            conn,
            target_tables,
            remote_manifest=remote_manifest,
            verification_report=verification_report,
            dry_run=dry_run,
        )
        removed: dict[str, int] = {}
        for table, result in results.items():
            count = result.get("rows_evictable" if dry_run else "rows_deleted", 0)
            removed[table] = count
            action_label = "would evict" if dry_run else "evicted"
            print(f"    {action_label} {table} ({count:,} rows)")
        return removed
    finally:
        conn.close()


def drop_postgres(dry: bool) -> bool:
    """Optionally remove legacy local Postgres container if configured."""
    compose_dir = ROOT / "serverless" / "local"
    if not compose_dir.exists():
        return True
    if dry:
        print("    would run: docker compose rm -sfv postgres")
        print("    would remove volume coolcrypto-serverless-local_pgdata")
        return True

    for cmd in (
        ["docker", "compose", "rm", "-sfv", "postgres"],
        ["docker", "volume", "rm", "coolcrypto-serverless-local_pgdata"],
    ):
        result = subprocess.run(cmd, cwd=str(compose_dir), capture_output=True, text=True)
        label = " ".join(cmd[:4])
        if result.returncode == 0:
            print(f"    {label}: ok")
        else:
            err = (result.stderr or "").strip().splitlines()[-1:] or [""]
            print(f"    {label}: {err[0][:100]}")
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description="Safely reclaim local SQLite storage after verified cloud migration.")
    ap.add_argument("--sqlite", default=str(ROOT / "storage" / "trading_cache.db"))
    ap.add_argument("--manifest", default=None, help="Path to remote archive manifest JSON")
    ap.add_argument("--verification-report", default=None, help="Path to restore verification report JSON")
    ap.add_argument("--table", action="append", dest="tables", default=None, help="Specific table(s) to evict")
    ap.add_argument("--yes", action="store_true", help="actually evict local data")
    ap.add_argument("--dry-run", action="store_true", help="plan eviction without deleting (default)")
    ap.add_argument("--vacuum", action="store_true", help="perform VACUUM after eviction (checks headroom)")
    ap.add_argument("--drop-postgres", action="store_true", help="remove local Docker Postgres container/volume")
    args = ap.parse_args()

    dry = args.dry_run or not args.yes
    db = Path(args.sqlite)
    if not db.exists():
        print(f"Source database not found: {db}")
        return 1

    before = db.stat().st_size
    print("=" * 62)
    print(f"  Source storage reclamation — {'DRY RUN' if dry else 'LIVE EVICTION'}")
    print("=" * 62)
    print(f"  sqlite : {db} ({human(before)})")

    # Storage Policy Preconditions check
    mode = get_storage_mode(db)
    sync_ok = local_flag(db, FLAG_CLOUD_SYNC_ENABLED)
    drill_ok = local_flag(db, FLAG_RESTORE_DRILL_VERIFIED)
    del_ok = local_flag(db, FLAG_DELETE_LOCAL_AFTER_VERIFY)

    print(f"  storage mode                : {mode}")
    print(f"  cloud sync enabled          : {sync_ok}")
    print(f"  restore drill verified      : {drill_ok}")
    print(f"  delete_local_after_verify   : {del_ok}\n")

    if not dry:
        if mode == STORAGE_MODE_LOCAL:
            print("ERROR: Storage mode is 'local'. Switch storage mode to 'cloud' or 'hybrid' first.")
            return 1
        if not sync_ok:
            print("ERROR: Cloud sync is not enabled (hybrid_cloud_sync_enabled=0).")
            return 1
        if not drill_ok:
            print("ERROR: Restore drill has not been verified (hybrid_restore_drill_verified=0).")
            return 1
        if not del_ok:
            print("ERROR: Deletion switch is disabled (hybrid_delete_local_after_verify=0).")
            return 1

    manifest = None
    if args.manifest:
        mpath = Path(args.manifest)
        if not mpath.exists():
            print(f"ERROR: Manifest file not found: {mpath}")
            return 1
        manifest = json.loads(mpath.read_text(encoding="utf-8"))

    report = None
    if args.verification_report:
        rpath = Path(args.verification_report)
        if not rpath.exists():
            print(f"ERROR: Verification report file not found: {rpath}")
            return 1
        report = json.loads(rpath.read_text(encoding="utf-8"))

    print("[1] Evicting local table data under storage policy guards...")
    removed = evict_tables(
        db,
        tables=args.tables,
        remote_manifest=manifest,
        verification_report=report,
        dry_run=dry,
    )

    if args.drop_postgres:
        print("\n[2] Removing legacy local Postgres container...")
        drop_postgres(dry)

    if args.vacuum:
        print("\n[3] Reclaiming disk space via VACUUM...")
        try:
            safe_vacuum(db, dry_run=dry)
        except RuntimeError as exc:
            print(f"    WARNING: {exc}")
            if not dry:
                return 1

    if not dry:
        after = db.stat().st_size
        manifest_record = {
            "deleted_at": time.time(),
            "sqlite_path": str(db),
            "bytes_before": before,
            "bytes_after": after,
            "tables_evicted": removed,
            "rows_evicted": sum(removed.values()),
        }
        out = ROOT / "storage" / "migration-cleanup.json"
        out.write_text(json.dumps(manifest_record, indent=2), encoding="utf-8")
        print(f"\n  Eviction completed: {sum(removed.values()):,} rows evicted across {len(removed)} tables.")
        print(f"  Audit manifest written to: {out}")
    else:
        print(f"\n  Dry run complete: would evict {sum(removed.values()):,} rows from {len(removed)} tables.")
        print("  Re-run with --yes, --manifest, and --verification-report to apply live eviction.")

    print("=" * 62)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
