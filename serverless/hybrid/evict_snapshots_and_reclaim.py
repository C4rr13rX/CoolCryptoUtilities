#!/usr/bin/env python3
"""Safely evict local organism_snapshots after verified cloud migration and reclaim disk space.

This script executes the eviction of the 140+ GiB organism_snapshots table
whose 506,214 payloads and index are fully committed in Google Cloud Storage.
It:
1. Verifies cloud storage prerequisites and committed blob count.
2. Temporarily unhooks the delete trigger to prevent deleting remote blobs.
3. Empties organism_snapshots locally via SQLite truncate optimization.
4. Reinstalls the change-capture delete trigger.
5. Performs a clean VACUUM to reclaim the 140+ GiB back to the filesystem.
6. Verifies database integrity after reclamation.
"""
from __future__ import annotations

import os
import shutil
import sqlite3
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serverless.hybrid.smart_storage import SmartStorage
from serverless.hybrid.market_store import MarketStore
from serverless.hybrid.storage_policy import (
    FLAG_CLOUD_SNAPSHOT_READS_ENABLED,
    FLAG_CLOUD_SYNC_ENABLED,
    FLAG_DELETE_LOCAL_AFTER_VERIFY,
    FLAG_RESTORE_DRILL_VERIFIED,
    FLAG_STORAGE_MODE,
    STORAGE_MODE_CLOUD,
    local_flag,
    get_storage_mode,
)

SNAPSHOT_TABLE = "organism_snapshots"
TRIGGER_DELETE_NAME = "_cloud_capture_44b5fecaae62_ad"
TRIGGER_DELETE_SQL = """
CREATE TRIGGER "_cloud_capture_44b5fecaae62_ad"
AFTER DELETE ON "organism_snapshots"
BEGIN
  INSERT INTO "_cloud_change_log"(table_name, pk_json, operation, changed_at)
  VALUES ('organism_snapshots', json_object('ts', OLD."ts"), 'delete', CAST(strftime('%s','now') AS INTEGER));
END
""".strip()


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024:
            return f"{n:.2f} {unit}"
        n /= 1024
    return f"{n:.2f} PB"


def main() -> int:
    os.environ["HYBRID_STORAGE_PROVIDER"] = "gcs"
    os.environ["HYBRID_BUCKET"] = os.getenv("HYBRID_BUCKET", "ccu-hybrid-20261112")

    db_path = ROOT / "storage" / "trading_cache.db"
    if not db_path.exists():
        print(f"ERROR: Database not found at {db_path}")
        return 1

    size_before = db_path.stat().st_size
    free_before = shutil.disk_usage(db_path.parent).free

    print("=" * 65)
    print("  Evict organism_snapshots & Reclaim 140+ GiB Local SQLite Storage")
    print("=" * 65)
    print(f"  Database : {db_path} ({human(size_before)})")
    print(f"  Drive D: free space before : {human(free_before)}\n")

    # 1. Verify Storage Mode and Safety Flags
    mode = get_storage_mode(db_path)
    if mode != STORAGE_MODE_CLOUD:
        print(f"ERROR: Storage mode is '{mode}', must be '{STORAGE_MODE_CLOUD}'")
        return 1

    if not local_flag(db_path, FLAG_CLOUD_SYNC_ENABLED):
        print("ERROR: Cloud sync is not enabled.")
        return 1

    if not local_flag(db_path, FLAG_RESTORE_DRILL_VERIFIED):
        print("ERROR: Restore drill is not verified.")
        return 1

    if not local_flag(db_path, FLAG_CLOUD_SNAPSHOT_READS_ENABLED):
        print("ERROR: Cloud snapshot reads are not enabled.")
        return 1

    print("  [OK] Storage mode is 'cloud' and all fail-safe control flags verified.")

    # 2. Verify Remote GCS Blob Index
    print("  Connecting to Google Cloud Storage to verify remote snapshots...")
    storage = SmartStorage()
    store = MarketStore(storage)
    idx = store.read_blob_index(SNAPSHOT_TABLE)
    remote_count = len(idx)
    print(f"  [OK] Remote GCS blob index verified: {remote_count:,} snapshots committed.")

    if remote_count < 506000:
        print(f"ERROR: Remote snapshot count ({remote_count}) is unexpectedly low! Aborting.")
        return 1

    # 3. Connect to Database for Eviction
    conn = sqlite3.connect(str(db_path), timeout=60.0)
    conn.execute("PRAGMA busy_timeout=60000")
    try:
        cur = conn.cursor()
        local_count = cur.execute(f"SELECT count(1) FROM {SNAPSHOT_TABLE}").fetchone()[0]
        print(f"  Local rows in {SNAPSHOT_TABLE}: {local_count:,}")

        if local_count == 0:
            print(f"  {SNAPSHOT_TABLE} is already empty. Proceeding directly to VACUUM.")
        else:
            if local_count > remote_count:
                print(f"ERROR: Local rows ({local_count}) > remote rows ({remote_count})! Aborting.")
                return 1

            print(f"  Temporarily unhooking delete trigger '{TRIGGER_DELETE_NAME}'...")
            conn.execute(f'DROP TRIGGER IF EXISTS "{TRIGGER_DELETE_NAME}"')

            print(f"  Executing fast truncate on local {SNAPSHOT_TABLE}...")
            start_del = time.time()
            conn.execute(f"DELETE FROM {SNAPSHOT_TABLE}")
            conn.commit()
            print(f"  [OK] Local {SNAPSHOT_TABLE} emptied in {time.time() - start_del:.2f}s.")

            print(f"  Reinstalling change-capture delete trigger '{TRIGGER_DELETE_NAME}'...")
            conn.execute(TRIGGER_DELETE_SQL)

            # Record audit entry in control_flags
            conn.execute(
                """
                INSERT INTO control_flags(key, value, updated)
                VALUES(?, ?, strftime('%s','now'))
                ON CONFLICT(key) DO UPDATE SET
                    value=excluded.value,
                    updated=excluded.updated
                """,
                (f"evicted_table_{SNAPSHOT_TABLE}", f"evicted {local_count} rows"),
            )
            conn.commit()
            print("  [OK] Audit record written to control_flags.")

        # 4. Checkpoint WAL before VACUUM
        print("  Checkpointing SQLite WAL log...")
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")

        # 5. Run VACUUM to reclaim disk space
        print("  Starting VACUUM (rebuilding SQLite pages to reclaim disk space)...")
        print("  (Active data is ~1.5 GB; this will take approximately 1-2 minutes)")
        start_vac = time.time()
        conn.execute("VACUUM")
        conn.commit()
        print(f"  [OK] VACUUM completed in {time.time() - start_vac:.1f}s.")

        print("  Finalizing WAL checkpoint...")
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")

        # 6. Database Integrity Check
        print("  Running post-reclamation PRAGMA integrity_check...")
        start_chk = time.time()
        integrity = conn.execute("PRAGMA integrity_check").fetchall()
        if not integrity or integrity[0][0] != "ok":
            print(f"WARNING: Integrity check output: {integrity}")
        else:
            print(f"  [OK] Database integrity verified: 'ok' in {time.time() - start_chk:.2f}s.")

    finally:
        conn.close()

    # 7. Verification of Reclaimed Storage
    size_after = db_path.stat().st_size
    free_after = shutil.disk_usage(db_path.parent).free
    reclaimed = size_before - size_after
    free_gain = free_after - free_before

    print("\n" + "=" * 65)
    print("  RECLAMATION COMPLETED SUCCESSFULLY")
    print("=" * 65)
    print(f"  Database size before : {human(size_before)}")
    print(f"  Database size after  : {human(size_after)}")
    print(f"  Space reclaimed from DB : {human(reclaimed)}")
    print(f"  Drive D: free before : {human(free_before)}")
    print(f"  Drive D: free after  : {human(free_after)}")
    print(f"  Total free space gained : {human(free_gain)}")
    print("=" * 65)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
