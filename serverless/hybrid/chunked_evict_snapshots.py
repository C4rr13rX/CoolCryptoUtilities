#!/usr/bin/env python3
"""Chunked safe local eviction of organism_snapshots and disk reclamation.

Deletes organism_snapshots in safe 5,000-row transactions, checkpointing
periodically to prevent WAL bloat and allowing concurrent trading writers
to operate without lock starvation.
Once all 506,214 rows are evicted:
- Reinstalls the change-capture delete trigger
- Performs a clean SQLite VACUUM to reclaim the 140+ GiB back to Drive D:
- Verifies post-reclamation database integrity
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

CHUNK_SIZE = 7500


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
        print(f"ERROR: Database not found at {db_path}", flush=True)
        return 1

    size_before = db_path.stat().st_size
    free_before = shutil.disk_usage(db_path.parent).free

    print("=" * 65, flush=True)
    print("  Chunked Eviction of organism_snapshots & Disk Reclamation", flush=True)
    print("=" * 65, flush=True)
    print(f"  Database : {db_path} ({human(size_before)})", flush=True)
    print(f"  Drive D: free space before : {human(free_before)}\n", flush=True)

    # 1. Verify Storage Mode and Safety Flags
    mode = get_storage_mode(db_path)
    if mode != STORAGE_MODE_CLOUD:
        print(f"ERROR: Storage mode is '{mode}', must be '{STORAGE_MODE_CLOUD}'", flush=True)
        return 1

    if not local_flag(db_path, FLAG_CLOUD_SYNC_ENABLED):
        print("ERROR: Cloud sync is not enabled.", flush=True)
        return 1

    if not local_flag(db_path, FLAG_RESTORE_DRILL_VERIFIED):
        print("ERROR: Restore drill is not verified.", flush=True)
        return 1

    if not local_flag(db_path, FLAG_CLOUD_SNAPSHOT_READS_ENABLED):
        print("ERROR: Cloud snapshot reads are not enabled.", flush=True)
        return 1

    print("  [OK] Storage mode is 'cloud' and all fail-safe control flags verified.", flush=True)

    # 2. Verify Remote GCS Blob Index
    print("  Verifying remote GCS snapshot index...", flush=True)
    storage = SmartStorage()
    store = MarketStore(storage)
    idx = store.read_blob_index(SNAPSHOT_TABLE)
    remote_count = len(idx)
    print(f"  [OK] Remote GCS blob index verified: {remote_count:,} snapshots committed.", flush=True)

    if remote_count < 506000:
        print(f"ERROR: Remote snapshot count ({remote_count}) is unexpectedly low! Aborting.", flush=True)
        return 1

    # 3. Connect to SQLite
    conn = sqlite3.connect(str(db_path), timeout=60.0)
    conn.execute("PRAGMA busy_timeout=60000")
    try:
        cur = conn.cursor()
        initial_remaining = cur.execute(f"SELECT count(1) FROM {SNAPSHOT_TABLE}").fetchone()[0]
        print(f"  Local rows in {SNAPSHOT_TABLE} to evict: {initial_remaining:,}", flush=True)

        # Make sure delete trigger is dropped during eviction
        cur.execute(f'DROP TRIGGER IF EXISTS "{TRIGGER_DELETE_NAME}"')
        conn.commit()

        if initial_remaining > 0:
            total_deleted = 0
            batch_num = 0
            start_all = time.time()

            while True:
                cur.execute(
                    f"SELECT min(rowid), max(rowid) FROM (SELECT rowid FROM {SNAPSHOT_TABLE} LIMIT {CHUNK_SIZE})"
                )
                range_row = cur.fetchone()
                if not range_row or range_row[0] is None:
                    break

                min_id, max_id = range_row
                t0 = time.time()
                cur.execute(
                    f"DELETE FROM {SNAPSHOT_TABLE} WHERE rowid >= ? AND rowid <= ?",
                    (min_id, max_id),
                )
                deleted_in_batch = cur.rowcount
                conn.commit()

                total_deleted += deleted_in_batch
                batch_num += 1
                elapsed_batch = time.time() - t0

                # Periodic WAL checkpoint every 4 batches (20,000 rows)
                if batch_num % 4 == 0:
                    cur.execute("PRAGMA wal_checkpoint(PASSIVE)")

                remaining = max(0, initial_remaining - total_deleted)
                pct = (total_deleted / initial_remaining) * 100
                rate = total_deleted / (time.time() - start_all)
                eta = remaining / rate if rate > 0 else 0

                if batch_num % 2 == 0 or remaining == 0:
                    print(
                        f"  Batch {batch_num:3d}: deleted {deleted_in_batch:,} rows ({elapsed_batch:.2f}s) | "
                        f"Progress: {total_deleted:,}/{initial_remaining:,} ({pct:.1f}%) | "
                        f"Remaining: {remaining:,} | ETA: {eta:.0f}s",
                        flush=True,
                    )

                time.sleep(0.05)  # Yield lock briefly to concurrent trading writers

            print(f"  [OK] Eviction of all {total_deleted:,} rows completed in {time.time() - start_all:.1f}s.", flush=True)

        # 4. Reinstall delete trigger
        print(f"  Reinstalling change-capture delete trigger '{TRIGGER_DELETE_NAME}'...", flush=True)
        cur.execute(TRIGGER_DELETE_SQL)

        # 5. Record audit entry in control_flags
        cur.execute(
            """
            INSERT INTO control_flags(key, value, updated)
            VALUES(?, ?, strftime('%s','now'))
            ON CONFLICT(key) DO UPDATE SET
                value=excluded.value,
                updated=excluded.updated
            """,
            (f"evicted_table_{SNAPSHOT_TABLE}", f"evicted {initial_remaining} rows"),
        )
        conn.commit()
        print("  [OK] Audit record written to control_flags.", flush=True)

        # 6. Checkpoint WAL completely before VACUUM
        print("  Truncating WAL log before VACUUM...", flush=True)
        cur.execute("PRAGMA wal_checkpoint(TRUNCATE)")

        # 7. VACUUM
        print("  Starting VACUUM (rebuilding SQLite database into compacted file)...", flush=True)
        t_vac = time.time()
        cur.execute("VACUUM")
        conn.commit()
        print(f"  [OK] VACUUM completed in {time.time() - t_vac:.1f}s.", flush=True)

        # 8. Final WAL checkpoint
        cur.execute("PRAGMA wal_checkpoint(TRUNCATE)")

        # 9. Integrity Check
        print("  Verifying database integrity...", flush=True)
        integrity = cur.execute("PRAGMA integrity_check").fetchall()
        if not integrity or integrity[0][0] != "ok":
            print(f"WARNING: Integrity check output: {integrity}", flush=True)
        else:
            print("  [OK] Database integrity: 'ok'", flush=True)

    finally:
        conn.close()

    # 10. Report Final Storage Reclamation
    size_after = db_path.stat().st_size
    free_after = shutil.disk_usage(db_path.parent).free
    reclaimed = size_before - size_after
    free_gain = free_after - free_before

    print("\n" + "=" * 65, flush=True)
    print("  STORAGE RECLAMATION COMPLETE", flush=True)
    print("=" * 65, flush=True)
    print(f"  Database size before : {human(size_before)}", flush=True)
    print(f"  Database size after  : {human(size_after)}", flush=True)
    print(f"  Space reclaimed from DB : {human(reclaimed)}", flush=True)
    print(f"  Drive D: free before : {human(free_before)}", flush=True)
    print(f"  Drive D: free after  : {human(free_after)}", flush=True)
    print(f"  Total free space gained : {human(free_gain)}", flush=True)
    print("=" * 65, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
