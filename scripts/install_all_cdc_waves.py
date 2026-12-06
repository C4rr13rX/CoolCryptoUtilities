"""Progressively install CDC triggers across Waves 2 through 6 on storage/trading_cache.db."""
from __future__ import annotations

import json
import sqlite3
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serverless.hybrid.sqlite_change_capture import (
    STAGED_WAVES,
    capture_status,
    install,
    table_schema,
)

DB_PATH = ROOT / "storage" / "trading_cache.db"


def main():
    print(f"Connecting to live database at {DB_PATH}...")
    conn = sqlite3.connect(str(DB_PATH), timeout=30)
    try:
        conn.execute("PRAGMA busy_timeout=30000")
        initial_status = capture_status(conn)
        print(f"Initial coverage: {initial_status['fully_covered_count']}/{initial_status['total_tables']} tables.")

        waves_to_run = [
            ("Wave 2", "wave2_research_discovery"),
            ("Wave 3", "wave3_branddozer_delegation"),
            ("Wave 4", "wave4_market_timeseries"),
            ("Wave 5", "wave5_reference_scaffolding"),
            ("Wave 6", "wave6_system_scaffolding"),
        ]

        for label, wave_key in waves_to_run:
            wave_tables = set(STAGED_WAVES[wave_key])
            available = {t["name"] for t in table_schema(conn)}
            target_tables = wave_tables & available
            print(f"Installing {label} ({wave_key}): {len(target_tables)} tables...")
            
            # Install with retry and backoff in case of active concurrent writer
            max_retries = 10
            for attempt in range(1, max_retries + 1):
                try:
                    conn.execute("PRAGMA busy_timeout=60000")
                    res = install(conn, target_tables)
                    print(f"  Installed {res['tables']} tables ({res['triggers']} triggers).")
                    break
                except sqlite3.OperationalError as exc:
                    if "database is locked" in str(exc) or "busy" in str(exc):
                        if attempt == max_retries:
                            raise
                        print(f"  Writer active, retrying in {attempt * 1.5:.1f}s (attempt {attempt}/{max_retries})...")
                        time.sleep(attempt * 1.5)
                    else:
                        raise

            status = capture_status(conn)
            print(f"  Current coverage: {status['fully_covered_count']}/{status['total_tables']} tables.")
            time.sleep(1)

        final_status = capture_status(conn)
        print("=" * 64)
        print(f"Final coverage: {final_status['fully_covered_count']}/{final_status['total_tables']} tables fully covered.")
        print(f"Journal rows currently captured: {final_status['journal_row_count']}")
        print(f"Uncovered tables: {len(final_status['uncovered_tables'])}")
        print("=" * 64)
        if final_status["uncovered_tables"]:
            print("Remaining uncovered:", final_status["uncovered_tables"])
    finally:
        conn.close()


if __name__ == "__main__":
    main()
