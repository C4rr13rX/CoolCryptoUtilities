#!/usr/bin/env python3
"""
Prove the migration is complete before anything is deleted.

Deleting source data is irreversible, so this checks the copy directly rather
than trusting that the migration reported success.  For every migrated table it
compares S3 against SQLite on:

* row counts, per partition (not just per table -- a table total can match
  while individual months are wrong);
* a content sample, so a partition of the right size but wrong data fails;
* blob presence and byte-identity for the snapshot payloads.

Exits non-zero if anything is missing.  ``cleanup_source.py`` refuses to run
unless this passes.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "web")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from serverless.hybrid.market_store import (  # noqa: E402
    BLOB_TABLES,
    PARTITIONED_TABLES,
    MarketStore,
    month_of,
)
from serverless.hybrid.smart_storage import BASE_PREFIX, SmartStorage  # noqa: E402

# Tables moved by migrate_to_s3.py (per-account application data).
APP_TABLES = [
    "securevault_securesetting",
    "branddozer_brandproject",
    "branddozer_deliveryproject",
    "branddozer_sprint",
    "branddozer_sprintitem",
    "branddozer_backlogitem",
    "branddozer_backgroundjob",
    "branddozer_deliveryrun",
    "branddozer_deliverysession",
    "branddozer_deliveryartifact",
    "branddozer_researchpaper",
    "branddozer_researchpaperrevision",
    "branddozer_researchclaim",
    "branddozer_researchsource",
]

problems: list[str] = []
checks = 0


def ok(label: str, condition: bool, detail: str = "") -> bool:
    global checks
    checks += 1
    if not condition:
        problems.append(f"{label}: {detail}")
        print(f"  [FAIL] {label} -- {detail}")
        return False
    print(f"  [ok]   {label}" + (f" ({detail})" if detail else ""))
    return True


def verify_partitioned(store: MarketStore, conn: sqlite3.Connection,
                       sample: int, allow_active_month_drift: bool = False) -> None:
    for table, ts_col in PARTITIONED_TABLES.items():
        total = conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
        if not total:
            continue

        manifest = store.read_manifest(table)
        by_month = Counter()
        for (ts,) in conn.execute(f'SELECT "{ts_col}" FROM "{table}"'):
            if ts is not None:
                by_month[month_of(float(ts))] += 1

        s3_months = {p["key"]: p["rows"] for p in manifest["partitions"]}
        missing = set(by_month) - set(s3_months)
        ok(f"{table}: all months present", not missing,
           f"missing {sorted(missing)}")

        current_month = month_of(time.time())
        closed_bad = [f"{m}: gcs={s3_months.get(m)} src={n}"
                      for m, n in by_month.items()
                      if m != current_month and s3_months.get(m) != n]
        current_ok = True
        current_note = ""
        if allow_active_month_drift and current_month in by_month:
            gcs_rows = s3_months.get(current_month)
            source_rows = by_month[current_month]
            current_ok = gcs_rows is not None and gcs_rows <= source_rows
            current_note = (f"; active {current_month}: snapshot={gcs_rows}, "
                            f"live={source_rows} (newer live rows may remain local)")
        else:
            closed_bad.extend(
                f"{m}: gcs={s3_months.get(m)} src={n}"
                for m, n in by_month.items()
                if m == current_month and s3_months.get(m) != n
            )
        ok(f"{table}: partition row counts verified",
           not closed_bad and current_ok,
           ("; ".join(closed_bad)[:180] if closed_bad else "closed months match")
           + current_note)

        # Counts can match while the bytes are wrong, so read one partition
        # back and compare actual field values against the source row.
        if sample and by_month:
            month = max(by_month)
            descriptor = next((p for p in manifest["partitions"]
                               if p["key"] == month), None)
            rows = store.read_partition(table, month)
            checked = mismatched = 0
            ts_col = PARTITIONED_TABLES[table]
            lower = dt.datetime.strptime(month, "%Y-%m").replace(
                tzinfo=dt.timezone.utc).timestamp()
            month_start = dt.datetime.strptime(month, "%Y-%m").replace(
                tzinfo=dt.timezone.utc)
            upper_dt = (month_start.replace(year=month_start.year + 1, month=1)
                        if month_start.month == 12
                        else month_start.replace(month=month_start.month + 1))
            upper = upper_dt.timestamp()
            max_snapshot_ts = float((descriptor or {}).get("max_ts", upper))
            cur = conn.execute(
                f'SELECT * FROM "{table}" WHERE "{ts_col}" >= ? '
                f'AND "{ts_col}" <= ? ORDER BY "{ts_col}" LIMIT ?',
                (lower, max_snapshot_ts, sample),
            )
            cols = [d[0] for d in cur.description]
            source_rows = [dict(zip(cols, raw)) for raw in cur.fetchall()]
            for source_row, cloud_row in zip(source_rows, rows[:sample]):
                for key, value in source_row.items():
                    got = cloud_row.get(key)
                    if isinstance(value, float) and isinstance(got, (int, float)):
                        if abs(value - float(got)) > 1e-9:
                            mismatched += 1
                            break
                    elif value is not None and str(value) != str(got):
                        mismatched += 1
                        break
                checked += 1
            if checked != min(sample, len(source_rows), len(rows)):
                mismatched += 1
            ok(f"{table}: sampled values identical", checked > 0 and mismatched == 0,
               f"{mismatched}/{checked} differ")


def verify_blobs(store: MarketStore, conn: sqlite3.Connection,
                 sample: int) -> None:
    for table, ts_col in BLOB_TABLES.items():
        total = conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
        if not total:
            continue
        index = store.read_blob_index(table)
        index_by_id: dict[str, dict] = {}
        duplicates = 0
        for entry in index:
            ident = str(entry.get("id", ""))
            if not ident or ident in index_by_id:
                duplicates += 1
            else:
                index_by_id[ident] = entry
        ok(f"{table}: remote index IDs unique", duplicates == 0,
           f"{duplicates} duplicate/empty IDs")

        columns = {row[1] for row in conn.execute(f'PRAGMA table_info("{table}")')}
        id_expr = '"id"' if "id" in columns else "rowid"
        indexed = missing = timestamp_mismatch = 0
        cursor = conn.execute(
            f'SELECT rowid, {id_expr}, "{ts_col}" FROM "{table}" ORDER BY rowid'
        )
        for rowid, source_id, source_ts in cursor:
            ident = str(source_id if source_id is not None else rowid)
            entry = index_by_id.get(ident)
            if entry is None:
                missing += 1
                continue
            indexed += 1
            try:
                if abs(float(entry["ts"]) - float(source_ts)) > 1e-5:
                    timestamp_mismatch += 1
            except (KeyError, TypeError, ValueError):
                timestamp_mismatch += 1
        extras = max(0, len(index_by_id) - indexed)
        ok(f"{table}: index covers every source row", missing == 0 and extras == 0,
           f"source={total:,} indexed={indexed:,} missing={missing:,} extra={extras:,}")
        ok(f"{table}: source timestamps match index", timestamp_mismatch == 0,
           f"{timestamp_mismatch} differ beyond 10 microseconds")

        # Sample payload identity through the index's content digest when
        # present; old index entries intentionally retain the legacy ID path.
        select_id = f', {id_expr}' if id_expr != "rowid" else ""
        rows = conn.execute(
            f'SELECT rowid{select_id}, "{ts_col}", payload FROM "{table}" '
            'ORDER BY rowid LIMIT ?', (sample,)
        ).fetchall()
        bad = 0
        for row in rows:
            rowid = row[0]
            offset = 1
            ident = str(row[offset] if id_expr != "rowid" and row[offset] is not None else rowid)
            if id_expr != "rowid":
                offset += 1
            source_ts, payload = row[offset], row[offset + 1]
            entry = index_by_id.get(ident)
            try:
                got = store.read_blob(
                    table, ident,
                    sha256=(entry or {}).get("blob_sha256"),
                ) if entry else None
                matches_timestamp = entry is not None and abs(
                    float(entry["ts"]) - float(source_ts)
                ) <= 1e-5
                if got != json.loads(payload) or not matches_timestamp:
                    bad += 1
            except (KeyError, TypeError, ValueError, RuntimeError, json.JSONDecodeError):
                bad += 1
        ok(f"{table}: sampled blobs byte-identical", bad == 0,
           f"{bad}/{len(rows)} differ")


def _jsonable(value):
    if isinstance(value, (bytes, bytearray)):
        try:
            return value.decode("utf-8")
        except UnicodeDecodeError:
            import base64

            return {"__b64__": base64.b64encode(value).decode("ascii")}
    return value


def verify_app_tables(storage: SmartStorage, conn: sqlite3.Connection,
                      sample: int = 25) -> None:
    conn.row_factory = sqlite3.Row
    for table in APP_TABLES:
        try:
            total = conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
        except sqlite3.Error:
            continue
        if not total:
            continue
        prefix = f"{BASE_PREFIX}/{table}/"
        pages = storage.client.get_paginator("list_objects_v2")
        object_count = 0
        for page in pages.paginate(Bucket=storage.bucket, Prefix=prefix):
            for item in page.get("Contents", []):
                name = item.get("Key", "")[len(prefix):]
                if "/" not in name and name.endswith(".json") and name != "_keys.json":
                    object_count += 1
        ok(f"{table}: row count matches", object_count == total,
           f"gcs={object_count} src={total}")
        mismatched = 0
        checked = 0
        for raw in conn.execute(f'SELECT * FROM "{table}" LIMIT ?', (sample,)):
            expected = {k: _jsonable(v) for k, v in dict(raw).items()}
            ident = expected.get("id")
            actual = storage.get_row(table, ident) if ident is not None else None
            if actual != expected:
                mismatched += 1
            checked += 1
        ok(f"{table}: sampled row contents match", mismatched == 0,
           f"{mismatched}/{checked} differ")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sqlite", default=str(ROOT / "storage" / "trading_cache.db"))
    ap.add_argument("--bucket", default=os.getenv("HYBRID_BUCKET", "coolcrypto-hybrid"))
    ap.add_argument("--endpoint",
                    default=os.getenv("AWS_S3_ENDPOINT_URL", "http://localhost:9000"))
    ap.add_argument("--sample", type=int, default=50,
                    help="rows/blobs to compare byte-for-byte per table")
    ap.add_argument(
        "--app-only", action="store_true",
        help="verify app tables only, avoiding scans of active market-data tables",
    )
    ap.add_argument(
        "--skip-blobs", action="store_true",
        help="skip blob tables intentionally left out of a staged migration",
    )
    ap.add_argument(
        "--allow-active-month-drift", action="store_true",
        help="allow a current-month snapshot to lag active source appends",
    )
    args = ap.parse_args()

    src = Path(args.sqlite)
    if not src.exists():
        print(f"source database not found: {src}")
        return 1

    storage = SmartStorage(bucket=args.bucket, endpoint_url=args.endpoint)
    store = MarketStore(storage)
    conn = sqlite3.connect(f"file:{src}?mode=ro", uri=True)

    print("=" * 62)
    print("  Migration verification (run before deleting anything)")
    print("=" * 62)

    print("\n[1] Application tables")
    verify_app_tables(storage, conn, args.sample)

    if not args.app_only:
        print("\n[2] Partitioned market data")
        verify_partitioned(store, conn, args.sample, args.allow_active_month_drift)

        if not args.skip_blobs:
            print("\n[3] Snapshot blobs")
            verify_blobs(store, conn, args.sample)

    print("\n" + "=" * 62)
    if problems:
        print(f"  {len(problems)} PROBLEM(S) of {checks} checks -- DO NOT DELETE")
        for p in problems:
            print(f"    - {p}")
        print("=" * 62)
        return 1
    if args.app_only:
        print(f"  all {checks} checks passed -- app-table cloud copy is verified; source remains in place")
    else:
        print(f"  all {checks} checks passed -- sampled migration checks passed; source remains in place")
    print("=" * 62)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
