"""Incrementally sync journaled organism snapshots to private GCS.

The update-aware path requires a separately verified baseline checkpoint,
uses the SQLite change journal to find inserts/updates/deletes, and advances
its GCS checkpoint only after immutable blobs and the index are read-back verified.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import os
import sqlite3
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serverless.hybrid.market_store import MarketStore
from serverless.hybrid.smart_storage import SmartStorage
from serverless.hybrid.storage_policy import local_flag

SNAPSHOT_TABLE = "organism_snapshots"
CHANGE_LOG_TABLE = "_cloud_change_log"
MARKET_PREFIX = os.getenv("HYBRID_MARKET_PREFIX", "database/market").strip("/")
SYNC_STATE_KEY = f"{MARKET_PREFIX}/organism_snapshots/_sync_state.json"
SYNC_STATE_FORMAT = 1
MAX_PENDING_SNAPSHOT_EVENTS = 100_000


def _missing_object(exc: Exception) -> bool:
    response = getattr(exc, "response", None)
    if getattr(exc, "code", None) == 404:
        return True
    if isinstance(response, dict):
        return response.get("Error", {}).get("Code") in {
            "NoSuchKey", "404", "NotFound",
        }
    return type(exc).__name__ in {"NotFound", "NoSuchKey"}


def read_sync_state(store: MarketStore) -> tuple[dict | None, int]:
    """Return the dedicated snapshot checkpoint and its GCS generation."""
    try:
        response = store.storage.client.get_object(
            Bucket=store.storage.bucket, Key=SYNC_STATE_KEY
        )
    except Exception as exc:  # noqa: BLE001
        if _missing_object(exc):
            return None, 0
        raise
    import json
    value = json.loads(response["Body"].read().decode("utf-8"))
    if value.get("format") != SYNC_STATE_FORMAT:
        raise RuntimeError("snapshot sync checkpoint has an unsupported format")
    watermark = value.get("high_watermark")
    if not isinstance(watermark, int) or watermark < 0:
        raise RuntimeError("snapshot sync checkpoint has an invalid watermark")
    index_generation = value.get("index_generation")
    if index_generation is not None and (
        not isinstance(index_generation, int) or index_generation < 0
    ):
        raise RuntimeError("snapshot sync checkpoint has an invalid index generation")
    return value, int(response["Generation"])


def write_sync_state(store: MarketStore, watermark: int, generation: int,
                     *, index_generation: int | None = None) -> int:
    """Compare-and-swap the dedicated snapshot checkpoint in GCS."""
    import json
    current, current_generation = read_sync_state(store)
    current_watermark = int(current["high_watermark"]) if current else 0
    if int(current_generation) != int(generation):
        raise RuntimeError("snapshot checkpoint changed before compare-and-swap")
    if int(watermark) < current_watermark:
        raise RuntimeError("snapshot checkpoint watermark must never move backwards")
    if index_generation is not None and int(index_generation) < 0:
        raise ValueError("snapshot index generation must be non-negative")
    payload_state = {
        "format": SYNC_STATE_FORMAT,
        "high_watermark": int(watermark),
    }
    pointer = index_generation
    if pointer is None and current is not None:
        pointer = current.get("index_generation")
    if pointer is not None:
        payload_state["index_generation"] = int(pointer)
    payload = json.dumps(payload_state, separators=(",", ":"), sort_keys=True).encode("utf-8")
    response = store.storage.client.put_object(
        Bucket=store.storage.bucket,
        Key=SYNC_STATE_KEY,
        Body=payload,
        ContentType="application/json",
        IfGenerationMatch=int(generation),
    )
    return int(response["Generation"])


def checkpoint_baseline(
    store: MarketStore, *, high_watermark: int = 0, retries: int = 5
) -> dict[str, Any]:
    """Register or update a baseline checkpoint in GCS for organism_snapshots."""
    if int(high_watermark) < 0:
        raise ValueError("high_watermark must be non-negative")
    for attempt in range(1, max(1, int(retries)) + 1):
        state, generation = read_sync_state(store)
        if (
            state is not None
            and state.get("index_generation") is not None
            and int(high_watermark) != int(state["high_watermark"])
        ):
            raise RuntimeError(
                "cannot move a digest-bound snapshot baseline without verifying a replacement index"
            )
        try:
            new_generation = write_sync_state(store, int(high_watermark), generation)
            return {
                "format": SYNC_STATE_FORMAT,
                "high_watermark": int(high_watermark),
                "generation": new_generation,
                "previous_watermark": state.get("high_watermark") if state else None,
            }
        except Exception as exc:  # noqa: BLE001
            if getattr(exc, "code", None) != 412 or attempt >= max(1, int(retries)):
                raise
    raise RuntimeError("could not commit snapshot baseline checkpoint after retries")


def snapshot_status(
    db_path: Path, store: MarketStore | None = None
) -> dict[str, Any]:
    """Inspect local SQLite snapshot and change journal counts alongside remote checkpoint."""
    import json
    stat: dict[str, Any] = {
        "sqlite_path": str(db_path),
        "local_snapshots_exist": False,
        "local_rows": 0,
        "local_max_ts": None,
        "journal_installed": False,
        "journal_total_changes": 0,
        "journal_max_change_id": 0,
        "remote_watermark": None,
        "remote_generation": None,
        "pending_journal_changes": 0,
    }
    if Path(db_path).exists():
        uri = f"file:{Path(db_path).resolve().as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=10)
        conn.row_factory = sqlite3.Row
        try:
            has_table = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (SNAPSHOT_TABLE,)
            ).fetchone()
            if has_table:
                stat["local_snapshots_exist"] = True
                row = conn.execute("SELECT COUNT(*), MAX(ts) FROM organism_snapshots").fetchone()
                if row:
                    stat["local_rows"] = int(row[0] or 0)
                    stat["local_max_ts"] = float(row[1]) if row[1] is not None else None

            has_journal = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (CHANGE_LOG_TABLE,)
            ).fetchone()
            if has_journal:
                stat["journal_installed"] = True
                j_row = conn.execute(
                    f"SELECT COUNT(*), MAX(change_id) FROM {CHANGE_LOG_TABLE} WHERE table_name=?",
                    (SNAPSHOT_TABLE,),
                ).fetchone()
                if j_row:
                    stat["journal_total_changes"] = int(j_row[0] or 0)
                    stat["journal_max_change_id"] = int(j_row[1] or 0)
        finally:
            conn.close()

    if store is not None:
        try:
            state, generation = read_sync_state(store)
            if state:
                stat["remote_watermark"] = int(state.get("high_watermark", 0))
                stat["remote_generation"] = int(generation)
                stat["pending_journal_changes"] = max(0, stat["journal_max_change_id"] - stat["remote_watermark"])
            else:
                stat["remote_watermark"] = None
                stat["remote_generation"] = 0
                stat["pending_journal_changes"] = stat["journal_max_change_id"]
        except Exception as exc:
            stat["remote_error"] = str(exc)
    else:
        stat["cloud_status"] = "offline_or_not_configured"
        stat["pending_journal_changes"] = stat["journal_max_change_id"]

    return stat


def _read_changed_rows(db_path: Path, after_change_id: int, row_limit: int,
                       byte_limit: int) -> tuple[list[dict], int]:
    """Read a bounded, consistent view without splitting a snapshot key's history.

    All pending journal keys are inspected in the same SQLite read snapshot so a
    row/byte cap cannot advance the checkpoint past only part of an ordered
    delete/reinsert or update sequence. No cloud writes happen in this function.
    """
    import json
    uri = f"file:{db_path.as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("BEGIN")
        exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
            (CHANGE_LOG_TABLE,),
        ).fetchone()
        if not exists:
            raise RuntimeError(
                "snapshot change journal is not installed; refusing incremental sync"
            )
        events = conn.execute(
            f"SELECT change_id, pk_json, operation FROM {CHANGE_LOG_TABLE} "
            "WHERE table_name=? AND change_id>? ORDER BY change_id LIMIT ?",
            (SNAPSHOT_TABLE, int(after_change_id), MAX_PENDING_SNAPSHOT_EVENTS + 1),
        ).fetchall()
        if len(events) > MAX_PENDING_SNAPSHOT_EVENTS:
            raise RuntimeError(
                "snapshot journal exceeds the planning safety ceiling; refusing sync"
            )
        if not events:
            return [], int(after_change_id)

        parsed: list[dict] = []
        seen_ids: set[int] = set()
        for event in events:
            change_id = int(event["change_id"])
            operation = str(event["operation"])
            if change_id in seen_ids:
                raise RuntimeError("snapshot journal contains duplicate change IDs")
            seen_ids.add(change_id)
            if operation not in {"upsert", "delete"}:
                raise RuntimeError(f"snapshot journal has unsupported operation: {operation!r}")
            try:
                pk = json.loads(event["pk_json"])
                stamp = float(pk["ts"]) if isinstance(pk, dict) and set(pk) == {"ts"} else math.nan
            except (TypeError, ValueError, KeyError, json.JSONDecodeError):
                stamp = math.nan
            if not math.isfinite(stamp):
                raise RuntimeError("snapshot journal entry has an invalid primary key")
            parsed.append({"change_id": change_id, "ts": stamp, "operation": operation})

        # Float JSON round-trips can differ by a few microseconds. Treat nearby
        # keys as potentially identical for boundary safety, but fail closed if
        # two distinct values are close enough that their identity is ambiguous.
        stamps = sorted({item["ts"] for item in parsed})
        for left, right in zip(stamps, stamps[1:]):
            if right - left <= 1e-5 and right != left:
                raise RuntimeError("snapshot journal contains ambiguous near-equal timestamp keys")

        cap = min(len(parsed), int(row_limit))
        if cap <= 0:
            return [], int(after_change_id)
        # If a key occurs on both sides of a tentative boundary, move the
        # boundary back to its first event; the sequence will be replayed whole.
        def keep_complete_prefix(limit: int) -> int:
            while limit > 0:
                prefix_keys = {item["ts"] for item in parsed[:limit]}
                crossing = [i for i in range(limit, len(parsed)) if parsed[i]["ts"] in prefix_keys]
                if not crossing:
                    return limit
                first_crossing_key = parsed[crossing[0]]["ts"]
                limit = next(i for i, item in enumerate(parsed) if item["ts"] == first_crossing_key)
            return 0

        cap = keep_complete_prefix(cap)
        if cap == 0:
            return [], int(after_change_id)

        # Resolve each selected key against the same read transaction. The
        # latest operation wins; a missing row is valid only for an explicit delete.
        latest: dict[float, dict] = {}
        for event in parsed[:cap]:
            latest[event["ts"]] = event
        changed_by_key: list[dict] = []
        for stamp, event in latest.items():
            matches = conn.execute(
                "SELECT rowid AS _rowid, ts, payload FROM organism_snapshots "
                "WHERE ts BETWEEN ? AND ? ORDER BY ABS(ts-?) LIMIT 2",
                (stamp - 1e-5, stamp + 1e-5, stamp),
            ).fetchall()
            if len(matches) > 1:
                raise RuntimeError("snapshot journal key does not resolve to one local row")
            value = dict(matches[0]) if matches else None
            if event["operation"] == "upsert" and value is None:
                raise RuntimeError("snapshot upsert has no matching local row; refusing sync")
            if event["operation"] == "delete" and value is not None:
                raise RuntimeError("snapshot delete still has a local row; refusing sync")
            size = 0
            if value is not None:
                payload = value.get("payload") or ""
                size = len(payload.encode("utf-8")) if isinstance(payload, str) else len(payload)
            changed_by_key.append({
                "change_id": event["change_id"], "ts": stamp,
                "operation": event["operation"], "row": value,
                "payload_size": size,
            })
        changed_by_key.sort(key=lambda item: item["change_id"])

        # Apply the byte cap to complete key histories too. If trimming the
        # final event would split a key, move back before that key's first event.
        total_bytes = 0
        accepted_events = 0
        for item in changed_by_key:
            if accepted_events and total_bytes + item["payload_size"] > int(byte_limit):
                first_for_key = next(
                    i for i, event in enumerate(parsed[:cap])
                    if event["ts"] == item["ts"]
                )
                cap = keep_complete_prefix(first_for_key)
                if cap == 0:
                    return [], int(after_change_id)
                return _read_changed_rows(db_path, after_change_id, cap, 2**63 - 1)
            total_bytes += item["payload_size"]
            accepted_events += 1
        return changed_by_key, max(item["change_id"] for item in parsed[:cap])
    finally:
        try:
            conn.rollback()
        except sqlite3.Error:
            pass
        conn.close()


def _validated_index(entries: list[dict]) -> dict[str, dict]:
    """Reject ambiguous remote index state before any snapshot blob is written."""
    by_id: dict[str, dict] = {}
    by_ts: list[tuple[float, str]] = []
    for item in entries:
        ident = str(item.get("id", ""))
        try:
            stamp = float(item["ts"])
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError("snapshot index contains an invalid entry") from exc
        if not ident or not math.isfinite(stamp):
            raise RuntimeError("snapshot index contains an invalid entry")
        digest = item.get("blob_sha256")
        if digest is not None and (
            not isinstance(digest, str) or len(digest) != 64
            or any(ch not in "0123456789abcdef" for ch in digest)
        ):
            raise RuntimeError("snapshot index contains an invalid content digest")
        for field in ("bytes", "raw_bytes"):
            value = item.get(field)
            if value is None:
                if digest is not None:
                    raise RuntimeError(
                        "content-addressed snapshot index entry is missing byte sizes"
                    )
                continue
            if type(value) is not int or value < 0:
                raise RuntimeError("snapshot index contains an invalid byte size")
        if ident in by_id:
            raise RuntimeError("snapshot index contains duplicate blob IDs")
        by_id[ident] = item
        by_ts.append((stamp, ident))
    by_ts.sort()
    for (left, _), (right, _) in zip(by_ts, by_ts[1:]):
        if right - left <= 1e-5:
            raise RuntimeError("snapshot index contains ambiguous near-equal timestamps")
    return by_id


def _canonical_index(entries: list[dict]) -> tuple[tuple, ...]:
    """Normalize Parquet's numeric types and ordering for readback comparison."""
    _validated_index(entries)
    return tuple(sorted((
        str(item["id"]), float(item["ts"]), int(item.get("bytes", 0)),
        int(item.get("raw_bytes", 0)), item.get("blob_sha256"),
    ) for item in entries))


def _batch_is_indexed(entries: list[dict], changes: list[dict]) -> bool:
    """Check the precise effects of a batch against a read-back index."""
    _validated_index(entries)
    for change in changes:
        stamp = float(change["ts"])
        matching = [item for item in entries if abs(float(item["ts"]) - stamp) <= 1e-5]
        if change["operation"] == "delete":
            if matching:
                return False
            continue
        row = change["row"]
        digest = change.get("blob_sha256")
        if row is None or digest is None or len(matching) != 1:
            return False
        expected_id = str(int(row["_rowid"]))
        item = matching[0]
        if str(item["id"]) != expected_id or item.get("blob_sha256") != digest:
            return False
    return True


def sync_changes(store: MarketStore, db_path: Path, *, dry_run: bool = False,
                 max_rows: int = 1_000, batch_bytes: int = 16 * 1024 * 1024,
                 retries: int = 5) -> dict:
    """Apply journaled snapshot inserts, updates and deletes after a verified baseline.

    This path deliberately refuses to infer a baseline from row counts. An
    operator must establish the checkpoint only after verifying a consistent
    full snapshot. Immutable blobs and the CAS-protected index are read back
    before checkpointing. Any generation mismatch stops before journal pruning.
    """
    state, state_generation = read_sync_state(store)
    if state is None:
        raise RuntimeError(
            "no verified snapshot baseline checkpoint exists; establish a consistent "
            "baseline before incremental sync"
        )
    after = int(state["high_watermark"])
    entries, index_generation = store.read_blob_index_versioned(SNAPSHOT_TABLE)
    _validated_index(entries)
    pointer = state.get("index_generation")
    if pointer is not None and int(pointer) != int(index_generation):
        raise RuntimeError(
            "snapshot checkpoint index generation differs from the current index; reconcile first"
        )
    changes, high = _read_changed_rows(
        db_path, after, int(max_rows), int(batch_bytes)
    )
    if not changes:
        return {"changes": 0, "high_watermark": after, "dry_run": dry_run}
    if dry_run:
        return {
            "changes": len(changes), "high_watermark": high,
            "pending_payload_bytes": sum(
                (len((item["row"].get("payload") or "").encode("utf-8"))
                 if item["row"] is not None and isinstance(item["row"].get("payload"), str)
                 else len(item["row"].get("payload") or b"")
                 if item["row"] is not None else 0)
                for item in changes
            ),
            "dry_run": True,
        }

    if not getattr(store.storage.client, "is_gcs", False):
        raise RuntimeError("snapshot change sync requires GCS generation preconditions")

    written = payload_bytes = 0
    merged: list[dict] = []
    for attempt in range(1, max(1, int(retries)) + 1):
        by_id = _validated_index(entries)
        written = payload_bytes = 0
        for change in changes:
            stamp = float(change["ts"])
            row = change["row"]
            existing_ids = [
                ident for ident, item in by_id.items()
                if abs(float(item["ts"]) - stamp) <= 1e-5
            ]
            if len(existing_ids) > 1:
                raise RuntimeError("multiple cloud index entries match one snapshot key")
            for ident in existing_ids:
                by_id.pop(ident, None)
            if change["operation"] == "delete":
                if row is not None:
                    raise RuntimeError("snapshot delete changed after preflight; refusing sync")
                # Keep unreachable old blobs as harmless orphans; deletion of
                # remote source objects is a separate, explicitly reviewed step.
                continue
            if change["operation"] != "upsert" or row is None:
                raise RuntimeError("snapshot batch failed operation/payload preflight")
            ident = str(int(row["_rowid"]))
            collision = by_id.get(ident)
            if collision is not None and abs(float(collision["ts"]) - stamp) > 1e-5:
                raise RuntimeError("snapshot row ID collides with a different cloud timestamp")
            payload = row.get("payload") or ""
            compressed_bytes, digest = store.write_blob_immutable(SNAPSHOT_TABLE, payload)
            raw = payload.encode("utf-8") if isinstance(payload, str) else payload
            by_id[ident] = {
                "id": ident, "ts": float(row["ts"]),
                "bytes": int(compressed_bytes), "raw_bytes": len(raw),
                "blob_sha256": digest,
            }
            change["blob_sha256"] = digest
            written += 1
            payload_bytes += int(compressed_bytes)
        merged = sorted(
            by_id.values(), key=lambda item: (float(item["ts"]), str(item["id"]))
        )
        try:
            store.write_blob_index(
                SNAPSHOT_TABLE, merged, expected_generation=index_generation
            )
            readback, published_index_generation = store.read_blob_index_versioned(
                SNAPSHOT_TABLE
            )
            if (
                int(published_index_generation) <= int(index_generation)
                or _canonical_index(readback) != _canonical_index(merged)
            ):
                raise RuntimeError("snapshot index readback did not match the committed batch")
            break
        except Exception as exc:  # noqa: BLE001
            if getattr(exc, "code", None) != 412 or attempt >= max(1, int(retries)):
                raise
            entries, index_generation = store.read_blob_index_versioned(SNAPSHOT_TABLE)
            _validated_index(entries)

    try:
        new_state_generation = write_sync_state(
            store, high, state_generation,
            index_generation=published_index_generation,
        )
    except Exception as exc:  # noqa: BLE001
        if getattr(exc, "code", None) != 412:
            raise
        committed, committed_generation = read_sync_state(store)
        if committed is None or int(committed["high_watermark"]) < high:
            raise RuntimeError(
                "snapshot index was updated but checkpoint CAS could not prove this exact batch; "
                "reconcile index and checkpoint before retrying"
            ) from exc
        current_index, current_index_generation = store.read_blob_index_versioned(SNAPSHOT_TABLE)
        if (
            committed.get("index_generation") is None
            or int(committed["index_generation"]) != int(current_index_generation)
            or not _batch_is_indexed(current_index, changes)
        ):
            raise RuntimeError(
                "concurrent checkpoint/index state does not prove this batch; reconcile before retrying"
            ) from exc
        new_state_generation = committed_generation

    # Read back both pointers after the checkpoint CAS. If a competing writer
    # replaced the index between its own CAS and this checkpoint write, stop
    # before pruning the local journal; the checkpoint will fail closed next run.
    committed, committed_generation = read_sync_state(store)
    current_index, current_index_generation = store.read_blob_index_versioned(SNAPSHOT_TABLE)
    if (
        committed is None
        or int(committed["high_watermark"]) < high
        or int(committed.get("index_generation", -1)) != int(current_index_generation)
        or int(current_index_generation) != int(published_index_generation)
        or not _batch_is_indexed(current_index, changes)
    ):
        raise RuntimeError(
            "snapshot checkpoint/index readback failed; local journal retained for reconciliation"
        )
    new_state_generation = committed_generation

    # Retain uncommitted/future events. The dedicated checkpoint is committed
    # only after the remote index; pruning is therefore safe to retry.
    conn = sqlite3.connect(db_path, timeout=30)
    try:
        conn.execute("BEGIN IMMEDIATE")
        cur = conn.execute(
            f"DELETE FROM {CHANGE_LOG_TABLE} WHERE table_name=? AND change_id<=?",
            (SNAPSHOT_TABLE, high),
        )
        pruned = int(cur.rowcount or 0)
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
    return {
        "changes": len(changes), "payloads_written": written,
        "compressed_bytes_written": payload_bytes,
        "index_entries": len(merged), "high_watermark": high,
        "state_generation": new_state_generation, "pruned_events": pruned,
        "dry_run": False,
    }


def sync(store: MarketStore, db_path: Path, *, dry_run: bool = False,
         max_rows: int = 1_000, batch_bytes: int = 16 * 1024 * 1024,
         cas_retries: int = 5) -> dict:
    """Use the update-aware path; the old append-only algorithm is unsafe for ongoing sync."""
    return sync_changes(
        store, db_path, dry_run=dry_run, max_rows=max_rows,
        batch_bytes=batch_bytes, retries=cas_retries,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sqlite", default=os.getenv(
        "TRADING_DB_PATH", str(ROOT / "storage" / "trading_cache.db")
    ))
    parser.add_argument("--sync", action="store_true",
                        help="sync journaled snapshot changes; requires a verified baseline checkpoint")
    parser.add_argument("--status", action="store_true", default=False,
                        help="show snapshot sync status and pending journal entries without mutating state")
    parser.add_argument("--checkpoint-baseline", nargs="?", const=0, type=int, default=None,
                        metavar="WATERMARK",
                        help="register or update the snapshot baseline checkpoint with given watermark (default: 0)")
    parser.add_argument("--max-rows", type=int, default=10_000,
                        help="cap rows per run; repeat to drain a larger backlog")
    parser.add_argument("--batch-bytes", type=int, default=16 * 1024 * 1024,
                        help="cap uncompressed payload memory per run (default 16 MiB)")
    args = parser.parse_args()

    sqlite_path = Path(args.sqlite)
    provider = os.getenv("HYBRID_STORAGE_PROVIDER", "").strip().lower()
    bucket = os.getenv("HYBRID_BUCKET", "").strip()

    if args.status:
        store = None
        if provider == "gcs" and bucket:
            try:
                store = MarketStore(SmartStorage())
            except Exception:
                store = None
        st = snapshot_status(sqlite_path, store)
        import json
        print(json.dumps(st, indent=2))
        return 0

    if args.checkpoint_baseline is not None:
        if provider != "gcs":
            parser.error("set HYBRID_STORAGE_PROVIDER=gcs before checkpointing")
        if not bucket:
            parser.error("set HYBRID_BUCKET to the private archive bucket before checkpointing")
        store = MarketStore(SmartStorage())
        res = checkpoint_baseline(store, high_watermark=args.checkpoint_baseline)
        import json
        print(json.dumps(res, indent=2))
        return 0

    if args.sync:
        if provider != "gcs":
            parser.error("set HYBRID_STORAGE_PROVIDER=gcs")
        if not bucket:
            parser.error("set HYBRID_BUCKET to the private archive bucket")
        if not local_flag(args.sqlite, "hybrid_cloud_sync_enabled"):
            parser.error("enable Cloud sync in the app's Storage Settings before uploading")
        if args.max_rows <= 0 or args.batch_bytes <= 0:
            parser.error("--max-rows and --batch-bytes must be greater than zero")
        store = MarketStore(SmartStorage())
        result = sync(store, sqlite_path, dry_run=False, max_rows=args.max_rows, batch_bytes=args.batch_bytes)
        print(result)
        return 0

    # Default is read-only dry run
    if provider == "gcs" and bucket:
        store = MarketStore(SmartStorage())
        result = sync(store, sqlite_path, dry_run=True, max_rows=args.max_rows, batch_bytes=args.batch_bytes)
        print(result)
    else:
        st = snapshot_status(sqlite_path, None)
        print(f"OFFLINE DRY RUN: organism_snapshots rows={st['local_rows']:,}, "
              f"journal entries={st['journal_total_changes']:,} (max change_id={st['journal_max_change_id']:,}).")
        print("To upload, set HYBRID_STORAGE_PROVIDER=gcs, HYBRID_BUCKET, enable Cloud sync, and pass --sync.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
