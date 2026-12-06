"""Read and manage persistent hybrid-storage modes, deletion policies, and fail-safe switches."""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Callable

STORAGE_MODE_LOCAL = "local"
STORAGE_MODE_CLOUD = "cloud"
STORAGE_MODE_HYBRID = "hybrid"
VALID_STORAGE_MODES = frozenset({STORAGE_MODE_LOCAL, STORAGE_MODE_CLOUD, STORAGE_MODE_HYBRID})

FLAG_CLOUD_SYNC_ENABLED = "hybrid_cloud_sync_enabled"
FLAG_CLOUD_SNAPSHOT_READS_ENABLED = "hybrid_cloud_snapshot_reads_enabled"
FLAG_RESTORE_DRILL_VERIFIED = "hybrid_restore_drill_verified"
FLAG_DELETE_LOCAL_AFTER_VERIFY = "hybrid_delete_local_after_verify"
FLAG_STORAGE_MODE = "hybrid_storage_mode"

PROTECTED_TABLES = frozenset({
    "sqlite_master",
    "sqlite_sequence",
    "sqlite_stat1",
    "sqlite_stat4",
    "control_flags",
    "django_migrations",
    "django_content_type",
    "auth_user",
    "auth_group",
    "auth_permission",
    "auth_group_permissions",
    "auth_user_groups",
    "auth_user_user_permissions",
    "django_session",
    "django_admin_log",
    "_cloud_change_log",
    "_cloud_change_log_schema",
    "_cloud_replay_table_state",
})


def quote_ident(value: str) -> str:
    escaped = value.replace('"', '""')
    return f'"{escaped}"'


def local_flag(db_path_or_conn: str | Path | sqlite3.Connection, key: str, default: bool = False) -> bool:
    """Read a boolean flag from control_flags safely in read-only mode."""
    if isinstance(db_path_or_conn, sqlite3.Connection):
        table = db_path_or_conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='control_flags'"
        ).fetchone()
        if not table:
            return default
        row = db_path_or_conn.execute(
            "SELECT value FROM control_flags WHERE key=?", (str(key),)
        ).fetchone()
        if not row:
            return default
        return str(row[0]).strip().lower() in {"1", "true", "yes", "on"}

    path = Path(db_path_or_conn)
    uri = f"file:{path.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=10)
    try:
        table = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='control_flags'"
        ).fetchone()
        if not table:
            return default
        row = conn.execute(
            "SELECT value FROM control_flags WHERE key=?", (str(key),)
        ).fetchone()
        if not row:
            return default
        return str(row[0]).strip().lower() in {"1", "true", "yes", "on"}
    finally:
        conn.close()


def set_control_flag(conn: sqlite3.Connection, key: str, value: Any) -> None:
    """Set a control flag in a writable connection transactionally."""
    conn.execute(
        "CREATE TABLE IF NOT EXISTS control_flags ("
        "key TEXT PRIMARY KEY, "
        "value TEXT, "
        "updated INTEGER"
        ")"
    )
    conn.execute(
        """
        INSERT INTO control_flags(key, value, updated)
        VALUES(?, ?, strftime('%s','now'))
        ON CONFLICT(key) DO UPDATE SET
            value=excluded.value,
            updated=excluded.updated
        """,
        (str(key), "" if value is None else str(value)),
    )


def get_storage_mode(db_path_or_conn: str | Path | sqlite3.Connection) -> str:
    """Return the active storage mode: 'local', 'cloud', or 'hybrid' (defaults to 'local')."""
    if isinstance(db_path_or_conn, sqlite3.Connection):
        table = db_path_or_conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='control_flags'"
        ).fetchone()
        if not table:
            return STORAGE_MODE_LOCAL
        row = db_path_or_conn.execute(
            "SELECT value FROM control_flags WHERE key=?", (FLAG_STORAGE_MODE,)
        ).fetchone()
        mode = str(row[0]).strip().lower() if row and row[0] is not None else STORAGE_MODE_LOCAL
        return mode if mode in VALID_STORAGE_MODES else STORAGE_MODE_LOCAL

    path = Path(db_path_or_conn)
    uri = f"file:{path.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=10)
    try:
        table = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='control_flags'"
        ).fetchone()
        if not table:
            return STORAGE_MODE_LOCAL
        row = conn.execute(
            "SELECT value FROM control_flags WHERE key=?", (FLAG_STORAGE_MODE,)
        ).fetchone()
        mode = str(row[0]).strip().lower() if row and row[0] is not None else STORAGE_MODE_LOCAL
        return mode if mode in VALID_STORAGE_MODES else STORAGE_MODE_LOCAL
    finally:
        conn.close()


def can_delete_local_table(
    db_path_or_conn: str | Path | sqlite3.Connection,
    table_name: str,
    *,
    remote_manifest: dict[str, Any] | None = None,
    verification_report: dict[str, Any] | None = None,
) -> tuple[bool, str]:
    """Evaluate whether a local table can be safely deleted or evicted.

    Enforces that:
    1. System tables and control flags are strictly protected.
    2. Cloud sync is enabled (hybrid_cloud_sync_enabled).
    3. Restore drill has passed verification (hybrid_restore_drill_verified).
    4. The user switch delete_local_after_verify is explicitly active.
    5. The storage mode is not 'local'.
    6. A table-specific, complete verification proof matches the immutable remote manifest.
    """
    raw_name = str(table_name or "").strip()
    norm_name = raw_name.lower()
    if not norm_name:
        return False, "Table name cannot be empty."
    if norm_name in PROTECTED_TABLES or norm_name.startswith("sqlite_") or norm_name.startswith("_cloud_"):
        return False, f"Table '{raw_name}' is a protected system table and cannot be evicted."

    # Must have cloud sync enabled
    if not local_flag(db_path_or_conn, FLAG_CLOUD_SYNC_ENABLED):
        return False, "Cloud sync is not enabled (hybrid_cloud_sync_enabled=0)."

    # Must have restore drill verified
    if not local_flag(db_path_or_conn, FLAG_RESTORE_DRILL_VERIFIED):
        return False, "Restore drill has not been verified (hybrid_restore_drill_verified=0)."

    # Must have delete_local_after_verify switch enabled
    if not local_flag(db_path_or_conn, FLAG_DELETE_LOCAL_AFTER_VERIFY):
        return False, "Delete switch is disabled (hybrid_delete_local_after_verify=0)."

    # Must not be in local storage mode
    mode = get_storage_mode(db_path_or_conn)
    if mode == STORAGE_MODE_LOCAL:
        return False, "Storage mode is 'local'; cannot delete local data while operating in local mode."

    # Caller-provided flags/status strings alone are not proof of a safe copy.
    if not isinstance(remote_manifest, dict) or not isinstance(verification_report, dict):
        return False, "Remote manifest and table-specific verification proof are required."

    snapshot_id = str(remote_manifest.get("snapshot_id", "")).strip()
    tables = remote_manifest.get("tables")
    if not snapshot_id or not isinstance(tables, list):
        return False, "Remote archive manifest is missing its snapshot ID or table inventory."
    matches = [
        entry for entry in tables
        if isinstance(entry, dict) and str(entry.get("table", "")).strip().lower() == norm_name
    ]
    if len(matches) != 1:
        return False, f"Table '{raw_name}' must appear exactly once in the remote archive manifest."
    manifest_entry = matches[0]
    try:
        manifest_rows = int(manifest_entry["rows"])
    except (KeyError, TypeError, ValueError):
        return False, f"Remote manifest has no valid row count for table '{raw_name}'."
    manifest_hash = str(manifest_entry.get("content_sha256", "")).lower()
    manifest_schema_hash = str(manifest_entry.get("schema_sha256", "")).lower()
    if manifest_rows < 0 or len(manifest_hash) != 64 or len(manifest_schema_hash) != 64:
        return False, f"Remote manifest has incomplete checksum/schema evidence for table '{raw_name}'."

    status = str(verification_report.get("status", "")).lower()
    if status not in {"ok", "verified", "passed"}:
        return False, f"Remote verification report is not positive (status: {status})."
    if str(verification_report.get("snapshot_id", "")).strip() != snapshot_id:
        return False, "Verification proof does not refer to the manifest snapshot."
    proof_tables = verification_report.get("tables")
    if not isinstance(proof_tables, dict):
        return False, "Verification proof has no table-specific evidence."
    proof = proof_tables.get(raw_name) or proof_tables.get(norm_name)
    if not isinstance(proof, dict):
        return False, f"Verification proof has no entry for table '{raw_name}'."
    if str(proof.get("coverage", "")).lower() != "complete":
        return False, f"Verification proof does not confirm complete capture coverage for '{raw_name}'."
    if str(proof.get("integrity_check", "")).lower() != "ok":
        return False, f"Verification proof does not confirm SQLite integrity for '{raw_name}'."
    source_hash = str(proof.get("source_sha256", "")).lower()
    remote_hash = str(proof.get("remote_sha256", "")).lower()
    schema_hash = str(proof.get("schema_sha256", "")).lower()
    try:
        source_rows = int(proof["source_rows"])
        remote_rows = int(proof["remote_rows"])
    except (KeyError, TypeError, ValueError):
        return False, f"Verification proof has no valid source/remote row counts for '{raw_name}'."
    if not (
        source_rows == remote_rows == manifest_rows
        and source_hash == remote_hash == manifest_hash
        and schema_hash == manifest_schema_hash
    ):
        return False, f"Source, verified remote copy, and manifest do not match for table '{raw_name}'."
    source_watermark = proof.get("source_watermark")
    remote_watermark = proof.get("remote_watermark")
    if source_watermark is None or source_watermark != remote_watermark:
        return False, f"Capture watermarks do not match for table '{raw_name}'."
    try:
        source_watermark = int(source_watermark)
    except (TypeError, ValueError):
        return False, f"Capture watermark is invalid for table '{raw_name}'."

    return True, f"Table '{raw_name}' is eligible for safe local space reclamation."


def cleanup_local_table(
    conn: sqlite3.Connection,
    table_name: str,
    *,
    remote_manifest: dict[str, Any] | None = None,
    verification_report: dict[str, Any] | None = None,
    dry_run: bool = True,
) -> dict[str, Any]:
    """Safely evict one local table through the same atomic batch path."""
    return cleanup_local_tables(
        conn,
        [table_name],
        remote_manifest=remote_manifest,
        verification_report=verification_report,
        dry_run=dry_run,
    )[table_name]


def cleanup_local_tables(
    conn: sqlite3.Connection,
    table_names: list[str],
    *,
    remote_manifest: dict[str, Any] | None = None,
    verification_report: dict[str, Any] | None = None,
    dry_run: bool = True,
) -> dict[str, dict[str, Any]]:
    """Validate and evict a table batch atomically without journaling the eviction.

    The write reservation is acquired before verification so another SQLite
    writer cannot change source rows between proof validation and eviction.
    CDC triggers for only the selected tables are removed transactionally
    while their already-cloud-backed rows are cleared, then recreated before
    commit. This prevents intentional local eviction from becoming a cloud
    DELETE while preserving normal CDC immediately after the transaction.
    """
    names = [str(name).strip() for name in table_names]
    if not names or any(not name for name in names):
        raise ValueError("At least one non-empty table name is required.")
    if len({name.lower() for name in names}) != len(names):
        raise ValueError("A cleanup batch cannot contain duplicate table names.")

    owns_transaction = not conn.in_transaction
    savepoint = "_safe_local_tables_cleanup"
    if owns_transaction:
        conn.execute("BEGIN IMMEDIATE")
    else:
        # A caller may already have opened a deferred transaction. Force its
        # read snapshot to acquire the SQLite writer reservation before any
        # proof is accepted; a stale WAL snapshot fails closed with SQLITE_BUSY.
        journal_exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='_cloud_change_log'"
        ).fetchone()
        if journal_exists:
            conn.execute(
                'UPDATE "_cloud_change_log" SET changed_at=changed_at WHERE 0'
            )
    conn.execute(f"SAVEPOINT {savepoint}")

    def rollback_cleanup() -> None:
        conn.execute(f"ROLLBACK TO SAVEPOINT {savepoint}")
        conn.execute(f"RELEASE SAVEPOINT {savepoint}")
        if owns_transaction:
            conn.rollback()

    try:
        from serverless.hybrid.sqlite_change_capture import (
            capture_status,
            install as install_capture,
            uninstall as uninstall_capture,
        )

        # Validate every static proof before any write. A batch is all-or-none:
        # silently evicting only a prefix would make operator expectations
        # depend on table ordering.
        proofs: dict[str, tuple[dict[str, Any], str, int]] = {}
        for name in names:
            allowed, reason = can_delete_local_table(
                conn, name, remote_manifest=remote_manifest,
                verification_report=verification_report,
            )
            if not allowed:
                raise PermissionError(f"Local cleanup rejected for table '{name}': {reason}")
            proof_tables = verification_report["tables"]
            proof = proof_tables.get(name) or proof_tables.get(name.lower())
            proofs[name] = (proof, reason, int(proof["source_rows"]))

        capture = capture_status(conn)
        if not capture["journal_installed"]:
            raise PermissionError("Change-capture journal is not installed; cleanup refused.")
        missing_coverage = [
            name for name in names if name not in capture["fully_covered_tables"]
        ]
        if missing_coverage:
            raise PermissionError(
                "Change capture is not fully installed for: "
                + ", ".join(missing_coverage) + "; cleanup refused."
            )

        watermark_row = conn.execute(
            "SELECT MAX(change_id) FROM _cloud_change_log"
        ).fetchone()
        pending = int(watermark_row[0]) if watermark_row and watermark_row[0] is not None else 0
        meta_exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' "
            "AND name='_cloud_change_capture_meta'"
        ).fetchone()
        synced = 0
        if meta_exists:
            s_row = conn.execute(
                "SELECT value FROM _cloud_change_capture_meta "
                "WHERE key='synced_high_watermark'"
            ).fetchone()
            synced = int(s_row[0]) if s_row and s_row[0] is not None else 0
        current_watermark = max(pending, synced)

        counts: dict[str, int] = {}
        for name, (proof, _reason, expected_rows) in proofs.items():
            if current_watermark != int(proof["source_watermark"]):
                raise PermissionError(
                    f"Local changes were captured after verification for '{name}'; cleanup refused."
                )
            row = conn.execute(f"SELECT COUNT(*) FROM {quote_ident(name)}").fetchone()
            count = int(row[0]) if row else 0
            if count != expected_rows:
                raise PermissionError(
                    f"Local table '{name}' changed after remote verification; cleanup refused."
                )
            counts[name] = count

        if dry_run:
            rollback_cleanup()
            return {
                name: {
                    "table": name, "status": "dry_run",
                    "rows_evictable": counts[name], "reason": proofs[name][1],
                }
                for name in names
            }

        # Intentional local cache eviction must not be captured as business
        # deletes. DDL is transactional in SQLite; rollback restores trigger
        # definitions and table contents together if any later step fails.
        uninstall_capture(conn, set(names), drop_journal=False)
        for name in names:
            conn.execute(f"DELETE FROM {quote_ident(name)}")
            conn.execute(
                """
                INSERT INTO control_flags(key, value, updated)
                VALUES(?, ?, strftime('%s','now'))
                ON CONFLICT(key) DO UPDATE SET
                    value=excluded.value,
                    updated=excluded.updated
                """,
                (f"evicted_table_{name}", f"evicted {counts[name]} rows"),
            )
        install_capture(conn, set(names))
        restored = capture_status(conn)
        not_restored = [name for name in names if name not in restored["fully_covered_tables"]]
        if not_restored:
            raise RuntimeError(
                "CDC triggers could not be restored for: " + ", ".join(not_restored)
            )

        conn.execute(f"RELEASE SAVEPOINT {savepoint}")
        if owns_transaction:
            conn.commit()
    except Exception:
        # The savepoint includes trigger DDL, deletes, and audit records.
        try:
            rollback_cleanup()
        except sqlite3.Error:
            if owns_transaction:
                conn.rollback()
        raise

    return {
        name: {
            "table": name, "status": "evicted",
            "rows_deleted": counts[name], "reason": proofs[name][1],
        }
        for name in names
    }


def switch_storage_mode(
    conn: sqlite3.Connection,
    target_mode: str,
    *,
    archive: dict[str, Any] | None = None,
    schema: dict[str, Any] | None = None,
    load_part: Callable[[str], bytes] | None = None,
    change_log=None,
    allow_rehydrate: bool = True,
) -> dict[str, Any]:
    """Switch active storage mode bidirectionally ('local' <-> 'cloud' / 'hybrid').

    When switching back to 'local':
    - Optionally rehydrates local tables from verified cloud archive & change log.
    - Validates SQLite database integrity.
    - Automatically disables delete_local_after_verify to guarantee local safety.
    """
    target_mode = str(target_mode).strip().lower()
    if target_mode not in VALID_STORAGE_MODES:
        raise ValueError(
            f"Invalid target storage mode '{target_mode}'. Must be one of {sorted(VALID_STORAGE_MODES)}"
        )

    current_mode = get_storage_mode(conn)
    if current_mode == target_mode:
        return {
            "status": "unchanged",
            "current_mode": current_mode,
            "rehydrated": False,
        }

    rehydrate_report = None
    if target_mode == STORAGE_MODE_CLOUD:
        if not local_flag(conn, FLAG_CLOUD_SYNC_ENABLED):
            raise ValueError("Cannot switch to cloud mode: hybrid_cloud_sync_enabled is not active.")
        if not local_flag(conn, FLAG_RESTORE_DRILL_VERIFIED):
            raise ValueError("Cannot switch to cloud mode: hybrid_restore_drill_verified is not active.")
        with conn:
            set_control_flag(conn, FLAG_STORAGE_MODE, STORAGE_MODE_CLOUD)
            set_control_flag(conn, FLAG_CLOUD_SNAPSHOT_READS_ENABLED, "1")

    elif target_mode == STORAGE_MODE_LOCAL:
        if allow_rehydrate and archive and schema and load_part:
            from serverless.hybrid.restore_full_sqlite_archive import restore_into_connection
            # Restore and verify inside an isolated in-memory connection
            temp_conn = sqlite3.connect(":memory:")
            temp_conn.row_factory = sqlite3.Row
            try:
                rehydrate_report = restore_into_connection(
                    temp_conn,
                    archive=archive,
                    schema=schema,
                    load_part=load_part,
                    external_snapshot_index_rows=None,
                    max_archive_bytes=10 * 1024 * 1024 * 1024,
                    change_log=change_log,
                )
                rehydrated_tables: set[str] = set()
                with conn:
                    for t_desc in archive.get("tables", []):
                        t_name = str(t_desc.get("table", ""))
                        if not t_name:
                            continue
                        t_obj = next(
                            (item for item in schema.get("sqlite_schema", [])
                             if item.get("type") == "table" and (item.get("name") == t_name or item.get("table") == t_name)),
                            None
                        )
                        if t_obj and t_obj.get("sql"):
                            conn.execute(f"DROP TABLE IF EXISTS {quote_ident(t_name)}")
                            conn.execute(t_obj["sql"])
                            rows = temp_conn.execute(f"SELECT * FROM {quote_ident(t_name)}").fetchall()
                            if rows:
                                col_count = len(rows[0])
                                placeholders = ", ".join("?" * col_count)
                                conn.executemany(
                                    f"INSERT INTO {quote_ident(t_name)} VALUES ({placeholders})",
                                    [tuple(r) for r in rows],
                                )
                            rehydrated_tables.add(t_name)

                    # Restore sqlite_sequence for rehydrated tables
                    for sequence in schema.get("sqlite_sequence", []):
                        seq_name = str(sequence.get("name", ""))
                        seq_val = int(sequence.get("seq", 0))
                        if seq_name in rehydrated_tables:
                            has_seq = conn.execute(
                                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='sqlite_sequence'"
                            ).fetchone()
                            if has_seq:
                                conn.execute("DELETE FROM sqlite_sequence WHERE name=?", (seq_name,))
                                conn.execute("INSERT INTO sqlite_sequence(name, seq) VALUES(?, ?)", (seq_name, seq_val))

                    # Recreate secondary objects (indexes, views, triggers) belonging to rehydrated tables
                    for sec_obj in schema.get("sqlite_schema", []):
                        if sec_obj.get("type") == "table" or sec_obj.get("sql") is None:
                            continue
                        sec_tbl = str(sec_obj.get("table") or sec_obj.get("tbl_name") or "")
                        if sec_tbl in rehydrated_tables:
                            conn.execute(sec_obj["sql"])

                    # Re-establish CDC triggers if change capture was installed on this database
                    has_journal = conn.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='_cloud_change_log'"
                    ).fetchone()
                    if has_journal and rehydrated_tables:
                        try:
                            from serverless.hybrid.sqlite_change_capture import install as install_capture
                            install_capture(conn, rehydrated_tables)
                        except Exception:
                            pass
            finally:
                temp_conn.close()
        # Verify integrity
        integrity = conn.execute("PRAGMA integrity_check").fetchall()
        if not integrity or integrity[0][0] != "ok":
            raise RuntimeError(f"Integrity check failed during switch to local mode: {integrity}")

        with conn:
            set_control_flag(conn, FLAG_DELETE_LOCAL_AFTER_VERIFY, "0")
            set_control_flag(conn, FLAG_STORAGE_MODE, STORAGE_MODE_LOCAL)
            set_control_flag(conn, FLAG_CLOUD_SNAPSHOT_READS_ENABLED, "0")
        try:
            from services.cloud_snapshot_archive import reset_cloud_snapshot_archive
            reset_cloud_snapshot_archive()
        except ImportError:
            pass

    elif target_mode == STORAGE_MODE_HYBRID:
        if not local_flag(conn, FLAG_CLOUD_SYNC_ENABLED):
            raise ValueError("Cannot switch to hybrid mode: hybrid_cloud_sync_enabled is not active.")
        with conn:
            set_control_flag(conn, FLAG_STORAGE_MODE, STORAGE_MODE_HYBRID)

    return {
        "status": "switched",
        "previous_mode": current_mode,
        "current_mode": target_mode,
        "rehydrated": rehydrate_report is not None,
        "rehydrate_report": rehydrate_report,
    }
