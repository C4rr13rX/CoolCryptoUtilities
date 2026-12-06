"""Installable, data-free SQLite change journal for the hybrid sync layer.

The journal records only table, primary-key JSON, operation, and sequence ID;
it never copies changed row contents or credentials into the journal. This tool
is dry-run by default. Never install on the live DB until the WAL impact and
cloud overlay consumer have been reviewed.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serverless.hybrid.storage_policy import local_flag

JOURNAL_TABLE = "_cloud_change_log"
META_TABLE = "_cloud_change_capture_meta"
CAPTURE_VERSION = "1"

STAGED_WAVES: dict[str, list[str]] = {
    "wave1_trading_ops": [
        "feedback_events", "trade_fills", "trade_outcomes", "trading_ops",
        "tradingagent_agentrun", "tradingagent_experiment", "tradingagent_constraint",
        "tradingagent_lossrecovery", "agentresearch_ghosttrade", "balances",
    ],
    "wave2_research_discovery": [
        "agentresearch_agentmessage", "agentresearch_agentprofile", "agentresearch_agenttraderecord",
        "agentresearch_alphatraderwallet", "agentresearch_arbitrageopportunity", "agentresearch_chainsettlementwallet",
        "agentresearch_ghosttradingsession", "agentresearch_livegraduatedstrategy", "agentresearch_marketresearchconfig",
        "agentresearch_marketsnapshot", "agentresearch_profitaccrualmarker", "agentresearch_profitvaultconfig",
        "agentresearch_strategylineagenode", "agentresearch_walletfollowtrade",
        "discovery_discoveredtoken", "discovery_discoveryevent", "discovery_honeypotcheck", "discovery_swapprobe",
        "edgeforge_edgesearchconfig", "edgeforge_researchagentpass", "edgeforge_strategyventure", "edgeforge_workerlineage",
        "investigation_articles", "investigation_entities", "investigation_evidence", "investigation_projects",
        "investigation_relations", "investigation_targets", "knowledge_documents", "knowledge_queue_items",
        "label_queue_items", "visual_label_queue_items", "news_sources", "news_source_articles",
    ],
    "wave3_branddozer_delegation": [
        "branddozer_acceptancerecord", "branddozer_backgroundjob", "branddozer_backlogitem", "branddozer_brandproject",
        "branddozer_changerequest", "branddozer_deliveryartifact", "branddozer_deliveryproject", "branddozer_deliveryrun",
        "branddozer_deliverysession", "branddozer_gaterun", "branddozer_governanceartifact", "branddozer_raidentry",
        "branddozer_releasecandidate", "branddozer_researchclaim", "branddozer_researchpaper",
        "branddozer_researchpaperrevision", "branddozer_researchsource", "branddozer_sprint", "branddozer_sprintitem",
        "c0d3r_web_messages", "c0d3r_web_runs", "c0d3r_web_sessions", "core_codegraphcache",
        "delegation_delegatedtask", "delegation_delegationhost", "delegation_delegationlog", "delegation_taskresourceprofile",
        "u53rxr080t_agentsession", "u53rxr080t_finding", "u53rxr080t_task",
    ],
    "wave4_market_timeseries": [
        "market_stream", "metrics", "ohlcv_bars", "ohlcv_datasets", "organism_snapshots", "prices", "transfers",
        "advisories", "pair_adjustments", "pair_suppression", "payouts_payout", "payouts_payoutdestination",
        "securevault_securesetting", "walletpanel_walletnftpreference",
    ],
    "wave5_reference_scaffolding": [
        "addressbook_addressbookentry", "equation_disciplines", "equation_gap_fills", "equation_gap_fills_equations",
        "equation_links", "equation_sources", "equation_variables", "equations", "experiments", "kv_store",
        "model_versions", "system_logs", "tech_matrix_records", "textbook_pages", "textbook_qa_candidates",
        "textbook_sources", "tradingagent_agentconfig", "unbounded_matrix_records",
    ],
    "wave6_system_scaffolding": [
        "auth_group", "auth_group_permissions", "auth_permission", "auth_user",
        "auth_user_groups", "auth_user_user_permissions", "control_flags",
        "django_admin_log", "django_content_type", "django_migrations", "django_session",
    ],
}


def resolve_wave(identifier: str | int) -> list[str]:
    """Resolve a wave number ('1', '2', 1) or wave key ('wave1_trading_ops') into its table list."""
    norm = str(identifier).strip().lower()
    if norm in STAGED_WAVES:
        return STAGED_WAVES[norm]
    for key, tables in STAGED_WAVES.items():
        wave_prefix = key.split("_")[0]
        if norm in {key, wave_prefix, wave_prefix.replace("wave", "")}:
            return tables
    valid = ", ".join(sorted(STAGED_WAVES))
    raise ValueError(f"Unknown wave identifier '{identifier}'. Available waves: {valid}")


def quote_ident(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def table_schema(conn: sqlite3.Connection) -> list[dict]:
    names = [row[0] for row in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' "
        "AND name NOT LIKE 'sqlite_%' ORDER BY name"
    ) if row[0] not in {JOURNAL_TABLE, META_TABLE}]
    tables = []
    for name in names:
        columns = list(conn.execute(f"PRAGMA table_info({quote_ident(name)})"))
        primary_key = [row[1] for row in sorted(columns, key=lambda item: item[5]) if row[5]]
        if not primary_key:
            raise ValueError(f"Cannot capture {name}: table has no declared primary key")
        tables.append({"name": name, "columns": [row[1] for row in columns], "pk": primary_key})
    return tables


def _pk_json(alias: str, pk: list[str]) -> str:
    args = []
    for column in pk:
        args.extend(("'" + column.replace("'", "''") + "'", f"{alias}.{quote_ident(column)}"))
    return f"json_object({', '.join(args)})"


def _trigger_sql(table: dict) -> list[tuple[str, str]]:
    name = table["name"]
    escaped_name = name.replace("'", "''")
    digest = hashlib.sha1(name.encode("utf-8")).hexdigest()[:12]
    stem = f"_cloud_capture_{digest}"
    qtable = quote_ident(name)
    changed = " OR ".join(
        f"OLD.{quote_ident(column)} IS NOT NEW.{quote_ident(column)}"
        for column in table["columns"]
    )
    pk_changed = " OR ".join(
        f"OLD.{quote_ident(column)} IS NOT NEW.{quote_ident(column)}"
        for column in table["pk"]
    )
    ins = f"""
CREATE TRIGGER IF NOT EXISTS {quote_ident(stem + '_ai')}
AFTER INSERT ON {qtable}
BEGIN
  INSERT INTO {quote_ident(JOURNAL_TABLE)}(table_name, pk_json, operation, changed_at)
  VALUES ('{escaped_name}', {_pk_json('NEW', table['pk'])}, 'upsert', CAST(strftime('%s','now') AS INTEGER));
END""".strip()
    upd = f"""
CREATE TRIGGER IF NOT EXISTS {quote_ident(stem + '_au')}
AFTER UPDATE ON {qtable}
WHEN {changed}
BEGIN
  INSERT INTO {quote_ident(JOURNAL_TABLE)}(table_name, pk_json, operation, changed_at)
  SELECT '{escaped_name}', {_pk_json('OLD', table['pk'])}, 'delete', CAST(strftime('%s','now') AS INTEGER)
  WHERE {pk_changed};
  INSERT INTO {quote_ident(JOURNAL_TABLE)}(table_name, pk_json, operation, changed_at)
  VALUES ('{escaped_name}', {_pk_json('NEW', table['pk'])}, 'upsert', CAST(strftime('%s','now') AS INTEGER));
END""".strip()
    dele = f"""
CREATE TRIGGER IF NOT EXISTS {quote_ident(stem + '_ad')}
AFTER DELETE ON {qtable}
BEGIN
  INSERT INTO {quote_ident(JOURNAL_TABLE)}(table_name, pk_json, operation, changed_at)
  VALUES ('{escaped_name}', {_pk_json('OLD', table['pk'])}, 'delete', CAST(strftime('%s','now') AS INTEGER));
END""".strip()
    return [(stem + "_ai", ins), (stem + "_au", upd), (stem + "_ad", dele)]


def install(conn: sqlite3.Connection, selected_tables: Iterable[str] | None = None) -> dict:
    """Create journal and per-table triggers inside one explicit transaction."""
    available = table_schema(conn)
    if selected_tables is not None:
        selected_set = set(selected_tables)
        available_names = {table["name"] for table in available}
        missing = selected_set - available_names
        if missing:
            raise ValueError(f"unknown SQLite tables: {', '.join(sorted(missing))}")
        tables = [table for table in available if table["name"] in selected_set]
    else:
        tables = available
    existing_meta = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name=?", (META_TABLE,)
    ).fetchone()
    if existing_meta:
        version = conn.execute(
            f"SELECT value FROM {quote_ident(META_TABLE)} WHERE key='version'"
        ).fetchone()
        if version and version[0] != CAPTURE_VERSION:
            raise RuntimeError(f"journal schema version mismatch: {version[0]}")

    savepoint = "_cloud_capture_install"
    conn.execute(f"SAVEPOINT {savepoint}")
    try:
        conn.execute(f"""CREATE TABLE IF NOT EXISTS {quote_ident(JOURNAL_TABLE)} (
            change_id INTEGER PRIMARY KEY AUTOINCREMENT,
            table_name TEXT NOT NULL,
            pk_json TEXT NOT NULL,
            operation TEXT NOT NULL CHECK(operation IN ('upsert','delete')),
            changed_at INTEGER NOT NULL
        )""")
        conn.execute(f"""CREATE INDEX IF NOT EXISTS _cloud_change_log_table_seq
            ON {quote_ident(JOURNAL_TABLE)}(table_name, change_id)""")
        conn.execute(f"""CREATE TABLE IF NOT EXISTS {quote_ident(META_TABLE)} (
            key TEXT PRIMARY KEY, value TEXT NOT NULL
        )""")
        conn.execute(
            f"INSERT OR REPLACE INTO {quote_ident(META_TABLE)}(key,value) VALUES('version',?)",
            (CAPTURE_VERSION,),
        )
        for table in tables:
            for _, sql in _trigger_sql(table):
                conn.execute(sql)
        conn.execute(f"RELEASE SAVEPOINT {savepoint}")
    except Exception:
        conn.execute(f"ROLLBACK TO SAVEPOINT {savepoint}")
        conn.execute(f"RELEASE SAVEPOINT {savepoint}")
        raise
    return {"tables": len(tables), "triggers": len(tables) * 3}


def capture_status(conn: sqlite3.Connection) -> dict:
    """Return an inventory of application tables and their change-capture trigger status."""
    available = table_schema(conn)
    all_table_names = {t["name"] for t in available}

    triggers = conn.execute(
        "SELECT tbl_name, name FROM sqlite_master WHERE type='trigger' "
        "AND name LIKE '_cloud_capture_%'"
    ).fetchall()
    trigger_map: dict[str, set[str]] = {}
    for tbl, name in triggers:
        trigger_map.setdefault(tbl, set()).add(name)

    fully_covered = []
    partially_covered = []
    uncovered = []

    for name in sorted(all_table_names):
        digest = hashlib.sha1(name.encode("utf-8")).hexdigest()[:12]
        stem = f"_cloud_capture_{digest}"
        expected = {stem + suffix for suffix in ("_ai", "_au", "_ad")}
        actual = trigger_map.get(name, set())
        if actual >= expected:
            fully_covered.append(name)
        elif actual:
            partially_covered.append(name)
        else:
            uncovered.append(name)

    journal_exists = bool(conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (JOURNAL_TABLE,)
    ).fetchone())

    journal_row_count = 0
    min_id = None
    max_id = None
    if journal_exists:
        row = conn.execute(
            f"SELECT COUNT(*), MIN(change_id), MAX(change_id) FROM {quote_ident(JOURNAL_TABLE)}"
        ).fetchone()
        if row:
            journal_row_count = int(row[0] or 0)
            min_id = int(row[1]) if row[1] is not None else None
            max_id = int(row[2]) if row[2] is not None else None

    return {
        "total_tables": len(all_table_names),
        "fully_covered_count": len(fully_covered),
        "fully_covered_tables": fully_covered,
        "partially_covered_count": len(partially_covered),
        "partially_covered_tables": partially_covered,
        "uncovered_count": len(uncovered),
        "uncovered_tables": uncovered,
        "journal_installed": journal_exists,
        "journal_row_count": journal_row_count,
        "journal_min_id": min_id,
        "journal_max_id": max_id,
    }


def uninstall(conn: sqlite3.Connection, selected_tables: Iterable[str] | None = None,
              *, drop_journal: bool = False) -> dict:
    """Drop change capture triggers and optionally the change journal transactionally."""
    status = capture_status(conn)
    all_covered = set(status["fully_covered_tables"]) | set(status["partially_covered_tables"])
    if selected_tables is not None:
        target_tables = all_covered & set(selected_tables)
    else:
        target_tables = all_covered

    savepoint = "_cloud_capture_uninstall"
    conn.execute(f"SAVEPOINT {savepoint}")
    dropped_triggers = 0
    try:
        for table in target_tables:
            digest = hashlib.sha1(table.encode("utf-8")).hexdigest()[:12]
            stem = f"_cloud_capture_{digest}"
            for suffix in ("_ai", "_au", "_ad"):
                trig_name = stem + suffix
                row = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='trigger' AND name=?", (trig_name,)
                ).fetchone()
                if row:
                    conn.execute(f"DROP TRIGGER IF EXISTS {quote_ident(trig_name)}")
                    dropped_triggers += 1

        journal_dropped = False
        remaining_triggers = conn.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='trigger' AND name LIKE '_cloud_capture_%'"
        ).fetchone()[0]

        if drop_journal and int(remaining_triggers) == 0:
            conn.execute(f"DROP TABLE IF EXISTS {quote_ident(JOURNAL_TABLE)}")
            conn.execute(f"DROP TABLE IF EXISTS {quote_ident(META_TABLE)}")
            journal_dropped = True

        conn.execute(f"RELEASE SAVEPOINT {savepoint}")
    except Exception:
        conn.execute(f"ROLLBACK TO SAVEPOINT {savepoint}")
        conn.execute(f"RELEASE SAVEPOINT {savepoint}")
        raise

    return {
        "uninstalled_tables": len(target_tables),
        "dropped_triggers": dropped_triggers,
        "journal_dropped": journal_dropped,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sqlite", default=os.getenv(
        "TRADING_DB_PATH", str(ROOT / "storage" / "trading_cache.db")
    ))
    parser.add_argument("--tables", default="",
                        help="optional comma-separated table allowlist; default is all")
    parser.add_argument("--wave", default=None,
                        help="target a specific staged rollout wave (1-5 or wave name)")
    parser.add_argument("--list-waves", action="store_true",
                        help="list all defined rollout waves and their coverage status")
    parser.add_argument("--install", action="store_true",
                        help="write the journal and triggers; default only reports the plan")
    parser.add_argument("--uninstall", action="store_true",
                        help="remove triggers from selected tables (or all tables)")
    parser.add_argument("--drop-journal", action="store_true",
                        help="with --uninstall, also drop journal tables if no triggers remain")
    parser.add_argument("--status", action="store_true",
                        help="report current change-capture trigger coverage across all tables")
    args = parser.parse_args()
    path = Path(args.sqlite)
    if not path.exists():
        parser.error(f"SQLite database not found: {path}")
    if args.install:
        if not local_flag(path, "hybrid_cloud_sync_enabled"):
            parser.error("enable Cloud sync in the app's Storage Settings before installing triggers")
        if (os.getenv("HYBRID_STORAGE_PROVIDER", "").strip().lower() != "gcs"
                or not os.getenv("HYBRID_BUCKET", "").strip()):
            parser.error("configure HYBRID_STORAGE_PROVIDER=gcs and HYBRID_BUCKET before installing triggers")
    writable = bool(args.install or args.uninstall)
    conn = sqlite3.connect(f"file:{path.resolve().as_posix()}?mode={'rw' if writable else 'ro'}",
                           uri=True, timeout=30)
    try:
        if args.list_waves:
            status = capture_status(conn)
            covered = set(status["fully_covered_tables"])
            print("=" * 64)
            print("  Staged Change-Capture Rollout Waves")
            print("=" * 64)
            for idx, (wave_key, wave_tbls) in enumerate(STAGED_WAVES.items(), 1):
                cov_count = len(set(wave_tbls) & covered)
                pct = (cov_count / len(wave_tbls) * 100) if wave_tbls else 0
                print(f"  [Wave {idx}] {wave_key}: {cov_count}/{len(wave_tbls)} covered ({pct:.0f}%)")
            print("=" * 64)
            return 0

        selected = None
        if args.wave:
            try:
                wave_tables = set(resolve_wave(args.wave))
                available_names = {t["name"] for t in table_schema(conn)}
                matched = wave_tables & available_names
                if not matched:
                    parser.error(f"None of the tables in wave '{args.wave}' exist in database.")
                selected = matched
            except ValueError as exc:
                parser.error(str(exc))
        elif args.tables:
            selected = {name.strip() for name in args.tables.split(",") if name.strip()} or None

        if args.status:
            import json
            print(json.dumps(capture_status(conn), indent=2))
            return 0
        if args.uninstall:
            result = uninstall(conn, selected, drop_journal=args.drop_journal)
            print(f"Uninstalled triggers from {result['uninstalled_tables']} tables "
                  f"({result['dropped_triggers']} triggers removed; journal_dropped={result['journal_dropped']}).")
            return 0
        if args.install:
            result = install(conn, selected)
            print(f"Installed change journal on {result['tables']} tables ({result['triggers']} triggers).")
        else:
            tables = table_schema(conn)
            if selected is not None:
                available = {table["name"] for table in tables}
                missing = selected - available
                if missing:
                    parser.error(f"unknown SQLite tables: {', '.join(sorted(missing))}")
                tables = [table for table in tables if table["name"] in selected]
            print(f"DRY RUN: would add one key-only change journal and {len(tables) * 3} triggers across {len(tables)} tables.")
            print("No schema or data was changed. Use --install only after reviewing write/WAL impact and the sync consumer.")
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
