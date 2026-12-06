"""Synthetic unit tests for SQLite change capture installation, status reporting, and uninstall.

All tests operate strictly on disposable in-memory or temporary SQLite fixtures.
NO live databases or production cloud infrastructure are touched.
"""
from __future__ import annotations

import json
import sqlite3
import pytest

from serverless.hybrid.sqlite_change_capture import (
    JOURNAL_TABLE,
    META_TABLE,
    capture_status,
    install,
    table_schema,
    uninstall,
)


def _init_synthetic_db() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT, email TEXT)")
    conn.execute("CREATE TABLE orders (order_id TEXT PRIMARY KEY, amount REAL, status TEXT)")
    conn.execute("CREATE TABLE items (sku TEXT PRIMARY KEY, qty INTEGER)")
    conn.commit()
    return conn


def test_table_schema_discovers_pks():
    conn = _init_synthetic_db()
    try:
        tables = table_schema(conn)
        names = {t["name"] for t in tables}
        assert names == {"users", "orders", "items"}
        user_table = next(t for t in tables if t["name"] == "users")
        assert user_table["pk"] == ["id"]
        assert "name" in user_table["columns"]
    finally:
        conn.close()


def test_install_and_trigger_execution():
    conn = _init_synthetic_db()
    try:
        # Install only on users and orders
        result = install(conn, {"users", "orders"})
        assert result["tables"] == 2
        assert result["triggers"] == 6

        # Check capture status
        status = capture_status(conn)
        assert status["total_tables"] == 3
        assert status["fully_covered_count"] == 2
        assert set(status["fully_covered_tables"]) == {"users", "orders"}
        assert status["uncovered_count"] == 1
        assert status["uncovered_tables"] == ["items"]
        assert status["journal_installed"] is True
        assert status["journal_row_count"] == 0

        # 1. INSERT triggers journal entry
        conn.execute("INSERT INTO users(id, name, email) VALUES (1, 'Alice', 'alice@example.com')")
        conn.commit()

        j_rows = conn.execute(f"SELECT * FROM {JOURNAL_TABLE} ORDER BY change_id").fetchall()
        assert len(j_rows) == 1
        assert j_rows[0]["table_name"] == "users"
        assert j_rows[0]["operation"] == "upsert"
        assert json.loads(j_rows[0]["pk_json"]) == {"id": 1}

        # 2. UPDATE with same values (no-op) should NOT trigger journal entry (WHEN clause suppression)
        conn.execute("UPDATE users SET name='Alice' WHERE id=1")
        conn.commit()
        assert conn.execute(f"SELECT COUNT(*) FROM {JOURNAL_TABLE}").fetchone()[0] == 1

        # 3. UPDATE with changed column triggers upsert
        conn.execute("UPDATE users SET name='Bob' WHERE id=1")
        conn.commit()
        assert conn.execute(f"SELECT COUNT(*) FROM {JOURNAL_TABLE}").fetchone()[0] == 2
        second = conn.execute(f"SELECT * FROM {JOURNAL_TABLE} WHERE change_id=2").fetchone()
        assert second["operation"] == "upsert"

        # 4. DELETE triggers delete event
        conn.execute("DELETE FROM users WHERE id=1")
        conn.commit()
        assert conn.execute(f"SELECT COUNT(*) FROM {JOURNAL_TABLE}").fetchone()[0] == 3
        third = conn.execute(f"SELECT * FROM {JOURNAL_TABLE} WHERE change_id=3").fetchone()
        assert third["operation"] == "delete"

        # 5. Table without triggers does not write to journal
        conn.execute("INSERT INTO items(sku, qty) VALUES ('SKU1', 10)")
        conn.commit()
        assert conn.execute(f"SELECT COUNT(*) FROM {JOURNAL_TABLE}").fetchone()[0] == 3

    finally:
        conn.close()


def test_uninstall_triggers_and_optional_journal_drop():
    conn = _init_synthetic_db()
    try:
        install(conn, {"users", "orders"})
        status = capture_status(conn)
        assert status["fully_covered_count"] == 2

        # 1. Uninstall single table without dropping journal
        res_single = uninstall(conn, {"users"}, drop_journal=True)
        assert res_single["uninstalled_tables"] == 1
        assert res_single["dropped_triggers"] == 3
        assert res_single["journal_dropped"] is False  # orders still has triggers

        status_after_one = capture_status(conn)
        assert status_after_one["fully_covered_count"] == 1
        assert status_after_one["fully_covered_tables"] == ["orders"]
        assert "users" in status_after_one["uncovered_tables"]
        assert status_after_one["journal_installed"] is True

        # 2. Uninstall remaining table with drop_journal=True
        res_all = uninstall(conn, None, drop_journal=True)
        assert res_all["uninstalled_tables"] == 1
        assert res_all["dropped_triggers"] == 3
        assert res_all["journal_dropped"] is True

        status_final = capture_status(conn)
        assert status_final["fully_covered_count"] == 0
        assert status_final["journal_installed"] is False
        assert conn.execute(
            f"SELECT 1 FROM sqlite_master WHERE type='table' AND name='{JOURNAL_TABLE}'"
        ).fetchone() is None

    finally:
        conn.close()


def test_resolve_wave_and_staged_wave_definitions():
    from serverless.hybrid.sqlite_change_capture import STAGED_WAVES, resolve_wave

    assert len(STAGED_WAVES) == 6
    assert "feedback_events" in resolve_wave(1)
    assert "feedback_events" in resolve_wave("1")
    assert "feedback_events" in resolve_wave("wave1")
    assert "feedback_events" in resolve_wave("wave1_trading_ops")
    assert "market_stream" in resolve_wave(4)
    assert "django_migrations" in resolve_wave(6)
    assert "django_migrations" in resolve_wave("6")
    assert "control_flags" in resolve_wave("wave6")
    assert "auth_user" in resolve_wave("wave6_system_scaffolding")

    with pytest.raises(ValueError, match="Unknown wave identifier '99'"):
        resolve_wave(99)


def test_staged_waves_complete_coverage_of_all_117_tables():
    from serverless.hybrid.sqlite_change_capture import STAGED_WAVES

    expected_wave6 = {
        "auth_group", "auth_group_permissions", "auth_permission", "auth_user",
        "auth_user_groups", "auth_user_user_permissions", "control_flags",
        "django_admin_log", "django_content_type", "django_migrations", "django_session",
    }
    assert set(STAGED_WAVES["wave6_system_scaffolding"]) == expected_wave6

    total_tables_listed = []
    for wave_name, tables in STAGED_WAVES.items():
        assert len(tables) == len(set(tables)), f"Duplicate tables within {wave_name}"
        total_tables_listed.extend(tables)

    # 1. Total table count is exactly 117
    assert len(total_tables_listed) == 117

    # 2. Each table belongs to exactly one wave (zero overlap)
    unique_tables = set(total_tables_listed)
    assert len(unique_tables) == 117

    # 3. Wave counts match intended breakdown
    assert len(STAGED_WAVES["wave1_trading_ops"]) == 10
    assert len(STAGED_WAVES["wave2_research_discovery"]) == 34
    assert len(STAGED_WAVES["wave3_branddozer_delegation"]) == 30
    assert len(STAGED_WAVES["wave4_market_timeseries"]) == 14
    assert len(STAGED_WAVES["wave5_reference_scaffolding"]) == 18
    assert len(STAGED_WAVES["wave6_system_scaffolding"]) == 11



def test_change_capture_cli_wave_and_list_waves(tmp_path, monkeypatch, capsys):
    from serverless.hybrid.sqlite_change_capture import main

    db_path = tmp_path / "cli_test.db"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE feedback_events (id INTEGER PRIMARY KEY, ts REAL)")
    conn.execute("CREATE TABLE trade_fills (id INTEGER PRIMARY KEY, ts REAL)")
    conn.commit()
    conn.close()

    # Test --list-waves
    monkeypatch.setattr("sys.argv", ["sqlite_change_capture.py", "--sqlite", str(db_path), "--list-waves"])
    assert main() == 0
    out = capsys.readouterr().out
    assert "Staged Change-Capture Rollout Waves" in out
    assert "[Wave 1]" in out

    # Test --wave 1 dry run
    monkeypatch.setattr("sys.argv", ["sqlite_change_capture.py", "--sqlite", str(db_path), "--wave", "1"])
    assert main() == 0
    out2 = capsys.readouterr().out
    assert "DRY RUN: would add one key-only change journal" in out2

