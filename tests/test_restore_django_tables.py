from __future__ import annotations

from dataclasses import dataclass
import json
import sqlite3
from typing import Any

import pytest

from serverless.hybrid.restore_django_tables import restore_table


@dataclass
class MockField:
    column: str


class MockModelMeta:
    def __init__(self, table: str, columns: list[str]):
        self.db_table = table
        self.fields = [MockField(column=col) for col in columns]


class MockModel:
    def __init__(self, table: str, columns: list[str]):
        self._meta = MockModelMeta(table, columns)


class MockStorage:
    def __init__(self, table_rows: dict[str, list[dict[str, Any]]]):
        self.table_rows = table_rows

    def list_table(self, table: str) -> list[dict[str, Any]]:
        return self.table_rows.get(table, [])


@pytest.fixture
def memory_db() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.execute(
        "CREATE TABLE branddozer_project ("
        "id INTEGER PRIMARY KEY, "
        "name TEXT NOT NULL, "
        "meta TEXT, "
        "score REAL"
        ")"
    )
    conn.commit()
    return conn


def test_restore_table_dry_run_reports_count_without_mutations(memory_db: sqlite3.Connection):
    model = MockModel("branddozer_project", ["id", "name", "meta", "score"])
    storage = MockStorage({
        "branddozer_project": [
            {"id": 1, "name": "Alpha", "meta": {"tag": "first"}, "score": 10.5, "_deleted": False},
            {"id": 2, "name": "Beta", "meta": {"tag": "second"}, "score": 20.0, "_deleted": False},
        ]
    })

    inserted, note = restore_table(storage, "branddozer_project", dry=True, connection=memory_db, model=model)

    assert inserted == 2
    assert note == "would restore"

    count = memory_db.execute("SELECT COUNT(*) FROM branddozer_project").fetchone()[0]
    assert count == 0


def test_restore_table_live_inserts_rows_and_serializes_json(memory_db: sqlite3.Connection):
    model = MockModel("branddozer_project", ["id", "name", "meta", "score"])
    storage = MockStorage({
        "branddozer_project": [
            {"id": 1, "name": "Alpha", "meta": {"tag": "first"}, "score": 10.5, "_deleted": False},
            {"id": 2, "name": "Beta", "meta": ["tag1", "tag2"], "score": 20.0, "_version": 3},
        ]
    })

    inserted, note = restore_table(storage, "branddozer_project", dry=False, connection=memory_db, model=model)

    assert inserted == 2
    assert "0 -> 2 rows" in note

    rows = memory_db.execute("SELECT id, name, meta, score FROM branddozer_project ORDER BY id").fetchall()
    assert len(rows) == 2
    assert rows[0][0] == 1
    assert rows[0][1] == "Alpha"
    assert json.loads(rows[0][2]) == {"tag": "first"}
    assert rows[0][3] == 10.5

    assert rows[1][0] == 2
    assert rows[1][1] == "Beta"
    assert json.loads(rows[1][2]) == ["tag1", "tag2"]
    assert rows[1][3] == 20.0


def test_restore_table_idempotent_replace(memory_db: sqlite3.Connection):
    model = MockModel("branddozer_project", ["id", "name", "meta", "score"])
    storage = MockStorage({
        "branddozer_project": [
            {"id": 1, "name": "Alpha", "meta": "initial", "score": 1.0},
        ]
    })

    restore_table(storage, "branddozer_project", dry=False, connection=memory_db, model=model)

    # Update row 1 in cloud store
    storage.table_rows["branddozer_project"] = [
        {"id": 1, "name": "Alpha-Updated", "meta": "refreshed", "score": 99.0},
    ]

    inserted, note = restore_table(storage, "branddozer_project", dry=False, connection=memory_db, model=model)
    assert inserted == 1
    assert "1 -> 1 rows" in note

    row = memory_db.execute("SELECT id, name, meta, score FROM branddozer_project WHERE id=1").fetchone()
    assert row[1] == "Alpha-Updated"
    assert row[2] == "refreshed"
    assert row[3] == 99.0


def test_restore_table_skips_invalid_rows_gracefully(memory_db: sqlite3.Connection):
    # Column 'name' is NOT NULL in database schema
    model = MockModel("branddozer_project", ["id", "name", "meta", "score"])
    storage = MockStorage({
        "branddozer_project": [
            {"id": 1, "name": "Valid", "score": 5.0},
            {"id": 2, "name": None, "score": 10.0},  # Fails NOT NULL constraint
        ]
    })

    inserted, note = restore_table(storage, "branddozer_project", dry=False, connection=memory_db, model=model)

    assert inserted == 1
    assert "1 skipped" in note

    count = memory_db.execute("SELECT COUNT(*) FROM branddozer_project").fetchone()[0]
    assert count == 1


def test_restore_table_returns_zero_on_unknown_model_or_empty_store(memory_db: sqlite3.Connection):
    storage = MockStorage({"empty_table": []})

    # Unknown model (model=None, not in django apps)
    count, note = restore_table(storage, "unknown_table_99", dry=True, connection=memory_db, model=None)
    assert count == 0
    assert "no model maps to this table" in note

    # Empty store
    model = MockModel("empty_table", ["id"])
    count, note = restore_table(storage, "empty_table", dry=True, connection=memory_db, model=model)
    assert count == 0
    assert "no rows in cloud store" in note
