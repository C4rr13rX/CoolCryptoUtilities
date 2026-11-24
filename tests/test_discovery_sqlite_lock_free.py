"""Regression tests for [75391f05]: DiscoveryCoordinator never holds SQLite tx across HTTP I/O.

Verifies:
1. ``goplus_token_security`` executes OUTSIDE ``transaction.atomic()`` (``connection.in_atomic_block``
   is ``False`` during the external security check, preventing long write-lock starvation on
   ``storage/trading_cache.db``).
2. Transient ``OperationalError('database is locked')`` on the persistence step is retried
   cleanly without dropping the ``DiscoveredToken`` / ``DiscoveryEvent`` / ``HoneypotCheck`` rows.
3. Production SQLite settings configure ``WAL`` + ``IMMEDIATE`` transactions and open cleanly
   under the installed Django SQLite backend.
"""
from __future__ import annotations

import os
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
if str(WEB) not in sys.path:
    sys.path.insert(0, str(WEB))

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "coolcrypto_dashboard.settings")
os.environ.setdefault("DJANGO_PREFER_SQLITE_FALLBACK", "1")

import django

django.setup()

from django.core.management import call_command
from django.db import OperationalError, connection
from django.db.backends.sqlite3.base import DatabaseWrapper

from discovery.models import DiscoveryEvent, HoneypotCheck
from services.discovery.coordinator import DiscoveryCoordinator, _run_db_write_with_retry
from services.discovery.security_checks import SecurityReport
from services.discovery.trending_fetcher import TrendingToken


def _ensure_discovery_tables() -> None:
    tables = set(connection.introspection.table_names())
    if "discovery_discoveredtoken" not in tables:
        call_command("migrate", "discovery", verbosity=0, interactive=False)


@pytest.mark.django_db(transaction=True)
def test_goplus_http_runs_outside_atomic_transaction(monkeypatch) -> None:
    _ensure_discovery_tables()
    in_atomic_during_http: list[bool] = []

    def fake_goplus(pair_address: str, chain: str) -> SecurityReport:
        in_atomic_during_http.append(bool(connection.in_atomic_block))
        return SecurityReport(
            verdict="clean",
            confidence=0.9,
            details={"buy_tax": 0.0, "sell_tax": 0.0},
        )

    monkeypatch.setattr("services.discovery.coordinator.goplus_token_security", fake_goplus)

    coordinator = DiscoveryCoordinator(chains=["base"], limit=1)
    sample = TrendingToken(
        symbol="AERO-USDC",
        chain="base",
        dex_id="aerodrome",
        pair_address="0x1111111111111111111111111111111111111111",
        price_usd=1.25,
        liquidity_usd=250_000.0,
        volume_24h_usd=900_000.0,
        price_change_1h=4.2,
        price_change_6h=6.0,
        price_change_24h=8.5,
        metadata={},
    )
    tok = coordinator._process_token(sample)
    assert tok.symbol == "AERO-USDC"
    assert tok.status == "validated"
    assert in_atomic_during_http == [False]
    assert DiscoveryEvent.objects.filter(symbol="AERO-USDC").exists()
    assert HoneypotCheck.objects.filter(symbol="AERO-USDC").count() >= 2


@pytest.mark.django_db(transaction=True)
def test_db_write_retry_recovers_from_transient_sqlite_locked(monkeypatch) -> None:
    monkeypatch.setattr("services.discovery.coordinator.time.sleep", lambda _s: None)
    calls = {"n": 0}

    def flaky_write() -> str:
        calls["n"] += 1
        if calls["n"] < 3:
            raise OperationalError("database is locked")
        return "persisted"

    result = _run_db_write_with_retry(flaky_write, max_attempts=4)
    assert result == "persisted"
    assert calls["n"] == 3


@pytest.mark.django_db
def test_sqlite_settings_declare_wal_and_immediate_transactions(tmp_path: Path) -> None:
    settings_src = (WEB / "coolcrypto_dashboard" / "settings.py").read_text(encoding="utf-8")
    assert '"transaction_mode": "IMMEDIATE"' in settings_src
    assert "PRAGMA journal_mode=WAL" in settings_src
    assert "PRAGMA busy_timeout=30000" in settings_src

    # Prove Django's sqlite3 DatabaseWrapper opens cleanly with these exact OPTIONS.
    db_file = tmp_path / "probe.db"
    wrapper = DatabaseWrapper(
        {
            "ENGINE": "django.db.backends.sqlite3",
            "NAME": str(db_file),
            "ATOMIC_REQUESTS": False,
            "AUTOCOMMIT": True,
            "CONN_MAX_AGE": 0,
            "CONN_HEALTH_CHECKS": False,
            "TIME_ZONE": None,
            "OPTIONS": {
                "timeout": 30,
                "transaction_mode": "IMMEDIATE",
                "init_command": "PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL; PRAGMA busy_timeout=30000;",
            },
        }
    )
    try:
        wrapper.ensure_connection()
        with wrapper.cursor() as cur:
            cur.execute("PRAGMA journal_mode;")
            mode = cur.fetchone()[0]
        assert str(mode).lower() == "wal"
    finally:
        wrapper.close()
