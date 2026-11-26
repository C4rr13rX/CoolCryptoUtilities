import json
import time

from services import wallet_reconciliation


def test_stale_wallet_cache_is_never_reported_as_current_money(monkeypatch) -> None:
    monkeypatch.setattr(wallet_reconciliation, "load_wallet_state", lambda: {
        "wallet": "0xabc",
        "updated_at": "2020-01-01T00:00:00Z",
        "balances": [{"chain": "base", "symbol": "USDC", "quantity": "50", "usd": 50}],
    })
    result = wallet_reconciliation.reconciled_wallet_snapshot("guardian")
    assert result["fresh"] is False
    assert result["total_usd"] is None
    assert result["cached_total_usd"] == 50.0


def test_fresh_complete_snapshot_resolves_alias_and_reports_total(monkeypatch) -> None:
    monkeypatch.setattr(wallet_reconciliation, "load_wallet_state", lambda: {
        "wallet": "0xabc",
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "balances": [
            {"chain": "base", "symbol": "USDC", "quantity": "2.5", "usd": 2.5},
            {"chain": "base", "symbol": "OLD", "quantity": "0", "usd": 99},
        ],
    })
    result = wallet_reconciliation.reconciled_wallet_snapshot("guardian")
    assert result["wallet"] == "0xabc"
    assert result["fresh"] is True
    assert result["total_usd"] == 2.5
    assert len(result["balances"]) == 1


def test_fresher_db_balances_reconcile_stale_stablecoin_usd_amount(monkeypatch) -> None:
    import pytest

    now_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    old_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - 300))
    db_rows = [
        {
            "wallet": "0xabc",
            "chain": "base",
            "symbol": "USDC",
            "token": "0x833",
            "quantity": "4.033782",
            "usd_amount": "18.18649773",  # Stale cached USD mark from prior balance
            "updated_at": now_iso,
        },
        {
            "wallet": "0xabc",
            "chain": "base",
            "symbol": "USDT",
            "token": "0xfde",
            "quantity": "5.009428",
            "usd_amount": "0",  # Missing USD mark on stablecoin
            "updated_at": now_iso,
        },
        {
            "wallet": "0xabc",
            "chain": "base",
            "symbol": "ETH",
            "token": "0x000",
            "quantity": "0.00321468",
            "usd_amount": "5.4692",
            "updated_at": now_iso,
        },
    ]
    merged = wallet_reconciliation._prefer_fresher_db_balances(
        {"wallet": "0xabc", "updated_at": old_iso, "balances": []},
        "0xabc",
        _rows_for_test=db_rows,
    )
    expected_total = 4.033782 + 5.009428 + 5.4692
    assert merged["totals"]["usd"] == pytest.approx(round(expected_total, 2), abs=0.01)

    monkeypatch.setattr(wallet_reconciliation, "load_wallet_state", lambda: merged)
    monkeypatch.setattr(wallet_reconciliation, "_prefer_fresher_db_balances", lambda snap, addr: snap)
    reconciled = wallet_reconciliation.reconciled_wallet_snapshot("guardian")
    assert reconciled["total_usd"] == pytest.approx(expected_total, abs=0.01)


def test_tradingagent_wallet_snapshot_sums_multichain_holdings_without_overwrite(monkeypatch) -> None:
    import pytest
    import sys
    from pathlib import Path

    web_root = str(Path(__file__).resolve().parents[1] / "web")
    if web_root not in sys.path:
        sys.path.insert(0, web_root)
    from tradingagent import engine as ta_engine

    monkeypatch.setattr(
        wallet_reconciliation,
        "reconciled_wallet_snapshot",
        lambda *a, **kw: {
            "wallet": "0xabc",
            "fresh": True,
            "age_seconds": 4.0,
            "total_usd": 14.5124,
            "balances": [
                {"chain": "base", "symbol": "ETH", "quantity": "0.00321468", "usd_amount": 5.4692},
                {"chain": "optimism", "symbol": "ETH", "quantity": "0.0000000068", "usd_amount": 0.0},
                {"chain": "base", "symbol": "USDC", "quantity": "4.033782", "usd_amount": 18.1865},
                {"chain": "base", "symbol": "USDT", "quantity": "5.009428", "usd_amount": 0.0},
            ],
        },
    )
    snap = ta_engine.wallet_snapshot()
    assert snap["stable_usd"] == pytest.approx(9.04321, abs=1e-5)
    assert snap["holdings"]["ETH"]["qty"] == pytest.approx(0.0032146868, abs=1e-9)
    assert snap["holdings"]["ETH"]["usd"] == pytest.approx(5.4692, abs=1e-4)
    assert snap["holdings"]["USDC"]["usd"] == pytest.approx(4.033782, abs=1e-4)
    assert snap["holdings"]["USDT"]["usd"] == pytest.approx(5.009428, abs=1e-4)

