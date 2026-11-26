from __future__ import annotations

import pytest

from db import TradingDatabase
from services.trading_accounting import (
    ACCOUNTING_VERSION,
    is_usd_accounting_pair,
    trading_accounting_snapshot,
    validate_outcome_math,
)


def _record(db: TradingDatabase, *, outcome_id: str = "trade-1:exit:1", profit: float = 1.4) -> bool:
    return db.record_trade_outcome(
        outcome_id=outcome_id,
        trade_id="trade-1",
        wallet="ghost",
        chain="base",
        symbol="ETH-USDC",
        session_id=2,
        base_token="ETH",
        quote_token="USDC",
        pnl_currency="USD",
        entry_price=100.0,
        exit_price=101.5,
        quantity=1.0,
        gross_profit=1.5,
        fee_cost=0.1,
        checkpoint=0.4,
        net_profit=profit,
        status="closed",
    )


def test_usd_accounting_pair_rejects_cross_crypto_and_stable_stable() -> None:
    assert is_usd_accounting_pair("ETH", "USDC") is True
    assert is_usd_accounting_pair("WBTC", "WETH") is False
    assert is_usd_accounting_pair("USDT", "USDC") is False


def test_outcome_math_requires_matching_units_and_equation() -> None:
    valid, reason = validate_outcome_math(
        entry_price=100.0,
        exit_price=101.5,
        quantity=1.0,
        gross_profit=1.5,
        fee_cost=0.1,
        net_profit=1.4,
        base_token="ETH",
        quote_token="USDC",
    )
    assert (valid, reason) == (True, "valid")

    valid, reason = validate_outcome_math(
        entry_price=35.0,
        exit_price=68_000.0,
        quantity=0.01,
        gross_profit=679.65,
        fee_cost=0.1,
        net_profit=679.55,
        base_token="WBTC",
        quote_token="WETH",
    )
    assert valid is False
    assert reason == "pnl_currency_not_usd"


def test_outcome_commit_is_idempotent_and_summary_uses_same_population(tmp_path) -> None:
    db = TradingDatabase(str(tmp_path / "accounting.db"))
    assert _record(db) is True
    assert _record(db) is False

    summary = db.trade_outcome_summary("ghost")
    assert summary["closed"] == 1
    assert summary["profitable"] == 1
    assert summary["unprofitable"] == 0
    assert summary["net_profit"] == pytest.approx(1.4)
    assert summary["checkpoint"] == pytest.approx(0.4)
    assert summary["win_rate"] == pytest.approx(1.0)


def test_dashboard_accounting_excludes_legacy_cache(tmp_path) -> None:
    db = TradingDatabase(str(tmp_path / "accounting.db"))
    db.save_state({
        "ghost_trading": {
            "accounting_version": 0,
            "total_profit": 189.61,
            "stable_bank": 27.67,
            "positions": {"ETH-USDC": {}},
        }
    })

    snapshot = trading_accounting_snapshot(db)

    assert snapshot["version"] == ACCOUNTING_VERSION
    assert snapshot["ghost"]["net_profit"] == 0.0
    assert snapshot["ghost"]["closed"] == 0
    assert snapshot["ghost"]["open"] == 1
    assert snapshot["integrity"]["valid"] is False
    assert snapshot["integrity"]["legacy_cached_profit"] == pytest.approx(189.61)


def test_ghost_accounting_reconciles_balance_exposure_gross_and_fees(tmp_path) -> None:
    db = TradingDatabase(str(tmp_path / "reconcile.db"))
    assert _record(db, outcome_id="trade-1:exit:1", profit=1.4) is True
    db.save_state({
        "ghost_trading": {
            "accounting_version": ACCOUNTING_VERSION,
            "initial_bankroll": 25.0,
            "stable_bank": 0.4,
            "total_profit": 1.0,
            "positions": {
                "ETH-USDC": {"symbol": "ETH-USDC", "mode": "ghost", "size": 0.01, "entry_price": 200.0},
            },
            # Orphaned closed symbol exposure must be ignored in favour of open positions.
            "active_exposure": {"UNI-USDC": 50.72, "ETH-USDC": 2.0},
            "sim_quote_balances": {"base:USDC": 100.0, "arbitrum:USDC": 100.0},
        }
    })

    snapshot = trading_accounting_snapshot(db)
    ghost = snapshot["ghost"]

    assert ghost["gross_profit"] == pytest.approx(1.5)
    assert ghost["fee_cost"] == pytest.approx(0.1)
    assert ghost["net_profit"] == pytest.approx(1.4)
    assert ghost["gross_profit"] - ghost["fee_cost"] == pytest.approx(ghost["net_profit"])
    assert ghost["exposure"] == pytest.approx(2.0)
    assert ghost["active_exposure"] == {"ETH-USDC": pytest.approx(2.0)}
    assert ghost["balance"] == pytest.approx(25.0 + 1.4 - 2.0)
    assert ghost["sim_quote_balances"] == {"base:USDC": pytest.approx(24.4)}
    assert snapshot["integrity"]["valid"] is True


def test_accounting_distinguishes_simulated_equity_turnover_and_unrealized_pnl(tmp_path) -> None:
    db_path = tmp_path / "equity.db"
    db = TradingDatabase(str(db_path))
    assert db.record_trade_outcome(
        outcome_id="trade-eq-1:exit:1",
        trade_id="trade-eq-1",
        wallet="ghost",
        chain="base",
        symbol="ETH-USDC",
        session_id=2,
        base_token="ETH",
        quote_token="USDC",
        pnl_currency="USD",
        entry_price=100.0,
        exit_price=101.5,
        quantity=2.0,
        gross_profit=3.0,
        fee_cost=0.2,
        checkpoint=0.5,
        net_profit=2.8,
        status="closed",
    ) is True
    # Annulled outcome must be counted separately and excluded from closed PnL and turnover.
    assert db.record_trade_outcome(
        outcome_id="trade-annul-1:exit:1",
        trade_id="trade-annul-1",
        wallet="ghost",
        chain="base",
        symbol="ETH-USDC",
        session_id=2,
        base_token="ETH",
        quote_token="USDC",
        pnl_currency="USD",
        entry_price=100.0,
        exit_price=90.0,
        quantity=1.0,
        gross_profit=-10.0,
        fee_cost=0.1,
        checkpoint=0.0,
        net_profit=-10.1,
        status="annulled",
    ) is True
    with db._conn:
        db._conn.execute(
            "INSERT INTO market_stream(ts, chain, symbol, price, volume, raw) VALUES (?, ?, ?, ?, ?, ?)",
            (1_800_000_000.0, "base", "WETH-USDC", 230.0, 1000.0, "{}"),
        )
    db.save_state({
        "ghost_trading": {
            "accounting_version": ACCOUNTING_VERSION,
            "initial_bankroll": 25.0,
            "stable_bank": 0.5,
            "total_profit": 2.3,
            "positions": {
                "WETH-USDC": {"symbol": "WETH-USDC", "mode": "ghost", "size": 0.01, "entry_price": 200.0},
            },
        }
    })

    from services import trading_accounting as ta_mod

    readers = [db]
    ro_cls = getattr(ta_mod, "QueryOnlyAccountingDb", None)
    if ro_cls is not None:
        readers.append(ro_cls(db_path))
    for reader in readers:
        snap = trading_accounting_snapshot(reader)
        ghost = snap["ghost"]
        assert ghost["annulled"] == 1
        assert ghost["entry_turnover_usd"] == pytest.approx(200.0)
        assert ghost["exit_turnover_usd"] == pytest.approx(203.0)
        assert ghost["turnover_usd"] == pytest.approx(403.0)
        assert ghost["cash_balance"] == pytest.approx(25.8)
        assert ghost["balance"] == pytest.approx(25.8)
        assert ghost["exposure"] == pytest.approx(2.0)
        assert ghost["open_mark_value"] == pytest.approx(2.3)
        assert ghost["unrealized_pnl"] == pytest.approx(0.3)
        assert ghost["simulated_equity"] == pytest.approx(28.1)
        assert ghost["cash_balance"] + ghost["open_mark_value"] == pytest.approx(ghost["simulated_equity"])


def test_settled_live_accounting_requires_mocked_66_char_tx_hash_and_rejects_simulated_rows(tmp_path) -> None:
    from services.swap_service import SwapOutcome, SwapService

    db_path = tmp_path / "live_settled.db"
    db = TradingDatabase(str(db_path))

    valid_entry_tx = "0x" + ("a1" * 32)
    valid_exit_tx = "0x" + ("b2" * 32)
    fake_short_tx = "0x" + ("c3" * 16)  # 34-char UUID-style fake hash must NOT count as settled on-chain

    def _mock_swap_recorder(out: SwapOutcome, ctx: dict) -> None:
        if out.broadcast:
            db.log_trade(
                wallet="live",
                chain=str(ctx.get("chain") or "base"),
                symbol=str(ctx.get("symbol") or "WETH-USDC"),
                action="swap",
                status="live-swap-settled" if out.confirmed else "live-swap-unconfirmed",
                details={**ctx, "tx_hash": out.tx_hash, "route": out.route},
            )

    svc = SwapService.__new__(SwapService)
    svc.recorder = _mock_swap_recorder
    svc._swap_routed = lambda **kw: SwapOutcome(  # type: ignore[method-assign]
        ok=True,
        broadcast=True,
        tx_hash=valid_exit_tx,
        route="UniswapV3",
        confirmed=True,
    )
    outcome = svc.swap(
        chain="base",
        sell="0x4200000000000000000000000000000000000006",
        buy="0x833589fCD6eDb6E08f4c7C32D4f71b54bdA02913",
        amount_human="0.005",
        purpose="live_exit",
        symbol="WETH-USDC",
        trade_id="2:WETH-USDC:settled",
    )
    assert outcome.ok is True
    db.log_trade(
        wallet="live",
        chain="base",
        symbol="WETH-USDC",
        action="exit",
        status="live-exit",
        details={
            "outcome_id": "2:WETH-USDC:settled:exit:1",
            "trade_id": "2:WETH-USDC:settled",
            "entry_tx_hash": valid_entry_tx,
            "tx_hash": outcome.tx_hash,
            "route_used": "UniswapV3",
        },
    )
    assert db.record_trade_outcome(
        outcome_id="2:WETH-USDC:settled:exit:1",
        trade_id="2:WETH-USDC:settled",
        wallet="live",
        chain="base",
        symbol="WETH-USDC",
        session_id=2,
        base_token="WETH",
        quote_token="USDC",
        pnl_currency="USD",
        entry_price=2000.0,
        exit_price=2012.0,
        quantity=0.005,
        gross_profit=0.06,
        fee_cost=0.01,
        checkpoint=0.0,
        net_profit=0.05,
        status="closed",
    ) is True

    # Simulated/fixture row with a non-66-char hash must NEVER be counted as a settled live trade.
    db.log_trade(
        wallet="live",
        chain="base",
        symbol="WETH-USDC",
        action="exit",
        status="live-exit",
        details={
            "outcome_id": "2:WETH-USDC:fixture:exit:1",
            "trade_id": "2:WETH-USDC:fixture",
            "tx_hash": fake_short_tx,
        },
    )
    assert db.record_trade_outcome(
        outcome_id="2:WETH-USDC:fixture:exit:1",
        trade_id="2:WETH-USDC:fixture",
        wallet="live",
        chain="base",
        symbol="WETH-USDC",
        session_id=2,
        base_token="WETH",
        quote_token="USDC",
        pnl_currency="USD",
        entry_price=2000.0,
        exit_price=2200.0,
        quantity=0.05,
        gross_profit=10.0,
        fee_cost=0.01,
        checkpoint=0.0,
        net_profit=9.99,
        status="closed",
    ) is True

    from services import trading_accounting as ta_mod

    readers = [db]
    ro_cls = getattr(ta_mod, "QueryOnlyAccountingDb", None)
    if ro_cls is not None:
        readers.append(ro_cls(db_path))
    for reader in readers:
        snap = trading_accounting_snapshot(reader)
        live = snap["live"]
        assert live["closed"] == 2
        assert live["settled_closed"] == 1
        assert live["unverified_closed"] == 1
        assert live["settled_gross_profit"] == pytest.approx(0.06)
        assert live["settled_fee_cost"] == pytest.approx(0.01)
        assert live["settled_net_profit"] == pytest.approx(0.05)
        assert live["settled_turnover_usd"] == pytest.approx((2000.0 + 2012.0) * 0.005)

