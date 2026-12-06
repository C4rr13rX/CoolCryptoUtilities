"""Overshoot take-profit rows must be named by exit/target ratio, never gain size."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from scripts.annul_overshoot_take_profits import (
    DEFAULT_FEE_RATE,
    apply_corrections,
    judge_overshoot_row,
    scan_overshoot_rows,
)


def _make_db(tmp_path: Path) -> Path:
    db_path = tmp_path / "test_outcomes.db"
    con = sqlite3.connect(str(db_path))
    con.execute(
        "CREATE TABLE trading_ops ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, wallet TEXT, chain TEXT, "
        "symbol TEXT, action TEXT, status TEXT, details TEXT)"
    )
    con.execute(
        "CREATE TABLE trade_outcomes ("
        "outcome_id TEXT PRIMARY KEY, trade_id TEXT, wallet TEXT, chain TEXT, "
        "symbol TEXT, entry_price REAL, exit_price REAL, quantity REAL, "
        "gross_profit REAL, fee_cost REAL, net_profit REAL, status TEXT, "
        "ts REAL, details TEXT)"
    )
    con.commit()
    con.close()
    return db_path


def _insert_round_trip(
    db_path: Path,
    *,
    hash_id: str,
    symbol: str,
    strategy_id: str,
    entry_price: float,
    target_price: float | None,
    exit_price: float,
    quantity: float = 10.0,
    fee_cost: float = 0.01,
    reason: str = "take_profit_limit",
    ts: float = 1_790_000_000.0,
) -> None:
    con = sqlite3.connect(str(db_path))
    trade_id = f"2:{symbol}:{hash_id}"
    if target_price is not None:
        con.execute(
            "INSERT INTO trading_ops (ts, wallet, chain, symbol, action, status, details) "
            "VALUES (?, 'ghost', 'base', ?, 'enter', 'ghost-entry', ?)",
            (
                ts - 60.0,
                symbol,
                json.dumps(
                    {
                        "trade_id": trade_id,
                        "strategy_id": strategy_id,
                        "target_price": target_price,
                    }
                ),
            ),
        )
    gross = (exit_price - entry_price) * quantity
    net = gross - fee_cost
    con.execute(
        "INSERT INTO trade_outcomes VALUES (?, ?, 'ghost', 'base', ?, ?, ?, ?, ?, ?, ?, 'closed', ?, ?)",
        (
            f"{trade_id}:exit:1",
            trade_id,
            symbol,
            entry_price,
            exit_price,
            quantity,
            gross,
            fee_cost,
            net,
            ts,
            json.dumps({"mode": "ghost", "reason": reason, "strategy_id": strategy_id}),
        ),
    )
    con.commit()
    con.close()


def test_large_legitimate_winner_at_its_own_target_is_kept_while_small_overshoot_is_caught(
    tmp_path: Path,
) -> None:
    """A size threshold gets BOTH of these wrong:
    - BIG_WIN (+30% return, target +30%, exit/target = 1.000) is a real fill at its limit -> KEEP.
    - SMALL_OVERSHOOT (+4% return, target +0.8%, exit/target = 1.0317 > 1+fee) is a gap fill -> CATCH.
    """
    db_path = _make_db(tmp_path)
    _insert_round_trip(
        db_path,
        hash_id="aaa111",
        symbol="WETH-USDC",
        strategy_id="money_button",
        entry_price=1.00,
        target_price=1.30,
        exit_price=1.3005,  # +30.05% gain, but only 0.038% past its 1.30 target (< 0.3187% fee)
    )
    _insert_round_trip(
        db_path,
        hash_id="bbb222",
        symbol="BSTONK-USDC",
        strategy_id="atf_static",
        entry_price=1.00,
        target_price=1.008,
        exit_price=1.040,  # only +4.0% gain, but 3.17% past its 1.008 target (> 0.3187% fee)
    )

    con = sqlite3.connect(str(db_path))
    rows = {r["symbol"]: r for r in scan_overshoot_rows(con, fee_rate=DEFAULT_FEE_RATE)}
    con.close()

    assert rows["WETH-USDC"]["is_overshoot"] is False
    assert rows["WETH-USDC"]["verdict"] == "at_or_within_limit"

    assert rows["BSTONK-USDC"]["is_overshoot"] is True
    assert rows["BSTONK-USDC"]["verdict"] == "overshoot"
    assert rows["BSTONK-USDC"]["target_ratio"] == pytest.approx(1.040 / 1.008)


def test_missing_entry_target_is_marked_unknown_and_never_guessed(tmp_path: Path) -> None:
    """A row with no recoverable target_price must not be annulled or repriced on a guessed limit."""
    db_path = _make_db(tmp_path)
    _insert_round_trip(
        db_path,
        hash_id="ccc333",
        symbol="UNI-USDC",
        strategy_id="rsi_reversal@1w",
        entry_price=2.859,
        target_price=None,
        exit_price=6.3723,
    )

    res = apply_corrections(db_path, action="reprice", backup=False)
    assert res["modified"] == 0

    con = sqlite3.connect(str(db_path))
    status, exit_px = con.execute(
        "SELECT status, exit_price FROM trade_outcomes WHERE symbol='UNI-USDC'"
    ).fetchone()
    con.close()
    assert status == "closed"
    assert exit_px == pytest.approx(6.3723)


def test_reprice_clamps_overshoot_to_its_own_limit_and_leaves_non_limit_exits_untouched(
    tmp_path: Path,
) -> None:
    db_path = _make_db(tmp_path)
    _insert_round_trip(
        db_path,
        hash_id="ddd444",
        symbol="AERO-USDC",
        strategy_id="atf_static",
        entry_price=1.00,
        target_price=1.05,
        exit_price=1.25,
        quantity=2.0,
        fee_cost=0.01,
        reason="take_profit_limit",
    )
    _insert_round_trip(
        db_path,
        hash_id="eee555",
        symbol="CBBTC-USDC",
        strategy_id="atf_static",
        entry_price=1.00,
        target_price=1.05,
        exit_price=0.95,
        quantity=2.0,
        fee_cost=0.01,
        reason="stop_loss",
    )

    res = apply_corrections(db_path, action="reprice", fee_rate=DEFAULT_FEE_RATE, backup=False)
    assert res["modified"] == 1

    expected_fill = 1.05 * (1.0 + DEFAULT_FEE_RATE)
    expected_gross = (expected_fill - 1.00) * 2.0
    expected_net = expected_gross - 0.01

    con = sqlite3.connect(str(db_path))
    exit_px, gross, net = con.execute(
        "SELECT exit_price, gross_profit, net_profit FROM trade_outcomes WHERE symbol='AERO-USDC'"
    ).fetchone()
    con.close()
    assert exit_px == pytest.approx(expected_fill)
    assert gross == pytest.approx(expected_gross)
    assert net == pytest.approx(expected_net)


def test_judge_overshoot_row_ignores_gain_size_completely() -> None:
    huge_real_win = judge_overshoot_row(
        entry_price=10.0,
        exit_price=18.0,  # +80% gain!
        quantity=1.0,
        gross_profit=8.0,
        net_profit=7.95,
        fee_cost=0.05,
        reason="target_hit",
        target_price=18.0,  # target was 18.0 -> ratio 1.000
    )
    assert huge_real_win["is_overshoot"] is False


def test_recover_entry_metadata_uses_status_ts_index_without_symbol_scan(tmp_path: Path) -> None:
    """Ensure ghost-entry lookup recovers target_price on large (>10k rowid) tables without symbol scan."""
    from scripts.annul_overshoot_take_profits import recover_entry_metadata

    db_path = _make_db(tmp_path)
    _insert_round_trip(
        db_path,
        hash_id="idx999",
        symbol="WETH-USDC",
        strategy_id="money_button",
        entry_price=2000.0,
        target_price=2015.0,
        exit_price=2040.0,
    )
    con = sqlite3.connect(str(db_path))
    # Force MAX(rowid) > 10_000 so the small-table symbol fallback cannot mask a broken status='ghost-entry' seek,
    # and store the entry under a mismatched symbol column to prove only the status+ts index path ran.
    con.execute("UPDATE trading_ops SET symbol = 'OTHER-PAIR' WHERE action = 'enter'")
    con.execute(
        "INSERT INTO trading_ops (rowid, ts, wallet, chain, symbol, action, status, details) "
        "VALUES (20001, 1790000001.0, 'ghost', 'base', 'NOISE-USDC', 'hold', 'hold', '{}')"
    )
    con.commit()
    meta = recover_entry_metadata(
        con,
        symbol="WETH-USDC",
        trade_id="2:WETH-USDC:idx999",
        outcome_ts=1_790_000_000.0,
    )
    con.close()
    assert meta["target_price"] == pytest.approx(2015.0)
    assert meta["strategy_id"] == "money_button"


def test_apply_corrections_reconciles_two_column_kv_store_and_skips_non_limit_metadata_scans(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Production kv_store has schema (key, value) with no updated_at column, and time_take_profit
    exits must not trigger 14-day trading_ops metadata scans."""
    import scripts.annul_overshoot_take_profits as mod

    db_path = _make_db(tmp_path)
    con = sqlite3.connect(str(db_path))
    con.execute("CREATE TABLE kv_store (key TEXT PRIMARY KEY, value TEXT)")
    con.execute(
        "INSERT INTO kv_store (key, value) VALUES ('state', ?)",
        (
            json.dumps(
                {
                    "ghost_trading": {
                        "total_trades": 99,
                        "wins": 99,
                        "total_profit": 99.0,
                        "realized_profit": 99.0,
                        "stable_bank": 12.0,
                        "active_exposure": {},
                        "sim_quote_balances": {"base:USDC": 124.0},
                    }
                }
            ),
        ),
    )
    con.commit()
    con.close()

    _insert_round_trip(
        db_path,
        hash_id="lim001",
        symbol="AERO-USDC",
        strategy_id="atf_static",
        entry_price=1.00,
        target_price=1.05,
        exit_price=1.25,
        quantity=2.0,
        fee_cost=0.01,
        reason="take_profit_limit",
    )
    _insert_round_trip(
        db_path,
        hash_id="tim002",
        symbol="AAVE-USDC",
        strategy_id="atf_static",
        entry_price=100.0,
        target_price=None,
        exit_price=103.5,
        quantity=1.0,
        fee_cost=0.01,
        reason="time_take_profit:3.50",
    )

    real_recover = mod.recover_entry_metadata
    scanned_symbols: list[str] = []

    def _counting_recover(conn, *, symbol: str, trade_id, outcome_ts: float):
        scanned_symbols.append(symbol)
        return real_recover(conn, symbol=symbol, trade_id=trade_id, outcome_ts=outcome_ts)

    monkeypatch.setattr(mod, "recover_entry_metadata", _counting_recover)
    res = apply_corrections(db_path, action="reprice", fee_rate=DEFAULT_FEE_RATE, backup=False)
    assert res["modified"] == 1
    assert scanned_symbols == ["AERO-USDC"]

    con = sqlite3.connect(str(db_path))
    kv_state = json.loads(con.execute("SELECT value FROM kv_store WHERE key = 'state'").fetchone()[0])
    expected_sum = con.execute(
        "SELECT SUM(net_profit) FROM trade_outcomes WHERE wallet = 'ghost' AND status = 'closed'"
    ).fetchone()[0]
    con.close()

    gt = kv_state["ghost_trading"]
    assert gt["total_trades"] == 2
    assert gt["total_profit"] == pytest.approx(expected_sum)
    assert gt["realized_profit"] == pytest.approx(expected_sum)
    assert gt["sim_quote_balances"]["base:USDC"] == pytest.approx(25.0 + expected_sum)

