"""Authoritative, idempotent trading accounting for dashboard and gates."""
from __future__ import annotations

import json
import math
import os
import re
import sqlite3
from pathlib import Path
from typing import Any, Dict, Iterable

ACCOUNTING_VERSION = 2
_SETTLED_TX_HASH_RE = re.compile(r"^0x[0-9a-fA-F]{64}$")
USD_STABLE_QUOTES = frozenset({
    "USDC", "USDT", "DAI", "USDBC", "USDC.E", "BUSD", "EURC", "TUSD", "FDUSD",
})


def is_usd_accounting_pair(base_token: str, quote_token: str) -> bool:
    """True only when the existing P&L formula produces USD-denominated output."""
    base = str(base_token or "").strip().upper()
    quote = str(quote_token or "").strip().upper()
    return bool(base and quote and base not in USD_STABLE_QUOTES and quote in USD_STABLE_QUOTES)


def is_usd_accounting_symbol(symbol: str) -> bool:
    """Same question asked of a ``BASE-QUOTE`` string.

    The pair form above is what ``trading/bot.py`` calls once a decision has
    already been computed; this is the form the SELECTOR needs, so a pair that
    can never produce a USD P&L is refused before it is given a price stream.

    Split raw rather than through ``trading/data_stream.py:_split_symbol``:
    that applies TOKEN_NORMALIZATION (WETH->ETH, USDBC->USDC), and normalising
    USDBC to USDC would turn a pair this predicate must judge on its literal
    tokens into a different pair. ``USD_STABLE_QUOTES`` already lists both
    spellings.

    A malformed symbol (no quote leg, or more than two legs) is refused. It
    cannot be judged, and ``is_usd_accounting_pair`` would refuse it at
    decision time anyway -- returning True here would only move the refusal
    later and spend a stream slot reaching it.
    """
    parts = [part for part in str(symbol or "").strip().upper().split("-") if part]
    if len(parts) != 2:
        return False
    return is_usd_accounting_pair(parts[0], parts[1])


def validate_outcome_math(
    *,
    entry_price: float,
    exit_price: float,
    quantity: float,
    gross_profit: float,
    fee_cost: float,
    net_profit: float,
    base_token: str,
    quote_token: str,
    tolerance: float = 1e-8,
) -> tuple[bool, str]:
    values = [entry_price, exit_price, quantity, gross_profit, fee_cost, net_profit]
    if not all(math.isfinite(float(value)) for value in values):
        return False, "non_finite_value"
    if entry_price <= 0.0 or exit_price <= 0.0 or quantity <= 0.0:
        return False, "non_positive_price_or_quantity"
    if fee_cost < 0.0:
        return False, "negative_fee"
    if not is_usd_accounting_pair(base_token, quote_token):
        return False, "pnl_currency_not_usd"
    expected_gross = (float(exit_price) - float(entry_price)) * float(quantity)
    scale = max(1.0, abs(expected_gross), abs(float(gross_profit)))
    if abs(expected_gross - float(gross_profit)) > max(tolerance, tolerance * scale):
        return False, "gross_profit_mismatch"
    expected_net = float(gross_profit) - float(fee_cost)
    scale = max(1.0, abs(expected_net), abs(float(net_profit)))
    if abs(expected_net - float(net_profit)) > max(tolerance, tolerance * scale):
        return False, "net_profit_mismatch"
    return True, "valid"


def _safe_float(value: Any) -> float:
    try:
        result = float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0
    return result if math.isfinite(result) else 0.0


def is_verified_tx_hash(value: Any) -> bool:
    return bool(_SETTLED_TX_HASH_RE.match(str(value or "").strip()))


def summarize_settled_live_cursor(cur: Any) -> Dict[str, Any]:
    """Join closed live trade_outcomes against 66-char tx-verified live-exit ops."""
    try:
        cur.execute(
            """
            SELECT outcome_id, trade_id, ts, entry_price, exit_price, quantity,
                   gross_profit, fee_cost, net_profit, details
            FROM trade_outcomes
            WHERE wallet='live' AND status='closed'
            """
        )
    except Exception:
        cur.execute(
            """
            SELECT outcome_id, trade_id, entry_price, exit_price, quantity,
                   gross_profit, fee_cost, net_profit, details
            FROM trade_outcomes
            WHERE wallet='live' AND status='closed'
            """
        )
    raw_outcomes = [dict(r) for r in (cur.fetchall() or [])]
    if not raw_outcomes:
        return {
            "settled_closed": 0,
            "unverified_closed": 0,
            "settled_entry_turnover_usd": 0.0,
            "settled_exit_turnover_usd": 0.0,
            "settled_turnover_usd": 0.0,
            "settled_gross_profit": 0.0,
            "settled_fee_cost": 0.0,
            "settled_net_profit": 0.0,
        }

    staged: list[tuple[Dict[str, Any], str]] = []
    needs_tx_lookup = False
    min_ts = float("inf")
    max_ts = 0.0
    for out in raw_outcomes:
        raw_det = out.get("details")
        try:
            out_det = raw_det if isinstance(raw_det, dict) else json.loads(raw_det or "{}")
        except Exception:
            out_det = {}
        if not isinstance(out_det, dict):
            out_det = {}
        if str(out_det.get("annulled") or "").lower() in ("1", "true", "yes"):
            continue
        direct_tx = str(out_det.get("tx_hash") or out_det.get("exit_tx_hash") or "").strip()
        if not is_verified_tx_hash(direct_tx):
            needs_tx_lookup = True
            ts_val = _safe_float(out.get("ts"))
            if ts_val > 0.0:
                min_ts = min(min_ts, ts_val)
                max_ts = max(max_ts, ts_val)
        staged.append((out, direct_tx))

    if not staged:
        return {
            "settled_closed": 0,
            "unverified_closed": 0,
            "settled_entry_turnover_usd": 0.0,
            "settled_exit_turnover_usd": 0.0,
            "settled_turnover_usd": 0.0,
            "settled_gross_profit": 0.0,
            "settled_fee_cost": 0.0,
            "settled_net_profit": 0.0,
        }

    by_outcome_id: Dict[str, str] = {}
    by_trade_id: Dict[str, str] = {}
    if needs_tx_lookup:
        try:
            if math.isfinite(min_ts) and max_ts > 0.0:
                cur.execute(
                    "SELECT details FROM trading_ops WHERE status='live-exit' AND ts >= ? AND ts <= ?",
                    (min_ts - 86400.0, max_ts + 86400.0),
                )
            else:
                cur.execute("SELECT details FROM trading_ops WHERE status='live-exit'")
        except Exception:
            cur.execute("SELECT details FROM trading_ops WHERE status='live-exit'")
        for op_row in cur.fetchall() or []:
            raw_det = op_row["details"] if hasattr(op_row, "keys") and "details" in op_row.keys() else op_row[0]
            try:
                det = raw_det if isinstance(raw_det, dict) else json.loads(raw_det or "{}")
            except Exception:
                det = {}
            if not isinstance(det, dict):
                continue
            txh = str(det.get("tx_hash") or "").strip()
            if not is_verified_tx_hash(txh):
                continue
            oid = str(det.get("outcome_id") or "").strip()
            tid = str(det.get("trade_id") or "").strip()
            if oid:
                by_outcome_id[oid] = txh
            if tid and tid not in by_trade_id:
                by_trade_id[tid] = txh

    settled_closed = 0
    unverified_closed = 0
    entry_turnover = 0.0
    exit_turnover = 0.0
    gross = 0.0
    fees = 0.0
    net = 0.0
    for out, direct_tx in staged:
        oid = str(out.get("outcome_id") or "").strip()
        tid = str(out.get("trade_id") or "").strip()
        matched_tx = (
            direct_tx if is_verified_tx_hash(direct_tx)
            else (by_outcome_id.get(oid) or by_trade_id.get(tid) or "")
        )
        if is_verified_tx_hash(matched_tx):
            settled_closed += 1
            qty = _safe_float(out.get("quantity"))
            entry_turnover += _safe_float(out.get("entry_price")) * qty
            exit_turnover += _safe_float(out.get("exit_price")) * qty
            gross += _safe_float(out.get("gross_profit"))
            fees += _safe_float(out.get("fee_cost"))
            net += _safe_float(out.get("net_profit"))
        else:
            unverified_closed += 1

    return {
        "settled_closed": settled_closed,
        "unverified_closed": unverified_closed,
        "settled_entry_turnover_usd": entry_turnover,
        "settled_exit_turnover_usd": exit_turnover,
        "settled_turnover_usd": entry_turnover + exit_turnover,
        "settled_gross_profit": gross,
        "settled_fee_cost": fees,
        "settled_net_profit": net,
    }


class QueryOnlyAccountingDb:
    """WAL-friendly query-only SQLite adapter matching TradingDatabase accounting methods."""

    def __init__(self, db_file: Path | str, timeout: float = 1.5) -> None:
        self._db_file = Path(db_file)
        self._timeout = timeout

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(str(self._db_file), timeout=self._timeout)
        con.execute(f"PRAGMA busy_timeout = {max(250, int(self._timeout * 1000))}")
        con.execute("PRAGMA query_only = ON")
        con.row_factory = sqlite3.Row
        return con

    def load_state(self) -> Dict[str, Any]:
        con = self._connect()
        try:
            row = con.execute("SELECT value FROM kv_store WHERE key = 'state'").fetchone()
            return json.loads(row[0]) if row and row[0] else {}
        except Exception:
            return {}
        finally:
            con.close()

    def trade_outcome_summary(self, wallet: str) -> Dict[str, Any]:
        con = self._connect()
        try:
            row = con.execute(
                """
                SELECT COALESCE(SUM(CASE WHEN status='closed' THEN 1 ELSE 0 END), 0) AS closed,
                       COALESCE(SUM(CASE WHEN status='annulled' THEN 1 ELSE 0 END), 0) AS annulled,
                       COALESCE(SUM(CASE WHEN status='closed' THEN entry_price * quantity ELSE 0.0 END), 0.0) AS entry_turnover_usd,
                       COALESCE(SUM(CASE WHEN status='closed' THEN exit_price * quantity ELSE 0.0 END), 0.0) AS exit_turnover_usd,
                       COALESCE(SUM(CASE WHEN status='closed' THEN gross_profit ELSE 0.0 END), 0.0) AS gross_profit,
                       COALESCE(SUM(CASE WHEN status='closed' THEN net_profit ELSE 0.0 END), 0.0) AS net_profit,
                       COALESCE(SUM(CASE WHEN status='closed' THEN checkpoint ELSE 0.0 END), 0.0) AS checkpoint,
                       COALESCE(SUM(CASE WHEN status='closed' THEN fee_cost ELSE 0.0 END), 0.0) AS fees,
                       COALESCE(SUM(CASE WHEN status='closed' AND net_profit > 0 THEN 1 ELSE 0 END), 0) AS profitable,
                       COALESCE(SUM(CASE WHEN status='closed' AND net_profit <= 0 THEN 1 ELSE 0 END), 0) AS unprofitable,
                       MAX(CASE WHEN status='closed' THEN ts ELSE NULL END) AS updated_at
                FROM trade_outcomes
                WHERE wallet=?
                """,
                (str(wallet),),
            ).fetchone()
            payload = dict(row or {})
            closed = int(payload.get("closed") or 0)
            profitable = int(payload.get("profitable") or 0)
            fees = float(payload.get("fees") or 0.0)
            entry_turnover = float(payload.get("entry_turnover_usd") or 0.0)
            exit_turnover = float(payload.get("exit_turnover_usd") or 0.0)
            return {
                "closed": closed,
                "annulled": int(payload.get("annulled") or 0),
                "profitable": profitable,
                "unprofitable": int(payload.get("unprofitable") or 0),
                "entry_turnover_usd": entry_turnover,
                "exit_turnover_usd": exit_turnover,
                "turnover_usd": entry_turnover + exit_turnover,
                "gross_profit": float(payload.get("gross_profit") or 0.0),
                "fee_cost": fees,
                "fees": fees,
                "net_profit": float(payload.get("net_profit") or 0.0),
                "checkpoint": float(payload.get("checkpoint") or 0.0),
                "win_rate": profitable / closed if closed else 0.0,
                "updated_at": payload.get("updated_at"),
            }
        finally:
            con.close()

    def latest_market_prices(self, symbols: Iterable[str]) -> Dict[str, float]:
        wanted = sorted({str(s or "").strip().upper() for s in symbols if str(s or "").strip()})
        if not wanted:
            return {}
        con = self._connect()
        try:
            out: Dict[str, float] = {}
            for sym in wanted:
                row = con.execute(
                    "SELECT price FROM market_stream WHERE symbol=? ORDER BY ts DESC LIMIT 1",
                    (sym,),
                ).fetchone()
                if row is not None:
                    px = _safe_float(row["price"])
                    if px > 0.0:
                        out[sym] = px
            return out
        except Exception:
            return {}
        finally:
            con.close()

    def settled_live_outcome_summary(self) -> Dict[str, Any]:
        con = self._connect()
        try:
            return summarize_settled_live_cursor(con.cursor())
        except Exception:
            return {
                "settled_closed": 0,
                "unverified_closed": 0,
                "settled_entry_turnover_usd": 0.0,
                "settled_exit_turnover_usd": 0.0,
                "settled_turnover_usd": 0.0,
                "settled_gross_profit": 0.0,
                "settled_fee_cost": 0.0,
                "settled_net_profit": 0.0,
            }
        finally:
            con.close()

    def closed_ghost_trade_ids(self, trade_ids: Iterable[str]) -> set[str]:
        wanted = sorted({str(t or "").strip() for t in trade_ids if str(t or "").strip()})
        if not wanted:
            return set()
        con = self._connect()
        try:
            ph = ",".join("?" * len(wanted))
            rows = con.execute(
                f"SELECT trade_id FROM trade_outcomes WHERE wallet='ghost' AND status='closed' AND trade_id IN ({ph})",
                wanted,
            ).fetchall()
            return {str(r[0]) for r in (rows or []) if r and r[0]}
        except Exception:
            return set()
        finally:
            con.close()

    def fetch_trade_outcomes(self, limit: int = 20) -> list[Dict[str, Any]]:
        con = self._connect()
        try:
            rows = con.execute(
                "SELECT * FROM trade_outcomes ORDER BY ts DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
            out = []
            for r in rows:
                item = dict(r)
                if isinstance(item.get("details"), str):
                    try:
                        item["details"] = json.loads(item["details"] or "{}")
                    except Exception:
                        pass
                out.append(item)
            return out
        except Exception:
            return []
        finally:
            con.close()


def trading_accounting_snapshot(db: Any) -> Dict[str, Any]:
    """Return one population for P&L, equity, exposure, turnover, and verified settled live trades."""
    state = db.load_state() or {}
    ghost_state = state.get("ghost_trading") if isinstance(state, dict) else {}
    ghost_state = ghost_state if isinstance(ghost_state, dict) else {}
    raw_positions = ghost_state.get("positions") if isinstance(ghost_state.get("positions"), dict) else {}

    cand_ghost_tids = [
        str(pos.get("trade_id") or "").strip()
        for pos in raw_positions.values()
        if isinstance(pos, dict)
        and str(pos.get("mode") or "ghost").lower() != "live"
        and str(pos.get("trade_id") or "").strip()
    ]
    closed_ghost_tids: set[str] = set()
    if cand_ghost_tids and hasattr(db, "closed_ghost_trade_ids"):
        try:
            closed_ghost_tids = set(db.closed_ghost_trade_ids(cand_ghost_tids) or set())
        except Exception:
            closed_ghost_tids = set()

    positions: Dict[str, Any] = {}
    for raw_sym, pos in raw_positions.items():
        if isinstance(pos, dict) and str(pos.get("mode") or "ghost").lower() != "live":
            tid = str(pos.get("trade_id") or "").strip()
            if tid and tid in closed_ghost_tids:
                continue
        positions[raw_sym] = pos

    ghost = dict(db.trade_outcome_summary("ghost"))
    live = dict(db.trade_outcome_summary("live"))

    open_symbols = [
        str((pos.get("symbol") if isinstance(pos, dict) else None) or raw_sym or "").upper()
        for raw_sym, pos in positions.items()
        if str((pos.get("symbol") if isinstance(pos, dict) else None) or raw_sym or "").strip()
    ]
    latest_prices: Dict[str, float] = {}
    if open_symbols and hasattr(db, "latest_market_prices"):
        try:
            latest_prices = dict(db.latest_market_prices(open_symbols) or {})
        except Exception:
            latest_prices = {}

    ghost_open_exposure: Dict[str, float] = {}
    ghost_open_mark: Dict[str, float] = {}
    live_open_exposure: Dict[str, float] = {}
    live_open_mark: Dict[str, float] = {}
    for raw_sym, pos in positions.items():
        if not isinstance(pos, dict):
            continue
        sym = str(pos.get("symbol") or raw_sym or "").upper()
        size = max(0.0, _safe_float(pos.get("size")))
        entry_px = max(0.0, _safe_float(pos.get("entry_price")))
        notional = size * entry_px
        mark_px = (
            latest_prices.get(sym)
            or _safe_float(pos.get("mark_price") or pos.get("last_price"))
            or entry_px
        )
        mark_val = size * max(0.0, mark_px)
        if str(pos.get("mode") or "ghost").lower() == "live":
            if sym and notional > 0.0:
                live_open_exposure[sym] = live_open_exposure.get(sym, 0.0) + notional
                live_open_mark[sym] = live_open_mark.get(sym, 0.0) + mark_val
        else:
            if sym and notional > 0.0:
                ghost_open_exposure[sym] = ghost_open_exposure.get(sym, 0.0) + notional
                ghost_open_mark[sym] = ghost_open_mark.get(sym, 0.0) + mark_val

    ghost_open_count = sum(
        1 for pos in positions.values()
        if not isinstance(pos, dict) or str(pos.get("mode") or "ghost").lower() != "live"
    )
    live_open_count = sum(
        1 for pos in positions.values()
        if isinstance(pos, dict) and str(pos.get("mode") or "").lower() == "live"
    )
    ghost["open"] = ghost_open_count
    ghost["total"] = int(ghost["closed"]) + int(ghost["open"])
    ghost["annulled"] = int(ghost.get("annulled") or 0)
    live["open"] = live_open_count
    live["total"] = int(live["closed"]) + int(live["open"])
    live["annulled"] = int(live.get("annulled") or 0)

    ghost_gross = _safe_float(ghost.get("gross_profit"))
    ghost_fee_cost = _safe_float(ghost.get("fee_cost", ghost.get("fees")))
    verified_profit = _safe_float(ghost.get("net_profit"))
    ghost_exposure = float(sum(ghost_open_exposure.values()))
    ghost_mark_value = float(sum(ghost_open_mark.values()))
    ghost_unrealized = ghost_mark_value - ghost_exposure
    default_bankroll = _safe_float(os.getenv("GHOST_SIM_PER_CHAIN_USD", "25.0")) or 25.0
    initial_bankroll = _safe_float(ghost_state.get("initial_bankroll"))
    if initial_bankroll <= 0.0:
        initial_bankroll = default_bankroll
    ghost_cash_balance = max(0.0, initial_bankroll + verified_profit - ghost_exposure)
    ghost_simulated_equity = max(0.0, initial_bankroll + verified_profit + ghost_unrealized)
    focus_chain = (os.getenv("LIVE_FOCUS_CHAIN") or "base").strip().lower() or "base"

    ghost_entry_turnover = _safe_float(ghost.get("entry_turnover_usd"))
    ghost_exit_turnover = _safe_float(ghost.get("exit_turnover_usd"))
    ghost["entry_turnover_usd"] = ghost_entry_turnover
    ghost["exit_turnover_usd"] = ghost_exit_turnover
    ghost["turnover_usd"] = _safe_float(ghost.get("turnover_usd")) or (ghost_entry_turnover + ghost_exit_turnover)
    ghost["gross_profit"] = ghost_gross
    ghost["realized_gross_profit"] = ghost_gross
    ghost["fee_cost"] = ghost_fee_cost
    ghost["fees"] = ghost_fee_cost
    ghost["realized_net_profit"] = verified_profit
    ghost["initial_bankroll"] = initial_bankroll
    ghost["exposure"] = ghost_exposure
    ghost["active_exposure"] = ghost_open_exposure
    ghost["open_mark_value"] = ghost_mark_value
    ghost["active_mark_value"] = ghost_open_mark
    ghost["unrealized_pnl"] = ghost_unrealized
    ghost["cash_balance"] = ghost_cash_balance
    ghost["balance"] = ghost_cash_balance
    ghost["simulated_equity"] = ghost_simulated_equity
    ghost["sim_quote_balances"] = {f"{focus_chain}:USDC": ghost_cash_balance}

    live_gross = _safe_float(live.get("gross_profit"))
    live_fee_cost = _safe_float(live.get("fee_cost", live.get("fees")))
    live_net = _safe_float(live.get("net_profit"))
    live_exposure = float(sum(live_open_exposure.values()))
    live_mark_value = float(sum(live_open_mark.values()))
    live_entry_turnover = _safe_float(live.get("entry_turnover_usd"))
    live_exit_turnover = _safe_float(live.get("exit_turnover_usd"))
    live["entry_turnover_usd"] = live_entry_turnover
    live["exit_turnover_usd"] = live_exit_turnover
    live["turnover_usd"] = _safe_float(live.get("turnover_usd")) or (live_entry_turnover + live_exit_turnover)
    live["gross_profit"] = live_gross
    live["realized_gross_profit"] = live_gross
    live["fee_cost"] = live_fee_cost
    live["fees"] = live_fee_cost
    live["realized_net_profit"] = live_net
    live["exposure"] = live_exposure
    live["active_exposure"] = live_open_exposure
    live["open_mark_value"] = live_mark_value
    live["active_mark_value"] = live_open_mark
    live["unrealized_pnl"] = live_mark_value - live_exposure

    settled_live = {
        "settled_closed": 0,
        "unverified_closed": int(live["closed"]),
        "settled_entry_turnover_usd": 0.0,
        "settled_exit_turnover_usd": 0.0,
        "settled_turnover_usd": 0.0,
        "settled_gross_profit": 0.0,
        "settled_fee_cost": 0.0,
        "settled_net_profit": 0.0,
    }
    if hasattr(db, "settled_live_outcome_summary"):
        try:
            settled_live = dict(db.settled_live_outcome_summary() or settled_live)
        except Exception:
            pass
    live.update(settled_live)

    version = int(ghost_state.get("accounting_version") or 0)
    cached_profit = _safe_float(ghost_state.get("total_profit"))
    cached_bank = _safe_float(ghost_state.get("stable_bank"))
    cache_consistent = version >= ACCOUNTING_VERSION and math.isclose(
        cached_profit + cached_bank,
        verified_profit,
        rel_tol=1e-9,
        abs_tol=1e-8,
    )
    quarantine = ghost_state.get("legacy_quarantine")
    return {
        "version": ACCOUNTING_VERSION,
        "source": "trade_outcomes",
        "ghost": ghost,
        "live": live,
        "recent_outcomes": db.fetch_trade_outcomes(limit=20),
        "integrity": {
            "valid": cache_consistent,
            "cache_consistent": cache_consistent,
            "state_accounting_version": version,
            "legacy_quarantined": isinstance(quarantine, dict),
            "legacy_cached_profit": cached_profit,
            "legacy_cached_bank": cached_bank,
            "verified_profit": verified_profit,
            "reason": "valid" if cache_consistent else "legacy_or_divergent_aggregate_excluded",
        },
    }
