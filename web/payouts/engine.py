"""Compute what may be paid out, from trades that actually closed.

The authoritative source is closed ``wallet='live'`` rows in ``trade_outcomes``
verified against 66-character ``0x...`` Base transaction hashes (on the outcome
or its matching ``live-exit`` row in ``trading_ops``). Ghost exits and annulled
rows are excluded -- simulated profit is not money -- and open positions are
excluded, because an unrealised gain is a price quote that can be gone before a
transfer confirms.

The sum is NET. Losses inside the window subtract, so a wallet cannot pay out
on its winners while quietly accumulating losers; that asymmetry is how a
"profitable" system drains itself.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import time
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
DB_PATH = ROOT / "storage" / "trading_cache.db"
_TX_HASH_66_RE = re.compile(r"^0x[0-9a-fA-F]{64}$")

#: Statuses that represent a CLOSED LIVE position with realised profit.
#: Ghost exits are deliberately absent, and live-swap-settled is excluded so a
#: single round trip that logs both live-exit and live-swap-settled is never counted twice.
REALISED_EXIT_STATUSES = ("live-exit",)


def _is_verified_tx(value: Any) -> bool:
    return bool(_TX_HASH_66_RE.match(str(value or "").strip()))


def _connect() -> Optional[sqlite3.Connection]:
    env_db = os.getenv("TRADING_DB_PATH")
    target = (
        Path(env_db)
        if env_db and DB_PATH == (ROOT / "storage" / "trading_cache.db")
        else Path(DB_PATH)
    )
    if not target.exists():
        return None
    try:
        return sqlite3.connect(f"file:{target.as_posix()}?mode=ro", uri=True)
    except Exception:  # noqa: BLE001 - a missing DB is "no profit", not a crash
        return None


def realised_profit_since(start_ts: float, end_ts: Optional[float] = None
                          ) -> Tuple[Decimal, int, float]:
    """Net realised profit in a window: ``(net_usd, trade_count, end_ts)``.

    Reads ``trade_outcomes`` (``wallet='live'``, ``status='closed'``, non-annulled)
    verified against 66-character ``0x...`` Base transaction hashes on the
    outcome or its ``live-exit`` row in ``trading_ops``, so pre-fix event-log
    artifacts and unverified/simulated rows can never alter payable profit.
    """
    end = float(end_ts if end_ts is not None else time.time())
    conn = _connect()
    if conn is None:
        return Decimal("0"), 0, end

    net = Decimal("0")
    count = 0
    try:
        has_outcomes_table = bool(
            conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='trade_outcomes'"
            ).fetchone()
        )
        if has_outcomes_table:
            raw_outcomes = conn.execute(
                "SELECT outcome_id, trade_id, net_profit, details "
                "FROM trade_outcomes "
                "WHERE wallet = 'live' AND status = 'closed' AND ts >= ? AND ts < ?",
                (float(start_ts), end),
            ).fetchall()
            if not raw_outcomes:
                return net, count, end

            staged: List[Tuple[str, str, Any, str]] = []
            needs_live_tx_lookup = False
            for oid, tid, net_profit, details in raw_outcomes:
                if net_profit is None:
                    continue
                try:
                    det = json.loads(details) if details else {}
                except Exception:  # noqa: BLE001
                    det = {}
                if not isinstance(det, dict):
                    det = {}
                if str(det.get("annulled") or "").lower() in ("1", "true", "yes"):
                    continue
                direct_tx = str(det.get("tx_hash") or det.get("exit_tx_hash") or "").strip()
                if not _is_verified_tx(direct_tx):
                    needs_live_tx_lookup = True
                staged.append((str(oid or "").strip(), str(tid or "").strip(), net_profit, direct_tx))

            if not staged:
                return net, count, end

            by_oid: Dict[str, str] = {}
            by_tid: Dict[str, str] = {}
            if needs_live_tx_lookup:
                try:
                    for (op_details,) in conn.execute(
                        "SELECT details FROM trading_ops WHERE status = 'live-exit'"
                    ):
                        try:
                            op_payload = json.loads(op_details) if op_details else {}
                        except Exception:  # noqa: BLE001
                            continue
                        if not isinstance(op_payload, dict):
                            continue
                        txh = str(op_payload.get("tx_hash") or "").strip()
                        if not _is_verified_tx(txh):
                            continue
                        oid_k = str(op_payload.get("outcome_id") or "").strip()
                        tid_k = str(op_payload.get("trade_id") or "").strip()
                        if oid_k:
                            by_oid[oid_k] = txh
                        if tid_k and tid_k not in by_tid:
                            by_tid[tid_k] = txh
                except sqlite3.OperationalError:
                    pass

            for oid_s, tid_s, net_profit, direct_tx in staged:
                matched_tx = (
                    direct_tx
                    if _is_verified_tx(direct_tx)
                    else (by_oid.get(oid_s) or by_tid.get(tid_s) or "")
                )
                if not _is_verified_tx(matched_tx):
                    continue
                try:
                    net += Decimal(str(float(net_profit)))
                except Exception:  # noqa: BLE001
                    continue
                count += 1
            return net, count, end

        placeholders = ",".join("?" for _ in REALISED_EXIT_STATUSES)
        seen_keys: set[str] = set()
        rows = conn.execute(
            f"SELECT details FROM trading_ops "
            f"WHERE ts >= ? AND ts < ? AND status IN ({placeholders})",
            (float(start_ts), end, *REALISED_EXIT_STATUSES),
        )
        for (details,) in rows:
            try:
                payload = json.loads(details) if details else {}
            except Exception:  # noqa: BLE001
                continue
            if not isinstance(payload, dict):
                continue
            txh = str(payload.get("tx_hash") or "").strip()
            if not _is_verified_tx(txh):
                continue
            dedup_key = str(payload.get("outcome_id") or payload.get("trade_id") or txh)
            if dedup_key in seen_keys:
                continue
            raw = payload.get("profit")
            if raw is None:
                continue
            try:
                net += Decimal(str(float(raw)))
            except Exception:  # noqa: BLE001
                continue
            seen_keys.add(dedup_key)
            count += 1
    except Exception:  # noqa: BLE001
        return Decimal("0"), 0, end
    finally:
        conn.close()

    return net, count, end


def wallet_usd(chain: Optional[str] = "base") -> Optional[Decimal]:
    """Spendable USD in the trading wallet, or None if it cannot be read.

    None is not zero. A payout must never be computed against an unreadable
    balance -- "we could not check the wallet" and "the wallet is empty" call
    for opposite actions, and only one of them is safe.
    """
    try:
        from services.wallet_reconciliation import (
            effective_token_usd,
            reconciled_wallet_snapshot,
        )
        snapshot = reconciled_wallet_snapshot()
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(snapshot, dict):
        return None

    # A STALE BALANCE IS AN UNREADABLE ONE.
    if snapshot.get("fresh") is False or str(snapshot.get("status") or "") == "stale":
        return None

    target_chain = str(chain or "").strip().lower()
    stable_symbols = {"USDC", "USDT", "DAI", "USDBC", "PYUSD", "USDS", "USDC.E"}
    stable_total = Decimal("0")
    found_any = False
    balances = snapshot.get("balances")
    if isinstance(balances, list):
        for row in balances:
            if not isinstance(row, dict):
                continue
            row_chain = str(row.get("chain") or "").strip().lower()
            if target_chain and row_chain and row_chain != target_chain:
                continue
            symbol = str(row.get("symbol") or row.get("asset") or "").upper()
            if symbol not in stable_symbols:
                continue
            qty_raw = row.get("quantity")
            qty_val: Optional[float] = None
            if qty_raw is not None:
                try:
                    qty_val = float(qty_raw)
                except (TypeError, ValueError):
                    qty_val = None
            raw_usd_val: Optional[float] = None
            for key in ("usd_value", "usd_amount", "value_usd", "usd"):
                value = row.get(key)
                if value is None:
                    continue
                try:
                    raw_usd_val = float(value)
                except Exception:  # noqa: BLE001
                    raw_usd_val = None
                break
            if qty_val is not None and qty_val > 0.0:
                resolved = effective_token_usd(symbol, qty_val, raw_usd_val if raw_usd_val is not None else 0.0)
                stable_total += Decimal(str(round(resolved, 8)))
                found_any = True
            elif raw_usd_val is not None:
                stable_total += Decimal(str(raw_usd_val))
                found_any = True

    if found_any:
        return stable_total

    return None


def plan_payout(destination, *, now: Optional[float] = None) -> Dict[str, Any]:
    """What this destination is owed right now, and why.

    Always returns a decision with a reason -- including when the answer is
    "nothing". A payout system that goes quiet is indistinguishable from one
    that is broken, and this one is moving real money.
    """
    from .models import Payout

    now_ts = float(now if now is not None else time.time())

    last = (Payout.objects
            .filter(destination=destination, status__in=("sent", "pending"))
            .order_by("-profit_window_end_ts")
            .first())
    window_start = float(last.profit_window_end_ts) if last else 0.0

    net, trades, window_end = realised_profit_since(window_start, now_ts)

    decision: Dict[str, Any] = {
        "destination_id": destination.pk,
        "destination": destination.name,
        "window_start_ts": window_start,
        "window_end_ts": window_end,
        "net_profit_usd": net,
        "trades_counted": trades,
        "amount_usd": Decimal("0"),
        "eligible": False,
        "reason": "",
    }

    if not destination.enabled:
        decision["reason"] = "destination disabled"
        return decision

    floor = Decimal(str(destination.min_net_profit_usd))
    if net <= floor:
        decision["reason"] = (
            f"net realised profit ${net:.2f} has not cleared the "
            f"${floor:.2f} floor")
        return decision

    # The share applies to profit ABOVE the floor, not to all of it. The floor
    # is capital the wallet keeps to go on trading with; paying a share of it
    # would shrink the book every time it grew.
    qualifying = net - floor
    amount = (qualifying * Decimal(str(destination.share))).quantize(Decimal("0.000001"))

    min_transfer = Decimal(str(destination.min_transfer_usd))
    if amount < min_transfer:
        decision["reason"] = (
            f"${amount:.2f} is below the ${min_transfer:.2f} minimum transfer; "
            f"letting it accumulate rather than paying it to the gas market")
        decision["net_profit_usd"] = net
        return decision

    balance = wallet_usd()
    if balance is None:
        decision["reason"] = "wallet balance unreadable; refusing to size a transfer blind"
        return decision

    reserve = Decimal(str(destination.reserve_usd))
    spendable = balance - reserve
    if spendable <= 0:
        decision["reason"] = (
            f"wallet ${balance:.2f} is at or below the ${reserve:.2f} reserve")
        return decision

    if amount > spendable:
        # Trim rather than skip: the profit was earned, and sending what the
        # wallet can afford is better than sending nothing until it can afford
        # all of it.
        amount = spendable.quantize(Decimal("0.000001"))
        decision["reason"] = f"trimmed to ${amount:.2f} to keep the ${reserve:.2f} reserve"
        if amount < min_transfer:
            decision["reason"] = (
                f"only ${amount:.2f} is free above the ${reserve:.2f} reserve, "
                f"below the ${min_transfer:.2f} minimum transfer")
            return decision

    decision["amount_usd"] = amount
    decision["qualifying_profit_usd"] = qualifying
    decision["eligible"] = True
    if not decision["reason"]:
        decision["reason"] = (
            f"{destination.share:.1%} of ${qualifying:.2f} earned above the "
            f"${floor:.2f} floor across {trades} closed trade(s)")
    return decision


def record_payout(destination, decision: Dict[str, Any]):
    """Persist a decision as a Payout row. Records skips too.

    A skipped payout is a fact worth keeping: it is the evidence that the
    system looked, and it is how a floor that never clears becomes visible
    instead of merely silent.
    """
    from .models import Payout

    return Payout.objects.create(
        destination=destination,
        amount_usd=decision.get("amount_usd") or Decimal("0"),
        qualifying_profit_usd=decision.get("qualifying_profit_usd")
        or decision.get("net_profit_usd") or Decimal("0"),
        profit_window_start_ts=float(decision.get("window_start_ts") or 0.0),
        profit_window_end_ts=float(decision.get("window_end_ts") or 0.0),
        trades_counted=int(decision.get("trades_counted") or 0),
        status="pending" if decision.get("eligible") else "skipped",
        reason=str(decision.get("reason") or "")[:256],
    )


def plan_all() -> List[Dict[str, Any]]:
    """Every enabled destination's current decision."""
    from .models import PayoutDestination

    return [plan_payout(d) for d in PayoutDestination.objects.filter(enabled=True)]
