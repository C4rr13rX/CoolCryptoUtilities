from __future__ import annotations

import os
import re
import sys
import json
import threading
import time
from pathlib import Path
from typing import Any, Dict

from django.db.models import Count
from rest_framework import generics, status
from rest_framework.request import Request
from rest_framework.response import Response
from rest_framework.views import APIView

from .models import Advisory, FeedbackEvent, MetricEntry, TradeLog
from .serializers import (
    AdvisorySerializer,
    FeedbackEventSerializer,
    MetricEntrySerializer,
    TradeLogSerializer,
)

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from db import get_db  # noqa: E402
from services.wallet_reconciliation import (  # noqa: E402
    effective_token_usd,
    reconciled_wallet_snapshot,
    request_wallet_refresh,
)
from services.trading_accounting import (  # noqa: E402
    QueryOnlyAccountingDb,
    USD_STABLE_QUOTES,
    is_verified_tx_hash,
    trading_accounting_snapshot,
)


def reconcile_readiness_wallet_state(
    wallet_state: Dict[str, Any] | None,
    wallet_snapshot: Dict[str, Any] | None,
) -> Dict[str, Any]:
    """Reconcile stale stablecoin USD marks and bogus dust classifications in readiness wallet_state."""
    ws = dict(wallet_state or {})
    snap = wallet_snapshot if isinstance(wallet_snapshot, dict) else {}
    rows = snap.get("balances") if isinstance(snap.get("balances"), list) else []
    if not rows:
        return ws

    focus_chain = str(ws.get("focus_chain") or "base").strip().lower() or "base"
    dust_floor = _safe_float(ws.get("dust_threshold_usd"), 0.05) or 0.05
    focus_stable = 0.0
    total_stable = 0.0
    total_usd = 0.0
    non_dust_focus_symbols: set[str] = set()
    for raw in rows:
        if not isinstance(raw, dict):
            continue
        sym = str(raw.get("symbol") or "").strip().upper()
        ch = str(raw.get("chain") or "").strip().lower()
        qty = _safe_float(raw.get("quantity"))
        if qty <= 0.0 or not sym:
            continue
        usd = effective_token_usd(sym, qty, _safe_float(raw.get("usd_amount", raw.get("usd"))))
        total_usd += usd
        if sym in USD_STABLE_QUOTES:
            total_stable += qty
            if ch == focus_chain:
                focus_stable += qty
        if ch == focus_chain and usd > dust_floor:
            non_dust_focus_symbols.add(sym)

    ws["stable_usd"] = round(focus_stable, 6)
    ws["stable_usd_total"] = round(total_stable, 6)
    ws["cached_capital_total_usd"] = round(total_usd, 6)
    if snap.get("fresh") and snap.get("total_usd") is not None:
        ws["capital_total_usd"] = round(_safe_float(snap.get("total_usd")), 6)
    else:
        ws["capital_total_usd"] = round(total_usd, 6)
    if isinstance(ws.get("dust_tokens"), list):
        ws["dust_tokens"] = [
            tok for tok in ws["dust_tokens"]
            if str(tok or "").strip().upper() not in non_dust_focus_symbols
        ]
    return ws


def reconcile_transition_plan_wallet(
    transition: Dict[str, Any] | None,
    wallet_snapshot: Dict[str, Any] | None,
) -> Dict[str, Any]:
    """Reconcile stale stablecoin marks ($18.1865 USDC / $0 USDT dust) across transition_plan wallet_state, risk_flags, and capital_plan."""
    tp = dict(transition or {})
    snap = wallet_snapshot if isinstance(wallet_snapshot, dict) else {}
    rows = snap.get("balances") if isinstance(snap.get("balances"), list) else []
    if not tp or not rows:
        return tp

    ws_in = tp.get("wallet_state") if isinstance(tp.get("wallet_state"), dict) else {}
    reconciled_ws = reconcile_readiness_wallet_state(ws_in, snap)
    if ws_in:
        tp["wallet_state"] = reconciled_ws

    focus_stable = _safe_float(reconciled_ws.get("stable_usd"))
    stable_deficit = _safe_float(reconciled_ws.get("stable_deficit_usd"))
    native_gap = _safe_float(reconciled_ws.get("native_buffer_gap_usd"))
    deployable_stable = round(max(0.0, focus_stable - stable_deficit - native_gap), 6)

    if isinstance(tp.get("risk_flags"), dict):
        rf = dict(tp["risk_flags"])
        if "deployable_stable_usd" in rf:
            rf["deployable_stable_usd"] = deployable_stable
        tp["risk_flags"] = rf

    if isinstance(tp.get("capital_plan"), dict):
        cp = dict(tp["capital_plan"])
        if "wallet_stable_usd" in cp:
            cp["wallet_stable_usd"] = round(focus_stable, 6)
        if "deployable_stable_usd" in cp:
            cp["deployable_stable_usd"] = deployable_stable
        if "safe_live_bankroll_usd" in cp:
            cp["safe_live_bankroll_usd"] = deployable_stable
        if isinstance(cp.get("live_ramp_schedule"), dict):
            ramp = dict(cp["live_ramp_schedule"])
            if "deployable_stable_usd" in ramp:
                ramp["deployable_stable_usd"] = deployable_stable
            cp["live_ramp_schedule"] = ramp
        tp["capital_plan"] = cp
    return tp


def reconcile_organism_snapshot(
    snapshot: Dict[str, Any] | None,
    *,
    accounting: Dict[str, Any] | None = None,
    wallet_snapshot: Dict[str, Any] | None = None,
    state_positions: Dict[str, Any] | None = None,
    closed_ghost_tids: set[str] | None = None,
    live_ready_ids: list[str] | None = None,
    is_latest: bool = False,
) -> Dict[str, Any]:
    """Reconcile stored organism_snapshots (mode, equity/totals, portfolio holdings USD, nested transition plans, zombie positions, and orphan exit directives)."""
    if not isinstance(snapshot, dict) or not snapshot:
        return {}
    snap = dict(snapshot)
    raw_mode = str(snap.get("mode") or "ghost").strip().lower()
    w_snap = wallet_snapshot if isinstance(wallet_snapshot, dict) else {}
    closed_tids = set(closed_ghost_tids or ())

    # 1. Reconcile top-level and nested transition plans / wallet_state
    if isinstance(snap.get("transition_plan"), dict):
        snap["transition_plan"] = reconcile_transition_plan_wallet(snap["transition_plan"], w_snap)
    if isinstance(snap.get("pipeline"), dict):
        pipe = dict(snap["pipeline"])
        if isinstance(pipe.get("transition_plan"), dict):
            pipe["transition_plan"] = reconcile_transition_plan_wallet(pipe["transition_plan"], w_snap)
        snap["pipeline"] = pipe
    if isinstance(snap.get("brain"), dict):
        brain = dict(snap["brain"])
        if isinstance(brain.get("transition_plan"), dict):
            brain["transition_plan"] = reconcile_transition_plan_wallet(brain["transition_plan"], w_snap)
        if isinstance(brain.get("live_transition"), dict):
            lt = dict(brain["live_transition"])
            if isinstance(lt.get("wallet_state"), dict):
                lt["wallet_state"] = reconcile_readiness_wallet_state(lt["wallet_state"], w_snap)
            if isinstance(lt.get("plan"), dict):
                lt["plan"] = reconcile_transition_plan_wallet(lt["plan"], w_snap)
            brain["live_transition"] = lt
        snap["brain"] = brain

    # 2. Reconcile portfolio holdings USD marks ($18.1865 USDC / $0 USDT) and summary totals
    if isinstance(snap.get("portfolio"), dict):
        pf = dict(snap["portfolio"])
        raw_holdings = pf.get("holdings")
        summary = dict(pf.get("summary") or {}) if isinstance(pf.get("summary"), dict) else {}
        focus_chain = str(summary.get("chain") or "base").strip().lower() or "base"
        if isinstance(raw_holdings, dict):
            fixed_holdings: Dict[str, Dict[str, Any]] = {}
            focus_stable = 0.0
            total_holdings_usd = 0.0
            for h_key, h_val in raw_holdings.items():
                if not isinstance(h_val, dict):
                    continue
                parts = str(h_key or "").split(":", 1)
                h_chain = parts[0].strip().lower() if len(parts) == 2 else focus_chain
                h_sym = (parts[1] if len(parts) == 2 else parts[0]).strip().upper()
                qty = _safe_float(h_val.get("quantity"))
                raw_usd = _safe_float(h_val.get("usd"))
                fixed_usd = effective_token_usd(h_sym, qty, raw_usd) if qty > 0.0 else max(0.0, raw_usd)
                h_copy = dict(h_val)
                h_copy["quantity"] = qty
                h_copy["usd"] = fixed_usd
                fixed_holdings[str(h_key)] = h_copy
                total_holdings_usd += fixed_usd
                if h_chain == focus_chain and h_sym in USD_STABLE_QUOTES and qty > 0.0:
                    focus_stable += qty
            pf["holdings"] = fixed_holdings
            if summary:
                summary["stable_usd"] = round(focus_stable, 6)
                summary["total_usd"] = round(total_holdings_usd, 6)
                pf["summary"] = summary
        snap["portfolio"] = pf

    # 3. Reconcile mode: a bot under halt_live or with 0 live_approved strategies is operating in ghost mode
    halt_live = False
    for tp_cand in (
        snap.get("transition_plan"),
        (snap.get("pipeline") or {}).get("transition_plan") if isinstance(snap.get("pipeline"), dict) else None,
        (snap.get("brain") or {}).get("transition_plan") if isinstance(snap.get("brain"), dict) else None,
        (((snap.get("brain") or {}).get("live_transition") or {}).get("plan"))
        if isinstance(snap.get("brain"), dict) and isinstance((snap.get("brain") or {}).get("live_transition"), dict)
        else None,
    ):
        if isinstance(tp_cand, dict):
            rf = tp_cand.get("risk_flags")
            if isinstance(rf, dict) and bool(rf.get("halt_live")):
                halt_live = True
                break
    unapproved = (live_ready_ids is not None) and (len(live_ready_ids) == 0)
    if raw_mode == "live" and (halt_live or unapproved):
        snap["mode"] = "ghost"
    else:
        snap["mode"] = raw_mode or "ghost"

    # 4. Evict closed zombie ghost positions, merge open kv_store positions on latest, and drop orphan exit directive
    raw_positions = snap.get("positions") if isinstance(snap.get("positions"), dict) else {}
    cleaned_positions: Dict[str, Any] = {}
    for p_key, p_val in raw_positions.items():
        if not isinstance(p_val, dict):
            continue
        sym_u = str(p_val.get("symbol") or p_key or "").upper()
        tid = str(p_val.get("trade_id") or "").strip()
        p_mode = str(p_val.get("mode") or "ghost").strip().lower()
        if p_mode != "live" and tid and tid in closed_tids:
            continue
        if sym_u:
            cleaned_positions[sym_u] = dict(p_val)

    st_pos_map: Dict[str, Any] = {}
    if isinstance(state_positions, dict):
        for sk, sv in state_positions.items():
            if not isinstance(sv, dict):
                continue
            sym_u = str(sv.get("symbol") or sk or "").upper()
            tid = str(sv.get("trade_id") or "").strip()
            if tid and tid in closed_tids:
                continue
            if sym_u:
                st_pos_map[sym_u] = dict(sv)

    if is_latest and st_pos_map:
        for sym_u, sv in st_pos_map.items():
            if sym_u not in cleaned_positions:
                cleaned_positions[sym_u] = dict(sv)
    snap["positions"] = cleaned_positions

    raw_exp = snap.get("exposure") if isinstance(snap.get("exposure"), dict) else {}
    cleaned_exp = {
        str(k).upper(): _safe_float(v)
        for k, v in raw_exp.items()
        if str(k).upper() in cleaned_positions
    }
    if is_latest and isinstance(accounting, dict) and isinstance((accounting.get("ghost") or {}).get("active_exposure"), dict):
        for ek, ev in (accounting["ghost"]["active_exposure"] or {}).items():
            cleaned_exp[str(ek).upper()] = _safe_float(ev)
    snap["exposure"] = cleaned_exp

    directive = snap.get("directive")
    if isinstance(directive, dict):
        d_act = str(directive.get("action") or "").strip().lower()
        d_sym = str(directive.get("symbol") or "").strip().upper()
        valid_open = set(cleaned_positions.keys()) | set(st_pos_map.keys())
        if snap["mode"] == "ghost" and d_act == "exit" and d_sym and d_sym not in valid_open:
            snap["directive"] = None

    # 5. Reconcile totals (fixing $22.1625 hybrid wallet+ghost equity and stale per-bot counters)
    totals = dict(snap.get("totals") or {}) if isinstance(snap.get("totals"), dict) else {}
    if is_latest and isinstance(accounting, dict) and isinstance(accounting.get("ghost"), dict):
        ghost_acc = accounting["ghost"]
        live_acc = accounting.get("live") if isinstance(accounting.get("live"), dict) else {}
        wallet_usd = (
            w_snap.get("total_usd")
            if w_snap.get("total_usd") is not None
            else w_snap.get("cached_total_usd")
        )
        totals.update(
            {
                "initial_bankroll": round(_safe_float(ghost_acc.get("initial_bankroll"), 25.0), 6),
                "equity": round(_safe_float(ghost_acc.get("simulated_equity", ghost_acc.get("balance"))), 6),
                "simulated_equity": round(_safe_float(ghost_acc.get("simulated_equity", ghost_acc.get("balance"))), 6),
                "cash_balance": round(_safe_float(ghost_acc.get("cash_balance", ghost_acc.get("balance"))), 6),
                "exposure": round(_safe_float(ghost_acc.get("exposure")), 6),
                "open_mark_value": round(_safe_float(ghost_acc.get("open_mark_value")), 6),
                "unrealized_pnl": round(_safe_float(ghost_acc.get("unrealized_pnl")), 6),
                "gross_profit": round(_safe_float(ghost_acc.get("gross_profit")), 6),
                "fee_cost": round(_safe_float(ghost_acc.get("fee_cost")), 6),
                "stable_bank": round(_safe_float(ghost_acc.get("checkpoint")), 6),
                "total_profit": round(_safe_float(ghost_acc.get("net_profit")), 6),
                "realized_profit": round(_safe_float(ghost_acc.get("net_profit")), 6),
                "wins": int(ghost_acc.get("profitable") or 0),
                "total_trades": int(ghost_acc.get("closed") or 0),
                "settled_live_trades": int(live_acc.get("settled_closed", live_acc.get("closed", 0)) or 0),
                "settled_live_net_profit": round(_safe_float(live_acc.get("settled_net_profit", live_acc.get("net_profit"))), 6),
            }
        )
        if wallet_usd is not None:
            totals["wallet_total_usd"] = round(_safe_float(wallet_usd), 6)
        snap["accounting"] = accounting
    elif raw_mode == "live" and snap["mode"] == "ghost" and totals:
        realized = _safe_float(totals.get("realized_profit", totals.get("total_profit")))
        totals["equity"] = round(max(0.0, 25.0 + realized), 6)
    if totals:
        snap["totals"] = totals

    return snap


#: A report older than this is not a reading, it is a memory. The dashboard
#: must say so rather than present it as current state.
REPORT_STALE_AFTER_SEC = float(os.getenv("TELEMETRY_REPORT_STALE_SEC", "600"))


def _load_report(path: Path) -> Dict[str, Any]:
    """Load a report file, stamped with its own freshness.

    Returning a bare dict made an absent or hours-old file indistinguishable
    from a live reading: every consumer did ``.get(key, False)``, so a missing
    file silently became "not ready" and the Bus Scheduler displayed
    "Ghost Lane HALTED" while ghost trading was running normally.

    ``_stale`` / ``_age_sec`` let a caller tell "we know this is false" apart
    from "we do not have a value", which is the difference between a status and
    a guess.
    """
    if not path.exists():
        return {"_missing": True, "_stale": True, "_age_sec": None}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {"_unreadable": True, "_stale": True, "_age_sec": None}
    if not isinstance(payload, dict):
        return {"_unreadable": True, "_stale": True, "_age_sec": None}
    try:
        age = max(0.0, time.time() - path.stat().st_mtime)
    except Exception:
        age = None
    payload["_age_sec"] = age
    payload["_stale"] = bool(age is None or age > REPORT_STALE_AFTER_SEC)
    return payload


_UUID_FLOOD_RE = re.compile(r"(?:^discovered_edgeforge_[0-9a-f]{6,}_[0-9a-f]{4,}|_sess_[0-9a-f]{4,})", re.IGNORECASE)


def _is_flood_strategy_id(sid: str) -> bool:
    return bool(_UUID_FLOOD_RE.search(str(sid or "")))


_LIVE_SWAPS_CACHE_LOCK = threading.RLock()
_LIVE_SWAPS_CACHE: list[Dict[str, Any]] = []
_LIVE_SWAPS_CACHE_TIME: float = 0.0
_ACCOUNTING_CACHE: Dict[str, Any] = {}
_ACCOUNTING_CACHE_TIME: float = 0.0
_DASHBOARD_COUNTS_CACHE: tuple[list[Dict[str, Any]], list[Dict[str, Any]]] | None = None
_DASHBOARD_COUNTS_CACHE_TIME: float = 0.0
_SNAPSHOT_CACHE: Dict[str, Any] = {}
_SNAPSHOT_CACHE_TIME: float = 0.0
_STATE_POSITIONS_CACHE: Dict[str, Any] = {}
_STATE_POSITIONS_CACHE_TIME: float = 0.0
_BUS_SCHEDULE_PAYLOAD_CACHE: Dict[str, Any] = {}
_BUS_SCHEDULE_PAYLOAD_TIME: float = 0.0
_BUS_SCHEDULE_REFRESHING = threading.Lock()


def _resolve_db_file(db: Any = None) -> Path:
    if db is not None and getattr(db, "path", None):
        return Path(str(getattr(db, "path")))
    if db is not None and getattr(db, "db_path", None):
        return Path(str(getattr(db, "db_path")))
    env_path = os.getenv("TRADING_DB_PATH")
    if env_path:
        return Path(env_path)
    return ROOT / "storage" / "trading_cache.db"


def _open_query_only_sqlite(db_file: Path, timeout: float = 1.5):
    """Open a WAL-friendly query-only SQLite connection without ?mode=ro -shm deadlocks on Windows."""
    import sqlite3

    con = sqlite3.connect(str(db_file), timeout=timeout)
    con.execute(f"PRAGMA busy_timeout = {max(250, int(timeout * 1000))}")
    con.execute("PRAGMA query_only = ON")
    return con


_RoAccountingDb = QueryOnlyAccountingDb


def _ro_sqlite_json_kv(db: Any, key: str, default: Any) -> Any:
    """Read a kv_store JSON entry via a non-blocking query-only SQLite connection."""
    try:
        db_file = _resolve_db_file(db)
        if not db_file.exists():
            return (db.get_json(key) if db is not None else None) or default
        con = _open_query_only_sqlite(db_file, timeout=1.5)
        try:
            row = con.execute("SELECT value FROM kv_store WHERE key = ?", (key,)).fetchone()
            if row and row[0]:
                return json.loads(row[0])
            return default
        finally:
            con.close()
    except Exception:
        return default


def _cached_latest_snapshot(db: Any = None) -> Dict[str, Any]:
    global _SNAPSHOT_CACHE, _SNAPSHOT_CACHE_TIME
    now = time.time()
    with _LIVE_SWAPS_CACHE_LOCK:
        if (now - _SNAPSHOT_CACHE_TIME) < 8.0 and _SNAPSHOT_CACHE:
            return _SNAPSHOT_CACHE
    snap: Dict[str, Any] = {}
    try:
        db_file = _resolve_db_file(db)
        if db_file.exists():
            con = _open_query_only_sqlite(db_file, timeout=1.5)
            try:
                # organism_snapshots has no index on `ts`, so `ORDER BY ts DESC`
                # sorted 750+ multi-MB JSON payloads in temp B-tree (8860ms).
                # `ORDER BY rowid DESC LIMIT 12` walks the primary key in 2.4ms.
                rows = con.execute("SELECT ts, payload FROM organism_snapshots ORDER BY rowid DESC LIMIT 12").fetchall()
                merged_sched: list[Dict[str, Any]] = []
                seen_syms: set[str] = set()
                merged_pos: Dict[str, Any] = {}
                fallback_tp: Dict[str, Any] = {}
                newest_ts = float(rows[0][0]) if rows and rows[0][0] else 0.0
                for idx_r, (r_ts, r_payload) in enumerate(rows):
                    if not r_payload:
                        continue
                    if idx_r > 0 and newest_ts > 0 and (newest_ts - float(r_ts or 0.0)) > 600.0:
                        break
                    parsed = json.loads(r_payload)
                    if not isinstance(parsed, dict):
                        continue
                    if idx_r == 0:
                        snap = dict(parsed)
                    if not fallback_tp:
                        cand_tp = parsed.get("transition_plan") or (parsed.get("pipeline") or {}).get("transition_plan")
                        if isinstance(cand_tp, dict) and cand_tp:
                            fallback_tp = cand_tp
                    for s_entry in (parsed.get("scheduler") or []):
                        if isinstance(s_entry, dict):
                            sym_u = str(s_entry.get("symbol") or "").upper()
                            if sym_u and sym_u not in seen_syms:
                                seen_syms.add(sym_u)
                                merged_sched.append(s_entry)
                    for p_sym, p_val in (parsed.get("positions") or {}).items():
                        p_u = str(p_sym or "").upper()
                        if p_u and p_u not in merged_pos:
                            merged_pos[p_u] = p_val
                if snap:
                    snap["scheduler"] = merged_sched
                    if merged_pos:
                        snap["positions"] = merged_pos
                    if not snap.get("transition_plan") and not (snap.get("pipeline") or {}).get("transition_plan") and fallback_tp:
                        snap["transition_plan"] = fallback_tp
            finally:
                con.close()
        elif db is not None:
            snap = db.fetch_latest_organism_snapshot() or {}
    except Exception:
        snap = dict(_SNAPSHOT_CACHE) if _SNAPSHOT_CACHE else {}
    if isinstance(snap, dict) and snap:
        with _LIVE_SWAPS_CACHE_LOCK:
            _SNAPSHOT_CACHE = snap
            _SNAPSHOT_CACHE_TIME = time.time()
    return snap if isinstance(snap, dict) else {}


def _cached_state_positions(db: Any = None) -> Dict[str, Any]:
    global _STATE_POSITIONS_CACHE, _STATE_POSITIONS_CACHE_TIME
    now = time.time()
    with _LIVE_SWAPS_CACHE_LOCK:
        if (now - _STATE_POSITIONS_CACHE_TIME) < 5.0:
            return dict(_STATE_POSITIONS_CACHE)
    out: Dict[str, Any] = {}
    try:
        saved = _ro_sqlite_json_kv(db, "state", {})
        gt = saved.get("ghost_trading") if isinstance(saved, dict) else {}
        raw_state_positions = gt.get("positions") if isinstance(gt, dict) else {}
        if isinstance(raw_state_positions, dict):
            for k, v in raw_state_positions.items():
                if isinstance(v, dict):
                    out[str(v.get("symbol") or k or "").upper()] = v
    except Exception:
        out = {}
    with _LIVE_SWAPS_CACHE_LOCK:
        _STATE_POSITIONS_CACHE = dict(out)
        _STATE_POSITIONS_CACHE_TIME = time.time()
    return out


def _cached_accounting(db: Any = None) -> Dict[str, Any]:
    global _ACCOUNTING_CACHE, _ACCOUNTING_CACHE_TIME
    now = time.time()
    if not os.getenv("PYTEST_CURRENT_TEST"):
        with _LIVE_SWAPS_CACHE_LOCK:
            if (now - _ACCOUNTING_CACHE_TIME) < 10.0 and _ACCOUNTING_CACHE:
                return _ACCOUNTING_CACHE
    db_file = _resolve_db_file(db)
    ro_db = _RoAccountingDb(db_file) if db_file.exists() else (db or get_db())
    snap = trading_accounting_snapshot(ro_db)
    with _LIVE_SWAPS_CACHE_LOCK:
        _ACCOUNTING_CACHE = snap
        _ACCOUNTING_CACHE_TIME = time.time()
    return snap


def _fast_dashboard_counts(
    db_file: Path | None = None,
    *,
    now: float | None = None,
    force_refresh: bool = False,
) -> tuple[list[Dict[str, Any]], list[Dict[str, Any]]]:
    """Resolve metrics_by_stage and feedback_by_severity in <200ms without 25.5M/3.0M full-table GROUP BY scans."""
    global _DASHBOARD_COUNTS_CACHE, _DASHBOARD_COUNTS_CACHE_TIME
    eff_now = float(now) if now is not None else time.time()
    if not force_refresh and not os.getenv("PYTEST_CURRENT_TEST"):
        with _LIVE_SWAPS_CACHE_LOCK:
            if _DASHBOARD_COUNTS_CACHE is not None and (eff_now - _DASHBOARD_COUNTS_CACHE_TIME) < 15.0:
                m_c, f_c = _DASHBOARD_COUNTS_CACHE
                return list(m_c), list(f_c)

    resolved = Path(db_file) if db_file is not None else _resolve_db_file(None)
    cutoff = eff_now - 86400.0
    con = _open_query_only_sqlite(resolved, timeout=1.5)
    try:
        max_m = int((con.execute("SELECT COALESCE(MAX(id), 0) FROM metrics").fetchone() or (0,))[0] or 0)
        if max_m > 50_000:
            stages = [
                str(r[0])
                for r in con.execute(
                    "WITH RECURSIVE stages(s) AS ("
                    "  SELECT MIN(stage) FROM metrics "
                    "  UNION ALL "
                    "  SELECT (SELECT MIN(stage) FROM metrics WHERE stage > s) FROM stages WHERE s IS NOT NULL"
                    ") SELECT s FROM stages WHERE s IS NOT NULL"
                ).fetchall()
                if r and r[0] is not None
            ]
            m_counts = []
            for st in stages:
                cnt = int(
                    (
                        con.execute(
                            "SELECT COUNT(*) FROM metrics WHERE stage = ? AND ts >= ?",
                            (st, cutoff),
                        ).fetchone()
                        or (0,)
                    )[0]
                    or 0
                )
                if cnt > 0:
                    m_counts.append({"stage": st, "total": cnt})
        else:
            m_counts = [
                {"stage": r[0], "total": int(r[1] or 0)}
                for r in con.execute("SELECT stage, COUNT(id) FROM metrics GROUP BY stage ORDER BY stage").fetchall()
            ]

        max_f = int((con.execute("SELECT COALESCE(MAX(id), 0) FROM feedback_events").fetchone() or (0,))[0] or 0)
        if max_f > 50_000:
            f_counts = [
                {"severity": r[0], "total": int(r[1] or 0)}
                for r in con.execute(
                    "SELECT severity, COUNT(id) FROM feedback_events WHERE ts >= ? GROUP BY severity ORDER BY severity",
                    (cutoff,),
                ).fetchall()
            ]
        else:
            f_counts = [
                {"severity": r[0], "total": int(r[1] or 0)}
                for r in con.execute(
                    "SELECT severity, COUNT(id) FROM feedback_events GROUP BY severity ORDER BY severity"
                ).fetchall()
            ]
    finally:
        con.close()

    with _LIVE_SWAPS_CACHE_LOCK:
        _DASHBOARD_COUNTS_CACHE = (list(m_counts), list(f_counts))
        _DASHBOARD_COUNTS_CACHE_TIME = eff_now
    return m_counts, f_counts


def _closed_ghost_tids_for(db: Any, candidate_tids: set[str]) -> set[str]:
    tids = sorted({str(t or "").strip() for t in candidate_tids if str(t or "").strip()})
    if not tids:
        return set()
    try:
        db_file = _resolve_db_file(db)
        if not db_file.exists():
            return set()
        con = _open_query_only_sqlite(db_file, timeout=1.0)
        try:
            ph = ",".join("?" * len(tids))
            return {
                str(r[0])
                for r in con.execute(
                    f"SELECT trade_id FROM trade_outcomes WHERE wallet='ghost' AND status='closed' AND trade_id IN ({ph})",
                    tids,
                ).fetchall()
                if r and r[0]
            }
        finally:
            con.close()
    except Exception:
        return set()


def _recent_live_swaps_fast(db: Any = None) -> list[Dict[str, Any]]:
    global _LIVE_SWAPS_CACHE, _LIVE_SWAPS_CACHE_TIME
    now_ts = time.time()
    if not os.getenv("PYTEST_CURRENT_TEST"):
        with _LIVE_SWAPS_CACHE_LOCK:
            if (now_ts - _LIVE_SWAPS_CACHE_TIME) < 10.0 and _LIVE_SWAPS_CACHE_TIME > 0.0:
                return list(_LIVE_SWAPS_CACHE)
    rows_out: list[Dict[str, Any]] = []
    try:
        import sqlite3
        db_file = _resolve_db_file(db)
        con = _open_query_only_sqlite(db_file, timeout=2.0)
        con.row_factory = sqlite3.Row
        try:
            raw_rows = []
            swaps_window_sec = max(86400.0, _safe_float(os.getenv("BUS_RECENT_LIVE_SWAPS_WINDOW_SEC"), 7.0 * 86400.0))
            for st in ("live-entry", "live-exit", "live-swap-settled"):
                raw_rows.extend(
                    con.execute(
                        "SELECT ts, chain, symbol, action, status, details "
                        "FROM trading_ops WHERE status = ? AND ts >= ? "
                        "ORDER BY ts DESC LIMIT 4",
                        (st, now_ts - swaps_window_sec),
                    ).fetchall()
                )
            # Prefer live-entry/live-exit metadata over live-swap-settled when both share a tx_hash.
            status_rank = {"live-entry": 0, "live-exit": 0, "live-swap-settled": 1}
            raw_rows.sort(
                key=lambda x: (status_rank.get(str(x["status"] or ""), 2), -float(x["ts"] or 0.0))
            )
            seen_txs: set[str] = set()
            for r in raw_rows:
                try:
                    det = json.loads(r["details"] or "{}")
                except Exception:
                    det = {}
                txh = str(det.get("tx_hash") or "")
                if len(txh) == 66 and txh.startswith("0x") and txh not in seen_txs:
                    seen_txs.add(txh)
                    rows_out.append({
                        "ts": float(r["ts"]),
                        "chain": str(r["chain"] or "base"),
                        "symbol": str(det.get("symbol") or r["symbol"] or "").upper(),
                        "action": str(r["action"] or ""),
                        "status": str(r["status"] or ""),
                        "tx_hash": txh,
                        "strategy_id": det.get("strategy_id") or None,
                        "size": _safe_float(det.get("size")),
                        "price": _safe_float(det.get("entry_price") or det.get("exit_price")),
                        "quote_spent": _safe_float(det.get("quote_spent") or det.get("amount_human")),
                        "horizon": det.get("horizon") or "10m",
                        "confidence": _safe_float(det.get("entry_confidence") or det.get("confidence"), 0.8),
                        "route": det.get("route_used") or det.get("route") or "UniswapV3",
                        "purpose": str(det.get("purpose") or ""),
                    })
            rows_out.sort(key=lambda x: float(x["ts"] or 0.0), reverse=True)
            rows_out = rows_out[:8]
        finally:
            con.close()
    except Exception:
        rows_out = []
    with _LIVE_SWAPS_CACHE_LOCK:
        _LIVE_SWAPS_CACHE = list(rows_out)
        _LIVE_SWAPS_CACHE_TIME = time.time()
    return rows_out


_STRATEGY_READINESS_CACHE_LOCK = threading.RLock()
_STRATEGY_READINESS_CACHE: Dict[str, Any] = {}
_STRATEGY_READINESS_CACHE_TIME: float = 0.0
_STRATEGY_READINESS_MTIME_NS: int = -1
_EARLY_ATF_LIVE_MAX_TS = 1788470000.0


def _settled_live_by_strategy(has_atf_context: bool = False) -> Dict[str, Dict[str, Any]]:
    """Reconcile tx-verified closed live outcomes per strategy when ledger/registry live counters are empty."""
    out: Dict[str, Dict[str, Any]] = {}
    try:
        db_file = _resolve_db_file(None)
        if not db_file.exists():
            return out
        con = _open_query_only_sqlite(db_file, timeout=1.5)
        con.row_factory = __import__("sqlite3").Row
        try:
            rows = con.execute(
                "SELECT outcome_id, trade_id, ts, wallet, status, net_profit, details "
                "FROM trade_outcomes WHERE status='closed'"
            ).fetchall() or []
            staged = []
            needs_tx_lookup = False
            min_ts = float("inf")
            max_ts = 0.0
            for r in rows:
                try:
                    det = json.loads(r["details"] or "{}")
                except Exception:
                    det = {}
                if not isinstance(det, dict):
                    det = {}
                if str(det.get("annulled") or "").lower() in ("1", "true", "yes"):
                    continue
                mode = str(det.get("mode") or r["wallet"] or "").strip().lower()
                if mode != "live":
                    continue
                direct_tx = str(det.get("tx_hash") or det.get("exit_tx_hash") or "").strip()
                ts_val = _safe_float(r["ts"])
                if not is_verified_tx_hash(direct_tx):
                    needs_tx_lookup = True
                    if ts_val > 0.0:
                        min_ts = min(min_ts, ts_val)
                        max_ts = max(max_ts, ts_val)
                staged.append((r, det, direct_tx, ts_val))

            by_oid: Dict[str, str] = {}
            by_tid: Dict[str, str] = {}
            if staged and needs_tx_lookup:
                try:
                    if min_ts <= max_ts and max_ts > 0.0:
                        op_rows = con.execute(
                            "SELECT details FROM trading_ops WHERE status='live-exit' AND ts >= ? AND ts <= ?",
                            (min_ts - 86400.0, max_ts + 86400.0),
                        ).fetchall() or []
                    else:
                        op_rows = con.execute("SELECT details FROM trading_ops WHERE status='live-exit'").fetchall() or []
                except Exception:
                    op_rows = con.execute("SELECT details FROM trading_ops WHERE status='live-exit'").fetchall() or []
                for op in op_rows:
                    try:
                        det = json.loads(op["details"] or "{}")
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
                        by_oid[oid] = txh
                    if tid and tid not in by_tid:
                        by_tid[tid] = txh

            for r, det, direct_tx, ts_val in staged:
                oid = str(r["outcome_id"] or "").strip()
                tid = str(r["trade_id"] or "").strip()
                matched_tx = direct_tx if is_verified_tx_hash(direct_tx) else (by_oid.get(oid) or by_tid.get(tid) or "")
                if not is_verified_tx_hash(matched_tx):
                    continue
                raw_sid = str(det.get("strategy_id") or "").strip()
                sid = raw_sid or ("atf_static" if (has_atf_context and ts_val <= _EARLY_ATF_LIVE_MAX_TS) else "unclassified")
                profit = _safe_float(r["net_profit"])
                bucket = out.setdefault(sid, {"trades": 0, "wins": 0, "losses": 0, "total_profit": 0.0})
                bucket["trades"] += 1
                if profit > 0.0:
                    bucket["wins"] += 1
                else:
                    bucket["losses"] += 1
                bucket["total_profit"] += profit
        finally:
            con.close()
    except Exception:
        return {}
    return out


def strategy_readiness(include_lifetime: bool = False) -> Dict[str, Any]:
    """Per-strategy ghost/live readiness for the dashboard (cached 15s + mtime)."""
    global _STRATEGY_READINESS_CACHE, _STRATEGY_READINESS_CACHE_TIME, _STRATEGY_READINESS_MTIME_NS
    now = time.time()
    is_pytest = bool(os.getenv("PYTEST_CURRENT_TEST"))
    if not is_pytest and not include_lifetime:
        with _STRATEGY_READINESS_CACHE_LOCK:
            if (now - _STRATEGY_READINESS_CACHE_TIME) < 15.0 and _STRATEGY_READINESS_CACHE:
                return dict(_STRATEGY_READINESS_CACHE)
    ghost_ready: list[str] = []
    live_ready: list[str] = []
    rows: list[Dict[str, Any]] = []
    data: Dict[str, Any] = {}
    if is_pytest:
        try:
            from trading.strategies.ledger import StrategyLedger

            ledger = StrategyLedger()
            data = dict(ledger._data or {})
        except Exception:
            data = {}
    else:
        ledger_file = ROOT / "data" / "strategy_ledger.json"
        try:
            st = ledger_file.stat()
            with _STRATEGY_READINESS_CACHE_LOCK:
                if (
                    not include_lifetime
                    and _STRATEGY_READINESS_CACHE
                    and st.st_mtime_ns == _STRATEGY_READINESS_MTIME_NS
                ):
                    _STRATEGY_READINESS_CACHE_TIME = now
                    return dict(_STRATEGY_READINESS_CACHE)
            parsed = json.loads(ledger_file.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                data = parsed
                _STRATEGY_READINESS_MTIME_NS = st.st_mtime_ns
        except Exception:
            with _STRATEGY_READINESS_CACHE_LOCK:
                if _STRATEGY_READINESS_CACHE:
                    return dict(_STRATEGY_READINESS_CACHE)
            data = {}
    strategy_registry = None
    if include_lifetime:
        try:
            from services import strategy_registry
        except Exception:
            strategy_registry = None

    settled_live_map = (
        _settled_live_by_strategy(has_atf_context=("atf_static" in data))
        if (not is_pytest or bool(os.getenv("TRADING_DB_PATH")))
        else {}
    )

    non_flood_keys = [sid for sid in data.keys() if not _is_flood_strategy_id(sid)]
    non_flood_keys.sort()
    for sid in non_flood_keys:
        entry = data.get(sid)
        if not isinstance(entry, dict):
            continue
        ghost = entry.get("ghost") or {}
        live = entry.get("live") or {}
        trades = int(ghost.get("trades", 0) or 0)
        wins = int(ghost.get("wins", 0) or 0)
        approved = bool(entry.get("live_approved"))
        # "Collecting" is a real state and must not read as an error.
        is_ghost_ready = trades > 0
        if is_ghost_ready:
            ghost_ready.append(sid)
        if approved:
            live_ready.append(sid)
        lifetime: Dict[str, Any] = {}
        if strategy_registry is not None:
            try:
                lifetime = dict(strategy_registry.lifetime_metrics(sid) or {})
            except Exception:
                lifetime = {}
        live_trades_count = int(live.get("trades", 0) or 0)
        live_profit_val = live.get("total_profit")
        if live_trades_count == 0 and sid in settled_live_map:
            live_trades_count = int(settled_live_map[sid]["trades"])
            live_profit_val = float(settled_live_map[sid]["total_profit"])
        if include_lifetime and not lifetime.get("live") and sid in settled_live_map:
            lifetime["live"] = dict(settled_live_map[sid])
        rows.append({
            "strategy_id": sid,
            "ghost_trades": trades,
            "ghost_wins": wins,
            "ghost_win_rate": (wins / trades) if trades else None,
            "ghost_profit": ghost.get("total_profit"),
            "live_approved": approved,
            "live_trades": live_trades_count,
            "live_profit": live_profit_val,
            "lifetime": lifetime,
        })
    res = {
        "strategies": rows,
        "ghost_ready_ids": ghost_ready,
        "live_ready_ids": live_ready,
        "ghost_ready": bool(ghost_ready),
        "live_ready": bool(live_ready),
        "is_live_trading": any(r["live_approved"] and r["live_trades"] > 0 for r in rows),
        "counts": {
            "total": len(rows),
            "ghost_ready": len(ghost_ready),
            "live_ready": len(live_ready),
        },
    }
    with _STRATEGY_READINESS_CACHE_LOCK:
        _STRATEGY_READINESS_CACHE = dict(res)
        _STRATEGY_READINESS_CACHE_TIME = time.time()
    return res


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


# Units for parsing a raw horizon ("45m", "1h", "1w", or seconds) to seconds.
_HORIZON_UNIT_SEC = {
    "s": 1, "sec": 1, "m": 60, "min": 60, "h": 3600, "hr": 3600, "hour": 3600,
    "d": 86400, "day": 86400, "w": 604800, "week": 604800,
    "mo": 2592000, "month": 2592000, "y": 31536000, "yr": 31536000,
}
_HORIZON_RE = re.compile(r"^(\d+(?:\.\d+)?)\s*(mo|min|sec|hr|hour|day|week|month|yr|s|m|h|d|w|y)$")


def _horizon_seconds(raw: Any) -> "float | None":
    """Best-effort parse of a horizon value into seconds; None if not a duration."""
    if raw is None:
        return None
    if isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        return float(raw) if raw > 0 else None
    match = _HORIZON_RE.match(str(raw).strip().lower())
    if not match:
        return None
    return float(match.group(1)) * _HORIZON_UNIT_SEC.get(match.group(2), 0)


def _horizon_label(raw: Any) -> "str | None":
    """Canonical sell-high timeframe chip: 45MIN / 1H / 12H / 1D / 1W / 1M(onth).

    Months use 'M', minutes use 'MIN' so the two never collide. Non-duration
    horizons (e.g. 'atf_quote_scout') pass through uppercased so the lane still
    labels them meaningfully.
    """
    sec = _horizon_seconds(raw)
    if sec is None:
        if raw in (None, "", "open"):
            return None
        return str(raw).replace("_", " ").upper()
    if sec < 3600:
        return f"{int(round(sec / 60))}MIN"
    if sec < 86400:
        return f"{int(round(sec / 3600))}H"
    if sec < 604800:
        return f"{int(round(sec / 86400))}D"
    if sec < 2592000:
        return f"{int(round(sec / 604800))}W"
    if sec < 31536000:
        return f"{int(round(sec / 2592000))}M"
    return f"{int(round(sec / 31536000))}Y"


class MetricsListView(generics.ListAPIView):
    serializer_class = MetricEntrySerializer

    def get_queryset(self):
        get_db()
        qs = MetricEntry.objects.all()
        stage = self.request.query_params.get("stage")
        category = self.request.query_params.get("category")
        if stage:
            qs = qs.filter(stage=stage)
        if category:
            qs = qs.filter(category=category)
        limit = int(self.request.query_params.get("limit", "200"))
        limit = max(1, min(limit, 1000))
        return qs.order_by("-ts")[:limit]


class FeedbackListView(generics.ListAPIView):
    serializer_class = FeedbackEventSerializer

    def get_queryset(self):
        get_db()
        qs = FeedbackEvent.objects.all()
        sources = self.request.query_params.getlist("source")
        severity = self.request.query_params.getlist("severity")
        if sources:
            qs = qs.filter(source__in=sources)
        if severity:
            qs = qs.filter(severity__in=[lvl.lower() for lvl in severity])
        limit = int(self.request.query_params.get("limit", "200"))
        limit = max(1, min(limit, 1000))
        return qs.order_by("-ts")[:limit]


class TradeLogView(generics.ListAPIView):
    serializer_class = TradeLogSerializer

    def get_queryset(self):
        get_db()
        qs = TradeLog.objects.all()
        wallet = self.request.query_params.get("wallet")
        status_param = self.request.query_params.get("status")
        if wallet:
            qs = qs.filter(wallet=wallet)
        if status_param:
            qs = qs.filter(status=status_param)
        limit = int(self.request.query_params.get("limit", "200"))
        limit = max(1, min(limit, 1000))
        return qs.order_by("-ts")[:limit]


class AdvisoryListView(generics.ListAPIView):
    serializer_class = AdvisorySerializer

    def get_queryset(self):
        get_db()
        qs = Advisory.objects.all()
        include_resolved = self.request.query_params.get("include_resolved")
        if not (include_resolved and include_resolved.lower() in {"1", "true", "yes"}):
            qs = qs.filter(resolved=False)
        severity = self.request.query_params.getlist("severity")
        if severity:
            qs = qs.filter(severity__in=[lvl.lower() for lvl in severity])
        limit = int(self.request.query_params.get("limit", "200"))
        limit = max(1, min(limit, 500))
        return qs.order_by("-ts")[:limit]


def build_dashboard_summary(*, request_refresh: bool = True) -> Dict[str, Any]:
    """Build one coherent app revision for both HTTP and WebSocket clients."""
    db = get_db()
    db_file = _resolve_db_file(db)
    if not os.getenv("PYTEST_CURRENT_TEST") and db_file.exists():
        try:
            metric_counts, feedback_counts = _fast_dashboard_counts(db_file)
        except Exception:
            metric_counts = list(MetricEntry.objects.values("stage").annotate(total=Count("id")))
            feedback_counts = list(FeedbackEvent.objects.values("severity").annotate(total=Count("id")))
    else:
        metric_counts = list(MetricEntry.objects.values("stage").annotate(total=Count("id")))
        feedback_counts = list(FeedbackEvent.objects.values("severity").annotate(total=Count("id")))
    advisory_counts = Advisory.objects.filter(resolved=False).values("severity").annotate(total=Count("id"))
    latest_metrics = MetricEntrySerializer(MetricEntry.objects.order_by("-ts")[:12], many=True).data
    latest_feedback = FeedbackEventSerializer(FeedbackEvent.objects.order_by("-ts")[:10], many=True).data
    recent_trades = TradeLogSerializer(TradeLog.objects.order_by("-ts")[:10], many=True).data
    active_advisories = AdvisorySerializer(
        Advisory.objects.filter(resolved=False).order_by("-ts")[:10],
        many=True,
    ).data
    state = (
        (db.load_state() or {})
        if (os.getenv("PYTEST_CURRENT_TEST") and not db_file.exists())
        else (_ro_sqlite_json_kv(db, "state", None) or (db.load_state() if hasattr(db, "load_state") else {}) or {})
    )
    raw_ghost_state = state.get("ghost_trading") or {}
    accounting = _cached_accounting(db) if db_file.exists() else trading_accounting_snapshot(db)
    ghost_acc = accounting["ghost"]
    stable_bank = float(ghost_acc.get("checkpoint", 0.0))
    total_profit = float(ghost_acc.get("net_profit", 0.0))
    ghost_state = dict(raw_ghost_state) if isinstance(raw_ghost_state, dict) else {}
    ghost_state.update(
        {
            "initial_bankroll": float(ghost_acc.get("initial_bankroll", 25.0)),
            "cash_balance": float(ghost_acc.get("cash_balance", ghost_acc.get("balance", 0.0))),
            "balance": float(ghost_acc.get("balance", 0.0)),
            "simulated_equity": float(ghost_acc.get("simulated_equity", 0.0)),
            "sim_quote_balances": dict(ghost_acc.get("sim_quote_balances") or {}),
            "active_exposure": dict(ghost_acc.get("active_exposure") or {}),
            "exposure": float(ghost_acc.get("exposure", 0.0)),
            "open_mark_value": float(ghost_acc.get("open_mark_value", 0.0)),
            "unrealized_pnl": float(ghost_acc.get("unrealized_pnl", 0.0)),
            "entry_turnover_usd": float(ghost_acc.get("entry_turnover_usd", 0.0)),
            "exit_turnover_usd": float(ghost_acc.get("exit_turnover_usd", 0.0)),
            "turnover_usd": float(ghost_acc.get("turnover_usd", 0.0)),
            "gross_profit": float(ghost_acc.get("gross_profit", 0.0)),
            "fee_cost": float(ghost_acc.get("fee_cost", 0.0)),
            "net_profit": total_profit,
            "total_profit": total_profit,
            "realized_profit": total_profit,
            "stable_bank": stable_bank,
            "total_trades": int(ghost_acc.get("closed", 0)),
            "annulled_trades": int(ghost_acc.get("annulled", 0)),
            "wins": int(ghost_acc.get("profitable", 0)),
        }
    )

    live_readiness = _load_report(ROOT / "data/reports/live_readiness.json")
    if not isinstance(live_readiness, dict):
        live_readiness = {}
    try:
        strategies = strategy_readiness()
        live_readiness["ghost_ready_strategies"] = strategies["ghost_ready_ids"]
        live_readiness["live_ready_strategies"] = strategies["live_ready_ids"]
        live_readiness["ghost_ready_any"] = strategies["ghost_ready"]
        live_readiness["live_ready_any"] = strategies["live_ready"]
        live_readiness["is_live_trading"] = strategies["is_live_trading"]
        if strategies["ghost_ready"] or strategies["live_ready"]:
            live_readiness["_stale"] = False
            live_readiness["_missing"] = False
    except Exception:
        pass
    snapshot = (
        (db.fetch_latest_organism_snapshot() or {})
        if os.getenv("PYTEST_CURRENT_TEST")
        else _cached_latest_snapshot(db)
    )
    transition = snapshot.get("transition_plan") if isinstance(snapshot, dict) else {}
    if not transition and isinstance(snapshot, dict):
        pipeline_snapshot = snapshot.get("pipeline") or {}
        if isinstance(pipeline_snapshot, dict):
            transition = pipeline_snapshot.get("transition_plan") or {}
    if not transition:
        confusion = _load_report(ROOT / "data/reports/confusion_matrices.json")
        transition = confusion.get("transition_plan") if isinstance(confusion, dict) else {}
    transition = transition if isinstance(transition, dict) else {}
    wallet_name = str((transition.get("wallet_state") or {}).get("wallet") or "guardian")
    wallet_snapshot = reconciled_wallet_snapshot(wallet_name)
    if request_refresh and not wallet_snapshot.get("fresh"):
        request_wallet_refresh()
    transition = reconcile_transition_plan_wallet(transition, wallet_snapshot)
    capital_plan = transition.get("capital_plan") if isinstance(transition, dict) else {}
    capital_plan = capital_plan if isinstance(capital_plan, dict) else {}
    funding_gate = capital_plan.get("funding_gate") or (
        transition.get("risk_flags", {}).get("funding_gate")
        if isinstance(transition.get("risk_flags"), dict) else {}
    )
    if isinstance(live_readiness.get("wallet_state"), dict):
        live_readiness["wallet_state"] = reconcile_readiness_wallet_state(
            live_readiness.get("wallet_state"),
            wallet_snapshot,
        )
    snapshot_ts = _safe_float(snapshot.get("timestamp")) if isinstance(snapshot, dict) else 0.0
    readiness_ts = _safe_float(live_readiness.get("updated_at")) if live_readiness else 0.0
    halt_live_flag = bool((transition.get("risk_flags") or {}).get("halt_live")) if isinstance(transition, dict) else False
    live_ready_any = bool(live_readiness.get("live_ready_any")) if isinstance(live_readiness, dict) else False
    is_live_trading_now = bool(live_readiness.get("is_live_trading")) if isinstance(live_readiness, dict) else False
    raw_snap_mode = str(snapshot.get("mode", "ghost") or "ghost").lower() if isinstance(snapshot, dict) else "ghost"
    effective_mode = (
        "live"
        if (is_live_trading_now or (raw_snap_mode == "live" and not halt_live_flag and live_ready_any))
        else "ghost"
    )
    operational_state = {
            "revision": f"{int(max(snapshot_ts, readiness_ts))}:{len(recent_trades)}:{len(active_advisories)}",
            "generated_at": time.time(),
            "source_timestamps": {
                "organism": snapshot_ts or None,
                "readiness": readiness_ts or None,
            },
            "mode": effective_mode,
            "wallet": wallet_snapshot,
            "funding_gate": funding_gate or {},
            "transition_plan": transition,
            "live_readiness": live_readiness or {"ready": False},
            "ghost_trading": ghost_state,
            "accounting": accounting,
            "recent_trades": recent_trades,
            "active_advisories": active_advisories,
    }
    return {
            "live_readiness": operational_state["live_readiness"],
            "metrics_by_stage": list(metric_counts),
            "feedback_by_severity": list(feedback_counts),
            "latest_metrics": latest_metrics,
            "latest_feedback": latest_feedback,
            "recent_trades": recent_trades,
            "advisories_by_severity": list(advisory_counts),
            "active_advisories": active_advisories,
            "stable_bank": stable_bank,
            "total_profit": total_profit,
            "accounting": accounting,
            "live_readiness": live_readiness or {"ready": False},
            "operational_state": operational_state,
            "transition_plan": transition,
            "funding_gate": funding_gate or {},
            "wallet": operational_state["wallet"],
    }


class DashboardSummaryView(APIView):
    def get(self, request: Request, *args, **kwargs) -> Response:
        return Response(build_dashboard_summary(), status=status.HTTP_200_OK)


class PipelineReadinessView(APIView):
    def get(self, request: Request, *args, **kwargs) -> Response:
        readiness = _load_report(ROOT / "data/reports/live_readiness.json")
        if readiness and "ghost_collection_ready" not in readiness:
            readiness["ghost_collection_ready"] = bool(readiness.get("mini_ready"))
            readiness["ghost_collection_reason"] = (
                "" if readiness["ghost_collection_ready"]
                else readiness.get("mini_reason") or "model_not_ready"
            )
        confusion_meta = _load_report(ROOT / "data/reports/confusion_matrices.json")
        horizon = _load_report(ROOT / "data/reports/horizon_profile.json")
        snapshot = (
            (get_db().fetch_latest_organism_snapshot() or {})
            if os.getenv("PYTEST_CURRENT_TEST")
            else _cached_latest_snapshot()
        )
        transition = snapshot.get("transition_plan") if isinstance(snapshot, dict) else {}
        if not transition and isinstance(snapshot, dict):
            pipeline_snapshot = snapshot.get("pipeline") or {}
            if isinstance(pipeline_snapshot, dict):
                transition = pipeline_snapshot.get("transition_plan") or {}
        # Per-strategy readiness, so the UI can say WHICH strategies are ready
        # instead of collapsing them into one aggregate verdict that
        # contradicts the system (Pipeline showed "Ghost Ready:
        # insufficient_accuracy" while atf_static was ghost-ready on positive
        # expectancy and approved for live).
        strategies = strategy_readiness()
        merged = dict(readiness or {})
        if not merged:
            merged = {"ready": False, "_missing": True, "_stale": True}
        merged["ghost_ready_strategies"] = strategies["ghost_ready_ids"]
        merged["live_ready_strategies"] = strategies["live_ready_ids"]
        merged["ghost_ready_any"] = strategies["ghost_ready"]
        merged["live_ready_any"] = strategies["live_ready"]
        merged["is_live_trading"] = strategies["is_live_trading"]
        if strategies["ghost_ready"] or strategies["live_ready"]:
            merged["_stale"] = False
            merged["_missing"] = False
        wallet_snap = reconciled_wallet_snapshot("guardian")
        if isinstance(merged.get("wallet_state"), dict):
            merged["wallet_state"] = reconcile_readiness_wallet_state(
                merged.get("wallet_state"),
                wallet_snap,
            )
        effective_tp = transition or (confusion_meta.get("transition_plan") if confusion_meta else {})
        effective_tp = reconcile_transition_plan_wallet(effective_tp, wallet_snap)
        payload = {
            "live_readiness": merged,
            "strategy_readiness": strategies,
            "confusion": confusion_meta.get("confusion") if confusion_meta else {},
            "decision_threshold": confusion_meta.get("decision_threshold") if confusion_meta else None,
            "horizon_profile": horizon.get("profile") if horizon else {},
            "transition_plan": effective_tp,
        }
        timestamps = [
            readiness.get("updated_at") if isinstance(readiness, dict) else None,
            confusion_meta.get("updated_at") if isinstance(confusion_meta, dict) else None,
            horizon.get("updated_at") if isinstance(horizon, dict) else None,
        ]
        payload["updated_at"] = max((ts for ts in timestamps if isinstance(ts, (int, float))), default=None)
        return Response(payload, status=status.HTTP_200_OK)


class BusScheduleView(APIView):
    def get(self, request: Request, *args, **kwargs) -> Response:
        global _BUS_SCHEDULE_PAYLOAD_CACHE, _BUS_SCHEDULE_PAYLOAD_TIME
        if os.getenv("PYTEST_CURRENT_TEST"):
            return self._build_bus_schedule_response(use_mock_db=True)
        now_req = time.time()
        with _LIVE_SWAPS_CACHE_LOCK:
            cached = dict(_BUS_SCHEDULE_PAYLOAD_CACHE) if _BUS_SCHEDULE_PAYLOAD_CACHE else None
            age = now_req - _BUS_SCHEDULE_PAYLOAD_TIME
        if cached is not None:
            if age >= 2.5 and _BUS_SCHEDULE_REFRESHING.acquire(blocking=False):
                def _bg_refresh() -> None:
                    try:
                        self._build_bus_schedule_response()
                    finally:
                        _BUS_SCHEDULE_REFRESHING.release()
                threading.Thread(target=_bg_refresh, daemon=True, name="bus-sched-refresh").start()
            return Response(cached, status=status.HTTP_200_OK)
        if not _BUS_SCHEDULE_REFRESHING.acquire(blocking=False):
            with _LIVE_SWAPS_CACHE_LOCK:
                if _BUS_SCHEDULE_PAYLOAD_CACHE:
                    return Response(dict(_BUS_SCHEDULE_PAYLOAD_CACHE), status=status.HTTP_200_OK)
            _BUS_SCHEDULE_REFRESHING.acquire()
        try:
            return self._build_bus_schedule_response()
        finally:
            _BUS_SCHEDULE_REFRESHING.release()

    def _build_bus_schedule_response(self, use_mock_db: bool = False) -> Response:
        global _BUS_SCHEDULE_PAYLOAD_CACHE, _BUS_SCHEDULE_PAYLOAD_TIME
        db = get_db() if use_mock_db else None
        snapshot = _cached_latest_snapshot(db)
        scheduler = snapshot.get("scheduler") if isinstance(snapshot, dict) else []
        transition = {}
        if isinstance(snapshot, dict):
            transition = snapshot.get("transition_plan") or {}
            if not transition:
                pipeline_payload = snapshot.get("pipeline") or {}
                if isinstance(pipeline_payload, dict):
                    transition = pipeline_payload.get("transition_plan") or {}
        if not transition:
            confusion = _load_report(ROOT / "data/reports/confusion_matrices.json")
            transition = confusion.get("transition_plan") if isinstance(confusion, dict) else {}
        transition = transition if isinstance(transition, dict) else {}
        try:
            bus_wallet_name = str((transition.get("wallet_state") or {}).get("wallet") or "guardian")
            transition = reconcile_transition_plan_wallet(
                transition,
                reconciled_wallet_snapshot(bus_wallet_name),
            )
        except Exception:
            pass

        risk_flags = transition.get("risk_flags") if isinstance(transition, dict) else {}
        readiness = _load_report(ROOT / "data/reports/live_readiness.json")
        bus_strategies = strategy_readiness()
        if isinstance(risk_flags, dict) and "halt_ghost" in risk_flags:
            ghost_collection_ready = not bool(risk_flags.get("halt_ghost"))
        elif isinstance(readiness, dict) and readiness.get("ghost_collection_ready") is not None:
            ghost_collection_ready = bool(readiness.get("ghost_collection_ready"))
        else:
            ghost_collection_ready = bool(bus_strategies["ghost_ready"])
        if not ghost_collection_ready and bus_strategies["ghost_ready"]:
            ghost_collection_ready = True
        capital_plan = transition.get("capital_plan") if isinstance(transition, dict) else {}
        bus_actions = transition.get("bus_swap_actions") if isinstance(transition, dict) else None
        if not isinstance(bus_actions, list):
            bus_actions = transition.get("bus_actions") if isinstance(transition, dict) else []

        ghost_schedule = []
        route_diagnostics = []
        atf_pending_actions = []
        atf_action_by_symbol = {}
        try:
            stored_atf_actions = _ro_sqlite_json_kv(db, "atf_static_strategy:pending_bus_actions", [])
        except Exception:
            stored_atf_actions = []
        if isinstance(stored_atf_actions, list):
            atf_pending_actions = [item for item in stored_atf_actions if isinstance(item, dict)]
            atf_action_by_symbol = {
                str(item.get("symbol") or item.get("pair") or item.get("token") or "").upper(): item
                for item in atf_pending_actions
                if str(item.get("symbol") or item.get("pair") or item.get("token") or "").strip()
            }

        live_is_halted = (
            bool(risk_flags.get("halt_live")) and not bus_strategies["live_ready"]
        ) if isinstance(risk_flags, dict) else False
        live_approved_sids = set(bus_strategies.get("live_ready_ids") or [])
        if not live_is_halted:
            live_approved_sids.update(["money_button", "money_button_dip"])

        live_schedule = []
        pending_ghost_route_directives = []

        if isinstance(scheduler, list):
            for entry in scheduler:
                if not isinstance(entry, dict):
                    continue
                route_status = entry.get("status", "unknown")
                directive = entry.get("last_directive")

                # Include diagnostic info for all routes (active, warming, waiting)
                diag = {
                    "symbol": entry.get("symbol"),
                    "status": route_status,
                    "history_points": entry.get("history_points", 0),
                    "evaluation_count": entry.get("evaluation_count", 0),
                    "last_filter_reason": entry.get("last_filter_reason", ""),
                    "price": _safe_float(entry.get("price")),
                    "updated_at": entry.get("last_update"),
                }
                # Include trade direction info if available
                if entry.get("last_trade_action"):
                    diag["last_trade_action"] = entry.get("last_trade_action")
                    diag["last_trade_price"] = _safe_float(entry.get("last_trade_price"))
                    diag["expected_next"] = entry.get("expected_next")
                route_diagnostics.append(diag)

                # Build schedule from routes with directives
                if not isinstance(directive, dict):
                    continue
                size = _safe_float(directive.get("size"))
                price = _safe_float(directive.get("target_price") or entry.get("price"))
                usd_value = round(size * price, 6) if size and price else 0.0
                dir_sid = str(directive.get("strategy_id") or "")
                
                sched_item = {
                    "symbol": entry.get("symbol"),
                    "action": directive.get("action") or "enter",
                    "size": size,
                    "price": price,
                    "usd_value": usd_value,
                    "horizon": directive.get("horizon"),
                    "confidence": _safe_float(directive.get("confidence")),
                    "reason": directive.get("reason"),
                    "tier": directive.get("tier"),
                    "updated_at": entry.get("last_update"),
                    "strategy_id": dir_sid or None,
                }
                if dir_sid in live_approved_sids:
                    live_schedule.append(sched_item)
                else:
                    pending_ghost_route_directives.append(sched_item)

        # Open ghost positions held by the trading bots. Route directives are
        # transient (only present the moment a strategy fires), so without this
        # merge the ghost lane looks empty while positions are actually being
        # held and worked. Prices fall back to the route diagnostic mark.
        price_by_symbol = {
            str(d.get("symbol") or "").upper(): _safe_float(d.get("price"))
            for d in route_diagnostics
            if d.get("symbol")
        }
        accounting_snap = _cached_accounting(db)
        raw_open_positions = snapshot.get("positions") if isinstance(snapshot, dict) else {}
        open_positions = dict(raw_open_positions) if isinstance(raw_open_positions, dict) else {}
        # Fallback & merge: _cached_latest_snapshot reads only the newest 12
        # per-symbol organism_snapshots, so open ghost positions on symbols not
        # in those 12 rows live in kv_store state['ghost_trading']['positions'].
        state_positions = _cached_state_positions(db)
        if isinstance(state_positions, dict):
            existing_upper = {str(k or "").upper() for k in open_positions.keys()}
            for st_sym, st_pos in state_positions.items():
                st_key = str((st_pos.get("symbol") if isinstance(st_pos, dict) else None) or st_sym or "").upper()
                if st_key and st_key not in existing_upper and isinstance(st_pos, dict):
                    open_positions[st_key] = st_pos
                    existing_upper.add(st_key)
        ghost_active_marks = (
            ((accounting_snap.get("ghost") or {}).get("active_mark_value"))
            if isinstance(accounting_snap, dict)
            else None
        )
        ghost_active_marks = ghost_active_marks if isinstance(ghost_active_marks, dict) else {}
        live_active_marks = (
            ((accounting_snap.get("live") or {}).get("active_mark_value"))
            if isinstance(accounting_snap, dict)
            else None
        )
        live_active_marks = live_active_marks if isinstance(live_active_marks, dict) else {}
        closed_ghost_tids: set[str] = set()
        if isinstance(open_positions, dict) and open_positions:
            cand_tids = sorted({
                str((p or {}).get("trade_id") or (state_positions.get(str((p or {}).get("symbol") or k or "").upper()) or {}).get("trade_id") or "").strip()
                for k, p in open_positions.items()
                if isinstance(p, dict)
            } - {""})
            if cand_tids:
                try:
                    db_file = _resolve_db_file(db)
                    if db_file.exists():
                        con = _open_query_only_sqlite(db_file, timeout=1.0)
                        try:
                            ph = ",".join("?" * len(cand_tids))
                            closed_ghost_tids = {
                                str(r[0])
                                for r in con.execute(
                                    f"SELECT trade_id FROM trade_outcomes WHERE wallet='ghost' AND status='closed' AND trade_id IN ({ph})",
                                    cand_tids,
                                ).fetchall()
                                if r and r[0]
                            }
                        finally:
                            con.close()
                except Exception:
                    closed_ghost_tids = set()

        open_ghost_symbols: set[str] = set()
        ghost_open_acc = (accounting_snap.get("ghost") or {}).get("open")
        if isinstance(open_positions, dict):
            for raw_symbol, pos in open_positions.items():
                if not isinstance(pos, dict):
                    continue
                symbol = str(pos.get("symbol") or raw_symbol or "").upper()
                if not symbol:
                    continue
                fallback = state_positions.get(symbol, {})
                size = _safe_float(pos.get("size") or fallback.get("size"))
                entry_price = _safe_float(pos.get("entry_price") or fallback.get("entry_price"))
                pos_mode = str(pos.get("mode") or fallback.get("mode") or "ghost").lower()
                strategy_id = str(pos.get("strategy_id") or fallback.get("strategy_id") or "")
                is_live_pos = pos_mode == "live" or (strategy_id and strategy_id in live_approved_sids)
                mark_val_map = live_active_marks if is_live_pos else ghost_active_marks
                acct_mark_val = _safe_float(mark_val_map.get(symbol))
                acct_mark_px = (acct_mark_val / size) if (size > 0.0 and acct_mark_val > 0.0) else 0.0
                mark_price = (
                    acct_mark_px
                    or price_by_symbol.get(symbol)
                    or _safe_float(pos.get("mark_price") or pos.get("last_price") or fallback.get("mark_price") or fallback.get("last_price"))
                    or entry_price
                )
                pnl_pct = (
                    round((mark_price - entry_price) / entry_price * 100.0, 4)
                    if entry_price > 0 and mark_price > 0
                    else 0.0
                )
                horizon = (
                    pos.get("horizon")
                    or fallback.get("horizon")
                    or (strategy_id.split("@")[-1] if "@" in strategy_id else "")
                    or "open"
                )
                if not is_live_pos:
                    pos_tid = str(pos.get("trade_id") or fallback.get("trade_id") or "").strip()
                    if pos_tid and pos_tid in closed_ghost_tids:
                        continue
                    if (
                        not pos_tid
                        and not use_mock_db
                        and ghost_open_acc is not None
                        and int(ghost_open_acc or 0) == 0
                        and symbol not in state_positions
                    ):
                        continue
                pos_item = {
                    "symbol": symbol,
                    "action": "hold",
                    "size": size,
                    "price": mark_price,
                    "entry_price": entry_price,
                    "usd_value": round(size * mark_price, 6) if size and mark_price else 0.0,
                    "pnl_pct": pnl_pct,
                    "horizon": horizon,
                    "confidence": _safe_float(pos.get("confidence")),
                    "reason": f"open {'live' if is_live_pos else 'ghost'} position ({strategy_id or 'bot'})",
                    "tier": pos.get("tier"),
                    "updated_at": pos.get("entry_ts"),
                    "strategy_id": strategy_id or None,
                    "source": "organism_snapshot:positions",
                }
                if is_live_pos:
                    live_schedule.append(pos_item)
                else:
                    open_ghost_symbols.add(symbol)
                    ghost_schedule.append(pos_item)

        # The ATF static quote-scout lane is intentionally ghost-only and does
        # not always create organism route directives. Merge its open positions
        # and pending bus actions here so the Bus Scheduler ghost section is a
        # complete operational view instead of only showing legacy routes.
        try:
            atf_positions = _ro_sqlite_json_kv(db, "atf_static_strategy:ghost_positions", {})
        except Exception:
            atf_positions = {}
        atf_position_symbols = set()
        if isinstance(atf_positions, dict):
            for raw_symbol, pos in atf_positions.items():
                if not isinstance(pos, dict):
                    continue
                symbol = str(pos.get("symbol") or raw_symbol or "").upper()
                if not symbol:
                    continue
                atf_position_symbols.add(symbol)
                pending = atf_action_by_symbol.get(symbol) or {}
                entry_price = _safe_float(pos.get("entry_price"))
                mark_price = _safe_float(pos.get("last_price"), entry_price)
                target_price = _safe_float(pos.get("target_price"))
                target_return = _safe_float(pos.get("target_return"))
                usd_value = _safe_float(
                    pos.get("budget_usd")
                    or pending.get("target_usd")
                    or pending.get("usd_value")
                    or 0.0
                )
                ghost_schedule.append(
                    {
                        "symbol": symbol,
                        "action": "hold",
                        "size": 0.0,
                        "price": mark_price or entry_price,
                        "entry_price": entry_price,
                        "target_price": target_price,
                        "target_return": target_return,
                        "usd_value": usd_value,
                        "horizon": "atf_quote_scout",
                        "confidence": _safe_float(pos.get("confidence")),
                        "reason": "ATF ghost quote-scout open position",
                        "tier": "ATF",
                        "updated_at": pos.get("last_seen_ts") or pos.get("entry_ts"),
                        "strategy_id": pos.get("strategy_id") or "atf_static",
                        "source": "atf_static_strategy:ghost_positions",
                        "chain": pos.get("chain"),
                        "token_address": pos.get("token_address"),
                        "pair_address": pos.get("pair_address"),
                    }
                )

        valid_ghost_exit_symbols = open_ghost_symbols | atf_position_symbols | set(state_positions.keys())
        held_ghost_symbols = open_ghost_symbols | atf_position_symbols
        for g_item in pending_ghost_route_directives:
            g_act = str(g_item.get("action") or "").strip().lower()
            g_sym = str(g_item.get("symbol") or "").strip().upper()
            if g_act == "exit" and g_sym not in valid_ghost_exit_symbols:
                continue
            if g_act == "enter" and g_sym in held_ghost_symbols:
                continue
            ghost_schedule.append(g_item)

        for action in atf_pending_actions:
            symbol = str(action.get("symbol") or action.get("pair") or action.get("token") or "").upper()
            if not symbol or symbol in atf_position_symbols:
                continue
            ghost_schedule.append(
                {
                    "symbol": symbol,
                    "action": action.get("action") or "evaluate_atf_static_entry",
                    "size": 0.0,
                    "price": 0.0,
                    "usd_value": _safe_float(action.get("target_usd") or action.get("usd_value")),
                    "horizon": "atf_pending",
                    "confidence": 0.0,
                    "reason": action.get("reason") or "ATF pending ghost bus action",
                    "priority": action.get("priority"),
                    "window_sec": action.get("window_sec"),
                    "updated_at": action.get("ts"),
                    "strategy_id": action.get("strategy_id") or "atf_static",
                    "source": "atf_static_strategy:pending_bus_actions",
                    "chain": action.get("chain"),
                    "token_address": action.get("token_address"),
                }
            )
        ghost_schedule.sort(key=lambda item: item.get("usd_value", 0.0), reverse=True)
        ghost_schedule = ghost_schedule[:16]

        # Summarize route statuses for quick overview
        status_counts = {}
        for diag in route_diagnostics:
            s = diag.get("status", "unknown")
            status_counts[s] = status_counts.get(s, 0) + 1

        # live_schedule already holds live-approved scheduler directives and open live positions
        if isinstance(bus_actions, list):
            for action in bus_actions:
                if not isinstance(action, dict):
                    continue
                size = _safe_float(action.get("size"))
                price = _safe_float(action.get("price"))
                usd_value = _safe_float(action.get("target_usd") or action.get("usd_value"))
                if not usd_value and size and price:
                    usd_value = round(size * price, 6)
                live_strategy_id = str(action.get("strategy_id") or "")
                live_horizon = (
                    action.get("horizon")
                    or (live_strategy_id.split("@")[-1] if "@" in live_strategy_id else "")
                    or action.get("window_sec")
                )
                live_schedule.append(
                    {
                        "symbol": action.get("symbol") or action.get("pair") or action.get("token"),
                        "action": action.get("action") or "bus_action",
                        "size": size,
                        "price": price,
                        "usd_value": usd_value,
                        "reason": action.get("reason"),
                        "priority": action.get("priority"),
                        "window_sec": action.get("window_sec"),
                        "horizon": live_horizon,
                        "strategy_id": live_strategy_id or None,
                    }
                )

        # Ensure active licensed strategies are scheduled and visible in the Live Lane
        live_symbols_present = {str(item.get("symbol") or "").upper() for item in live_schedule if item.get("symbol")}

        # 1. Money Button & Money Button Dip licensed Base routes (gate-clean pairs, only when live is unhalted)
        if not live_is_halted and ("money_button_dip" in live_approved_sids or "money_button" in live_approved_sids):
            raw_rec = risk_flags.get("recommended_live_usd") if isinstance(risk_flags, dict) else None
            rec_val = _safe_float(raw_rec, 1.10) if raw_rec is not None else 1.10
            if rec_val > 0.0:
                rec_clip = min(2.0, max(0.50, rec_val))
                try:
                    from services import symbol_edge_gate as _seg
                except Exception:
                    _seg = None
                for mb_sym, mb_sid, mb_hz in [
                    ("WETH-USDC", "money_button", "10m"),
                    ("WETH-USDT", "money_button_dip", "30m"),
                    ("ETH-USDT", "money_button_dip", "30m"),
                    ("MORPHO-USDC", "money_button_dip", "30m"),
                ]:
                    if _seg is not None:
                        try:
                            if _seg.refusal_reason(mb_sym, strategy_id=mb_sid):
                                continue
                        except Exception:
                            pass
                    if mb_sym not in live_symbols_present:
                        live_symbols_present.add(mb_sym)
                        live_schedule.append({
                            "symbol": mb_sym,
                            "action": "licensed_live_route",
                            "size": 0.0,
                            "price": price_by_symbol.get(mb_sym, 0.0),
                            "usd_value": round(rec_clip, 4),
                            "horizon": mb_hz,
                            "confidence": 0.85,
                            "reason": f"{mb_sid} licensed live route [BASE:{mb_sym}]",
                            "priority": 1,
                            "window_sec": 600 if mb_hz == "10m" else 1800,
                            "strategy_id": mb_sid,
                        })

        # 2. Recent settled live swaps on Base (indexed equality seeks <2ms, cached 10s)
        recent_live_swaps = _recent_live_swaps_fast(db)
        seen_sched_txs: set[str] = set()
        for sw in recent_live_swaps:
            if sw["status"] in ("live-entry", "live-exit", "live-swap-settled"):
                txh = sw["tx_hash"]
                if txh in seen_sched_txs:
                    continue
                seen_sched_txs.add(txh)
                swap_sym = sw["symbol"]
                live_schedule.insert(0, {
                    "symbol": swap_sym,
                    "action": sw["status"],
                    "size": sw["size"],
                    "price": sw["price"] or price_by_symbol.get(swap_sym, 0.0),
                    "usd_value": round(sw["quote_spent"] or 0.55, 6),
                    "horizon": sw["horizon"],
                    "confidence": sw["confidence"],
                    "reason": f"settled on Base ({txh})",
                    "tx_hash": txh,
                    "updated_at": sw["ts"],
                    "strategy_id": sw["strategy_id"] or "money_button",
                    "source": "trading_ops:live",
                })

        # 3. LiveGraduatedStrategy models
        try:
            from agentresearch.models import LiveGraduatedStrategy
            for lgs in LiveGraduatedStrategy.objects.filter(live_status="active").order_by("-updated_at")[:6]:
                if _is_flood_strategy_id(lgs.strategy_id):
                    continue
                sym = str(lgs.symbol or "").upper()
                if sym not in live_symbols_present:
                    live_symbols_present.add(sym)
                    live_schedule.append({
                        "symbol": sym,
                        "action": "licensed_live_route",
                        "size": 0.0,
                        "price": price_by_symbol.get(sym, 0.0),
                        "usd_value": _safe_float(lgs.clip_usd, 1.0) or 1.0,
                        "horizon": "5m",
                        "confidence": _safe_float(lgs.ghost_win_rate, 0.60),
                        "reason": f"Self-Graduated Live: {lgs.name}",
                        "priority": 1,
                        "window_sec": 300,
                        "strategy_id": lgs.strategy_id,
                    })
        except Exception:
            pass

        live_schedule.sort(key=lambda item: (0 if item.get("tx_hash") else 1, -item.get("usd_value", 0.0)))
        live_schedule = live_schedule[:16]

        # Stamp a canonical sell-high timeframe chip (1H/12H/1D/1W/1M…) onto
        # every lane item so the UI shows the model/strategy's expected holding
        # horizon. Raw 'horizon' is preserved; 'horizon_label' is the display.
        for item in ghost_schedule:
            item["horizon_label"] = _horizon_label(item.get("horizon"))
        for item in live_schedule:
            item["horizon_label"] = _horizon_label(item.get("horizon"))

        live_ramp = {}
        if isinstance(capital_plan, dict):
            live_ramp = capital_plan.get("live_ramp_schedule") or {}

        payload = {
            "available": bool(snapshot),
            "timestamp": snapshot.get("timestamp") if isinstance(snapshot, dict) else None,
            "accounting": {
                "ghost": accounting_snap["ghost"],
                "live": accounting_snap["live"],
            },
            "ghost": {
                "halted": not ghost_collection_ready,
                "reason": (
                    readiness.get("ghost_collection_reason")
                    or readiness.get("mini_reason")
                    or "model_not_ready"
                ) if not ghost_collection_ready else None,
                "active_strategies": bus_strategies["ghost_ready_ids"],
                "risk_multiplier": max(
                    0.25 if ghost_collection_ready else 0.0,
                    _safe_float(risk_flags.get("ghost_risk_multiplier")) if isinstance(risk_flags, dict) else 0.0,
                ),
                "schedule": ghost_schedule,
            },
            "strategies": bus_strategies,
            "live": {
                # Halted only when the plan says so AND no strategy is
                # approved: a lane with an approved strategy is not halted.
                "halted": (
                    bool(risk_flags.get("halt_live")) and not bus_strategies["live_ready"]
                ) if isinstance(risk_flags, dict) else False,
                "reason": (
                    risk_flags.get("halt_reason") or None
                ) if isinstance(risk_flags, dict) else None,
                "approved_strategies": bus_strategies["live_ready_ids"],
                "recommended_live_usd": _safe_float(risk_flags.get("recommended_live_usd")) if isinstance(risk_flags, dict) else 0.0,
                "min_clip_usd": _safe_float(risk_flags.get("min_clip_usd")) if isinstance(risk_flags, dict) else 0.0,
                "recent_swaps": recent_live_swaps,
                "schedule": live_schedule,
                "ramp": {
                    "first_tranche_usd": _safe_float(live_ramp.get("first_tranche_usd")),
                    "max_live_usd": _safe_float(live_ramp.get("max_live_usd")),
                    "deployable_stable_usd": _safe_float(live_ramp.get("deployable_stable_usd")),
                    "first_tranche_cap_usd": _safe_float(live_ramp.get("first_tranche_cap_usd")),
                },
            },
            "summary": {
                "bus_actions_pending": bool(risk_flags.get("bus_actions_pending")) if isinstance(risk_flags, dict) else False,
                "bus_action_count": (len(bus_actions) if isinstance(bus_actions, list) else 0) + len(atf_pending_actions),
                "atf_ghost_positions": len(atf_position_symbols),
                "atf_pending_bus_actions": len(atf_pending_actions),
                "route_status_counts": status_counts,
                "total_routes": len(route_diagnostics),
            },
            "route_diagnostics": route_diagnostics[:30],
        }
        with _LIVE_SWAPS_CACHE_LOCK:
            _BUS_SCHEDULE_PAYLOAD_CACHE = dict(payload)
            _BUS_SCHEDULE_PAYLOAD_TIME = time.time()
        return Response(payload, status=status.HTTP_200_OK)


class OrganismLatestView(APIView):
    def get(self, request: Request, *args, **kwargs) -> Response:
        is_pytest = bool(os.getenv("PYTEST_CURRENT_TEST"))
        db = get_db() if is_pytest else None
        raw_snapshot = (
            (db.fetch_latest_organism_snapshot() if db is not None else None)
            if is_pytest
            else _cached_latest_snapshot()
        ) or {}
        if raw_snapshot:
            try:
                acct = _cached_accounting(db)
            except Exception:
                acct = None
            try:
                w_snap = reconciled_wallet_snapshot("guardian")
            except Exception:
                w_snap = None
            try:
                st_pos = _cached_state_positions(db)
            except Exception:
                st_pos = {}
            try:
                strats = strategy_readiness()
                live_ids = list(strats.get("live_ready_ids") or [])
            except Exception:
                live_ids = None
            cand_tids = {
                str((v or {}).get("trade_id") or "").strip()
                for v in list((raw_snapshot.get("positions") or {}).values()) + list((st_pos or {}).values())
                if isinstance(v, dict)
            }
            closed_tids = _closed_ghost_tids_for(db, cand_tids)
            snapshot = reconcile_organism_snapshot(
                raw_snapshot,
                accounting=acct,
                wallet_snapshot=w_snap,
                state_positions=st_pos,
                closed_ghost_tids=closed_tids,
                live_ready_ids=live_ids,
                is_latest=True,
            )
        else:
            snapshot = {}
        return Response(
            {
                "snapshot": snapshot,
                "available": bool(snapshot),
            },
            status=status.HTTP_200_OK,
        )


class OrganismHistoryView(APIView):
    def get(self, request: Request, *args, **kwargs) -> Response:
        is_pytest = bool(os.getenv("PYTEST_CURRENT_TEST"))
        start_ts = request.query_params.get("start_ts")
        end_ts = request.query_params.get("end_ts")
        limit_param = request.query_params.get("limit", "200")
        try:
            limit = max(1, min(int(limit_param), 1000))
        except ValueError:
            limit = 200
        try:
            start = float(start_ts) if start_ts is not None else None
        except ValueError:
            start = None
        try:
            end = float(end_ts) if end_ts is not None else None
        except ValueError:
            end = None

        db = get_db() if is_pytest else None
        db_file = _resolve_db_file(db)
        raw_history: list[Dict[str, Any]] = []
        if not is_pytest and db_file.exists():
            try:
                clauses = []
                params: list[Any] = []
                if start is not None:
                    clauses.append("ts >= ?")
                    params.append(start)
                if end is not None:
                    clauses.append("ts <= ?")
                    params.append(end)
                where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
                params.append(int(limit))
                con = _open_query_only_sqlite(db_file, timeout=2.0)
                try:
                    rows = con.execute(
                        f"SELECT ts, payload FROM organism_snapshots {where} ORDER BY ts DESC LIMIT ?",
                        params,
                    ).fetchall()
                finally:
                    con.close()
                for _ts, raw_payload in rows:
                    if not raw_payload:
                        continue
                    try:
                        parsed = json.loads(raw_payload)
                        if isinstance(parsed, dict):
                            raw_history.append(parsed)
                    except Exception:
                        continue
            except Exception:
                raw_history = get_db().fetch_organism_history(start_ts=start, end_ts=end, limit=limit)
        else:
            raw_history = (db or get_db()).fetch_organism_history(start_ts=start, end_ts=end, limit=limit)

        try:
            acct = _cached_accounting(db)
        except Exception:
            acct = None
        try:
            w_snap = reconciled_wallet_snapshot("guardian")
        except Exception:
            w_snap = None
        try:
            st_pos = _cached_state_positions(db)
        except Exception:
            st_pos = {}
        try:
            strats = strategy_readiness()
            live_ids = list(strats.get("live_ready_ids") or [])
        except Exception:
            live_ids = None

        all_tids: set[str] = {
            str((v or {}).get("trade_id") or "").strip()
            for v in (st_pos or {}).values()
            if isinstance(v, dict)
        }
        for snap_item in raw_history:
            if isinstance(snap_item, dict) and isinstance(snap_item.get("positions"), dict):
                for pv in snap_item["positions"].values():
                    if isinstance(pv, dict) and pv.get("trade_id"):
                        all_tids.add(str(pv["trade_id"]).strip())
        closed_tids = _closed_ghost_tids_for(db, all_tids)

        reconciled_history = [
            reconcile_organism_snapshot(
                item,
                accounting=acct,
                wallet_snapshot=w_snap,
                state_positions=st_pos,
                closed_ghost_tids=closed_tids,
                live_ready_ids=live_ids,
                is_latest=(idx == 0 and start is None and end is None),
            )
            for idx, item in enumerate(raw_history)
            if isinstance(item, dict)
        ]
        return Response(
            {
                "snapshots": reconciled_history,
                "count": len(reconciled_history),
            },
            status=status.HTTP_200_OK,
        )


class OrganismSettingsView(APIView):
    def get(self, request: Request, *args, **kwargs) -> Response:
        db = get_db()
        return Response({"label_scale": db.get_label_scale()}, status=status.HTTP_200_OK)

    def post(self, request: Request, *args, **kwargs) -> Response:
        db = get_db()
        try:
            scale = float(request.data.get("label_scale"))
        except (TypeError, ValueError):
            return Response({"detail": "label_scale must be numeric"}, status=status.HTTP_400_BAD_REQUEST)
        db.set_label_scale(scale)
        return Response({"label_scale": db.get_label_scale()}, status=status.HTTP_200_OK)
