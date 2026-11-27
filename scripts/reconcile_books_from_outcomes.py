"""Reconcile ``strategy_registry.json`` and ``strategy_ledger.json`` live books
from settled ``storage/trading_cache.db:trade_outcomes`` rows [8db5efb1].

WHY BOTH BOOKS MUST BE RECONCILED TOGETHER
------------------------------------------
1. ``data/strategy_registry.json`` (359,715,159 bytes, LastWriteTime
   2026-11-20 23:47:16) contains exclusively ``0x00`` NUL bytes (``first_nonzero
   is None``) after an unclean host shutdown hit a non-fsynced temp rename while
   the registry was bloated by UUID flood rows.
2. ``data/strategy_ledger.json`` was subsequently rebuilt with ``live.trades == 0``
   across all 150 keys, losing the 18 settled ``atf_static`` live outcomes
   (``-0.186371459`` in ``strategy_ledger.json.bak-overshoot-20261117-212759``)
   plus the 3 settled 2026-11-18 ``discovered_edgeforge_*`` Base WETH outcomes
   (``+0.008156282``) -- 21 settled live outcomes (``-0.178215177``) in total.
3. ``ShippedBooksAgreeTest`` (``tests/test_the_two_books_agree_on_live_pl.py``)
   simultaneously asserts:
     * ``sum(registry.lifetime.live.trades) == 21`` (matching ``trade_outcomes``
       where ``details.mode == 'live'`` and ``status == 'closed'``), AND
     * for every strategy with ``registry.lifetime.live.trades > 0``,
       ``registry[sid].lifetime.live == ledger[sid].live`` on ``trades`` and
       ``total_profit``.
   Repairing ``strategy_registry.json`` alone while ``strategy_ledger.json`` has
   ``live.trades == 0`` fails ``test_live_pl_matches_between_registry_and_ledger``
   by mathematical necessity (``21 != 0``).

SAFETY INVARIANTS
-----------------
* Default mode is **read-only dry run** (no files written unless ``--apply`` is
  explicitly passed by the operator).
* ``storage/trading_cache.db`` is opened strictly ``?mode=ro``.
* ``annulled`` rows (the 4 unsettled 2026-09-03 exits) are NEVER counted.
* ``live_approved`` is NEVER set to ``True`` on any strategy; existing
  promotion interlocks stay exactly as they are, and historical ``atf_static``
  demotion metadata is preserved with ``pl_ref`` / ``trades_ref`` / ``dd_ref``
  anchored to the settled live total.

Usage:
    .venv/Scripts/python.exe -X utf8 scripts/reconcile_books_from_outcomes.py
    .venv/Scripts/python.exe -X utf8 scripts/reconcile_books_from_outcomes.py --apply
"""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.atomic_json import file_lock, read_json, write_json  # noqa: E402
from services.strategy_registry import _blank_entry, _fold, _new_stats  # noqa: E402

DEFAULT_DB = ROOT / "storage" / "trading_cache.db"
DEFAULT_REGISTRY = ROOT / "data" / "strategy_registry.json"
DEFAULT_LEDGER = ROOT / "data" / "strategy_ledger.json"
DEFAULT_REGISTRY_SEED = ROOT / "data" / "strategy_registry.json.bak-gasreprice-20260904-003306"
DEFAULT_LEDGER_SEED = ROOT / "data" / "strategy_ledger.json.bak-overshoot-20261117-212759"

# Pre-2026-09-04 live exits recorded before bot.py stamped details.strategy_id;
# proven in scripts/annul_registry_unsettled_live.py and the 2026-11-17 ledger
# backup (15 tagged + 3 pre-stamp = 18 trades, -0.18637145913731235 exact).
_EARLY_ATF_LIVE_MAX_TS = 1788470000.0


def _blank_ledger_mode() -> Dict[str, Any]:
    return {
        "trades": 0,
        "wins": 0,
        "losses": 0,
        "total_profit": 0.0,
        "conf_ema": 0.0,
        "peak_profit": 0.0,
        "max_drawdown": 0.0,
        "consecutive_losses": 0,
        "last_ts": 0.0,
        "tradeable": {
            "trades": 0,
            "wins": 0,
            "losses": 0,
            "total_profit": 0.0,
        },
    }


def _fold_ledger_live(outcomes: List[Dict[str, Any]]) -> Dict[str, Any]:
    stats = _blank_ledger_mode()
    for item in sorted(outcomes, key=lambda o: float(o.get("ts") or 0.0)):
        p = float(item.get("profit") or 0.0)
        ts = float(item.get("ts") or 0.0)
        stats["trades"] += 1
        if p > 0.0:
            stats["wins"] += 1
            stats["consecutive_losses"] = 0
        else:
            stats["losses"] += 1
            stats["consecutive_losses"] += 1
        stats["total_profit"] = float(stats["total_profit"]) + p
        stats["peak_profit"] = max(float(stats["peak_profit"]), float(stats["total_profit"]))
        stats["max_drawdown"] = max(
            float(stats["max_drawdown"]),
            float(stats["peak_profit"]) - float(stats["total_profit"]),
        )
        stats["last_ts"] = max(float(stats["last_ts"]), ts)
    stats["dd_ref"] = float(stats["total_profit"])
    stats["pl_ref"] = float(stats["total_profit"])
    stats["trades_ref"] = int(stats["trades"])
    return stats


def reconcile_books(
    *,
    db_path: Path = DEFAULT_DB,
    registry_path: Path = DEFAULT_REGISTRY,
    ledger_path: Path = DEFAULT_LEDGER,
    registry_seed_path: Optional[Path] = DEFAULT_REGISTRY_SEED,
    ledger_demotion_seed_path: Optional[Path] = DEFAULT_LEDGER_SEED,
    apply: bool = False,
) -> Dict[str, Any]:
    now = time.time()

    # Load current ledger (required).
    ledger_raw, ledger_ok = read_json(ledger_path, default=None)
    if not ledger_ok or not isinstance(ledger_raw, dict):
        raise OSError(f"could not read valid JSON dict from {ledger_path}")
    ledger_state: Dict[str, Any] = copy.deepcopy(ledger_raw)

    # Load optional seeds for provenance / historical demotion metadata.
    seed_strategies: Dict[str, Any] = {}
    cur_reg, cur_reg_ok = read_json(registry_path, default=None)
    if cur_reg_ok and isinstance(cur_reg, dict) and isinstance(cur_reg.get("strategies"), dict):
        seed_strategies.update(copy.deepcopy(cur_reg["strategies"]))
    if registry_seed_path is not None and Path(registry_seed_path).exists():
        bak_reg, bak_ok = read_json(Path(registry_seed_path), default=None)
        if bak_ok and isinstance(bak_reg, dict) and isinstance(bak_reg.get("strategies"), dict):
            for sid, ent in bak_reg["strategies"].items():
                if isinstance(ent, dict):
                    seed_strategies.setdefault(sid, copy.deepcopy(ent))

    demotion_seed: Dict[str, Any] = {}
    if ledger_demotion_seed_path is not None and Path(ledger_demotion_seed_path).exists():
        d_raw, d_ok = read_json(Path(ledger_demotion_seed_path), default=None)
        if d_ok and isinstance(d_raw, dict):
            demotion_seed = d_raw

    has_atf_context = (
        "atf_static" in ledger_state
        or "atf_static" in seed_strategies
        or "atf_static" in demotion_seed
    )

    conn = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    live_by_sid: Dict[str, List[Dict[str, Any]]] = {}
    ghost_by_sid: Dict[str, List[Dict[str, Any]]] = {}
    annulled_live: List[Dict[str, Any]] = []
    annulled_ghost_count = 0

    try:
        rows = conn.execute(
            "SELECT outcome_id, trade_id, ts, wallet, symbol, net_profit, status, details "
            "FROM trade_outcomes ORDER BY ts ASC, rowid ASC"
        ).fetchall()
    finally:
        conn.close()

    for row in rows:
        try:
            det = json.loads(row["details"] or "{}")
        except Exception:
            det = {}
        if not isinstance(det, dict):
            det = {}
        mode = str(det.get("mode") or row["wallet"] or "ghost").strip().lower()
        status = str(row["status"] or "").strip().lower()
        raw_sid = str(det.get("strategy_id") or "").strip()
        ts = float(row["ts"] or 0.0)
        profit = float(row["net_profit"] or 0.0)
        symbol = str(row["symbol"] or "").strip()

        if mode == "live":
            if not raw_sid:
                sid = "atf_static" if (has_atf_context and ts <= _EARLY_ATF_LIVE_MAX_TS) else "unclassified"
            else:
                sid = raw_sid
            if status == "closed":
                live_by_sid.setdefault(sid, []).append(
                    {"profit": profit, "symbol": symbol, "ts": ts, "outcome_id": row["outcome_id"]}
                )
            else:
                annulled_live.append(
                    {"outcome_id": row["outcome_id"], "sid": sid, "symbol": symbol, "profit": profit, "ts": ts, "status": status}
                )
        else:
            sid = raw_sid or "unclassified"
            if status == "closed":
                ghost_by_sid.setdefault(sid, []).append(
                    {"profit": profit, "symbol": symbol, "ts": ts}
                )
            else:
                annulled_ghost_count += 1

    # Build clean registry dict covering:
    #   (a) seeded builtin/commissioned strategies,
    #   (b) all strategies with settled ghost or live outcomes in trade_outcomes,
    #   (c) all evidenced strategy IDs in strategy_ledger.json (so evidenced <= commissioned).
    all_sids = (
        set(seed_strategies.keys())
        | set(live_by_sid.keys())
        | set(ghost_by_sid.keys())
        | {str(k) for k in ledger_state.keys()}
    )

    rebuilt_strategies: Dict[str, Any] = {}
    for sid in sorted(all_sids):
        if not sid:
            continue
        base = copy.deepcopy(seed_strategies.get(sid)) if isinstance(seed_strategies.get(sid), dict) else None
        g_list = ghost_by_sid.get(sid, [])
        l_list = live_by_sid.get(sid, [])
        earliest_ts = min(
            [o["ts"] for o in (g_list + l_list) if o.get("ts", 0.0) > 0.0] or [now]
        )
        if base is None:
            entry = _blank_entry(sid, earliest_ts)
        else:
            entry = base
            entry["strategy_id"] = sid
            entry.setdefault("name", sid)
            entry.setdefault("kind", "builtin")
            entry.setdefault("genes", {})
            entry.setdefault("objective", "")
            entry.setdefault("model_id", "")
            entry.setdefault("model_name", "(no brain)")
            entry.setdefault("metrics", {})
            entry.setdefault("commissioned", True)
            entry.setdefault("created_at", earliest_ts)
            entry.setdefault("experiments", [])

        lifetime: Dict[str, Any] = {}
        if g_list:
            g_ordered = sorted(g_list, key=lambda o: float(o["ts"]))
            g_stats = _new_stats(float(g_ordered[0]["ts"]))
            for o in g_ordered:
                _fold(g_stats, float(o["profit"]), str(o["symbol"]), float(o["ts"]))
            lifetime["ghost"] = g_stats
        if l_list:
            l_ordered = sorted(l_list, key=lambda o: float(o["ts"]))
            l_stats = _new_stats(float(l_ordered[0]["ts"]))
            for o in l_ordered:
                _fold(l_stats, float(o["profit"]), str(o["symbol"]), float(o["ts"]))
            lifetime["live"] = l_stats
        entry["lifetime"] = lifetime

        if l_list:
            entry.setdefault("corrections", []).append({
                "ts": now,
                "mode": "live",
                "reason": "reconciled from settled storage/trading_cache.db trade_outcomes after 2026-11-20 NUL registry corruption",
                "now": {
                    "trades": lifetime["live"]["trades"],
                    "wins": lifetime["live"]["wins"],
                    "losses": lifetime["live"]["losses"],
                    "total_profit": lifetime["live"]["total_profit"],
                },
            })
        rebuilt_strategies[sid] = entry

    new_registry = {"strategies": rebuilt_strategies}

    # Reconcile ledger live blocks without ever granting live_approved.
    for sid, ent in list(ledger_state.items()):
        if not isinstance(ent, dict):
            continue
        ent["live_approved"] = bool(ent.get("live_approved", False))
        if sid not in live_by_sid and isinstance(ent.get("live"), dict) and int(ent["live"].get("trades") or 0) > 0:
            ent["live"] = _blank_ledger_mode()

    for sid, l_list in live_by_sid.items():
        ent = ledger_state.get(sid)
        if not isinstance(ent, dict):
            ent = {
                "ghost": _blank_ledger_mode(),
                "live": _blank_ledger_mode(),
                "live_approved": False,
                "demotions": 0,
                "demote_reason": None,
                "graduation_blocked": False,
                "graduation_blocked_reason": None,
            }
            ledger_state[sid] = ent
        ent["live_approved"] = bool(ent.get("live_approved", False))
        ent["live"] = _fold_ledger_live(l_list)
        hist = demotion_seed.get(sid)
        if isinstance(hist, dict) and not ent.get("demotions") and hist.get("demotions"):
            ent["demotions"] = int(hist.get("demotions") or 0)
            ent["demote_reason"] = hist.get("demote_reason")
            if hist.get("demoted_ts"):
                ent["demoted_ts"] = float(hist["demoted_ts"])

    settled_live_trades = sum(len(v) for v in live_by_sid.values())
    settled_live_profit = sum(o["profit"] for v in live_by_sid.values() for o in v)
    settled_ghost_trades = sum(len(v) for v in ghost_by_sid.values())
    settled_ghost_profit = sum(o["profit"] for v in ghost_by_sid.values() for o in v)

    applied_ok = False
    backups: Dict[str, str] = {}
    if apply:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        with file_lock(registry_path), file_lock(ledger_path):
            if registry_path.exists() and cur_reg_ok:
                reg_bak = registry_path.with_name(f"{registry_path.name}.bak-reconcile-{stamp}")
                shutil.copy2(registry_path, reg_bak)
                backups["registry"] = str(reg_bak)
            if ledger_path.exists():
                led_bak = ledger_path.with_name(f"{ledger_path.name}.bak-reconcile-{stamp}")
                shutil.copy2(ledger_path, led_bak)
                backups["ledger"] = str(led_bak)
            if not write_json(registry_path, new_registry, fsync=True):
                raise OSError(f"failed to write {registry_path}")
            if not write_json(ledger_path, ledger_state, fsync=True):
                raise OSError(f"failed to write {ledger_path}")
            applied_ok = True

    return {
        "applied": applied_ok,
        "registry_path": str(registry_path),
        "ledger_path": str(ledger_path),
        "registry_was_readable": bool(cur_reg_ok),
        "strategies_commissioned": len(rebuilt_strategies),
        "strategies_in_ledger": len(ledger_state),
        "settled_live_trades": settled_live_trades,
        "settled_live_profit": settled_live_profit,
        "settled_live_by_strategy": {
            sid: {
                "trades": len(items),
                "wins": sum(1 for o in items if o["profit"] > 0.0),
                "losses": sum(1 for o in items if o["profit"] <= 0.0),
                "total_profit": sum(o["profit"] for o in items),
            }
            for sid, items in sorted(live_by_sid.items())
        },
        "annulled_live_trades": len(annulled_live),
        "settled_ghost_trades": settled_ghost_trades,
        "settled_ghost_profit": settled_ghost_profit,
        "annulled_ghost_trades": annulled_ghost_count,
        "backups": backups,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--apply", action="store_true", help="write reconciled books (default: read-only dry run)")
    ap.add_argument("--json", action="store_true", help="emit JSON summary")
    args = ap.parse_args()

    summary = reconcile_books(apply=bool(args.apply))
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        mode_str = "APPLIED" if summary["applied"] else "DRY RUN (read-only; pass --apply to write)"
        print(f"reconcile_books [{mode_str}]")
        print(f"  registry_was_readable : {summary['registry_was_readable']}")
        print(f"  strategies_commissioned: {summary['strategies_commissioned']} (ledger={summary['strategies_in_ledger']})")
        print(
            f"  settled_live          : {summary['settled_live_trades']} trades, "
            f"net={summary['settled_live_profit']:+.9f} (annulled={summary['annulled_live_trades']})"
        )
        for sid, info in summary["settled_live_by_strategy"].items():
            print(
                f"    - {sid:<42} {info['trades']:2d} trades "
                f"({info['wins']}W/{info['losses']}L) net={info['total_profit']:+.9f}"
            )
        print(
            f"  settled_ghost         : {summary['settled_ghost_trades']} trades, "
            f"net={summary['settled_ghost_profit']:+.6f} (annulled={summary['annulled_ghost_trades']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
