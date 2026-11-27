"""Know what the bus scheduler has already promised before trading against it.

The scheduler runs multi-horizon routes: a directive carries a horizon, and
the position it opens is expected to resolve inside that window. That is the
bus -- capital committed to be somewhere by a certain time.

The reading agent trades the same wallet. If it buys a token the scheduler is
mid-route on, or sells one the scheduler is holding to a horizon, it does not
merely take a separate position: it moves the shared balance out from under a
plan already in flight. The scheduler then either cannot size its next leg or
exits into a book that changed for reasons it never saw.

So before the agent acts on a symbol it is told what is already scheduled on
it, and what returning that capital in time would require -- the plan to get
the people back on the bus.

Nothing here blocks a trade. The agent may still decide the opportunity is
worth breaking a route for; it simply may not do so unknowingly, and the plan
it must satisfy travels with the decision.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DB = ROOT / "storage" / "trading_cache.db"

#: Horizon labels the scheduler uses, in seconds. A directive's horizon is the
#: deadline the capital is expected back by.
HORIZON_SECONDS = {
    "5m": 300, "10m": 600, "15m": 900, "30m": 1800,
    "1h": 3600, "5h": 18000, "12h": 43200,
    "1d": 86400, "3d": 259200, "5d": 432000, "1w": 604800,
}


def _horizon_seconds(label: str) -> Optional[int]:
    return HORIZON_SECONDS.get(str(label or "").strip().lower())


def _resolve_db_path() -> Path:
    import os

    env_db = os.getenv("TRADING_DB_PATH")
    if env_db and DB == (ROOT / "storage" / "trading_cache.db"):
        return Path(env_db)
    return Path(DB)


def _position_book_with_min_ts(conn) -> tuple[Optional[set], Optional[float]]:
    """Active symbols from ``state['ghost_trading']['positions']`` plus earliest open ``entry_ts``."""
    try:
        row = conn.execute(
            "SELECT value FROM kv_store WHERE key = 'state'").fetchone()
    except Exception:  # noqa: BLE001
        return None, None
    if not row or not row[0]:
        return None, None
    try:
        state = json.loads(row[0])
    except Exception:  # noqa: BLE001
        return None, None
    if not isinstance(state, dict):
        return None, None
    gt = state.get("ghost_trading")
    if isinstance(gt, dict) and isinstance(gt.get("positions"), dict):
        positions = gt["positions"]
    elif isinstance(state.get("positions"), dict):
        positions = state["positions"]
    else:
        return None, None

    cand_tids = sorted({
        str(pos.get("trade_id") or "").strip()
        for pos in positions.values()
        if isinstance(pos, dict)
        and str(pos.get("mode") or "ghost").lower() != "live"
        and str(pos.get("trade_id") or "").strip()
    })
    closed_tids: set[str] = set()
    if cand_tids:
        try:
            ph = ",".join("?" * len(cand_tids))
            closed_tids = {
                str(r[0])
                for r in conn.execute(
                    f"SELECT trade_id FROM trade_outcomes WHERE wallet='ghost' AND status='closed' AND trade_id IN ({ph})",
                    cand_tids,
                ).fetchall()
                if r and r[0]
            }
        except Exception:  # noqa: BLE001
            closed_tids = set()

    active_syms: set[str] = set()
    open_timestamps: List[float] = []
    all_have_ts = True
    for sym, pos in positions.items():
        if isinstance(pos, dict) and str(pos.get("mode") or "ghost").lower() != "live":
            tid = str(pos.get("trade_id") or "").strip()
            if tid and tid in closed_tids:
                continue
        active_syms.add(str(sym))
        if isinstance(pos, dict):
            raw_ts = pos.get("entry_ts") if pos.get("entry_ts") is not None else pos.get("ts")
            try:
                fts = float(raw_ts) if raw_ts is not None else 0.0
            except (TypeError, ValueError):
                fts = 0.0
            if fts > 0.0:
                open_timestamps.append(fts)
            else:
                all_have_ts = False
        else:
            all_have_ts = False

    min_open_ts = min(open_timestamps) if (active_syms and all_have_ts and open_timestamps) else None
    return active_syms, min_open_ts


def _position_book(conn) -> Optional[set]:
    """Symbols the bot actually holds, or None if the book cannot be read.

    Reads ``state['ghost_trading']['positions']`` (falling back to top-level
    ``state['positions']`` only if ``ghost_trading`` is absent in a synthetic
    fixture), and excludes already-closed ghost ``trade_id``s so zombie slots
    never masquerade as active commitments.
    """
    book, _ = _position_book_with_min_ts(conn)
    return book


def scheduled_commitments(window_sec: float = 86400) -> List[Dict[str, Any]]:
    """Positions the scheduler has opened and is still expecting to resolve.

    Read from the recorded directives rather than from the live scheduler
    object, because the agent runs in a different process: asking the
    scheduler directly would either need it in-process or return whatever a
    second instance happened to reconstruct.
    """
    out: List[Dict[str, Any]] = []
    conn = None
    try:
        import sqlite3

        db_path = _resolve_db_path()
        if not db_path.exists():
            return out
        conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
        now = time.time()

        # THE BOOK IS THE TRUTH; CHECK IT BEFORE SCANNING THE LOG.
        # When the persisted book parses and holds zero active positions, no
        # commitment can survive filtering -- return immediately without
        # touching trading_ops overflow pages.
        book, min_open_ts = _position_book_with_min_ts(conn)
        if book is not None and not book:
            return out

        cutoff = now - window_sec
        if min_open_ts is not None:
            cutoff = max(cutoff, min_open_ts - 60.0)
        entries: Dict[str, Dict[str, Any]] = {}
        if book is not None:
            sym_list = sorted(book)
            sym_ph = ",".join("?" * len(sym_list))
            op_rows = conn.execute(
                f"SELECT ts, symbol, status, details FROM trading_ops "
                f"WHERE status IN ('ghost-entry', 'ghost-exit', 'live-entry', 'live-exit') "
                f"AND ts > ? AND symbol IN ({sym_ph}) ORDER BY ts",
                (cutoff, *sym_list),
            ).fetchall()
        else:
            op_rows = conn.execute(
                "SELECT ts, symbol, status, details FROM trading_ops "
                "WHERE status IN ('ghost-entry', 'ghost-exit', 'live-entry', 'live-exit') "
                "AND ts > ? AND COALESCE(details, '') NOT LIKE '%tid_ghost_grad_%' "
                "ORDER BY ts",
                (cutoff,),
            ).fetchall()

        for ts, symbol, statusstr, details in op_rows:
            symbol = str(symbol or "")
            try:
                payload = json.loads(details) if details else {}
            except Exception:
                payload = {}
            if isinstance(payload, dict) and str(payload.get("trade_id") or "").startswith("tid_ghost_grad_"):
                continue

            if str(statusstr).endswith("-entry"):
                horizon = str(payload.get("horizon") or "")
                entries[symbol] = {
                    "symbol": symbol,
                    "opened_at": float(ts or 0.0),
                    "horizon": horizon,
                    "horizon_sec": _horizon_seconds(horizon),
                    "strategy_id": str(payload.get("strategy_id") or ""),
                    "size": payload.get("size"),
                    "target_price": payload.get("target_price"),
                    "live": str(statusstr).startswith("live"),
                }
            else:
                entries.pop(symbol, None)

        if entries:
            for release_status in ("position-released", "position-abandoned-dark-feed",
                                   "live-position-dropped-phantom"):
                for (symbol,) in conn.execute(
                        "SELECT symbol FROM trading_ops WHERE status = ? AND ts > ?",
                        (release_status, cutoff)):
                    entries.pop(str(symbol or ""), None)

        if book is not None:
            entries = {sym: rec for sym, rec in entries.items() if sym in book}

        for record in entries.values():
            horizon_sec = record.get("horizon_sec")
            age = time.time() - record["opened_at"]
            record["age_sec"] = round(age, 1)
            if horizon_sec:
                record["due_in_sec"] = round(horizon_sec - age, 1)
                record["overdue"] = age > horizon_sec
            else:
                # No horizon recorded means no deadline can be checked. Say so
                # rather than implying the position is on schedule.
                record["due_in_sec"] = None
                record["overdue"] = None
            out.append(record)
    except Exception:
        pass
    finally:
        if conn is not None:
            conn.close()

    out.sort(key=lambda r: (r.get("due_in_sec") is None, r.get("due_in_sec") or 0))
    return out


def conflicts_for(symbols: List[str], window_sec: float = 86400
                  ) -> Dict[str, Dict[str, Any]]:
    """Which of these symbols the scheduler is already committed on."""
    wanted = {str(s or "").upper() for s in symbols if s}
    return {c["symbol"].upper(): c for c in scheduled_commitments(window_sec)
            if c["symbol"].upper() in wanted}


def moonlight_window(commitment: Dict[str, Any],
                     *, round_trip_sec: float = 300.0) -> Dict[str, Any]:
    """The slack inside a commitment -- time that is free to earn in.

    A commitment is a DEADLINE, not a prohibition. The teenager who has to be
    home by curfew is not thereby forbidden to leave; they are forbidden to be
    late. The hours in between are theirs, and what they earn in them is
    theirs too.

    That is the difference between this and treating a scheduled position as
    a blocker. A 3-day horizon does not mean the capital is busy for three
    days -- it means it must be back in three days. If a round trip resolves
    in ten minutes, that window holds roughly 430 of them, and refusing all
    of them to protect a deadline three days out is not prudence, it is
    leaving the whole night unused.

    Returns how many round trips fit, and how much slack is left after
    reserving one full trip as the margin for getting home.
    """
    due_in = commitment.get("due_in_sec")
    if due_in is None:
        # No deadline recorded means no window can be computed. Silence is not
        # permission: treat it as fully committed until it exits.
        return {"trips": 0, "slack_sec": 0.0, "reason":
                f"{commitment.get('symbol')} has no recorded horizon, so no "
                f"return window can be measured"}

    due_in = float(due_in)
    trip = max(60.0, float(round_trip_sec))

    # RESERVE THE TRIP HOME. Never plan into the last round trip's worth of
    # time -- being late is the one failure that is not recoverable, because
    # the scheduler is sizing its next leg against capital it expects back.
    usable = due_in - trip
    if usable <= 0:
        return {"trips": 0, "slack_sec": 0.0, "reason":
                f"{commitment.get('symbol')} is due back in {due_in / 60:.1f} "
                f"min, which is inside the {trip / 60:.1f} min a round trip "
                f"needs -- there is no night left to go out in"}

    trips = int(usable // trip)
    return {
        "trips": trips,
        "slack_sec": round(usable, 1),
        "reason": (
            f"{commitment.get('symbol')} is due back in {due_in / 60:.1f} min. "
            f"After reserving {trip / 60:.1f} min to get home, {usable / 60:.1f} "
            f"min are free -- about {trips} round trip(s) of earning inside a "
            f"commitment that is not otherwise doing anything."),
    }


def compounding_plan(realised_profit_usd: float, clip_usd: float,
                     *, reinvest_fraction: float = 0.5) -> Dict[str, Any]:
    """What the earnings should become: a bigger operation, not a bigger spend.

    The soda money does not get spent on sodas. It buys a second cooler, then
    a van. Profit that is simply re-risked at the same clip grows nothing --
    the operation stays the size it was and only the variance grows.

    So realised profit raises the CLIP, which is the size of the next trade,
    and does so on the half that is kept working while the other half stays
    banked. That is the difference between a business that compounds and one
    that merely churns.
    """
    profit = float(realised_profit_usd or 0.0)
    clip = max(0.01, float(clip_usd or 0.0))

    if profit <= 0:
        return {"new_clip_usd": clip, "reinvested_usd": 0.0,
                "reason": "nothing realised yet; the operation stays its "
                          "current size"}

    reinvest = profit * max(0.0, min(1.0, float(reinvest_fraction)))
    new_clip = clip + reinvest
    return {
        "new_clip_usd": round(new_clip, 6),
        "reinvested_usd": round(reinvest, 6),
        "banked_usd": round(profit - reinvest, 6),
        "reason": (
            f"${profit:.4f} realised: ${reinvest:.4f} back into the clip "
            f"(${clip:.4f} -> ${new_clip:.4f}), ${profit - reinvest:.4f} "
            f"banked. The next trade is bigger because the last one worked, "
            f"which is the only way small money becomes large money."),
    }


def return_plan(commitment: Dict[str, Any], clip_usd: float) -> Dict[str, Any]:
    """What it would take to get this capital back on the bus in time.

    Answers the question the agent actually has to satisfy: if I use this
    capital now, by when must it be back, and is that achievable at the size I
    am trading?
    """
    due_in = commitment.get("due_in_sec")
    horizon = commitment.get("horizon") or "unknown"

    if due_in is None:
        return {
            "feasible": None,
            "detail": f"{commitment.get('symbol')} has no recorded horizon, so "
                      f"no return deadline can be checked. Treat it as "
                      f"committed until it exits.",
        }

    if due_in <= 0:
        return {
            "feasible": False,
            "detail": f"{commitment.get('symbol')} is ALREADY OVERDUE on its "
                      f"{horizon} horizon by {abs(due_in) / 60:.1f} min. The "
                      f"scheduler is waiting on capital that has not come back; "
                      f"closing this is worth more than opening anything new.",
        }

    # A round trip needs an entry and an exit to both settle. Settlement here
    # has taken minutes, not seconds, so a deadline inside a few minutes is not
    # a window a trade can fit through.
    minimum_round_trip_sec = 300.0
    feasible = due_in > minimum_round_trip_sec

    return {
        "feasible": feasible,
        "due_in_min": round(due_in / 60.0, 1),
        "detail": (
            f"{commitment.get('symbol')} is due back in {due_in / 60:.1f} min "
            f"on its {horizon} horizon."
            + ("" if feasible else
               " That is inside the ~5 min a round trip needs to settle, so "
               "using this capital now will make the scheduler miss its "
               "window.")),
    }


def bus_briefing(clip_usd: float = 0.0, window_sec: float = 86400) -> List[str]:
    """The scheduler's commitments, as lines the agent can act on."""
    commitments = scheduled_commitments(window_sec)
    if not commitments:
        return ["The bus scheduler has no open commitments; nothing is riding."]

    lines = [f"The scheduler is holding {len(commitments)} position(s). "
             f"Trading these symbols moves capital a plan is already using."]

    overdue = [c for c in commitments if c.get("overdue")]
    if overdue:
        lines.append(
            f"{len(overdue)} are ALREADY OVERDUE: "
            + ", ".join(f"{c['symbol']} ({c.get('horizon') or '?'})"
                        for c in overdue[:6])
            + ". Closing an overdue position returns capital the scheduler is "
              "waiting on, which is usually worth more than a new entry.")

    for commitment in commitments[:8]:
        plan = return_plan(commitment, clip_usd)
        lines.append("  " + plan["detail"])
        # ...and what the commitment leaves FREE. A deadline three days out is
        # not three days of idleness; it is three days minus one trip home.
        window = moonlight_window(commitment)
        if window.get("trips", 0) > 0:
            lines.append("    " + window["reason"])
    return lines
