"""Audit every action the pipeline took, with exact numbers and a significance test.

The system already computes distributions, Kelly and confusion matrices in
``trading/metrics.py``. What it never had was the question those feed: given
what we ACTUALLY did, is the result distinguishable from luck?

That gap is why this repo has repeatedly acted on noise. A strategy was
promoted on 3 trades, demoted on 2 consecutive losses, and once graduated on
records that were pure fabrication. Every one of those decisions would have
failed a sample-size test that nobody was running.

So this module answers four questions, in exact arithmetic over the recorded
actions rather than over a model of them:

    algebra       what did each round trip actually cost and return, gross,
                  net of fees, and in the units the wallet moved in?
    probability   given the win rate and the payoff, what is the expected
                  value of the next trade, and what fraction of the bankroll
                  does Kelly justify?
    statistics    is this edge distinguishable from zero at this sample size,
                  or is it noise dressed as a result?
    calculus      how is performance CHANGING -- the first derivative of
                  cumulative P/L, and whether the trend is accelerating or
                  decaying?

Every function refuses to answer rather than guess. ``n=0`` returns zeros with
``sufficient=False``, because a confident number computed from nothing is more
dangerous than an admitted gap -- that is the failure that produced four
strategies with invented records.
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DB = ROOT / "storage" / "trading_cache.db"

#: Below this, a win rate is not a measurement. Chosen because the normal
#: approximation to the binomial needs roughly this much to be meaningful, and
#: because this repo has already promoted a strategy on three trades.
MIN_SAMPLE = 20

#: Below this magnitude an acceleration is numerical noise, not a trend.
#: Subtracting equal per-trade gains leaves values around 1e-18, and treating
#: those as a real second derivative reports a straight line as decaying.
_ACCEL_EPS = 1e-12

#: Round-trip cost in fraction. Two legs plus slippage: a move smaller than
#: this is not profit, it is the fee arriving late.
DEFAULT_ROUND_TRIP_COST = 0.0065


# ------------------------------------------------------------- gathering --

def _connect() -> Optional[sqlite3.Connection]:
    import os

    env_db = os.getenv("TRADING_DB_PATH")
    target = Path(env_db) if env_db and DB == (ROOT / "storage" / "trading_cache.db") else Path(DB)
    if not target.exists():
        return None
    try:
        return sqlite3.connect(f"file:{target.as_posix()}?mode=ro", uri=True)
    except Exception:
        return None


_TX66_RE = re.compile(r"^0x[0-9a-fA-F]{64}$")


def recorded_actions(since_sec: float = 86400 * 7, limit: int = 5000) -> List[Dict[str, Any]]:
    """Every genuine trading action on record, excluding synthetic GraduationCoordinator floods."""
    conn = _connect()
    if conn is None:
        return []

    cutoff = time.time() - since_sec
    out: List[Dict[str, Any]] = []
    try:
        rows = conn.execute(
            "SELECT ts, symbol, action, status, details FROM trading_ops "
            "WHERE ts > ? AND COALESCE(details, '') NOT LIKE '%tid_ghost_grad_%' "
            "ORDER BY ts DESC LIMIT ?",
            (cutoff, int(limit)),
        ).fetchall()
        for ts, symbol, action, status, details in reversed(rows):
            record: Dict[str, Any] = {
                "ts": float(ts or 0.0),
                "symbol": str(symbol or ""),
                "action": str(action or ""),
                "status": str(status or ""),
            }
            try:
                payload = json.loads(details) if details else {}
            except Exception:
                payload = {}
            if isinstance(payload, dict):
                if str(payload.get("trade_id") or "").startswith("tid_ghost_grad_"):
                    continue
                for key in ("profit", "net_pnl", "size", "entry_price", "exit_price",
                            "reason", "exit_reason", "strategy_id", "tx_hash"):
                    if key in payload:
                        record[key] = payload[key]
            out.append(record)
    except Exception:
        pass
    finally:
        conn.close()
    return out


def _outcomes(actions: Sequence[Dict[str, Any]], *, live_only: bool = False
              ) -> List[float]:
    """Realised returns, as fractions. One number per closed round trip."""
    values: List[float] = []
    for row in actions:
        status = row.get("status") or ""
        if live_only and not status.startswith("live"):
            continue
        if not live_only and not (status.startswith("ghost-exit")
                                  or status.startswith("live-exit")):
            continue
        if live_only and "exit" not in status:
            continue
        raw = row.get("profit", row.get("net_pnl"))
        try:
            value = float(raw)
        except (TypeError, ValueError):
            continue
        if math.isnan(value) or math.isinf(value):
            continue
        values.append(value)
    return values


# --------------------------------------------------------------- algebra --

def algebra(actions: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Exact arithmetic over what was done. No estimates, no models.

    Counts every status, so refusals are as visible as fills. A pipeline that
    refuses 26 entries and fills 2 is not a pipeline with 2 trades -- it is one
    with 28 decisions, and the 26 are the story.
    """
    counts: Dict[str, int] = {}
    for row in actions:
        status = row.get("status") or "?"
        counts[status] = counts.get(status, 0) + 1

    settled = sum(v for k, v in counts.items() if k.endswith("swap-settled"))
    refused = sum(v for k, v in counts.items()
                  if "refused" in k or "blocked" in k or "failed" in k)
    entries = sum(v for k, v in counts.items() if k.endswith("-entry"))
    exits = sum(v for k, v in counts.items() if k.endswith("-exit"))

    returns = _outcomes(actions)
    gross_win = sum(r for r in returns if r > 0)
    gross_loss = abs(sum(r for r in returns if r < 0))

    return {
        "actions_total": len(actions),
        "actions": len(actions),
        "by_status": dict(sorted(counts.items(), key=lambda kv: -kv[1])),
        "settled_swaps": settled,
        "settled": settled,
        "refused_or_failed": refused,
        "entries": entries,
        "exits": exits,
        # Entries without matching exits are capital that went out and did not
        # come back. This number being large is the shape of stranded funds.
        "unclosed": max(0, entries - exits),
        "open_positions": max(0, entries - exits),
        "gross_win": round(gross_win, 8),
        "gross_loss": round(gross_loss, 8),
        "net": round(gross_win - gross_loss, 8),
        "profit_factor": round(gross_win / gross_loss, 6) if gross_loss > 0
                         else (999.0 if gross_win > 0 else 0.0),
    }


# ----------------------------------------------------------- probability --

def _kelly_fraction(prob_win: float, payoff_ratio: float) -> float:
    mod = sys.modules.get("trading.metrics")
    if mod is not None and hasattr(mod, "kelly_fraction"):
        return float(mod.kelly_fraction(prob_win, payoff_ratio))
    b = float(payoff_ratio)
    p = float(prob_win)
    if b <= -1.0 or b == 0.0:
        return 0.0
    return max(0.0, min(1.0, ((b + 1.0) * p - 1.0) / b))


def _percentile_linear(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (q / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return float(sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo]))


def _distribution_report(values: Sequence[float]) -> Dict[str, float]:
    mod = sys.modules.get("trading.metrics")
    if mod is not None and hasattr(mod, "distribution_report"):
        return dict(mod.distribution_report(values))
    clean = [float(v) for v in values if math.isfinite(float(v))]
    if not clean:
        clean = [0.0]
    n = len(clean)
    mean = sum(clean) / n
    std = math.sqrt(sum((x - mean) ** 2 for x in clean) / (n - 1)) if n > 1 else 0.0
    if n > 2:
        skew = (sum((x - mean) ** 3 for x in clean) / n) / (std ** 3 + 1e-9)
        kurt = (sum((x - mean) ** 4 for x in clean) / n) / (std ** 4 + 1e-9) - 3.0
    else:
        skew = 0.0
        kurt = 0.0
    s = sorted(clean)
    p05 = _percentile_linear(s, 5.0)
    p50 = _percentile_linear(s, 50.0)
    p95 = _percentile_linear(s, 95.0)
    var95 = -p05
    tail = [x for x in s if x <= p05]
    es95 = -(sum(tail) / len(tail)) if tail else var95
    return {
        "mean": mean,
        "std": std,
        "skewness": skew,
        "kurtosis": kurt,
        "p05": p05,
        "p50": p50,
        "p95": p95,
        "value_at_risk_95": var95,
        "expected_shortfall_95": es95,
    }


def probability(returns: Sequence[float],
                round_trip_cost: float = DEFAULT_ROUND_TRIP_COST) -> Dict[str, Any]:
    """Expected value of the next trade, and what Kelly justifies risking.

    Expectancy is computed NET OF THE ROUND TRIP. A strategy with a positive
    gross edge and a negative net one is a strategy that pays the exchange to
    take its risk, and reporting the gross number is how that gets missed.
    """
    n = len(returns)
    if n == 0:
        return {"sufficient": False, "n": 0, "reason": "no closed trades"}

    wins = [r for r in returns if r > 0]
    losses = [r for r in returns if r < 0]
    win_rate = len(wins) / n
    avg_win = sum(wins) / len(wins) if wins else 0.0
    avg_loss = abs(sum(losses) / len(losses)) if losses else 0.0
    payoff = (avg_win / avg_loss) if avg_loss > 0 else (999.0 if avg_win else 0.0)

    expectancy = win_rate * avg_win - (1 - win_rate) * avg_loss
    expectancy_net = expectancy - round_trip_cost

    try:
        kelly = _kelly_fraction(win_rate, payoff)
    except Exception:
        kelly = 0.0

    return {
        "sufficient": n >= MIN_SAMPLE,
        "n": n,
        "win_rate": round(win_rate, 6),
        "avg_win": round(avg_win, 8),
        "avg_loss": round(avg_loss, 8),
        "payoff_ratio": round(payoff, 6),
        "expectancy_gross": round(expectancy, 8),
        "round_trip_cost": round_trip_cost,
        "expectancy_net": round(expectancy_net, 8),
        # The honest answer when the edge does not clear its own costs.
        "edge_survives_fees": expectancy_net > 0,
        "kelly_fraction": round(kelly, 6),
        # Half-Kelly is the size to actually use: full Kelly assumes the
        # measured edge is the true edge, and at n<100 it is mostly variance.
        "kelly_half": round(kelly / 2.0, 6),
    }


# ------------------------------------------------------------ statistics --

def statistics(returns: Sequence[float]) -> Dict[str, Any]:
    """Is this edge distinguishable from zero, or is it noise?

    A one-sample t-test on the returns. The null hypothesis is that the true
    mean is zero -- that we have no edge and the result is variance. Failing to
    reject it is not a failure of the strategy; it is the honest statement that
    the sample cannot tell us either way, and acting as though it could is what
    put fabricated records into production here.
    """
    n = len(returns)
    if n < 2:
        return {"sufficient": False, "n": n, "reason": "need at least 2 trades"}

    mean = sum(returns) / n
    variance = sum((r - mean) ** 2 for r in returns) / (n - 1)
    std = math.sqrt(variance)
    stderr = std / math.sqrt(n) if n > 0 else 0.0
    t_stat = (mean / stderr) if stderr > 0 else 0.0

    # Two-sided p-value via the normal approximation. Adequate at n>=20 and
    # conservative below it, which is the direction we want to err.
    p_value = math.erfc(abs(t_stat) / math.sqrt(2.0))

    try:
        dist = _distribution_report(returns)
    except Exception:
        dist = {}

    # 95% CI on the mean. If it straddles zero, we cannot say the edge exists.
    margin = 1.96 * stderr
    ci_low, ci_high = mean - margin, mean + margin

    return {
        "sufficient": n >= MIN_SAMPLE,
        "n": n,
        "mean": round(mean, 8),
        "std": round(std, 8),
        "stderr": round(stderr, 8),
        "t_statistic": round(t_stat, 6),
        "p_value": round(p_value, 6),
        "significant_at_05": bool(p_value < 0.05 and n >= MIN_SAMPLE),
        "ci95_low": round(ci_low, 8),
        "ci95_high": round(ci_high, 8),
        # The plain-language answer, so nobody has to interpret a p-value
        # under time pressure.
        "verdict": _verdict(n, mean, p_value, ci_low, ci_high),
        "distribution": dist,
    }


def _verdict(n: int, mean: float, p_value: float,
             ci_low: float, ci_high: float) -> str:
    if n < MIN_SAMPLE:
        return (f"UNPROVEN: {n} trades is below the {MIN_SAMPLE} needed to "
                f"tell an edge from variance. Do not size on this.")
    if ci_low <= 0.0 <= ci_high:
        return (f"NOT SIGNIFICANT: the 95% interval [{ci_low:+.5f}, "
                f"{ci_high:+.5f}] contains zero, so no edge is demonstrated.")
    if mean > 0:
        return (f"POSITIVE EDGE: mean {mean:+.5f} per trade, p={p_value:.4f}, "
                f"interval excludes zero.")
    return (f"NEGATIVE EDGE: mean {mean:+.5f} per trade, p={p_value:.4f}. "
            f"This is losing money measurably, not by chance.")


# -------------------------------------------------------------- calculus --

def calculus(returns: Sequence[float]) -> Dict[str, Any]:
    """How performance is CHANGING, not just where it stands.

    A cumulative total says where we are. Its derivative says whether we are
    still getting there -- a strategy that made money and is now handing it
    back looks identical to a healthy one until you differentiate.
    """
    n = len(returns)
    if n < 3:
        return {"sufficient": False, "n": n, "reason": "need at least 3 trades"}

    cumulative: List[float] = []
    running = 0.0
    for r in returns:
        running += r
        cumulative.append(running)

    # First derivative: per-trade rate of change of the cumulative curve.
    first = [cumulative[i] - cumulative[i - 1] for i in range(1, n)]
    # Second derivative: is that rate itself rising or falling?
    second = [first[i] - first[i - 1] for i in range(1, len(first))]

    # Least-squares slope of the cumulative curve -- the trend line an eye
    # would draw, computed rather than guessed.
    xs = list(range(n))
    mean_x = sum(xs) / n
    mean_y = sum(cumulative) / n
    denom = sum((x - mean_x) ** 2 for x in xs)
    slope = (sum((xs[i] - mean_x) * (cumulative[i] - mean_y)
                 for i in range(n)) / denom) if denom else 0.0

    # Drawdown from the running peak: what has already been handed back.
    peak = cumulative[0]
    max_dd = 0.0
    for value in cumulative:
        peak = max(peak, value)
        max_dd = max(max_dd, peak - value)

    recent = first[-5:] if len(first) >= 5 else first
    recent_rate = sum(recent) / len(recent) if recent else 0.0
    accel = sum(second) / len(second) if second else 0.0

    return {
        "sufficient": n >= MIN_SAMPLE,
        "n": n,
        "cumulative_final": round(cumulative[-1], 8),
        "trend_slope": round(slope, 8),
        "recent_rate": round(recent_rate, 8),
        "acceleration": round(accel, 8),
        "peak": round(max(cumulative), 8),
        "max_drawdown": round(max_dd, 8),
        # Giving back more than a third of the peak is the shape of a strategy
        # whose edge has gone, whatever the total still says.
        "giving_back": bool(max(cumulative) > 0
                            and max_dd > max(cumulative) * 0.33),
        # Acceleration is compared against a tolerance, not against zero.
        # Floating-point subtraction of equal gains leaves values like -1e-18,
        # which read as "decaying" when the curve is perfectly straight --
        # a steadily profitable strategy would have been reported as fading.
        "direction": ("improving" if slope > 0 and accel >= -_ACCEL_EPS else
                      "decaying" if slope > 0 else
                      "worsening" if slope < 0 else "flat"),
    }


# ----------------------------------------------------------------- audit --

def _book_block(
    gross_returns: Sequence[float],
    fee_returns: Sequence[float],
    net_returns: Sequence[float],
    usd_nets: Sequence[float],
) -> Dict[str, Any]:
    rt_cost = (sum(fee_returns) / len(fee_returns)) if fee_returns else DEFAULT_ROUND_TRIP_COST
    prob = probability(gross_returns, round_trip_cost=round(rt_cost, 8))
    stats = statistics(net_returns)
    calc = calculus(net_returns)
    n = int(stats.get("n") or prob.get("n") or 0)
    return {
        "n": n,
        "significant": bool(stats.get("significant_at_05", False)),
        "win_rate": prob.get("win_rate"),
        "payoff": prob.get("payoff_ratio"),
        "expectancy_net": prob.get("expectancy_net"),
        "edge_survives_fees": bool(prob.get("edge_survives_fees", False)),
        "max_drawdown": calc.get("max_drawdown"),
        "net_usd": round(sum(usd_nets), 8),
        "probability": prob,
        "statistics": stats,
        "calculus": calc,
    }


def full_audit(since_sec: float = 86400 * 7) -> Dict[str, Any]:
    """The complete picture, reconciling trading_ops status counts with trade_outcomes books."""
    cutoff = time.time() - since_sec
    conn = _connect()
    if conn is None:
        empty_alg = algebra([])
        empty_book = _book_block([], [], [], [])
        return {
            "window_hours": round(since_sec / 3600, 1),
            "as_of": time.time(),
            "algebra": empty_alg,
            "ghost": empty_book,
            "live": dict(empty_book),
        }

    counts: Dict[str, int] = {}
    ghost_gross: List[float] = []
    ghost_fees: List[float] = []
    ghost_nets: List[float] = []
    ghost_usd: List[float] = []
    live_gross: List[float] = []
    live_fees: List[float] = []
    live_nets: List[float] = []
    live_usd: List[float] = []
    open_override: Optional[int] = None
    has_outcomes = False
    try:
        tables_present = {
            str(r[0])
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            if r and r[0]
        }
        has_outcomes = "trade_outcomes" in tables_present
        has_fills = "trade_fills" in tables_present
        has_ops = "trading_ops" in tables_present
        has_kv = "kv_store" in tables_present

        # Single-query recursive B-tree status skip-scan + covering-index COUNT (0 overflow page reads)
        if has_ops:
            for st_name, cnt_val in conn.execute(
                "WITH RECURSIVE st(s) AS ("
                "  SELECT MIN(status) FROM trading_ops WHERE status IS NOT NULL "
                "  UNION ALL "
                "  SELECT (SELECT MIN(status) FROM trading_ops WHERE status > st.s) "
                "  FROM st WHERE st.s IS NOT NULL"
                ") SELECT s, (SELECT COUNT(*) FROM trading_ops WHERE status = st.s AND ts > ?) "
                "FROM st WHERE s IS NOT NULL",
                (cutoff,),
            ).fetchall():
                c_int = int(cnt_val or 0)
                if st_name is not None and c_int > 0:
                    counts[str(st_name)] = c_int

        if has_outcomes:
            conn.row_factory = sqlite3.Row
            raw_outcomes = conn.execute(
                "SELECT outcome_id, trade_id, wallet, entry_price, quantity, "
                "gross_profit, fee_cost, net_profit, details "
                "FROM trade_outcomes WHERE status='closed' AND ts > ? ORDER BY ts",
                (cutoff,),
            ).fetchall()

            parsed_outcomes = []
            needs_live_tx_lookup = False
            for r in raw_outcomes:
                try:
                    det = json.loads(r["details"]) if r["details"] else {}
                except Exception:
                    det = {}
                if not isinstance(det, dict):
                    det = {}
                if str(det.get("annulled") or "").lower() in ("1", "true", "yes"):
                    continue
                wallet = str(r["wallet"] or "").lower()
                dtx = str(det.get("tx_hash") or det.get("exit_tx_hash") or "").strip()
                if wallet == "live" and not _TX66_RE.match(dtx):
                    needs_live_tx_lookup = True
                parsed_outcomes.append((r, wallet, dtx))

            verified_oids: set[str] = set()
            verified_tids: set[str] = set()
            if needs_live_tx_lookup and has_ops:
                for (op_det,) in conn.execute("SELECT details FROM trading_ops WHERE status='live-exit'"):
                    try:
                        d = json.loads(op_det) if op_det else {}
                    except Exception:
                        continue
                    if isinstance(d, dict) and _TX66_RE.match(str(d.get("tx_hash") or "").strip()):
                        if d.get("outcome_id"):
                            verified_oids.add(str(d["outcome_id"]))
                        if d.get("trade_id"):
                            verified_tids.add(str(d["trade_id"]))

            for r, wallet, dtx in parsed_outcomes:
                if wallet == "live":
                    oid_s = str(r["outcome_id"] or "")
                    tid_s = str(r["trade_id"] or "")
                    if not (_TX66_RE.match(dtx) or oid_s in verified_oids or tid_s in verified_tids):
                        continue
                epx = float(r["entry_price"] or 0.0)
                qty = float(r["quantity"] or 0.0)
                notional = epx * qty
                gp = float(r["gross_profit"] or 0.0)
                fc = float(r["fee_cost"] or 0.0)
                np_val = float(r["net_profit"] or 0.0)
                if wallet == "live":
                    live_usd.append(np_val)
                    if notional > 0.0:
                        live_gross.append(gp / notional)
                        live_fees.append(fc / notional)
                        live_nets.append(np_val / notional)
                elif wallet == "ghost":
                    ghost_usd.append(np_val)
                    if notional > 0.0:
                        ghost_gross.append(gp / notional)
                        ghost_fees.append(fc / notional)
                        ghost_nets.append(np_val / notional)

        if has_kv:
            kv_row = conn.execute("SELECT value FROM kv_store WHERE key='state'").fetchone()
            if kv_row and kv_row[0]:
                st_obj = json.loads(kv_row[0])
                raw_pos = ((st_obj.get("ghost_trading") or {}).get("positions")) if isinstance(st_obj, dict) else None
                if isinstance(raw_pos, dict):
                    cand_tids = sorted({
                        str(p.get("trade_id") or "").strip()
                        for p in raw_pos.values()
                        if isinstance(p, dict)
                        and str(p.get("mode") or "ghost").lower() != "live"
                        and str(p.get("trade_id") or "").strip()
                    })
                    closed_tids: set[str] = set()
                    if cand_tids and has_outcomes:
                        ph = ",".join("?" * len(cand_tids))
                        closed_tids = {
                            str(x[0])
                            for x in conn.execute(
                                f"SELECT trade_id FROM trade_outcomes WHERE wallet='ghost' AND status='closed' AND trade_id IN ({ph})",
                                cand_tids,
                            ).fetchall()
                            if x and x[0]
                        }
                    open_override = sum(
                        1 for p in raw_pos.values()
                        if not (
                            isinstance(p, dict)
                            and str(p.get("mode") or "ghost").lower() != "live"
                            and str(p.get("trade_id") or "").strip() in closed_tids
                        )
                    )

        if has_outcomes:
            if has_fills:
                # Reconcile genuine ghost-entry/ghost-exit counts from trade_fills (~2.4k rows total)
                # without ever touching trading_ops overflow pages on the 10.96 GB DB.
                fill_ge = 0
                fill_gx = 0
                for (f_det,) in conn.execute("SELECT details FROM trade_fills WHERE ts > ?", (cutoff,)):
                    try:
                        fd = json.loads(f_det) if f_det else {}
                    except Exception:
                        continue
                    if not isinstance(fd, dict):
                        continue
                    mode = str(fd.get("mode") or "").lower()
                    if mode == "ghost_entry":
                        fill_ge += 1
                    elif mode == "ghost_exit":
                        fill_gx += 1
                clean_gx = max(fill_gx, len(ghost_usd))
                if fill_ge > 0:
                    counts["ghost-entry"] = fill_ge
                else:
                    counts.pop("ghost-entry", None)
                if clean_gx > 0:
                    counts["ghost-exit"] = clean_gx
                else:
                    counts.pop("ghost-exit", None)
            elif has_ops:
                for g_st in ("ghost-entry", "ghost-exit"):
                    raw_cnt = counts.get(g_st, 0)
                    if 0 < raw_cnt <= 500:
                        clean_cnt = int(
                            conn.execute(
                                "SELECT COUNT(*) FROM trading_ops "
                                "WHERE status = ? AND ts > ? AND COALESCE(details, '') NOT LIKE '%tid_ghost_grad_%'",
                                (g_st, cutoff),
                            ).fetchone()[0]
                            or 0
                        )
                        if clean_cnt > 0:
                            counts[g_st] = clean_cnt
                        else:
                            counts.pop(g_st, None)
                    elif raw_cnt > 500:
                        counts[g_st] = len(ghost_usd) + ((open_override or 0) if g_st == "ghost-entry" else 0)
    except Exception:
        pass
    finally:
        conn.close()

    settled = sum(v for k, v in counts.items() if k.endswith("swap-settled"))
    refused = sum(v for k, v in counts.items() if "refused" in k or "blocked" in k or "failed" in k)
    entries = sum(v for k, v in counts.items() if k.endswith("-entry"))
    exits = sum(v for k, v in counts.items() if k.endswith("-exit"))
    unclosed = max(0, entries - exits)

    all_usd = ghost_usd + live_usd
    gross_win = sum(x for x in all_usd if x > 0)
    gross_loss = abs(sum(x for x in all_usd if x < 0))
    alg = {
        "actions_total": sum(counts.values()),
        "actions": sum(counts.values()),
        "by_status": dict(sorted(counts.items(), key=lambda kv: -kv[1])),
        "settled_swaps": settled,
        "settled": settled,
        "refused_or_failed": refused,
        "entries": entries,
        "exits": exits,
        "unclosed": unclosed,
        "open_positions": open_override if open_override is not None else unclosed,
        "gross_win": round(gross_win, 8),
        "gross_loss": round(gross_loss, 8),
        "net": round(gross_win - gross_loss, 8),
        "profit_factor": round(gross_win / gross_loss, 6) if gross_loss > 0 else (999.0 if gross_win > 0 else 0.0),
    }

    return {
        "window_hours": round(since_sec / 3600, 1),
        "as_of": time.time(),
        "algebra": alg,
        "ghost": _book_block(ghost_gross, ghost_fees, ghost_nets, ghost_usd),
        "live": _book_block(live_gross, live_fees, live_nets, live_usd),
    }


def audit_summary(audit: Optional[Dict[str, Any]] = None) -> List[str]:
    """The audit as sentences an agent can act on."""
    audit = audit or full_audit()
    lines: List[str] = []

    alg = audit.get("algebra") or {}
    lines.append(
        f"{alg.get('actions_total', 0)} recorded actions: "
        f"{alg.get('settled_swaps', 0)} settled, "
        f"{alg.get('refused_or_failed', 0)} refused or failed, "
        f"{alg.get('unclosed', 0)} positions opened and not closed.")
    lines.append(
        f"net {alg.get('net', 0):+.6f} "
        f"(gross win {alg.get('gross_win', 0):.6f}, "
        f"gross loss {alg.get('gross_loss', 0):.6f}, "
        f"profit factor {alg.get('profit_factor', 0)}).")

    for scope in ("ghost", "live"):
        block = audit.get(scope) or {}
        stats = block.get("statistics") or {}
        prob = block.get("probability") or {}
        calc = block.get("calculus") or {}
        if not stats.get("n"):
            lines.append(f"{scope}: no closed trades.")
            continue
        lines.append(f"{scope}: {stats.get('verdict')}")
        if prob.get("n"):
            lines.append(
                f"{scope}: win rate {prob.get('win_rate', 0):.3f}, payoff "
                f"{prob.get('payoff_ratio', 0):.3f}, expectancy net of fees "
                f"{prob.get('expectancy_net', 0):+.6f} -- edge survives fees: "
                f"{prob.get('edge_survives_fees')}. Half-Kelly size "
                f"{prob.get('kelly_half', 0):.4f} of bankroll.")
        if calc.get("n"):
            lines.append(
                f"{scope}: trend {calc.get('direction')}, slope "
                f"{calc.get('trend_slope', 0):+.6f}/trade, max drawdown "
                f"{calc.get('max_drawdown', 0):.6f}"
                + (" -- GIVING BACK its peak." if calc.get("giving_back") else "."))
    return lines
