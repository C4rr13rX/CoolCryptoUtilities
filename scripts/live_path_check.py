"""Prove, link by link, what stands between here and a profitable live trade.

Every gate can PASS and still produce zero live trades, because passing the
gates is not the same as the machinery being wired. Observed 2026-08-27: all
six risk gates PASS with block_reason empty, and no live row was ever written
-- bots were being CONSTRUCTED with live_trading_enabled=False from the
degenerate model metric, so the execution path could not run at all.

This walks the whole chain and reports, for each link, a verdict backed by a
number:

    1  FEED        corroborated prices exist
    2  SIGNALS     candidates are being produced
    3  GHOST       positions open and close
    4  LEDGER      outcomes reach the promotion record
    5  GRADUATION  a strategy is approved for live
    6  RISK        the transition plan permits capital
    7  WALLET      deployable funds exist
    8  EXECUTOR    a bot exists that CAN place a live order
    9  LIVE        real trades are STILL happening (not "have ever happened")
   10  PROFIT      those trades made money

Run it on a schedule. The first FAIL is the thing to fix; everything after it
is unknowable until then.

    python scripts/live_path_check.py
    python scripts/live_path_check.py --json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DB_PATH = "file:%s?mode=ro" % (ROOT / "storage" / "trading_cache.db")


class Link:
    def __init__(self, index: int, name: str) -> None:
        self.index = index
        self.name = name
        self.ok: Optional[bool] = None      # None = unknown, not False
        self.detail = "--"
        self.fix = ""

    def passed(self, detail: str) -> "Link":
        self.ok, self.detail = True, detail
        return self

    def failed(self, detail: str, fix: str = "") -> "Link":
        self.ok, self.detail, self.fix = False, detail, fix
        return self

    def unknown(self, detail: str) -> "Link":
        self.ok, self.detail = None, detail
        return self

    def to_dict(self) -> Dict[str, Any]:
        return {"step": self.index, "name": self.name, "ok": self.ok,
                "detail": self.detail, "fix": self.fix}


def _db():
    db_file = Path(os.getenv("TRADING_DB_PATH") or (ROOT / "storage" / "trading_cache.db"))
    con = sqlite3.connect(str(db_file), timeout=3.0)
    con.execute("PRAGMA busy_timeout = 3000")
    con.execute("PRAGMA query_only = ON")
    return con


SYSTEM_LOG = ROOT / "logs" / "system.log"
_LOG_TS_RE = re.compile(rb"(20\d\d-\d\d-\d\d \d\d:\d\d:\d\d)")


def _production_procs() -> Optional[List[float]]:
    """Start times of every live production INSTANCE -- roots, not pids.

    Counting pids is wrong and this function did it for one commit: a single
    healthy instance shows as two pids (a root and its child), so a pid count
    reported "2 production processes alive" against a tree Dune's
    scripts/production_instances.py correctly reads as ONE. A root is a
    matching process whose parent is not itself a matching process.

    The predicate is imported from production_instances rather than restated,
    so there is one definition of "is this production". It matters: that one
    requires BOTH "main.py" and "start_production", where a bare
    "start_production" substring also matches supervisors and our own probes.

    Returns None -- an UNKNOWN, never an empty list -- when psutil is missing.
    An absent dependency must not be reported as a dead host: that is the
    exact confusion this whole function exists to remove.
    """
    try:
        import psutil  # type: ignore
    except Exception:
        return None
    try:
        from scripts.production_instances import _is_production  # type: ignore
    except Exception:
        def _is_production(cmdline) -> bool:  # type: ignore[misc]
            joined = " ".join(cmdline or [])
            return "main.py" in joined and "start_production" in joined

    procs: Dict[int, Dict[str, Any]] = {}
    for proc in psutil.process_iter(["pid", "ppid", "cmdline", "create_time"]):
        try:
            if _is_production(proc.info.get("cmdline")):
                procs[proc.info["pid"]] = proc.info
        except Exception:
            continue
    return [float(i.get("create_time") or 0.0)
            for i in procs.values() if i.get("ppid") not in procs]


def _log_silent_minutes(now: float) -> Optional[float]:
    """Minutes since the newest line in logs/system.log, or None if unreadable.

    Read by seeking to the end: the file is ~1GB and this runs on the ladder.
    """
    try:
        size = SYSTEM_LOG.stat().st_size
        with SYSTEM_LOG.open("rb") as fh:
            fh.seek(max(0, size - 65536))
            tail = fh.read().splitlines()
        # Lines are '[2026-09-23 07:22:14] [INFO] ...' -- the stamp is NOT at
        # offset 0, and slicing [:19] silently yields an unparseable string and
        # a None that reads as 'log unreadable'. Match it instead.
        for line in reversed(tail):
            m = _LOG_TS_RE.search(line[:48])
            if not m:
                continue
            try:
                stamp = time.mktime(time.strptime(m.group(1).decode(), "%Y-%m-%d %H:%M:%S"))
            except Exception:
                continue
            return max(0.0, (now - stamp) / 60.0)
    except Exception:
        return None
    return None


def check_feed(now: float) -> Link:
    """Is there a tick? -- but FIRST, is there a process to produce one?

    These are different failures with opposite fixes and this link used to
    print the same eight words for both. Measured over the 528 hours to
    2026-09-23 06:00: 60 hours had no production log line at all, and a
    FURTHER 54 hours -- including an unbroken 60-hour run from 2026-09-13
    11:00 -- had production alive and logging with ZERO market_stream rows.
    "no ticks in 10min" was the verdict for all 114, and it cost three wrong
    readings in pass 679 alone. So:

      no process          -> UNKNOWN. With nothing running there is no feed
                             measurement to report, and reporting one invites
                             a fix aimed at the feed when the host is down.
      process, no ticks   -> FAIL, and say how long the process has been up,
                             because a 2-minute-old process has not had time
                             to fill a 10-minute window.
      process and ticks   -> PASS, worded exactly as it always was.
    """
    procs = _production_procs()

    if procs is not None and not procs:
        silent = _log_silent_minutes(now)
        detail = "PRODUCTION IS NOT RUNNING -- no feed verdict"
        if silent is not None:
            detail += " (log silent %.0f min)" % silent
        return link_unknown_process(detail)

    try:
        c = _db()
        fresh = list(c.execute(
            "SELECT COUNT(DISTINCT symbol) FROM market_stream WHERE ts > ?", (now - 900,)
        ))[0][0]
        total = list(c.execute("SELECT COUNT(*) FROM market_stream WHERE ts > ?", (now - 600,)))[0][0]
    except Exception as exc:
        return Link(1, "FEED").unknown("db unreadable: %s" % exc)

    link = Link(1, "FEED")
    if procs is None:
        note = " (process state unknown: psutil missing)"
    elif len(procs) > 1:
        note = " (%d production INSTANCES alive -- pooled counts)" % len(procs)
    else:
        note = ""

    if total <= 0:
        up = ""
        if procs:
            up = ", production up %.0f min" % ((now - max(procs)) / 60.0)
        return link.failed(
            "process ALIVE but no ticks in 10min%s%s" % (up, note),
            "feed is starved, not dead-host: check MarketDataStream / endpoint allowlist")
    return link.passed(
        "%d ticks/10min across %d fresh symbols%s" % (total, fresh, note))


def link_unknown_process(detail: str) -> Link:
    link = Link(1, "FEED")
    link.fix = ("start production (an external supervisor normally does this); "
                "60 of the last 528 hours had no production process at all")
    return link.unknown(detail)


def check_signals(now: float) -> Link:
    link = Link(2, "SIGNALS")
    try:
        from services.atf_static_strategy import latest_signals
        signals = latest_signals(1800)
    except Exception as exc:
        return link.unknown("signal source unavailable: %s" % exc)
    if not signals:
        return link.failed("no candidates in 30min", "check discovery + strategy refresh")
    return link.passed("%d candidates" % len(signals))


def check_ghost(now: float) -> Link:
    """Report the number that is ZERO, not the mechanism that might explain it.

    This link used to fail with "no ghost activity in 1h" whenever it counted
    zero ghost-entry and zero ghost-exit rows. That label was measurably false
    for most of the hours it printed in: at p674, 15 ghost enter rows landed in
    the hour it called silent, and at p722 the same query hour carried 49 ghost
    enter rows (28 ghost_candidate_quote_ok + 21 ghost_candidate) against 0
    ghost-entry and 0 ghost-exit. Ghost activity was never the thing that was
    zero. CONVERSION was.

    The distinction matters because the two states have different fixes and the
    old label pointed at the wrong one. If no candidates arrive, the fault is
    upstream in discovery/strategy refresh. If candidates arrive and none of
    them become a ghost-entry, the fault is in the entry path, and the refusal
    rows say which gate ate them. The conversion defect itself is owned by
    [1accb139]; this function only has to stop mislabelling it.
    """
    link = Link(3, "GHOST")
    try:
        c = _db()
        entries = list(c.execute(
            "SELECT COUNT(*) FROM trading_ops WHERE status='ghost-entry' AND ts > ?",
            (now - 3600,)))[0][0]
        exits = list(c.execute(
            "SELECT COUNT(*) FROM trading_ops WHERE status='ghost-exit' AND ts > ?",
            (now - 3600,)))[0][0]
        # Candidates are the INPUT to the entry path. They are written by the
        # ghost lane under action='enter' with a ghost_candidate* status, which
        # is a different string from the ghost-entry that marks a CONVERSION.
        candidates = list(c.execute(
            "SELECT COUNT(*) FROM trading_ops WHERE action='enter' "
            "AND status LIKE 'ghost_candidate%' AND ts > ?",
            (now - 3600,)))[0][0]
        # The top refusal status in the same window names the gate that is
        # eating them, so the operator does not have to go and find it.
        # Exclude non-refusal scheduler audit traces (entry-arbitration and
        # entry-deferred-label-horizon, which only fires when >=1 real-horizon
        # enter candidate survives to take the tick).
        refusals = list(c.execute(
            "SELECT status, COUNT(*) FROM trading_ops WHERE action='hold' "
            "AND status LIKE 'entry-%' "
            "AND status NOT IN ('entry-arbitration', 'entry-deferred-label-horizon') "
            "AND ts > ? "
            "GROUP BY status ORDER BY COUNT(*) DESC LIMIT 1",
            (now - 3600,)))
    except Exception as exc:
        return link.unknown("db unreadable: %s" % exc)
    if entries > 0 or exits > 0:
        return link.passed("%d entries, %d exits in 1h (from %d candidates)"
                           % (entries, exits, candidates))
    if candidates <= 0:
        # Genuinely nothing arriving: the old label is correct in THIS branch
        # only, and it is the branch that almost never fires.
        # NB: Link.failed() ASSIGNS self.fix, so the fix must be passed as its
        # second argument -- setting link.fix before the call is silently wiped.
        return link.failed(
            "0 ghost candidates in 1h: none arriving",
            "check discovery + strategy refresh; nothing is reaching the entry path")
    top = (" top refusal %s x%d" % (refusals[0][0], refusals[0][1])) if refusals else ""
    return link.failed(
        "%d candidates in 1h, 0 converted to ghost-entry;%s"
        % (candidates, top or " no entry-* refusal rows logged"),
        "candidates arrive and do not convert -- read the entry-* refusal statuses "
        "in trading_ops, not the position cap; conversion defect is [1accb139]")


def check_ledger() -> Link:
    link = Link(4, "LEDGER")
    try:
        from trading.strategies.ledger import StrategyLedger
        data = dict(StrategyLedger()._data or {})
    except Exception as exc:
        return link.unknown("ledger unreadable: %s" % exc)
    if not data:
        return link.failed("ledger empty",
                           "outcomes are not reaching StrategyLedger.record()")
    import re as _re
    flood_re = _re.compile(
        r"(?:^discovered_edgeforge_[0-9a-f]{6,}_[0-9a-f]{4,}|_sess_[0-9a-f]{4,}|^grad_ar_)",
        _re.IGNORECASE,
    )

    def _rank_item(kv):
        sid, entry = kv
        ghost = (entry or {}).get("ghost") or {}
        trades = int(ghost.get("trades", 0) or 0)
        is_flood = bool(flood_re.search(str(sid or "")))
        tier = 0 if (trades > 0 and not is_flood) else (1 if trades > 0 else 2)
        return (tier, -trades, 1 if is_flood else 0, str(sid or ""))

    rows = []
    for sid, entry in sorted(data.items(), key=_rank_item):
        ghost = (entry or {}).get("ghost") or {}
        rows.append("%s %d/%d" % (sid, int(ghost.get("wins", 0) or 0), int(ghost.get("trades", 0) or 0)))
    return link.passed("; ".join(rows))


def check_graduation() -> Link:
    link = Link(5, "GRADUATION")
    try:
        from trading.strategies.ledger import StrategyLedger
        data = dict(StrategyLedger()._data or {})
    except Exception as exc:
        return link.unknown("ledger unreadable: %s" % exc)
    approved = [sid for sid, e in data.items() if e.get("live_approved")]
    if not approved:
        return link.failed("no strategy approved for live",
                           "needs STRATEGY_GRADUATION_MIN_TRADES / MIN_WINRATE")
    return link.passed("approved: %s" % ", ".join(approved))


def risk_block_detail(flags: Dict[str, Any]) -> str:
    """Render step 6's blocked-detail naming the number that is ZERO.

    live_blocked_reason is a MECHANISM name. For weeks step 6 printed
    "blocked: ghost_validation_block", which says which subsystem said no and
    says nothing about why, so three passes were aimed at the wrong link. The
    same risk_flags dict already carries the actual reason and the actual
    shortfall, and they do not agree with the mechanism name:

        live_blocked_reason  ghost_validation_block
        ghost_reason         no_qualified_strategy:cold_start_bootstrap
        ghost_samples        0
        ghost_min_trades     20

    Measured over 68 halt rows since 2026-09-16, ghost_reason is
    no_qualified_strategy:cold_start_bootstrap on 60 (88.2%) and
    insufficient_samples on 5 (7.4%) -- so "insufficient samples", the reason a
    selector.py docstring gives, is the minority case and the label nobody
    should be working from. A docstring is a claim with a date on it.

    Kept as a pure function of the flags dict so it can be proven against real
    stored risk_flags without a multi-minute TrainingPipeline build.

    ORDER MATTERS AND IS NOT COSMETIC: graduation_status.py renders this
    truncated, so whatever leads is the only part guaranteed to survive. The
    shortfall leads, the measured reason is second, and the mechanism name --
    the least actionable of the three and the one that has been printing alone
    -- goes last.
    """
    reason = str(flags.get("live_blocked_reason") or "")
    ghost_reason = str(flags.get("ghost_reason") or "")
    parts = []
    # The shortfall is the number that is zero. It leads, because it is the
    # only part of this line anybody can act on.
    samples = flags.get("ghost_samples")
    need = flags.get("ghost_min_trades")
    if samples is not None and need:
        parts.append("ghost_samples=%s of %s needed" % (samples, need))
    if ghost_reason and ghost_reason != reason:
        parts.append("ghost_reason=%s" % ghost_reason)
    parts.append("blocked: %s" % reason)
    return "; ".join(parts)


def check_risk() -> Link:
    link = Link(6, "RISK")
    try:
        import trading.data_loader as dl
        dl.HistoricalDataLoader._load_news = lambda self: []
        from trading.pipeline import TrainingPipeline
        from db import get_db
        plan = TrainingPipeline(db=get_db())._build_transition_plan()
    except Exception as exc:
        return link.unknown("plan unavailable: %s" % type(exc).__name__)
    flags = plan.get("risk_flags") or {}
    reason = flags.get("live_blocked_reason") or ""
    usd = float(flags.get("recommended_live_usd") or 0.0)
    if reason:
        return link.failed(risk_block_detail(flags), "see scripts/live_gate_map.py")
    if usd <= 0:
        return link.failed("recommended_live_usd = $0.00",
                           "sizing collapsed; check SAVINGS_/LIVE_MIN_CLIP_USD")
    return link.passed("permits $%.2f" % usd)


def check_wallet() -> Link:
    link = Link(7, "WALLET")
    try:
        c = _db()
        rows = list(c.execute(
            "SELECT symbol, quantity FROM balances WHERE wallet='guardian' AND chain='base'"))
    except Exception as exc:
        return link.unknown("db unreadable: %s" % exc)
    stable = 0.0
    # SUM `quantity`, NOT `usd_amount`. For a stable the quantity IS the dollar
    # value, and it is the only one of the two fields that tracks the chain --
    # `usd_amount` is a cached mark that freezes while the quantity moves
    # underneath it. balances.py:574-594 documents the same defect measured
    # 2026-09-04, and web/tradingagent/engine.py:134-137 already applies this
    # exact rule for exactly this reason. This line was the last stable total
    # in the repo still reading the stale field.
    #
    # Measured 2026-09-22, base block 51666177, wallet
    # 0x291c854811e92906a658fb94aa511bf919f968ad: the USDC row carried
    # quantity 14.662954 -- matching an on-chain balanceOf to four decimals --
    # against usd_amount 18.18649773, an implied $1.2403 for a dollar
    # stablecoin. USDT on the same snapshot implied exactly $1.000000. So this
    # link printed "$23.18 deployable stable" for a wallet that could spend
    # $19.66, overstating it by $3.52 (17.9%). At the $10 clip the cost work
    # assumes, $23.18 reads as room for two positions and $19.66 is room for
    # one.
    for symbol, quantity in rows:
        if str(symbol).upper() in {"USDC", "USDT", "DAI", "USDBC"}:
            try:
                stable += float(quantity or 0.0)
            except (TypeError, ValueError):
                pass
    if stable <= 0.35:
        return link.failed("deployable stable $%.2f" % stable,
                           "fund the wallet or rebalance ETH -> USDC")
    return link.passed("$%.2f deployable stable" % stable)


def check_executor() -> Link:
    """Does a bot exist that CAN place a live order?

    The link that was silently broken: bots were CONSTRUCTED with
    live_trading_enabled=False from the degenerate model metric, so no amount
    of graduation could reach execution.
    """
    link = Link(8, "EXECUTOR")
    if os.getenv("ENABLE_LIVE_TRADING", "0").strip().lower() not in {"1", "true", "yes", "on"}:
        return link.failed("ENABLE_LIVE_TRADING is off", "set ENABLE_LIVE_TRADING=1")
    try:
        from trading.selector import GhostTradingSupervisor
        import trading.data_loader as dl
        dl.HistoricalDataLoader._load_news = lambda self: []
        from trading.pipeline import TrainingPipeline
        from db import get_db
        readiness = TrainingPipeline(db=get_db()).live_readiness_report()
    except Exception as exc:
        return link.unknown("readiness unavailable: %s" % type(exc).__name__)
    # Measure the condition the SELECTOR actually computes, not one of its two
    # terms. selector.build() and the reconcile path both strip the flag only
    # when `not _readiness_permits_live(readiness) AND not _operator_armed_live()`
    # -- probing _readiness_permits_live alone reported link 8 FAILED while the
    # bots were in fact being built live-capable off an explicit
    # ENABLE_LIVE_TRADING=1. A ladder rung that measures a different predicate
    # than the code it describes is worse than no rung.
    permits = GhostTradingSupervisor._readiness_permits_live(readiness)
    armed = GhostTradingSupervisor._operator_armed_live()
    if not permits and not armed:
        return link.failed(
            "bots built with live_trading_enabled=False (ready=%s ghost_ready=%s)"
            % (readiness.get("ready"), readiness.get("ghost_ready")),
            "selector._readiness_permits_live must accept a graduated strategy",
        )
    if not permits and armed:
        # The flag survives, but bot.py still gates every entry on
        # _strategy_live_approved -> strategy_ledger.is_live_approved(sid).
        # Say which of the two is carrying the rung, so this never reads as
        # earned graduation.
        return link.passed(
            "bots built live-capable on an EXPLICIT operator arm "
            "(ENABLE_LIVE_TRADING=1), NOT on ghost evidence "
            "(ghost_ready=%s reason=%s) -- entries still require a "
            "ledger-approved strategy"
            % (readiness.get("ghost_ready"), readiness.get("ghost_reason"))
        )
    return link.passed("bots may trade live (ghost_reason=%s)" % readiness.get("ghost_reason"))


#: Statuses that mean money actually moved. ``LIKE 'live%'`` also matches
#: live-entry-blocked / live-entry-failed / live-dry-run-entry -- refusals and
#: simulations, which would have declared this link passed on the evidence that
#: it was failing.
EXECUTED_LIVE_STATUSES = ("live-entry", "live-exit")

#: How stale the newest executed live row may be and still count as a LIVE
#: lane. An ALL-TIME count answers "did this ever execute", which is a
#: historical fact and not a state -- COVE p681 measured all sixteen '%live%'
#: statuses stopping together at 2026-09-05 21:10 while this link went on
#: printing "[PASS] LIVE 38 executed live rows" for 17.6 days, because the
#: count carried no ts filter. The ladder exists to locate the FIRST FAILING
#: LINK right now, so this rung has to be a state.
#:
#: 24h, not the 1h used for the refusal counter below: live trades are rare by
#: design and a short window would manufacture a failure on a healthy lane.
#: A lane that has placed nothing in a full day is not passing as a live lane.
LIVE_SILENCE_FAIL_SECONDS = float(os.getenv("LIVE_SILENCE_FAIL_SECONDS", "86400"))


def check_live(now: float) -> Link:
    link = Link(9, "LIVE")
    try:
        c = _db()
        placeholders = ",".join("?" * len(EXECUTED_LIVE_STATUSES))
        total, newest = list(c.execute(
            "SELECT COUNT(*), MAX(ts) FROM trading_ops WHERE status IN (%s)"
            % placeholders,
            EXECUTED_LIVE_STATUSES))[0]
        refused = list(c.execute(
            "SELECT COUNT(*) FROM trading_ops WHERE status IN "
            "('guard-blocked-live','live-entry-blocked','live-entry-failed',"
            "'live-entry-unfunded','live-entry-below-profit-floor') AND ts > ?",
            (now - 3600,)))[0][0]
    except Exception as exc:
        return link.unknown("db unreadable: %s" % exc)
    if total <= 0:
        detail = "no live trades yet"
        if refused:
            detail += " (%d live entries REFUSED in 1h)" % refused
        return link.failed(detail, "fix the first FAIL above")
    if newest is None:
        # Rows exist but carry no usable ts. Say so rather than passing on a
        # count whose freshness cannot be established.
        return link.unknown(
            "%d executed live rows ALL TIME but MAX(ts) is NULL -- "
            "freshness unmeasurable" % total)
    # trading_ops.ts is a UNIX FLOAT, not a datetime string. Host clock is
    # local; state the timezone so this never reads as UTC.
    silent = max(0.0, float(now) - float(newest))
    stamp = time.strftime("%Y-%m-%d %H:%M %Z", time.localtime(float(newest)))
    if silent > LIVE_SILENCE_FAIL_SECONDS:
        detail = (
            "SILENT %.1fh -- %d executed live rows ALL TIME, newest %s. "
            "The lane is not executing; an unchanged scoreboard is NOT "
            "evidence that a change failed." % (silent / 3600.0, total, stamp)
        )
        if refused:
            detail += " (%d live entries REFUSED in 1h)" % refused
        return link.failed(detail, "fix the first FAIL above")
    return link.passed(
        "%d executed live rows ALL TIME, newest %s (%.1fh ago)"
        % (total, stamp, silent / 3600.0))


def check_profit() -> Link:
    link = Link(10, "PROFIT")
    try:
        from services import strategy_registry
        rows = strategy_registry.list_strategies()
    except Exception as exc:
        try:
            from services.trading_accounting import QueryOnlyAccountingDb
            db_path = os.getenv("TRADING_DB_PATH") or str(ROOT / "storage" / "trading_cache.db")
            if Path(db_path).exists():
                settled = QueryOnlyAccountingDb(db_path).settled_live_outcome_summary()
                s_trades = int(settled.get("settled_closed") or 0)
                if s_trades > 0:
                    s_total = float(settled.get("settled_net_profit") or 0.0)
                    if s_total <= 0:
                        return link.failed(
                            "live P/L %+.4f over %d settled trades (fallback: registry unreadable)"
                            % (s_total, s_trades),
                            "run scripts/reconcile_books_from_outcomes.py --apply and keep demotion guards active",
                        )
                    return link.passed(
                        "live P/L %+.4f over %d settled trades (fallback: registry unreadable)"
                        % (s_total, s_trades)
                    )
        except Exception:
            pass
        return link.unknown("registry unreadable: %s" % exc)
    total = 0.0
    trades = 0
    for row in rows:
        live = ((row.get("lifetime") or {}).get("live")) or {}
        try:
            total += float(live.get("total_profit") or 0.0)
            trades += int(live.get("trades") or 0)
        except (TypeError, ValueError):
            continue
    if trades <= 0:
        return link.unknown("no live trades to measure")
    if total <= 0:
        return link.failed("live P/L %+.4f over %d trades" % (total, trades),
                           "demotion guards should cut this off")
    return link.passed("live P/L %+.4f over %d trades" % (total, trades))


def run() -> List[Link]:
    now = time.time()
    return [
        check_feed(now), check_signals(now), check_ghost(now), check_ledger(),
        check_graduation(), check_risk(), check_wallet(), check_executor(),
        check_live(now), check_profit(),
    ]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    links = run()
    if args.json:
        print(json.dumps([l.to_dict() for l in links], indent=2))
    else:
        print("\n" + "=" * 78)
        print("PATH TO A PROFITABLE LIVE TRADE")
        print("=" * 78)
        for link in links:
            mark = "PASS " if link.ok else ("FAIL " if link.ok is False else "  -- ")
            print("  [%s] %-2d %-11s %s" % (mark, link.index, link.name, link.detail))
            if link.ok is False and link.fix:
                print("            -> %s" % link.fix)
        first = next((l for l in links if l.ok is False), None)
        print("-" * 78)
        if first is None:
            print("  Every link passes.")
        else:
            print("  NEXT: step %d (%s) -- %s" % (first.index, first.name, first.detail))
            print("  Everything after it is unknowable until this is fixed.")
        print("=" * 78)
    return 0 if all(l.ok is not False for l in links) else 1


if __name__ == "__main__":
    sys.exit(main())
