from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from db import get_db
from services.watchlists import load_watchlists, save_watchlists
from trading.portfolio import PortfolioState, STABLE_TOKENS


REPO_ROOT = Path(__file__).resolve().parents[1]
SIGNAL_KEY = "atf_static_strategy:signals"
LATEST_KEY = "atf_static_strategy:latest"
PENDING_BUS_KEY = "atf_static_strategy:pending_bus_actions"
FEEDBACK_KEY = "atf_static_strategy:feedback"
GHOST_POSITIONS_KEY = "atf_static_strategy:ghost_positions"
try:
    from services.symbol_edge_gate import refusal_reason as _symbol_edge_refusal
except Exception:  # noqa: BLE001 - a missing gate must not stop the scout
    def _symbol_edge_refusal(_symbol: str, _strategy_id=None):  # type: ignore[misc]
        return None
try:
    from services.symbol_motion_gate import refusal_reason as _symbol_motion_refusal
except Exception:  # noqa: BLE001 - a missing gate must not stop the scout
    def _symbol_motion_refusal(_symbol: str):  # type: ignore[misc]
        return None
try:
    from services.stop_survivability_gate import (
        refusal_reason as _stop_survivability_refusal,
    )
except Exception:  # noqa: BLE001 - a missing gate must not stop the scout
    def _stop_survivability_refusal(_symbol: str):  # type: ignore[misc]
        return None
try:
    from services.strategy_edge_gate import refusal_reason as _strategy_edge_refusal
except Exception:  # noqa: BLE001 - a missing gate must not stop the scout
    def _strategy_edge_refusal(_strategy_id: str):  # type: ignore[misc]
        return None

try:
    from services.roundtrip_cost import (
        ghost_clip_usd as _ghost_clip_usd,
        net_profit_usd as _net_profit_usd,
        roundtrip_cost_rate as _roundtrip_cost_rate,
        roundtrip_cost_usd as _roundtrip_cost_usd,
    )
except Exception:  # noqa: BLE001 - never let a costing import stop the scout
    def _ghost_clip_usd() -> float:  # type: ignore[misc]
        return 2.0

    # The shims take ``symbol`` and ignore it. Nothing here can price a token
    # -- the census lives in the module that failed to import -- so they are
    # honest about being token-blind rather than pretending otherwise, and the
    # signature stays call-compatible so a costing outage degrades to the old
    # behaviour instead of raising TypeError inside the exit loop.
    def _roundtrip_cost_usd(notional: float | None = None, symbol: object = None) -> float:  # type: ignore[misc]
        return 0.004047 + 0.003187 * float(notional or 2.0)

    def _roundtrip_cost_rate(notional: float | None = None, symbol: object = None) -> float:  # type: ignore[misc]
        n = float(notional or 2.0)
        return max(_roundtrip_cost_usd(n) / n, 0.003187)

    def _net_profit_usd(return_pct: float, notional: float | None = None, symbol: object = None) -> float:  # type: ignore[misc]
        n = float(notional or 2.0)
        return float(return_pct) * n - _roundtrip_cost_usd(n)

SOURCE = "c0d3rv2_atf_static"

#: Ledger identity for trades this module opens and closes ITSELF.
#:
#: Deliberately NOT "atf_static". Two different executors trade the ATF
#: signals: this scout, and ``trading/strategies/atf_static.py`` running
#: inside the bot. They share a signal source and nothing else -- the scout
#: enters on its own corroborated quote and exits on an 8% stop, a 1h hold
#: or its target, while the bot enters through the CDCL solver and exits on
#: triggers, a 2% stop, confidence drops and timed exits. Same entry idea,
#: entirely different realised P/L.
#:
#: They were reporting into ONE ledger id, and that is the root cause of
#: link 9. Measured 2026-09-02 over the whole database: of 376 closed
#: ``atf_static`` trades, **368 (97.9%) were taken by this scout** and 8 by
#: the bot. The scout hardcodes ``wallet="ghost"`` and ``mode="ghost"`` and
#: publishes ``live_execution_enabled: False`` -- it has no live branch and
#: cannot spend money at all. So ``atf_static`` was granted ``live_approved``
#: on the record of an executor that can never place a live trade, while the
#: executor that CAN place one had 8 trades against the 20 promotion needs.
#:
#: The bot then reached its live entry gate 264 times in 24h and the swap
#: guard PASSED 94 of them -- every one downgraded to ghost, because the only
#: graduated strategy never produces the directives that arrive there. The
#: one strategy allowed to spend could not, and the ones that could were not
#: allowed to. Splitting the id is what makes the ledger mean what the live
#: gate reads it to mean.
SCOUT_STRATEGY_ID = "atf_static_scout"

#: The signal identity. The bot-side plugin publishes under this and it is
#: what the live gate consults, so nothing this module executes may claim it.
SIGNAL_STRATEGY_ID = "atf_static"


def _record_ghost_outcome(
    strategy_id: str,
    profit: float,
    symbol: str = "",
    held_sec: Optional[float] = None,
) -> None:
    """
    Report a closed ghost trade to the strategy ledger.

    This loop runs its own ghost cycle rather than going through
    ``bot.py``'s exit path, which is the only other place that calls
    ``StrategyLedger.record()``. Without this the outcomes were written to
    ``trading_ops`` and nowhere else: 196 closed trades over four days that
    the graduation gate never saw, so the ledger sat unchanged and no
    strategy could ever accumulate the 20 trades promotion requires.

    Callers must pass ``SCOUT_STRATEGY_ID``. See its docstring for why an
    outcome this module produced must never be filed under the id the live
    gate reads.

    ``held_sec`` is the round trip's age in SECONDS -- the same ``age`` this
    module already publishes as ``details["age_sec"]``. The ledger refuses an
    outcome held far past the horizon it grades on; without this argument every
    outcome from here arrives with no holding period and that guard cannot see
    it. See ``trading.strategies.ledger._exceeds_evidence_horizon``.

    Deliberately best-effort. A ledger write must never abort a trading
    cycle -- losing one outcome is recoverable, stalling the loop is not.
    """
    try:
        from trading.strategies.ledger import StrategyLedger

        StrategyLedger().record(
            strategy_id,
            profit=float(profit),
            mode="ghost",
            symbol=symbol,
            held_sec=held_sec,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[atf-static] ledger record failed: {type(exc).__name__}: {exc}",
              file=sys.stderr)


def _float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def _now() -> float:
    return time.time()


def _float_env(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _bool_env(name: str, default: str = "0") -> bool:
    return (os.getenv(name, default) or default).strip().lower() in {"1", "true", "yes", "on"}


def _stale_underwater_sec(max_hold_sec: float) -> float:
    """How long a losing position may be carried before it is closed anyway.

    THE BACKSTOP MUST FIRE WHERE ITS OUTCOME STILL COUNTS AS EVIDENCE.

    ``stale_underwater`` is the ONLY exit reason this module can reach with a
    losing position that never hit its stop: ``target_hit`` requires clearing
    the round trip and ``max_hold`` requires ``profit > cost_rate``, so both
    are winners by construction. Every slow loss the scout takes is therefore
    labelled here or nowhere.

    That bucket used to fire at ``max(2 * max_hold_sec, 4h)`` -- 14400s at the
    shipped defaults. ``trading.strategies.ledger._max_evidence_hold_sec()``
    returns ``MAX_HOLD_SECONDS * STRATEGY_MAX_EVIDENCE_HOLD_MULTIPLE``, which
    is 3600 * 4 = 14400s at the shipped defaults. The same number. The exit
    that realises a slow loss fired exactly AT the horizon past which
    graduation refuses to count the round trip, and because the scout only
    evaluates positions on a tick, the exit always landed a few minutes the
    wrong side of it.

    Measured 2026-09-07 over every ``ghost-exit`` row in ``trading_ops``,
    filtered to live-tradeable symbols and split on
    ``_exceeds_evidence_horizon``:

        dropped as out-of-horizon      3 rows   0 wins   3 losses   -0.0706
        exit reasons                   stale_underwater x3
        ages                           4.07h, 4.09h, 4.10h  (horizon 4.00h)

    Every live-tradeable round trip the horizon filter has ever dropped is a
    loss, and all of them are this bucket. The filter is not sampling the book,
    it is deleting one tail of it. Downstream, ``atf_static_scout``'s
    graduation record reads 62 trades / 62 wins / 0 losses / +0.2708 and clears
    the 20-trip, 55%, net-positive bar outright -- on a book whose losses are
    structurally invisible. It is the only strategy in the population that
    clears that bar.

    So the bound is clamped to a fraction of the horizon the ledger actually
    grades on, imported rather than restated so the two cannot drift apart --
    the same reason ``_max_evidence_hold_sec`` derives itself from
    ``MAX_HOLD_SECONDS``. At the defaults this moves the backstop from 14400s
    to 10800s, leaving a full hour of tick lag before the outcome stops
    counting; the observed lag is 4-6 minutes.

    ``max_hold_sec`` and the return value are SECONDS.
    ``ATF_STATIC_STALE_HORIZON_MARGIN`` is a dimensionless fraction in (0, 1).
    A tighter ``ATF_STATIC_MAX_UNDERWATER_SEC`` is still honoured: the clamp
    only ever lowers the bound, never raises it.
    """
    bound = max(
        max_hold_sec * 2.0,
        _float_env("ATF_STATIC_MAX_UNDERWATER_SEC", 4.0 * 3600.0),
    )
    try:
        from trading.strategies.ledger import _max_evidence_hold_sec

        horizon = float(_max_evidence_hold_sec())
    except Exception:  # noqa: BLE001
        # The ledger is imported lazily throughout this module because a
        # bookkeeping import must never be what stops a position closing.
        return bound
    # A multiple of zero or less disables the horizon check entirely, and then
    # there is nothing to stay inside of.
    if horizon <= 0.0:
        return bound
    margin = _float_env("ATF_STATIC_STALE_HORIZON_MARGIN", 0.75)
    if not 0.0 < margin < 1.0:
        margin = 0.75
    bound = min(bound, horizon * margin)
    # The backstop is what happens AFTER the hold timer declines to close a
    # loser, so the clamp must never pull it in front of that timer. Only a
    # pathological horizon (STRATEGY_MAX_EVIDENCE_HOLD_MULTIPLE below ~1.33)
    # can push it that far; there the bound degrades to the hold timer itself,
    # which is the ATF_STATIC_HOLD_FORCES_EXIT behaviour and is safe.
    return max(bound, max_hold_sec)


def _feed_price(db: Any, symbol: str, chain: str, max_age_sec: float) -> Optional[float]:
    """Representative streamed price for ``symbol``, or None if the feed is silent.

    Uses the MEDIAN of recent ticks rather than the single latest one.
    ``market_stream`` carries interleaved sources, and when one of them
    publishes a different denomination the series alternates between correct
    and wrong values on a scale of minutes. Observed 2026-08-27 against
    DexScreener ($29M liquidity) as ground truth:

        AERO-USDC  truth 0.5153  feed alternating 0.5138 and 1.14   (2.2x)
        MAMO-USDC  truth 0.01055 feed alternating 0.0105 and 0.1723 (16x)

    Comparing a good quote against whichever tick happened to land last made
    corroboration a coin flip -- it refused 100% of live signals, so no
    position could open at all. The median ignores a minority of bad ticks
    while still going silent when the whole series is wrong.
    """
    window = max(max_age_sec, 0.0)
    try:
        rows = db.recent_market_prices(symbol, chain, since_ts=_now() - window, limit=25)
    except Exception:
        rows = None
    prices: List[float] = []
    if rows:
        for row in rows:
            try:
                value = _float(row[0] if isinstance(row, (list, tuple)) else row, 0.0)
            except Exception:
                continue
            if value > 0.0:
                prices.append(value)
    if not prices:
        # Fall back to the single-tick lookup when the batch helper is absent.
        try:
            row = db.get_market_price(symbol, chain, ts=_now() - window, after=True)
        except Exception:
            return None
        if not row:
            return None
        price = _float(row[0], 0.0)
        return price if price > 0.0 else None
    prices.sort()
    mid = len(prices) // 2
    if len(prices) % 2:
        return prices[mid]
    return (prices[mid - 1] + prices[mid]) / 2.0


def _symbol_specific_hole(
    db: Any,
    symbol: str,
    chain: str,
    stamps: List[float],
    max_hole: float,
) -> float:
    """Longest stretch this symbol was silent *while the feed was up*, seconds.

    Every gap in ``stamps`` is re-measured against the rest of the feed. Time
    inside a gap when nothing ticked anywhere is a pipeline outage and is not
    charged to the symbol; time when other symbols were ticking normally is
    lost coverage and is.

    Feed liveness is bucketed at ``ATF_STATIC_FEED_LIVE_BUCKET_SEC`` (60s by
    default) and the answer is the longest RUN of consecutive live buckets in
    which this symbol produced nothing. Bucketing keeps the measure stable
    against the feed's own jitter -- a one-tick blip does not make the feed
    "up", and a two-second lull does not make it "down".

    Fails CLOSED on any error: returns the raw gap, so a database that cannot
    answer leaves the original guard exactly as strict as it was.
    """
    raw = 0.0
    for index in range(len(stamps) - 1):
        raw = max(raw, stamps[index + 1] - stamps[index])
    if raw <= max_hole:
        return raw
    bucket = max(1.0, _float_env("ATF_STATIC_FEED_LIVE_BUCKET_SEC", 60.0))
    worst = 0.0
    try:
        for index in range(len(stamps) - 1):
            start, end = stamps[index], stamps[index + 1]
            if end - start <= max_hole:
                continue
            others = db.feed_tick_times(
                chain, since_ts=start, until_ts=end, exclude_symbol=symbol
            )
            if not others:
                continue        # nothing ticked anywhere: an outage, not a hole
            live = sorted({int((tick - start) // bucket) for tick in others})
            run_start = previous = live[0]
            for slot in live[1:]:
                if slot != previous + 1:
                    worst = max(worst, (previous - run_start + 1) * bucket)
                    run_start = slot
                previous = slot
            worst = max(worst, (previous - run_start + 1) * bucket)
    except Exception:  # noqa: BLE001 - cannot check is not the same as safe
        return raw
    return worst


def _feed_coverage_ratio(
    db: Any,
    symbol: str,
    chain: str,
    stamps: List[float],
    window: float,
) -> Optional[float]:
    """Share of the feed's LIVE minutes in which this symbol also ticked.

    The question every other test here is trying to ask, asked directly. A
    stop can only fire on a tick, so what matters is how often we get to look
    at the symbol -- not the typical spacing between looks, and not the single
    worst gap.

    Both of the existing measures are defeated by the same shape, a symbol
    that ticks in bursts. BPAD-USDC at its 2026-09-05 17:48:02 live entry:

        22 ticks in the trailing hour, median gap 1.3s        -> passes
        max gap 2864s                                          -> escalates
        longest consecutive live-bucket run inside it: 300s    -> passes

    Twenty of those 22 ticks were one 90-second burst. The median describes
    the burst, not the coverage. And ``_symbol_specific_hole`` scores the
    escalation by the longest run of CONSECUTIVE live buckets, which needs the
    rest of the feed to be continuously up -- it never is here. During BPAD's
    2864s of silence the feed delivered 426 ticks, but they landed in only 12
    of the 47 minutes, so the longest unbroken run was 300s and a 47-minute
    symbol blackout scored as five. The entry was allowed. The position then
    went 1678s unpriced, and the first tick after the hole fired the stop at
    -19.21% against a 1.5% stop, closing -0.2549 on a $1.50 clip -- larger
    than the entire live book, which was -0.1864 over 18 round trips and
    +0.0686 without it.

    Counting TOTAL live minutes rather than consecutive ones is what fixes
    this: 12 of 47, and the ratio is scored against the feed's own liveness so
    a pipeline outage cancels from both sides. If nothing ticked anywhere,
    those minutes are in neither total and the symbol is not charged for them
    -- the property ``_symbol_specific_hole`` was written to protect, kept.

    Returns None when the feed's liveness cannot be established, which the
    caller treats as "no opinion" rather than as a refusal.
    """
    if not stamps:
        return None
    start = _now() - window
    bucket = max(1.0, _float_env("ATF_STATIC_FEED_LIVE_BUCKET_SEC", 60.0))
    try:
        others = db.feed_tick_times(
            chain, since_ts=start, until_ts=_now(), exclude_symbol=symbol
        )
    except Exception:  # noqa: BLE001 - cannot measure is not the same as sparse
        return None
    mine = {int((tick - start) // bucket) for tick in stamps if tick >= start}
    live = {int((tick - start) // bucket) for tick in (others or [])} | mine
    if not live:
        return None
    return len(mine) / len(live)


def _feed_is_dense_enough(db: Any, symbol: str, chain: str) -> bool:
    """Can a stop-loss actually be enforced on this symbol?

    The stop is evaluated when a tick arrives. If ticks are minutes or hours
    apart, price gaps past the stop and the realised loss is unbounded --
    measured 2026-08-27, 4 of 6 stop_loss exits breached an 8% stop (worst
    -22.2% on SOL-USDC, which had a 663-minute hole between ticks).

    Requires BOTH a minimum sample count and a recent median gap below the
    ceiling. Median rather than max: one long outage should not disqualify a
    symbol that is otherwise well covered, but a consistently thin feed should.
    """
    if not _bool_env("ATF_STATIC_REQUIRE_DENSE_FEED", "1"):
        return True
    window = _float_env("ATF_STATIC_FEED_DENSITY_WINDOW_SEC", 3600.0)
    max_gap = _float_env("ATF_STATIC_MAX_MEDIAN_TICK_GAP_SEC", 300.0)
    min_ticks = int(_float_env("ATF_STATIC_MIN_TICKS_FOR_ENTRY", 6))
    try:
        rows = db.recent_market_prices(
            symbol, chain, since_ts=_now() - window, limit=200
        )
    except Exception:
        return False
    stamps = sorted(float(r[1]) for r in (rows or []) if len(r) > 1)
    if len(stamps) < max(2, min_ticks):
        return False
    gaps = [stamps[i + 1] - stamps[i] for i in range(len(stamps) - 1)]
    if not gaps:
        return False
    gaps.sort()
    mid = len(gaps) // 2
    median_gap = gaps[mid] if len(gaps) % 2 else (gaps[mid - 1] + gaps[mid]) / 2.0
    if median_gap > max_gap:
        return False
    # A healthy median is not enough: the stop is breached by the WORST gap,
    # not the typical one.
    #
    # Measured 2026-08-28 on every stop_loss exit in the ledger -- each breach
    # coincided with a single long hole in the feed while the position was
    # open, even though entry-time density looked fine:
    #
    #   BSTONK-USDC    -8.39%  20 ticks @ 42s median at entry, then a 10.9min
    #                          hole during the hold (2 ticks total)
    #   BASEJUICE-USDC -8.10%  29.8min hole
    #   BASECAT-USDC   -8.52%   9.6min hole
    #
    # Those three breaches are the whole of the tail: they held ES95 at 0.0834
    # against a 0.08 guardrail and blocked live trading entirely. The median
    # test passed all three, because one long hole barely moves a median.
    #
    # So bound the tail directly. A feed that has recently gone quiet for
    # longer than the stop can survive is a feed that cannot enforce the stop,
    # regardless of how good it looks on average.
    #
    # The budget is calibrated, not guessed. Sampled across the 1h windows the
    # gate actually reads, on 2026-08-27 12:00-20:00 (an uninterrupted
    # stretch), healthy symbols carried these median max-gaps:
    #
    #   CBBTC 624s   AERO 1052s   MAMO 770s   BASECAT 567s   BSTONK 983s
    #
    # Normal jitter therefore reaches ~1000s even on feeds that are fine. A
    # 600s budget would refuse every symbol permanently -- trading one bug for
    # a worse one. 1200s clears that jitter while still catching the holes
    # that actually breached the stop (BASEJUICE 1788s, and the hold-time
    # holes that produced all three breaches).
    # A HOLE ONLY INDICTS THE SYMBOL IF THE FEED WAS UP DURING IT.
    #
    # This test read the raw gap, so a single pipeline-wide outage was charged
    # against every symbol separately. Measured 2026-09-05 09:30, the largest
    # 1h gap for nine unrelated symbols:
    #
    #   AERO-USDC    2347s  08:32:34 -> 09:11:42
    #   CBETH-USDC   2421s  08:31:20 -> 09:11:42
    #   CBBTC-USDC   1387s  08:49:20 -> 09:12:27
    #   CBDOGE-USDC  1384s  08:48:38 -> 09:11:42
    #   BSTONK-USDC  1489s  08:46:53 -> 09:11:42
    #   CBXRP-USDC   1488s  08:46:53 -> 09:11:41
    #   BASECAT-USDC 1389s  08:48:32 -> 09:11:42
    #   COMP-USDC    1410s  08:48:50 -> 09:12:20
    #   DAI-USDC     2407s  08:32:35 -> 09:12:42
    #
    # Every one ends within a second of 09:11:42, across the production restart
    # at 09:00:03. It is ONE outage, not nine coverage failures -- and these are
    # the densest feeds we have (AERO 4.7s median, CBBTC 2.6s, CBETH 1.8s).
    #
    # Charging it per symbol refused 32 of 36 symbols; the only four that passed
    # were ones whose history was too short to contain the outage. Because the
    # window is an hour long, every restart then blocked EVERY entry for the
    # following hour -- a self-inflicted trading blackout, and the mechanical
    # reason the day booked zero live trades.
    #
    # So measure the hole over the time the feed was actually UP. If other
    # symbols were ticking while this one was silent, that is exactly the lost
    # coverage the guard was written to catch and it still refuses. If nothing
    # ticked anywhere, no stop could have been enforced on any symbol and the
    # gap is evidence about the pipeline, not about this symbol.
    max_hole = _float_env("ATF_STATIC_MAX_TICK_HOLE_SEC", 1200.0)
    if max_hole > 0.0 and gaps[-1] > max_hole:
        if _symbol_specific_hole(db, symbol, chain, stamps, max_hole) > max_hole:
            return False
    # The feed must also be live NOW, not merely dense in aggregate: a window
    # that ended twenty minutes ago describes a feed that has already stopped.
    # Budgeted separately so disabling the hole check does not also disable
    # the staleness check -- they answer different questions.
    max_stale = _float_env("ATF_STATIC_MAX_FEED_STALENESS_SEC", 1200.0)
    if max_stale > 0.0 and stamps and (_now() - stamps[-1]) > max_stale:
        return False
    # HOW OFTEN DO WE GET TO LOOK AT THIS SYMBOL AT ALL?
    #
    # The three tests above are all defeated by a bursty feed -- see
    # ``_feed_coverage_ratio`` for the BPAD-USDC entry that passed every one
    # of them on 22 ticks that were really one 90-second burst, then lost
    # -0.2549 through a 1678s hole. This asks the question directly.
    #
    # Calibrated on the book rather than chosen. Coverage measured at the
    # entry instant of all 18 live round trips, sorted:
    #
    #   21.6% -0.01688   25.7% -0.02514   27.3% -0.25493   27.8% -0.02142
    #   ------------------------------- 30% -------------------------------
    #   34.1% -0.00544   38.5% +0.24203   45.2% -0.02790   45.2% -0.02352
    #   47.2% -0.01908   50.0% -0.00308   51.2% +0.01039   56.0% -0.01318
    #   60.0% -0.00190   60.0% +0.00211   60.6% -0.00492   63.0% -0.03324
    #   81.0% +0.00187   81.0% +0.00784
    #
    # Every trade below 30% lost money, four for four, and they carry -0.3184
    # of the book's -0.1864. The threshold sits in the empty band between
    # 27.8% and 34.1% -- the widest gap in the distribution -- rather than on
    # a value tuned to a P/L outcome. Cutting at 35% or 40% instead would book
    # a better or worse backtest purely by including or excluding BSTONK's
    # +0.242 at 38.5%, which is fitting to one trade.
    #
    # Honest limit: n=18, and the size of the improvement rests on two tail
    # trades. The SIGN is what this rests on -- 4 of 4 below the line lost --
    # together with the mechanism, which is not statistical. A stop fires on a
    # tick; a symbol we see in a fifth of the live minutes has no enforceable
    # stop, and the 7d measurement across 24,053 inter-tick gaps on traded
    # symbols shows the p90 move reaching 6.16% by 900s of silence against a
    # 1.5% stop.
    #
    # Fails OPEN, unlike the tests above. If the feed's own liveness cannot be
    # read, the other three checks have already passed and this leaves the
    # gate exactly as strict as it was before -- a measurement failure must
    # not become a silent trading blackout.
    min_coverage = _float_env("ATF_STATIC_MIN_FEED_COVERAGE", 0.30)
    if min_coverage > 0.0:
        coverage = _feed_coverage_ratio(db, symbol, chain, stamps, window)
        if coverage is not None and coverage < min_coverage:
            return False
    return True


def _log_corroboration_refusal(reason: str, **fields: Any) -> None:
    """Name which corroboration branch refused, with its numbers.

    Instrumentation only. `print()` is void in this process (stdout capture is
    dead), so `system.log` is the one channel a line survives on, and a failure
    to log must never stall the entry loop.
    """
    try:
        from services.logging_utils import log_message

        parts = []
        for key, val in fields.items():
            if val is None:
                parts.append("%s=none" % key)
            elif isinstance(val, float):
                parts.append("%s=%.8g" % (key, val))
            else:
                parts.append("%s=%s" % (key, val))
        log_message(
            "atf-static",
            "corroboration refused: %s %s" % (reason, " ".join(parts)),
            severity="warning",
        )
    except Exception:  # noqa: BLE001 - a probe must never stall the loop
        pass


def _corroborated_price(
    db: Any,
    symbol: str,
    chain: str,
    quoted: float,
    out: Optional[Dict[str, Any]] = None,
) -> Optional[float]:
    """Validate a DexScreener quote against the streamed feed.

    Positions were being opened and marked purely from ``signal["price_usd"]``,
    which no guard had ever checked. Observed 2026-08-27: BASELIFE-USDC entered
    at 2.05e-07 and "exited" at 4.39e-06 for +2038% -- on a symbol with ZERO
    rows in ``market_stream``. That single fabricated fill was 81% of the
    strategy's entire net profit and carried its ghost record to graduation.

    A quote is only usable when the feed both (a) has a recent tick for the
    symbol at all, and (b) agrees with the quote to within
    ``ATF_STATIC_MAX_FEED_DEV``. Anything else is priced from nothing and must
    not become a trade -- the same rule the synthetic-tick guard already
    applies to the stream itself.

    Returns the price to use, or None to skip the symbol entirely.

    ``out``, when given, is filled with the refusal reason and the two numbers
    behind it. It exists because the aggregate log line this refusal used to
    leave -- "refused N uncorroborated candidate(s)" -- carries a COUNT and no
    symbol, no branch and no price, so every outside-in measurement of this
    funnel has been guesswork. The caller on the ENTRY path writes ``out`` to
    ``trading_ops`` as one row per refused candidate. Filled on refusal only,
    and never on the exit/mark callers, which do not pass it: those refusals
    are a different population and mixing them would break the reconciliation
    against the aggregate line, which is entry-only.
    """
    if quoted <= 0.0:
        if out is not None:
            out.update({"reason": "quoted_price_not_positive", "quoted": quoted})
        return None
    if not _bool_env("ATF_STATIC_REQUIRE_FEED_PRICE", "1"):
        return quoted
    # WHICH OF THE TWO REFUSALS FIRED, NAMED.
    #
    # Both branches below return None, both land in the caller's
    # `skipped_unpriced` list, and that list is logged in AGGREGATE at the end
    # of the entry loop as "refused N uncorroborated candidate(s)". So the one
    # trace this refusal leaves cannot say WHY, and the quoted price is never
    # persisted on a refusal -- it is not recoverable from the database after
    # the fact. Measured 2026-09-23: the atf scout converts 15 quote-OK
    # candidates to ZERO entries in 24h and this is the gate that stops them,
    # 6716 such log lines all-time, dominated by MAMO-USDC and UNI-USDC.
    #
    # The obvious reading -- a freshness window tighter than the feed's own
    # gaps -- was MEASURED AND IS WRONG: over 24h the 900s window is
    # satisfiable 94.0% of the time on MAMO-USDC and 90.4% on UNI-USDC (p95
    # inter-tick gap 5.3 and 9.7 min), and both are top-3 streamed symbols at
    # 1192 and 641 ticks. A 94%-available window cannot produce a near-total
    # refusal rate. That leaves the deviation branch, which would mean the
    # quote disagrees with our own tape by >35% on our best-supplied symbols.
    #
    # That is a serious claim and it is UNPROVEN, because the log cannot tell
    # the two apart. This records which branch fired and the two numbers, and
    # changes NO behaviour: same returns, same signature, same thresholds.
    max_age = _float_env("ATF_STATIC_FEED_MAX_AGE_SEC", 900.0)
    feed = _feed_price(db, symbol, chain, max_age)
    if feed is None:
        _log_corroboration_refusal(
            "no_tick_within_max_age",
            symbol=symbol,
            chain=chain,
            quoted=quoted,
            feed=None,
            max_age=max_age,
        )
        if out is not None:
            out.update({
                "reason": "no_tick_within_max_age",
                "quoted": quoted,
                "feed": None,
                "max_age_sec": max_age,
            })
        return None
    max_dev = _float_env("ATF_STATIC_MAX_FEED_DEV", 0.35)
    if max_dev > 0.0:
        deviation = abs(quoted - feed) / feed
        if deviation > max_dev:
            _log_corroboration_refusal(
                "quote_deviates_from_feed",
                symbol=symbol,
                chain=chain,
                quoted=quoted,
                feed=feed,
                deviation=deviation,
                max_dev=max_dev,
            )
            if out is not None:
                out.update({
                    "reason": "quote_deviates_from_feed",
                    "quoted": quoted,
                    "feed": feed,
                    "deviation": deviation,
                    "max_dev": max_dev,
                })
            return None
    # Prefer the feed: it is the corroborated number, and marking against it
    # keeps entry and exit on the same price basis.
    return feed


def refresh_feedback_scores(*, max_age_sec: float = 6 * 3600.0) -> Dict[str, Any]:
    """
    Feed ghost/live outcomes back into ATF's next candidate scoring pass.

    This is intentionally pair-level and model-agnostic: C0D3R/ATF publishes
    candidates, the existing ghost/live machinery produces outcomes, and this
    function converts those outcomes into small scheduler knobs instead of
    hiding failures.
    """
    db = get_db()
    since = _now() - max(300.0, float(max_age_sec))
    rows = db.fetch_trades(limit=int(os.getenv("ATF_STATIC_FEEDBACK_TRADE_LIMIT", "500")), since_ts=since)
    by_symbol: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        details = row.get("details") if isinstance(row.get("details"), dict) else {}
        status = str(row.get("status") or details.get("status") or "").lower()
        action = str(row.get("action") or details.get("action") or "").lower()
        reason = str(details.get("reason") or "")
        sid = str(details.get("strategy_id") or details.get("strategy") or "")
        # Both executors of the ATF signals feed this pair-level scoring: the
        # scout's own round trips and the bot's. Splitting the ledger ids kept
        # the two apart where it decides who may spend money; here the
        # question is "how has this PAIR behaved", and both are evidence of
        # that. Matching only the bot's id would have silently emptied the
        # feedback loop the moment the scout was renamed -- 368 of the 376
        # closed trades are the scout's.
        if (
            sid not in {SIGNAL_STRATEGY_ID, SCOUT_STRATEGY_ID}
            and "ATF researched candidate" not in reason
        ):
            continue
        if action != "exit" and not status.endswith("-exit"):
            continue
        symbol = str(row.get("symbol") or details.get("symbol") or "").upper()
        if not symbol:
            continue
        try:
            profit = float(details.get("profit") or 0.0)
        except Exception:
            profit = 0.0
        ent = by_symbol.setdefault(symbol, {"symbol": symbol, "trades": 0, "wins": 0, "losses": 0, "profit": 0.0})
        ent["trades"] += 1
        ent["profit"] += profit
        if profit > 0:
            ent["wins"] += 1
        else:
            ent["losses"] += 1

    scores: Dict[str, Dict[str, Any]] = {}
    for symbol, ent in by_symbol.items():
        trades = max(1, int(ent["trades"]))
        wins = int(ent["wins"])
        win_rate = wins / trades
        profit = float(ent["profit"])
        # Conservative until there is a sample. Positive performers get more
        # allocation/priority; losers get throttled but remain visible.
        multiplier = 1.0
        priority = 0
        if trades >= 3:
            if win_rate >= 0.58 and profit > 0:
                multiplier = min(1.75, 1.0 + (win_rate - 0.5) + min(profit / 10.0, 0.5))
                priority = 8
            elif win_rate <= 0.42 or profit < 0:
                multiplier = max(0.25, 1.0 - (0.5 - win_rate) - min(abs(profit) / 10.0, 0.5))
                priority = -8
        scores[symbol] = {
            **ent,
            "win_rate": round(win_rate, 6),
            "profit": round(profit, 8),
            "allocation_multiplier": round(multiplier, 6),
            "priority": priority,
            "updated": _now(),
        }
        try:
            db.upsert_pair_adjustment(
                symbol,
                allocation_multiplier=multiplier,
                size_multiplier=max(0.25, min(1.75, multiplier)),
                priority=priority,
                details={"source": SOURCE, "feedback": scores[symbol]},
            )
        except Exception:
            pass

    payload = {"source": SOURCE, "ts": _now(), "max_age_sec": max_age_sec, "scores": scores}
    db.set_json(FEEDBACK_KEY, payload)
    return payload


def _feedback_for(symbol: str, feedback: Dict[str, Any]) -> Dict[str, Any]:
    scores = feedback.get("scores") if isinstance(feedback, dict) else {}
    if not isinstance(scores, dict):
        return {}
    return scores.get(symbol.upper()) or {}


def _stable_source(portfolio: PortfolioState, chain: str) -> tuple[str, float]:
    portfolio.refresh(force=True)
    best_symbol = "USDC"
    best_qty = 0.0
    for (holding_chain, symbol), holding in portfolio.holdings.items():
        if holding_chain != chain.lower():
            continue
        if symbol.upper() not in STABLE_TOKENS and symbol.upper() not in {"USDBC", "USDC.E"}:
            continue
        qty = float(holding.quantity or 0.0)
        usd = float(holding.usd or qty)
        if usd > best_qty:
            best_symbol = symbol.upper()
            best_qty = qty
    return best_symbol, best_qty


def _quote_probe(
    *,
    chain: str,
    sell_token: str,
    buy_token: str,
    amount: float,
    from_address: str,
    slippage_bps: int,
    timeout_sec: int = 45,
) -> Dict[str, Any]:
    payload = {
        "chain": chain,
        "sell_token": sell_token,
        "buy_token": buy_token,
        "amount": f"{amount:.8f}",
        "from_address": from_address,
        "slippage_bps": slippage_bps,
    }
    cmd = [sys.executable, "-u", "main.py", "--action", "swap_quote", "--payload", json.dumps(payload)]
    started = _now()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(REPO_ROOT),
            text=True,
            # The child inherits PYTHONUTF8 (services/utf8_mode.py) so it writes
            # UTF-8. Without these, `text=True` decodes with the locale encoding
            # -- cp1252 here -- and a non-ASCII token symbol in the quote log
            # came back as mojibake. `replace` keeps a partially undecodable
            # tail from raising in the parent: a quote must fail on its merits,
            # never on the encoding of the log that describes it.
            encoding="utf-8",
            errors="replace",
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout_sec,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        output = proc.stdout or ""
        return {
            "ok": proc.returncode == 0 and "No quote providers available" not in output,
            "returncode": proc.returncode,
            "duration_sec": round(_now() - started, 3),
            "payload": payload,
            "output_tail": output[-4000:],
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "ok": False,
            "returncode": None,
            "duration_sec": round(_now() - started, 3),
            "payload": payload,
            "error": f"quote_timeout:{exc}",
        }
    except Exception as exc:
        return {
            "ok": False,
            "returncode": None,
            "duration_sec": round(_now() - started, 3),
            "payload": payload,
            "error": str(exc),
        }


def _run_ghost_quote_scout(
    *,
    db: Any,
    signals: List[Dict[str, Any]],
    chain: str,
    quote_token: str,
    max_positions: int,
) -> Dict[str, Any]:
    """Ghost-only ATF entries/exits from verified quote-probed candidates."""
    if not _bool_env("ATF_STATIC_QUOTE_GHOST_SCOUT_ENABLED", "1"):
        return {"enabled": False}
    now = _now()
    try:
        positions = db.get_json(GHOST_POSITIONS_KEY) or {}
    except Exception:
        positions = {}
    if not isinstance(positions, dict):
        positions = {}
    try:
        max_hold_sec = max(60.0, min(24 * 3600.0, float(os.getenv("ATF_STATIC_GHOST_MAX_HOLD_SEC", "3600"))))
    except Exception:
        max_hold_sec = 3600.0
    try:
        stop_loss = max(0.001, min(0.50, float(os.getenv("ATF_STATIC_GHOST_STOP_LOSS", "0.08"))))
    except Exception:
        stop_loss = 0.08
    try:
        min_profit = max(0.0, min(0.50, float(os.getenv("ATF_STATIC_GHOST_MIN_EXIT_PROFIT", "0.005"))))
    except Exception:
        min_profit = 0.005

    by_symbol = {
        str(sig.get("symbol") or "").upper(): sig
        for sig in signals
        if isinstance(sig, dict) and str(sig.get("symbol") or "").strip()
    }
    events: List[Dict[str, Any]] = []
    skipped_unpriced: List[str] = []
    skipped_sparse_feed: List[str] = []
    skipped_negative_edge: List[str] = []

    for symbol, pos in list(positions.items()):
        if not isinstance(pos, dict):
            positions.pop(symbol, None)
            continue
        sig = by_symbol.get(str(symbol).upper())
        entry = _float(pos.get("entry_price"), 0.0)
        # An exit is only meaningful if the ENTRY was real too.
        #
        # Corroborating just the exit still books fiction when the position was
        # opened before the feed was trustworthy. Observed 2026-08-27 after the
        # cross-chain fix landed: BASENOUN-USDC held an entry of 3.08e-05 while
        # the feed's entire history spans 1.5e-04..3.5e-04, and exiting it
        # against the now-correct price booked +402% -- and SOL-USDC booked a
        # -22% "stop_loss" it never took. Ten of twelve open positions carried
        # entries no tick could support.
        #
        # Such a position is not a trade, it is a stale record. Drop it without
        # recording an outcome rather than let it reach the ledger.
        if _corroborated_price(db, symbol, chain, entry) is None:
            try:
                from services.logging_utils import log_message

                log_message(
                    "atf-static",
                    "dropped stale position %s: entry %.10g has no corroborating tick"
                    % (symbol, entry),
                    severity="warning",
                )
            except Exception:  # noqa: BLE001
                pass
            positions.pop(symbol, None)
            continue
        quoted_mark = _float(
            (sig or {}).get("price_usd"),
            _float(pos.get("last_price"), _float(pos.get("entry_price"), 0.0)),
        )
        # An exit mark decides realised P/L, so it needs the same corroboration
        # the entry did. Marking against an unchecked quote is what booked a
        # +2038% "target_hit" on a symbol the feed had never carried.
        mark = _corroborated_price(db, symbol, chain, quoted_mark)
        if mark is None:
            # Hold the position and keep the last good mark. A silent feed is
            # not a reason to realise a price nothing can confirm.
            pos["last_seen_ts"] = now
            continue
        if entry <= 0 or mark <= 0:
            continue
        age = now - _float(pos.get("entry_ts"), now)
        profit = (mark / entry) - 1.0
        # What THIS SYMBOL's round trip costs, as a fraction of the clip it is
        # priced at. Every "is this position worth closing" test below compares
        # against THIS, never against zero -- a position marked out at a return
        # smaller than one round trip is not a winner, it is a fee.
        #
        # The symbol matters, and until 2026-09-17 this asked without it. Pool
        # cost quoted at a $2 clip runs 2.01bp on WETH and 3301.53bp on COMP
        # -- a factor of 1,642 -- against one constant 31.87bp. Asking blind
        # set the "is this a win" floor 16x too high on the cheapest symbol
        # this account trades and 104x too low on the dearest, so a COMP exit
        # at +0.5% booked as a target_hit was a 32% loss to the pool. A symbol
        # the census never priced still gets the constant, and says so.
        clip_usd = _ghost_clip_usd()
        cost_rate = _roundtrip_cost_rate(clip_usd, symbol)
        # Ask for the TARGET by its own name, then fall back. The third rung is
        # `expected_return` only because every row written before this change
        # carried the take-profit target under that key; on a signal written
        # after it, rung two answers and rung three is never reached. Reading
        # the target by name here means the pending `expected_return` ->
        # forecast swap cannot silently reprice an exit.
        target_return = _float(
            pos.get("target_return"),
            _float(
                (sig or {}).get("target_return"),
                _float((sig or {}).get("expected_return"), 0.0),
            ),
        )
        reason = ""
        # ``cost_rate`` joins the floor so a mis-set ATF_STATIC_GHOST_MIN_EXIT_PROFIT
        # cannot book a "target_hit" that loses money. At the defaults
        # (min_profit 0.005 vs cost 0.0039 on a $6 clip) it changes nothing.
        if profit >= max(min_profit, target_return, cost_rate):
            reason = "target_hit"
        elif profit <= -stop_loss:
            reason = "stop_loss"
        elif age >= max_hold_sec:
            # The hold timer must not realise a loss.
            #
            # Closing on the clock sells at whatever the price happens to be
            # when the timer expires. Measured on the last 20 atf_static
            # trades: target_hit won 4/4 (100%) while max_hold won only 9/16
            # (56%) -- so the timer was the direct source of every losing
            # trade that was not a stop-loss.
            #
            # A position that is merely slow is not a position that is wrong.
            # The stop-loss above already bounds the downside; letting the
            # clock crystallise a small loss converts a recoverable position
            # into a realised one for no reason.
            #
            # So the timer only closes a WINNER. An underwater position keeps
            # running until it either recovers past the profit floor or hits
            # its stop. ATF_STATIC_HOLD_FORCES_EXIT=1 restores the old
            # unconditional behaviour.
            #
            # And "winner" means AFTER the round trip, not above zero.
            #
            # This test read ``profit > 0.0``, which is a gross return compared
            # against nothing. Measured 2026-09-06 over the 5-day ghost book,
            # 83 exits closed on this timer and 47 of them (56.6%) marked out
            # inside one round trip -- CBXRP at +0.045%, AERO at +0.004%,
            # CBBTC at +0.333%, every one of them booked as a "win" and every
            # one of them a guaranteed loss once the 0.386% round trip on a $6
            # clip is charged. Across all 242 trades, 80 exits (33.1%) closed
            # inside the cost: +0.0597 of gross return between them, -$1.4951
            # net. That is the whole of the difference between a book that
            # earns and one that pays fees to stand still.
            #
            # A position between zero and the cost is NOT closed here. It falls
            # through to the stale bound below exactly as a losing one does, so
            # it is still capped -- it just is not crystallised at a price that
            # cannot pay for the crystallising.
            hold_forces_exit = _bool_env("ATF_STATIC_HOLD_FORCES_EXIT", "0")
            if hold_forces_exit or profit > cost_rate:
                reason = "max_hold"
            else:
                # Bound how long a losing position may be carried, so a dead
                # token cannot occupy a slot indefinitely. Beyond this it is
                # closed as a stop even if the stop threshold was never hit.
                #
                # The bound is clamped to stay inside the ledger's evidence
                # horizon. Every slow loss this module realises is labelled
                # here, and before the clamp this fired at the same 14400s the
                # horizon rejected, so all three such rows ever recorded were
                # dropped from the graduation book. See _stale_underwater_sec.
                if age >= _stale_underwater_sec(max_hold_sec):
                    reason = "stale_underwater"
        if not reason:
            pos["last_price"] = mark
            pos["last_seen_ts"] = now
            continue
        entry_ts = _float(pos.get("entry_ts"), now - age)
        # ``profit`` is USD, net of the round trip -- the same unit and the same
        # cost model trading/bot.py records, because the live gate and the
        # strategy ledger sum both writers into ONE number.
        #
        # This module used to write the bare fraction here. Measured 2026-09-06,
        # 104 of the 242 trades in the 5-day ghost book were scout rows, so 43%
        # of the book the live gate reads was fractions added to dollars, and
        # none of those 104 had ever been charged a fee. See
        # services/roundtrip_cost.py for the measurement.
        #
        # ``profit_unit`` is written so a reader can tell a corrected row from a
        # legacy one by fact rather than by guessing from its magnitude.
        # The symbol goes in here too, for the same reason it goes into the
        # exit GATE at the top of this function. Measured 2026-09-25 (p708) over
        # the 10 closed scout rows in trade_outcomes: every stored fee_cost is
        # EXACTLY the token-blind default ($0.004047 + $0.003187 x $6 clip =
        # $0.023169), because the 2026-09-17 symbol fix reached line ~974 and
        # these three booking sites were left asking blind. Symbol-aware, the
        # same ten round trips cost $0.345770 against $0.231690 booked -- the
        # book was UNDER-charging by $0.114080, so the scout's ghost P/L has
        # been FLATTERED, not penalised. That is the direction that matters:
        # this is a strategy near the graduation bar being helped by a fee it
        # never paid. Correcting it makes the number worse and true.
        profit_usd = _net_profit_usd(profit, clip_usd, symbol)
        details = {
            "source": SOURCE,
            "strategy_id": SCOUT_STRATEGY_ID,
            "symbol": symbol,
            "chain": chain,
            "entry_price": entry,
            "exit_price": mark,
            "profit": profit_usd,
            "profit_unit": "usd",
            "return_pct": profit,
            "clip_usd": clip_usd,
            "roundtrip_cost_usd": _roundtrip_cost_usd(clip_usd, symbol),
            "age_sec": age,
            "reason": reason,
            # The risk layer reads exits through MetricsCollector, which keys on
            # entry_ts/exit_ts and reads the exit label from "exit_reason".
            # Publishing only "reason" and burying the timestamp inside
            # "position" meant 58 of 60 exits reported as "unspecified" and none
            # of them could be paired to their own entry. Emit the field names
            # the reader actually uses; "reason" stays for existing consumers.
            "exit_reason": reason,
            "entry_ts": entry_ts,
            "exit_ts": now,
            "timestamp": now,
            "position": pos,
            "signal": sig,
        }
        db.log_trade(wallet="ghost", chain=chain, symbol=symbol, action="exit", status="ghost-exit", details=details)
        # THE RECEIPT. Written here because until pass 672 it was not written
        # anywhere.
        #
        # Measured 2026-09-22 over all 265 rows of ``trade_outcomes``: ZERO
        # name ``atf_static_scout``, while the strategy ledger credits it with
        # 22 tradeable / 255 pooled round trips and ranks it first on the
        # graduation board at +0.1030. The reason is directly above: this loop
        # wrote a ``trading_ops`` event (``ghost-exit``) and called
        # ``_record_ghost_outcome`` into ``StrategyLedger``, and neither of
        # those is ``trade_outcomes``. Every de-contamination instrument in
        # this repo -- the implausibility filter, the TP clamp, the tradeable
        # predicate, ``scripts/tradeable_book.py``, every census -- reads
        # ``trade_outcomes``. So the one book that clears both graduation bars
        # was the one book none of them could audit, and a counter nothing can
        # audit is not evidence.
        #
        # This adds a row and changes no bar, no gate and no guard: the ledger
        # call below is unchanged and still the number graduation reads. The
        # receipt exists so the ledger's claim can be CHECKED.
        #
        # ``outcome_id`` follows trading/bot.py:10823's shape
        # (``<trade_id>:exit:<n>``) and is deterministic in entry_ts, so a
        # replayed cycle cannot double-count one round trip -- the INSERT is
        # ``ON CONFLICT DO NOTHING``.
        try:
            qty = (clip_usd / entry) if entry > 0 else 0.0
            db.record_trade_outcome(
                outcome_id="%s-%s:%d:exit:1" % (SCOUT_STRATEGY_ID, symbol, int(entry_ts)),
                trade_id="%s-%s:%d" % (SCOUT_STRATEGY_ID, symbol, int(entry_ts)),
                wallet="ghost",
                chain=chain,
                symbol=symbol,
                session_id=int(getattr(db, "ghost_session_id", 0) or 0),
                base_token=str(symbol).split("-")[0].upper(),
                quote_token=(str(symbol).split("-")[1].upper() if "-" in str(symbol) else "USDC"),
                pnl_currency="USD",
                entry_price=entry,
                exit_price=mark,
                quantity=qty,
                # Gross is the move on the clip; fee is the round trip this
                # module already charges. net = gross - fee holds by
                # construction, because ``profit_usd`` is defined that way in
                # ``_net_profit_usd``.
                gross_profit=float(profit) * clip_usd,
                fee_cost=_roundtrip_cost_usd(clip_usd, symbol),
                # Ghost rows never checkpoint: there is no stable to move.
                checkpoint=0.0,
                net_profit=profit_usd,
                status="closed",
                ts=now,
                details={
                    "strategy_id": SCOUT_STRATEGY_ID,
                    "mode": "ghost",
                    "source": SOURCE,
                    "reason": reason,
                    "exit_reason": reason,
                    "entry_ts": entry_ts,
                    "exit_ts": now,
                    "age_sec": age,
                    "return_pct": profit,
                    "clip_usd": clip_usd,
                },
            )
        except Exception as exc:  # noqa: BLE001 - a receipt must never stall the loop
            # print() is void in this process (stdout capture is dead), so the
            # one channel a failure can survive on is system.log.
            try:
                from services.logging_utils import log_message

                log_message(
                    "atf-static",
                    "scout trade_outcomes receipt failed for %s: %s: %s"
                    % (symbol, type(exc).__name__, exc),
                    severity="warning",
                )
            except Exception:  # noqa: BLE001
                pass
        # The ledger is USD too: trading/bot.py records ``economic_profit``
        # here, and graduation scores the two writers against one threshold.
        _record_ghost_outcome(SCOUT_STRATEGY_ID, profit_usd, symbol=symbol,
                              held_sec=age)
        # Both, named. An event feed that says "profit" without saying which
        # unit is how the ghost book came to add percentages to dollars.
        events.append({
            "symbol": symbol,
            "action": "exit",
            "profit": profit_usd,
            "profit_unit": "usd",
            "return_pct": profit,
            "reason": reason,
        })
        positions.pop(symbol, None)

    open_count = len(positions)
    # THIS SCOUT ITSELF, IF THE BOOK HAS CONDEMNED IT.
    #
    # Checked ONCE here rather than per symbol: every row this loop writes
    # carries SCOUT_STRATEGY_ID, so the verdict cannot differ between symbols
    # and re-asking inside the loop would only cost a cache lookup per
    # candidate.
    #
    # Placed AFTER the exit pass above and before the entry loop below, which
    # is the whole point: a condemned strategy must still be able to close
    # what it already holds. Gating exits would strand every open position and
    # recreate the disarming bug that left a demoted bot unable to sell what
    # it had bought.
    #
    # Entries only, and evidence is the reason. This scout took 352 of the
    # book's 458 ghost trades (77%) while containing zero swap calls -- it is
    # a simulator that can never place a live trade, and every entry it takes
    # is evidence denied to a strategy that could. See
    # services/strategy_edge_gate.py.
    scout_refusal = _strategy_edge_refusal(SCOUT_STRATEGY_ID)
    if scout_refusal:
        db.log_trade(
            wallet="ghost",
            chain=chain,
            symbol="ATF-STATIC",
            action="hold",
            status="entry-refused-strategy-edge",
            details={
                "reason": "strategy_cannot_pay_its_round_trip",
                "detail": scout_refusal,
                "strategy_id": SCOUT_STRATEGY_ID,
                "candidates_skipped": len(signals),
            },
        )
        signals = []
    for sig in signals:
        symbol = str(sig.get("symbol") or "").upper()
        if not symbol or symbol in positions:
            continue
        if open_count >= max(1, int(max_positions)):
            break
        quote_probe = sig.get("quote_probe") if isinstance(sig.get("quote_probe"), dict) else {}
        if not quote_probe.get("ok"):
            continue
        corroboration: Dict[str, Any] = {}
        entry_price = _corroborated_price(
            db, symbol, chain, _float(sig.get("price_usd"), 0.0),
            out=corroboration,
        )
        if not entry_price or entry_price <= 0:
            # No streamed tick to confirm the quote: refuse the entry rather
            # than open a position priced from a source nothing can check.
            skipped_unpriced.append(symbol)
            # ONE ROW PER REFUSED CANDIDATE, not a count at the end of the loop.
            #
            # The aggregate line below ("refused N uncorroborated candidate(s)")
            # carries a COUNT and at most eight sorted symbol names. It cannot
            # answer "which symbol, which branch, how often" without parsing
            # logs, and six passes of this loop have measured this funnel from
            # the outside and guessed. This row makes the refusal a first-class
            # database fact: one read-only query over trading_ops now returns a
            # per-symbol, per-reason census.
            #
            # SCOUT LANE ONLY. `ghost-entry` has two writers that do not share a
            # denominator: this scout, which cannot enter without its own
            # quote_ok row, and trading/bot.py's directive path, which never
            # emits quote_ok and never reaches this gate. A count taken off
            # these rows is a count of SCOUT candidates and must never be
            # divided by a pooled entry denominator.
            #
            # Behaviour is unchanged: same refusal, same `continue`, same
            # aggregate line. A logging failure must not stall the entry loop.
            try:
                db.log_trade(
                    wallet="ghost",
                    chain=chain,
                    symbol=symbol,
                    action="hold",
                    status="entry-refused-uncorroborated-price",
                    details={
                        "symbol": symbol,
                        "reason": str(corroboration.get("reason") or "uncorroborated_price"),
                        "detail": "the streamed feed does not corroborate the quoted price",
                        "strategy_id": SCOUT_STRATEGY_ID,
                        "lane": "scout",
                        "quoted": corroboration.get("quoted"),
                        "feed": corroboration.get("feed"),
                        "deviation": corroboration.get("deviation"),
                        "max_dev": corroboration.get("max_dev"),
                        "max_age_sec": corroboration.get("max_age_sec"),
                    },
                )
            except Exception:  # noqa: BLE001 - instrumentation must never stall the loop
                pass
            continue
        # A stop-loss is only as good as the feed that triggers it.
        #
        # The stop is checked when a tick ARRIVES, so on a sparse feed the
        # price gaps straight past it. Measured 2026-08-27: 4 of 6 stop_loss
        # exits breached the 8% stop, losing 11.2%, 11.3% and 22.2%, and
        # SOL-USDC had a 663-minute hole between ticks (14 ticks total). That
        # single -22% exit pushed tail risk to 0.095 against a 0.08 guardrail
        # and blocked live trading entirely.
        #
        # Entering a position we cannot bound the downside on is not a risk we
        # are choosing -- it is one we cannot see. Refuse it.
        if not _feed_is_dense_enough(db, symbol, chain):
            skipped_sparse_feed.append(symbol)
            continue
        # SYMBOLS THE BOOK HAS PROVEN WE LOSE ON.
        #
        # This scout writes `ghost-entry` rows directly and never passes
        # through trading/bot.py, so the gate wired into the bot's entry path
        # does not see it. Measured 2026-09-04 14:16, minutes after that gate
        # went live: BASECAT-USDC -- 37 closed round trips at mean -0.0517,
        # t=-3.30 -- was entered from HERE while the bot was correctly
        # refusing it. One rule, two entry paths, and only one of them was
        # holding the line.
        # Asked of (SCOUT_STRATEGY_ID, symbol), not of the symbol alone: the
        # pooled book mixes this scout's simulated round trips with the bot's
        # real ones, and on AERO-USDC those two records have opposite signs
        # (+5.736% over 18 unattributed/scout rows against -0.992% over
        # atf_static's 17). Each executor is now judged on its own.
        edge_refusal = _symbol_edge_refusal(symbol, SCOUT_STRATEGY_ID)
        if edge_refusal:
            skipped_negative_edge.append(symbol)
            db.log_trade(
                wallet="ghost",
                chain=chain,
                symbol=symbol,
                action="hold",
                status="entry-refused-symbol-edge",
                details={
                    "symbol": symbol,
                    "reason": "symbol_has_a_measured_negative_edge",
                    "detail": edge_refusal,
                    "strategy_id": SCOUT_STRATEGY_ID,
                },
            )
            continue
        # ...and neither is a symbol that cannot move far enough to pay for the
        # round trip. Same reasoning as the gate above and wired here for the
        # same reason: this scout writes `ghost-entry` rows directly, so a gate
        # that lives only in trading/bot.py does not see it.
        motion_refusal = _symbol_motion_refusal(symbol)
        if motion_refusal:
            skipped_negative_edge.append(symbol)
            db.log_trade(
                wallet="ghost",
                chain=chain,
                symbol=symbol,
                action="hold",
                status="entry-refused-symbol-motion",
                details={
                    "symbol": symbol,
                    "reason": "symbol_cannot_cover_a_round_trip",
                    "detail": motion_refusal,
                    "strategy_id": SCOUT_STRATEGY_ID,
                },
            )
            continue
        # ...and neither is a symbol whose stop cannot bind on its own feed.
        #
        # Wired here for the reason the two gates above are: this scout writes
        # `ghost-entry` rows directly and never passes through trading/bot.py,
        # so a gate that lives only there does not see it. MOONBASE-USDC --
        # p99 single-tick jump 99,381% -- was entered from this path, lost
        # 12.41% against a 2% stop, and single-handedly held ES95 tail risk
        # above its guardrail, freezing the live lane.
        stop_refusal = _stop_survivability_refusal(symbol)
        if stop_refusal:
            skipped_negative_edge.append(symbol)
            db.log_trade(
                wallet="ghost",
                chain=chain,
                symbol=symbol,
                action="hold",
                status="entry-refused-stop-survivability",
                details={
                    "symbol": symbol,
                    "reason": "a_stop_cannot_bind_on_this_feed",
                    "detail": stop_refusal,
                    "strategy_id": SCOUT_STRATEGY_ID,
                },
            )
            continue
        # Same ordering as the exit rule above, for the same reason: the entry
        # is setting a TAKE-PROFIT, not recording a forecast. `expected_return`
        # is the pre-change spelling of the same number and stays as a fallback
        # for signals already on disk.
        target_return = max(
            min_profit,
            _float(sig.get("target_return"), _float(sig.get("expected_return"), 0.0)),
        )
        position = {
            "source": SOURCE,
            "strategy_id": SCOUT_STRATEGY_ID,
            "symbol": symbol,
            "chain": chain,
            "quote_token": quote_token.upper(),
            "entry_ts": now,
            "entry_price": entry_price,
            "last_price": entry_price,
            "target_return": target_return,
            "target_price": entry_price * (1.0 + target_return),
            "confidence": sig.get("confidence"),
            "score": sig.get("score"),
            "token_address": sig.get("token_address"),
            "pair_address": sig.get("pair_address"),
            "quote_probe": quote_probe,
        }
        positions[symbol] = position
        db.log_trade(
            wallet="ghost",
            chain=chain,
            symbol=symbol,
            action="enter",
            status="ghost-entry",
            details={
                **position,
                "reason": f"ATF researched candidate quote_ok=True target={target_return:.2%}",
                "signal": sig,
            },
        )
        events.append({"symbol": symbol, "action": "enter", "target_return": target_return})
        open_count += 1

    try:
        db.set_json(GHOST_POSITIONS_KEY, positions)
    except Exception:
        pass
    if skipped_unpriced:
        # Surface the refusal instead of silently trading less. A signal the
        # feed cannot corroborate is a data problem to fix, not a candidate to
        # quietly drop.
        try:
            from services.logging_utils import log_message

            log_message(
                "atf-static",
                "refused %d uncorroborated candidate(s): %s"
                % (len(skipped_unpriced), ", ".join(sorted(set(skipped_unpriced))[:8])),
                severity="warning",
            )
        except Exception:
            pass
    if skipped_sparse_feed:
        # Surface it: a symbol we cannot stop out of is a coverage problem to
        # fix, not a candidate to silently drop.
        try:
            from services.logging_utils import log_message

            log_message(
                "atf-static",
                "refused %d candidate(s) with a feed too sparse to enforce a stop: %s"
                % (len(skipped_sparse_feed),
                   ", ".join(sorted(set(skipped_sparse_feed))[:8])),
                severity="warning",
            )
        except Exception:
            pass
    if skipped_negative_edge:
        # Reported for the same reason the sparse-feed refusal is: a silent
        # refusal is indistinguishable from the scout never having found the
        # candidate, and that silence is what let BASECAT keep being entered
        # from this path while the bot's own gate refused it.
        try:
            from services.logging_utils import log_message

            log_message(
                "atf-static",
                "refused %d candidate(s) with a measured negative edge: %s"
                % (len(skipped_negative_edge),
                   ", ".join(sorted(set(skipped_negative_edge))[:8])),
                severity="warning",
            )
        except Exception:
            pass
    return {
        "enabled": True,
        "open": len(positions),
        "events": events,
        "skipped_unpriced": sorted(set(skipped_unpriced)),
        "skipped_sparse_feed": sorted(set(skipped_sparse_feed)),
        "skipped_negative_edge": sorted(set(skipped_negative_edge)),
    }


def _scout_held_pairs(db: Any) -> set:
    """Pairs this scout is holding a ghost position in, right now.

    These must never be dropped from the candidate list, whatever any gate
    says about entering them. ``pairs`` below is built ONLY from candidates
    that survive ``_drop_already_refused``, and ``pairs`` is what refreshes the
    ``stream`` and ``ghost`` watchlists -- so dropping a candidate takes its
    price feed away. The scout's exit path needs a corroborated tick for every
    rule it has (``_corroborated_price`` returns None on a silent feed and the
    loop ``continue``s), so a held symbol that loses its feed is never closed
    at all.

    This is the dark-feed stranding this repo has already paid for: one slot
    held 11.5 days, and 18 of 25 abandonments with a LIVE feed. Entering and
    exiting are different questions, and a standing refusal answers only the
    first.

    Note this reads the SCOUT's own book (``GHOST_POSITIONS_KEY``), which is a
    different store from the bot's ``ghost_trading.positions`` that
    ``_certainly_refused_as_held`` reads. Neither one sees the other's
    positions, and it is this one whose exits depend on the watchlist above.
    """
    try:
        positions = db.get_json(GHOST_POSITIONS_KEY) or {}
        if not isinstance(positions, dict):
            return set()
        return {str(sym or "").strip().upper() for sym in positions if str(sym or "").strip()}
    except Exception:  # noqa: BLE001 - unreadable book protects nothing extra
        return set()


def _drop_already_refused(
    candidates: List[Any],
    *,
    quote_token: str,
    strategy_id: str = SIGNAL_STRATEGY_ID,
    protected: Optional[set] = None,
) -> List[Any]:
    """Drop candidates the gates have already, standingly, refused.

    The gates below run per ENTRY and they are correct, but a candidate slot
    is spent long before the entry gate sees it: the scout quote-probes the
    symbol, writes a ghost_candidate row, and publishes a bus action, all for
    a verdict that was already on file.

    Measured 2026-09-06 over 30 minutes: BASECAT-USDC was offered 10 times and
    refused 20 times, against a symbol_edge_gate verdict standing on 35 closed
    round trips at a mean return of -1.565% versus a 0.650% cost. **58% of all
    candidate slots went to symbols with a standing refusal.** Discovery kept
    proposing what the gates kept declining, and every one of those slots was
    a slot an eligible symbol did not get.

    This is a PRE-FILTER, not a new gate. It asks the same three gates the
    same questions they would be asked a moment later, and refusing here
    changes no decision -- it only stops the pipeline paying for the same
    refusal twice. Every gate still runs at the entry site, so a symbol whose
    verdict changes between here and there is still judged correctly.

    ``strategy_id`` is what makes "the same question" true. ``symbol_edge_gate``
    judges a ``(strategy, symbol)`` pair as well as the pooled symbol, and
    ``trading/bot.py:7707`` -- the entry gate these candidates are walking
    toward -- passes the executor id. This call site did not, so it asked the
    strictly EASIER pooled question and kept candidates the entry gate was
    already certain to refuse.

    AERO-USDC is the live case, measured 2026-09-07: pooled it is ALLOWED
    (n=46, mean +1.805%), and for ``atf_static`` it is BANNED (n=17, mean
    -0.992%, t=-6.24 on excess return). The signals this function feeds carry
    ``strategy_id: "atf_static"``, so every AERO candidate survived this filter
    and then died downstream -- 16 pre-drops and 17 entry-gate refusals in the
    hours before this changed, each one costing a candidate slot, a 0x quote
    probe, a ``ghost_candidate`` row and a bus action for a verdict already on
    file. That is the exact waste this function was written to stop; the pair
    verdict simply arrived after it.

    ``protected`` names pairs that are never dropped however they are judged --
    see ``_scout_held_pairs``. Dropping a candidate removes it from the stream
    watchlist, and a held position with no feed is never closed.

    Fails OPEN in every direction: a gate that cannot be imported, or that
    raises, leaves the candidate in the list to be judged downstream as
    before.
    """
    keep_always = {str(p or "").strip().upper() for p in (protected or set())}
    sid = str(strategy_id or "") or None
    try:
        from services.symbol_edge_gate import refusal_reason as _edge
    except Exception:  # noqa: BLE001
        def _edge(_symbol: str, _strategy_id=None):  # type: ignore[misc]
            return None
    try:
        from services.symbol_motion_gate import refusal_reason as _motion
    except Exception:  # noqa: BLE001
        def _motion(_symbol: str):  # type: ignore[misc]
            return None
    try:
        from services.stop_survivability_gate import refusal_reason as _stop
    except Exception:  # noqa: BLE001
        def _stop(_symbol: str):  # type: ignore[misc]
            return None

    kept: List[Any] = []
    for candidate in candidates:
        try:
            base = str(getattr(candidate, "symbol", "") or "").upper()
            if not base:
                continue
            pair = f"{base}-{str(quote_token or 'USDC').upper()}"
            if pair in keep_always:
                kept.append(candidate)
                continue
            if _edge(pair, sid) or _motion(pair) or _stop(pair):
                continue
        except Exception:  # noqa: BLE001 - never drop on an error
            kept.append(candidate)
            continue
        kept.append(candidate)
    # If every candidate carries a standing refusal, hand back the original
    # list rather than nothing: an empty cycle produces no evidence at all,
    # and the entry gates will refuse them individually anyway.
    return kept or list(candidates)


def _certainly_refused_as_held(*, quote_token: str, strategy_id: str = "atf_static") -> set:
    """Pair symbols whose entry the book will refuse before any gate runs.

    ``_drop_already_refused`` above pre-filters the three GATE refusals, on the
    argument that a candidate slot spent re-proposing a standing refusal is a
    slot an eligible symbol did not get. That argument is right and it was
    aimed at the rarest third of the census. Measured 2026-09-07 over 6h from
    ``trading_ops``, ``atf_static`` -- the only executor that can spend real
    money -- was refused 57 times:

        entry-refused-duplicate           25   <- held by atf_static itself
        entry-refused-slot-busy           17   <- held by another strategy
        entry-refused-symbol-edge         11   } the 15 the pre-filter
        entry-refused-symbol-motion        3   } already catches
        entry-refused-stop-survivability   1   }

    So 42 of 57 (74%) were "the symbol is already held", 40 of them on
    AERO-USDC alone, against a position atf_static had been holding for up to
    3169s. Unlike a gate verdict, that is not an estimate: it is read off the
    position book, and the entry site will refuse it with certainty. Each one
    still cost a 0x quote probe on a feed that is already rate-limited.

    This matters because the ONLY thing between here and a live trade is
    atf_static's evidence rate. Re-arming needs 20 ghost round trips gathered
    since its demotion; it had 8 in 31.3h (0.26/h), while three quarters of
    its candidate slots were being spent on symbols it already held.

    Mirrors ``TradingBot._interpret_predictions`` exactly rather than
    approximating it, because both of its carve-outs are load-bearing:

      * A LIVE-APPROVED strategy drops NOTHING. Its entry may be live, and a
        live entry deliberately displaces a ghost position -- including its
        own, the ghost->live upgrade at bot.py:6807. Pre-filtering that away
        would silently re-close link 6, which cost 7 of 9 live-capable symbols
        on 2026-09-02. The waste this fixes only exists while the strategy is
        ghost-only, which is precisely when it is trying to earn its licence.
      * A position past ``MAX_HOLD_SECONDS``, one held with no ``strategy_id``,
        or another strategy's LIVE position is still enterable at the entry
        site, so none of those are dropped here.

    Returns an empty set on any failure: a book that cannot be read leaves the
    candidate list exactly as it was.
    """
    try:
        from trading.strategies.ledger import StrategyLedger

        if strategy_id in set(StrategyLedger().approved_ids() or ()):
            return set()          # its entries may be live, and live displaces
    except Exception:  # noqa: BLE001 - never narrow the funnel on an error
        return set()

    try:
        state = get_db().load_state()
        positions = ((state or {}).get("ghost_trading") or {}).get("positions") or {}
        if not isinstance(positions, dict):
            return set()
        max_hold_sec = float(os.getenv("MAX_HOLD_SECONDS", "3600"))
        now = _now()
        held: set = set()
        for symbol, position in positions.items():
            if not isinstance(position, dict):
                continue
            pair = str(symbol or "").strip().upper()
            if not pair:
                continue
            held_strategy = str(position.get("strategy_id") or "")
            if not held_strategy:
                continue      # books as "unclassified"; bot.py does not refuse
            age = now - float(position.get("entry_ts", position.get("ts", 0.0)) or 0.0)
            if age >= max_hold_sec:
                continue      # evictable -- the stale-slot escape hatch
            if held_strategy == strategy_id:
                held.add(pair)                       # entry-refused-duplicate
            elif str(position.get("mode") or "") != "live":
                held.add(pair)                       # entry-refused-slot-busy
        return held
    except Exception:  # noqa: BLE001
        return set()


def _add_streamed_candidates(candidates: List[Any], *, max_positions: int) -> List[Any]:
    """Append symbols we already stream and have already proven can pay.

    ``select_candidates`` builds its list from DexScreener and Gecko NEW
    POOLS. That is the right job for finding what just appeared, and it means
    a symbol we have streamed for a week -- whose edge, motion and
    stop-survivability are already measured -- can NEVER become a candidate,
    because it is not new.

    Measured 2026-09-06, one hour after production came back: 79% of ghost
    candidates were offered on symbols the gates refuse, and eleven of the
    thirteen symbols passing every gate had never been offered one. Two
    entries in an hour against a feed carrying 774 ticks per ten minutes.

    APPENDED, NEVER SUBSTITUTED. New-pool discovery keeps its slots; this only
    fills the space underneath. The two answer different questions and a
    pipeline that asks only the first keeps rediscovering the same
    unprofitable memecoins while ignoring instruments it has a week of
    evidence about.

    A REAL ADDRESS OR NOTHING. The consumer needs ``candidate.address`` to
    build a swap, and a fabricated one would produce a signal that cannot
    execute -- or worse, one that executes against the wrong token. A symbol
    the address book cannot resolve is skipped rather than guessed at; see
    the ticker-squatting note in services/token_address_book.py for why
    resolving by ticker is a safety failure rather than a convenience.

    Best-effort throughout: a candidate source that raises would stop the
    trading cycle, and having no suggestions is a normal state.
    """
    try:
        from services.streamed_symbol_candidates import streamed_candidates
        from services.token_address_book import lookup as _lookup_address
        from tools.c0d3rV2.crypto_paper_trade import Candidate
    except Exception:  # noqa: BLE001
        return candidates

    try:
        already = {str(getattr(c, "symbol", "") or "").upper() for c in candidates}
        added: List[Any] = []
        for proposal in streamed_candidates(limit=max(1, int(max_positions)) * 4):
            base = str(proposal.symbol or "").split("-")[0].upper()
            if not base or base in already:
                continue
            address = _lookup_address("base", base)
            if not address:
                continue
            already.add(base)
            added.append(Candidate(
                token=base,
                symbol=base,
                address=str(address),
                # Empty rather than invented: the scout keys its dedupe on
                # pair_address or address, and a fake pair would collide with
                # a real one.
                pair_address="",
                dex="streamed",
                url="",
                price_usd=0.0,
                liquidity_usd=0.0,
                volume_m5=0.0,
                volume_h1=0.0,
                # The scout derives expected_return from price_change_m5, and
                # the honest value here is zero: this proposal rests on how
                # OFTEN the symbol clears its cost, not on a recent move. The
                # target floor takes over from there.
                price_change_m5=0.0,
                price_change_h1=0.0,
                buys_m5=0,
                sells_m5=0,
                buys_h1=0,
                sells_h1=0,
                fdv=0.0,
                market_cap=0.0,
                # Clear-rate as the score, so a symbol that pays more often is
                # ranked above one that rarely does -- the same ordering the
                # proposer already applied.
                score=float(proposal.clear_rate),
                rationale=proposal.rationale,
            ))
        return list(candidates) + added
    except Exception:  # noqa: BLE001
        return candidates


#: A candidate already on the stream watchlist must have ticked this recently
#: to be offered again.
#:
#: One hour, NOT the 600s ``streamed_symbol_candidates`` uses, and the
#: difference is deliberate. That module is picking the symbols most worth
#: trading right now, so it wants the hottest feed. This one is deciding
#: whether a symbol is DEAD, which is a far stronger claim and needs a far
#: wider margin. The production census separates the two cleanly with room to
#: spare: the dead symbols were last priced 31.0h, 30.9h, 6.3h and 1.7h ago,
#: while the slow-but-live ones were at 26, 26, 26 and 35 minutes. A 600s line
#: would have called those four dead and starved the funnel further; an hour
#: sits in the gap and touches only what is unambiguously silent.
UNSTREAMABLE_FRESH_SEC = float(os.getenv("ATF_STATIC_CANDIDATE_FRESH_SEC", "3600"))


def _drop_unstreamable(
    candidates: List[Any],
    *,
    quote_token: str,
    protected: Optional[set] = None,
    now: Optional[float] = None,
) -> List[Any]:
    """Drop candidates the price feed has already failed to carry.

    Every entry rule and every exit rule hangs off a market sample. A candidate
    on a symbol with no tick cannot be entered, cannot be priced and cannot be
    stopped -- it dies silently, ABOVE the gates, so it does not even leave a
    refusal row explaining itself. It is the most expensive kind of wasted
    slot: invisible.

    Measured 2026-09-07 over the two hours to 05:10, from ``trading_ops``:

        48 ghost candidates emitted, 2 ghost entries
        VIRTUAL-USDC   17 candidates   last tick 31.0h ago
        AIXBT-USDC      4 candidates   last tick 30.9h ago
        TBTC-USDC       1 candidate    last tick  6.3h ago

    22 of the 48 (45.8%) were offered on symbols the stream had not priced in
    over a day. None appears anywhere in the refusal census, because none
    reached a gate. Of the 35 symbols on ``watchlists.stream``, 25 (71.4%) had
    produced no tick in the last hour and 8 had never produced one at all --
    and ``build_static_strategy_signals`` re-prepends every offered candidate
    to the FRONT of that list each cycle, so the dead ones kept their place
    ahead of the ten symbols that were actually ticking.

    THE RULE, and why it is not simply "must be fresh":

      * held or protected -> kept, always. Dropping a candidate takes its
        stream watchlist entry with it, and a held position with no feed is
        never closed. Same reason as ``_drop_already_refused``.
      * ticked inside ``UNSTREAMABLE_FRESH_SEC`` (one hour) -> kept. A slow
        feed is not a dead one: CBZEC, FOLD, U1 and OPENAI were last priced
        26-35 minutes ago in the same census and all four are tradeable. The
        threshold sits in the gap between those and the 1.7h-31h symbols so it
        can only touch what is unambiguously silent.
      * NOT on the stream watchlist -> kept. A new pool has never had a chance
        to stream, and putting it on the watchlist is precisely how it gets
        one. Refusing here would switch new-pool discovery off entirely.
      * on the watchlist AND not fresh -> DROPPED. It has had at least a full
        cycle subscribed and the streamer still cannot price it.

    That third clause is what keeps this a liveness filter rather than a ban on
    anything new. The watchlist is the record of "we already asked for this
    one"; a symbol that is on it and silent has been asked and did not answer.

    Fails OPEN: an unreadable feed, a missing watchlist or any exception leaves
    the list exactly as it arrived, to be judged downstream as before.
    """
    if not candidates:
        return candidates
    stamp = float(now if now is not None else time.time())
    quote = str(quote_token or "USDC").upper()
    keep_always = {str(p or "").strip().upper() for p in (protected or set())}
    try:
        subscribed = {
            str(s or "").strip().upper()
            for s in (load_watchlists().get("stream") or [])
        }
    except Exception:  # noqa: BLE001 - no watchlist means nothing is proven dead
        return candidates
    try:
        import sqlite3

        db_path = REPO_ROOT / "storage" / "trading_cache.db"
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            fresh = {
                str(row[0] or "").strip().upper()
                for row in conn.execute(
                    "SELECT DISTINCT symbol FROM market_stream WHERE ts > ?",
                    (stamp - UNSTREAMABLE_FRESH_SEC,),
                )
                if row and row[0]
            }
        finally:
            conn.close()
    except Exception:  # noqa: BLE001 - an unreadable feed is not evidence
        return candidates

    kept: List[Any] = []
    for candidate in candidates:
        try:
            base = str(getattr(candidate, "symbol", "") or "").upper()
            if not base:
                continue
            pair = f"{base}-{quote}"
            if pair in keep_always or pair in fresh or pair not in subscribed:
                kept.append(candidate)
        except Exception:  # noqa: BLE001 - never drop on an error
            kept.append(candidate)
    return kept


def build_static_strategy_signals(
    *,
    budget_usd: float = 20.0,
    max_positions: int = 3,
    chain: str = "base",
    quote_token: str = "USDC",
    slippage_bps: int = 100,
    probe_quotes: bool = True,
) -> Dict[str, Any]:
    """
    Research Base candidates and publish them as normal scheduler-readable
    strategy signals.

    This does not broadcast transactions. It writes:
      * watchlists.stream / watchlists.ghost entries
      * trading_ops audit rows
      * kv_store persistent ATF strategy signals
      * quote/readiness probe results when possible
    """
    chain = (chain or "base").lower()
    db = get_db()
    started = _now()
    try:
        from tools.c0d3rV2.crypto_paper_trade import select_candidates
    except Exception as exc:
        raise RuntimeError(f"Unable to load C0D3R/ATF candidate selector: {exc}") from exc

    try:
        portfolio = PortfolioState(chains=(chain,))
        wallet = portfolio.wallet
        stable_symbol, stable_qty = _stable_source(portfolio, chain)
    except Exception as exc:
        portfolio = None  # type: ignore[assignment]
        wallet = os.getenv("PRIMARY_WALLET", "")
        stable_symbol, stable_qty = quote_token.upper(), 0.0
        db.log_trade(
            wallet="ghost",
            chain=chain,
            symbol="ATF-STATIC",
            action="wallet_read",
            status="warning",
            details={"source": SOURCE, "error": str(exc)},
        )

    effective_budget = max(1.0, float(budget_usd))
    if stable_qty > 0:
        effective_budget = min(effective_budget, max(1.0, stable_qty))
    per_position_usd = effective_budget / max(1, int(max_positions))
    probe_amount = max(0.01, min(float(os.getenv("ATF_STATIC_QUOTE_PROBE_USD", "0.25")), per_position_usd))

    candidates = select_candidates(budget_usd=effective_budget, max_positions=max_positions)
    candidates = _add_streamed_candidates(candidates, max_positions=max_positions)
    # Read ONCE and share with both filters below: it is a book load, and both
    # of them need the same answer to the same question -- which pairs must
    # never lose their stream entry because something is holding them.
    scout_held = _scout_held_pairs(db)
    # Liveness BEFORE the standing-refusal filter, deliberately. A symbol the
    # feed cannot price never reaches a gate, so it has no standing refusal to
    # be caught by; asking the gates first would let it through and spend the
    # slot anyway. See _drop_unstreamable for the census.
    candidates = _drop_unstreamable(
        candidates,
        quote_token=quote_token,
        protected=scout_held,
    )
    candidates = _drop_already_refused(
        candidates,
        quote_token=quote_token,
        # The executor whose entry gate these candidates are walking toward.
        # The signals built below all publish this id, and bot.py:7707 judges
        # them with it, so this is the question that decides whether a real
        # entry can ever happen on the symbol.
        strategy_id=SIGNAL_STRATEGY_ID,
        # Never drop a symbol the scout is holding: the drop takes its price
        # feed with it and the exit path needs a tick.
        protected=scout_held,
    )
    # Read ONCE per cycle, not per candidate: the book does not move while we
    # iterate, and load_state() is not free.
    held_pairs = _certainly_refused_as_held(quote_token=quote_token)
    feedback = refresh_feedback_scores() if _bool_env("ATF_STATIC_FEEDBACK_ENABLED", "1") else {}
    signals: List[Dict[str, Any]] = []
    bus_actions: List[Dict[str, Any]] = []
    pairs: List[str] = []

    for idx, candidate in enumerate(candidates, start=1):
        symbol = str(candidate.symbol or "").upper()
        if not symbol or not candidate.address:
            continue
        pair_symbol = f"{symbol}-{quote_token.upper()}"
        pairs.append(pair_symbol)
        # The skip goes AFTER pairs.append, deliberately. `pairs` becomes the
        # stream watchlist below, and a symbol we HOLD is the last thing that
        # may lose its feed: every exit rule hangs off a market sample, so a
        # held position with no stream is never closed at all. Dropping the
        # candidate must cost the quote probe, the ghost_candidate row and the
        # bus action -- never the price feed keeping the position exitable.
        if pair_symbol in held_pairs:
            continue
        outcome = _feedback_for(pair_symbol, feedback)
        feedback_multiplier = max(0.25, min(1.75, _float(outcome.get("allocation_multiplier"), 1.0)))
        expected_return = max(0.0, min(0.15, (_float(candidate.price_change_m5) / 100.0) * 0.35 + (_float(candidate.score) * 0.04)))
        expected_return = max(0.0, min(0.15, expected_return * feedback_multiplier))
        confidence = max(0.05, min(0.9, _float(candidate.score) * feedback_multiplier))
        target_floor = max(0.005, min(0.10, _float(os.getenv("ATF_STATIC_TARGET_RETURN", "0.05"), 0.05)))
        target_return = max(0.015, min(0.15, max(expected_return, target_floor if confidence >= 0.35 else 0.015)))
        target_price = _float(candidate.price_usd) * (1.0 + target_return)
        # THE FORECAST AND THE TAKE-PROFIT TARGET ARE TWO DIFFERENT NUMBERS AND
        # ONLY ONE OF THEM WAS EVER WRITTEN DOWN.
        #
        # `expected_return` below has always carried `target_return` -- the
        # take-profit, computed at the line above as
        # `max(0.015, min(0.15, max(forecast, ATF_STATIC_TARGET_RETURN)))`.
        # Its contract, stated in trading/strategies/base.py:376, is "the net
        # edge the strategy expects to capture by taking `action` NOW". Those
        # do not agree, and the disagreement is not cosmetic:
        #
        #   * For every row whose forecast falls below the floor -- the
        #     majority -- the persisted value is a LITERAL: 0.015, or the
        #     ATF_STATIC_TARGET_RETURN default of 0.05. A literal carries no
        #     rank information, which is the measured Spearman rho +0.0453 at
        #     a permutation p of 0.1129 (pass 486, n=1245 priced enter rows).
        #     Nothing was tuned on noise there; it was tuned on a constant.
        #   * Only rows CLEARING the floor carry the forecast from the line
        #     above, and those are exactly the thin-tape rows: deciles 9-10 of
        #     the persisted field have an exactly-unchanged 15-minute forward
        #     price on 49 of 253 rows (19.4%) against 3 of 992 (0.3%) in
        #     deciles 1-8, median 716 ticks per symbol against 1242.
        #
        # So the forecast is NOT recorded anywhere in this repo -- not in
        # trading_ops, not in trade_outcomes, not in kv_store -- and the 214.4x
        # calibration ratio pass 486 measured is a ratio on a take-profit
        # target, not on a forecast. You cannot decide which of the two the
        # entry gate should admit on until both are on the record.
        #
        # This writes both, and changes NO consumer's behaviour: `target_return`
        # is byte-identical to what `expected_return` already carried, and
        # `expected_return` keeps carrying it. `forecast_return` is new and is
        # the raw, uncapped-by-the-floor value from `expected_return` above --
        # the number the calibration must actually be measured against once
        # forward rows exist. The swap at `expected_return` is a SEPARATE
        # change and must not ride along with this one: flipping it today would
        # refuse every row whose forecast is 0, and there is no measurement in
        # the repo that says how many rows that is.
        signal = {
            "source": SOURCE,
            "ts": _now(),
            "chain": chain,
            "symbol": pair_symbol,
            "base_token": symbol,
            "quote_token": quote_token.upper(),
            "token_address": candidate.address,
            "pair_address": candidate.pair_address,
            "action": "enter",
            "strategy_id": "atf_static",
            "expected_return": round(target_return, 6),
            "forecast_return": round(expected_return, 6),
            "target_return": round(target_return, 6),
            "forecast_is_floored": bool(expected_return < target_return),
            "target_price": target_price,
            "confidence": round(confidence, 6),
            "score": candidate.score,
            "budget_usd": round(per_position_usd, 6),
            "rationale": candidate.rationale,
            "feedback": outcome,
            "url": candidate.url,
            "liquidity_usd": candidate.liquidity_usd,
            "volume_h1": candidate.volume_h1,
            "price_usd": candidate.price_usd,
            "quote_probe": None,
        }
        if probe_quotes and wallet:
            signal["quote_probe"] = _quote_probe(
                chain=chain,
                sell_token=stable_symbol,
                buy_token=candidate.address,
                amount=min(probe_amount, max(stable_qty, probe_amount)),
                from_address=wallet,
                slippage_bps=slippage_bps,
            )
        status = "ghost_candidate_quote_ok" if (signal.get("quote_probe") or {}).get("ok") else "ghost_candidate"
        db.log_trade(
            wallet="ghost",
            chain=chain,
            symbol=pair_symbol,
            action="enter",
            status=status,
            details=signal,
        )
        signals.append(signal)
        bus_actions.append(
            {
                "action": "evaluate_atf_static_entry",
                "reason": "c0d3rv2_atf_candidate",
                "priority": 2,
                "chain": chain,
                "symbol": pair_symbol,
                "token_address": candidate.address,
                "target_usd": round(per_position_usd, 6),
                "quote_token": quote_token.upper(),
                "strategy_id": "atf_static",
                "window_sec": int(os.getenv("ATF_STATIC_BUS_WINDOW_SEC", "900")),
            }
        )

    if pairs:
        current = load_watchlists(db)
        pair_set = [p.upper() for p in pairs]
        current["stream"] = pair_set + [p for p in current.get("stream", []) if p not in pair_set]
        current["ghost"] = pair_set + [p for p in current.get("ghost", []) if p not in pair_set]
        save_watchlists(current, db=db)

    ghost_scout = _run_ghost_quote_scout(
        db=db,
        signals=signals,
        chain=chain,
        quote_token=quote_token,
        max_positions=max_positions,
    )

    payload = {
        "source": SOURCE,
        "ts": _now(),
        "duration_sec": round(_now() - started, 3),
        "chain": chain,
        "wallet": wallet,
        "quote_token": quote_token.upper(),
        "stable_source": stable_symbol,
        "stable_quantity": stable_qty,
        "budget_usd": budget_usd,
        "effective_budget_usd": effective_budget,
        "signals": signals,
        "bus_actions": bus_actions,
        "ghost_scout": ghost_scout,
        "live_execution_enabled": False,
        "live_execution_note": "Signals are ghost/scheduler inputs. Real swaps remain controlled by existing live readiness and dry-run gates.",
    }
    db.set_json(SIGNAL_KEY, signals)
    db.set_json(LATEST_KEY, payload)
    db.set_json(PENDING_BUS_KEY, bus_actions)
    db.log_trade(
        wallet="ghost",
        chain=chain,
        symbol="ATF-STATIC",
        action="strategy_publish",
        status="published" if signals else "no_candidates",
        details={k: v for k, v in payload.items() if k != "signals"},
    )
    return payload


def latest_signals(max_age_sec: float = 1800.0) -> List[Dict[str, Any]]:
    db = get_db()
    rows = db.get_json(SIGNAL_KEY) or []
    if not isinstance(rows, list):
        return []
    cutoff = _now() - max(30.0, float(max_age_sec))
    fresh = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        if _float(row.get("ts")) < cutoff:
            continue
        fresh.append(row)
    return fresh


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Publish C0D3R/ATF static strategy signals into ghost trading.")
    parser.add_argument("--budget-usd", type=float, default=float(os.getenv("ATF_STATIC_BUDGET_USD", "20")))
    parser.add_argument("--max-positions", type=int, default=int(os.getenv("ATF_STATIC_MAX_POSITIONS", "3")))
    parser.add_argument("--chain", default=os.getenv("ATF_STATIC_CHAIN", "base"))
    parser.add_argument("--quote-token", default=os.getenv("ATF_STATIC_QUOTE_TOKEN", "USDC"))
    parser.add_argument("--slippage-bps", type=int, default=int(os.getenv("ATF_STATIC_SLIPPAGE_BPS", "100")))
    parser.add_argument("--no-probe-quotes", action="store_true")
    args = parser.parse_args(argv)
    payload = build_static_strategy_signals(
        budget_usd=args.budget_usd,
        max_positions=args.max_positions,
        chain=args.chain,
        quote_token=args.quote_token,
        slippage_bps=args.slippage_bps,
        probe_quotes=not args.no_probe_quotes,
    )
    print(json.dumps(payload, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
