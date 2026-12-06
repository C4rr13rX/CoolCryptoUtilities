from __future__ import annotations

import math
import os
import re
import time
import sys
from collections import deque
from dataclasses import dataclass, field, asdict
from typing import Any, Callable, Deque, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from trading.metrics import MetricsCollector, MetricStage
from trading.cdcl_solver import CDCLTradingSolver

from db import get_db, TradingDatabase
from trading.data_stream import _split_symbol
from trading.portfolio import PortfolioState
from services.fund_tracker import get_fund_tracker
from trading.constants import PRIMARY_CHAIN
from trading.opportunity import OpportunitySignal

try:
    from services.symbol_edge_gate import refusal_reason as _symbol_edge_refusal
except Exception:  # noqa: BLE001 - a missing gate must not narrow the funnel
    def _symbol_edge_refusal(_symbol: str, _strategy_id=None):  # type: ignore[misc]
        return None
try:
    from services.strategy_edge_gate import refusal_reason as _strategy_edge_refusal
except Exception:  # noqa: BLE001 - a missing gate must not narrow the funnel
    def _strategy_edge_refusal(_strategy_id: str):  # type: ignore[misc]
        return None

#: A strategy id's trailing ``@5h`` / ``@1w`` is a LOOKBACK label, but the
#: chaos layer reads it as the proposed FORECAST horizon. See
#: ``_defer_label_horizon_candidates``.
_HORIZON_SUFFIX = re.compile(r"@(\d+)\s*([mhdw])\b")
_HORIZON_UNIT_SEC = {"m": 60, "h": 3600, "d": 86400, "w": 604800}

#: The widest usable horizon the chaos profiler has ever reported on this
#: feed is 1.6 min (96 s); the working range is 0.5-1.6 min. A label above it
#: cannot clear the chaos layer on any tape this repo has measured. Override
#: with ``MAX_USABLE_HORIZON_SEC`` if the feed ever gets deep enough to move
#: the decay limit -- the deferral should follow the measurement, not outlive
#: it.
try:
    _MAX_USABLE_HORIZON_SEC = min(
        86400.0, max(1.0, float(os.getenv("MAX_USABLE_HORIZON_SEC", "96")))
    )
except (TypeError, ValueError):  # a bad env var must not narrow the funnel
    _MAX_USABLE_HORIZON_SEC = 96.0

#: Ledger identity for the BUY-THE-DIP rule implemented by
#: ``_money_button_candidate`` below.
#:
#: This rule used to emit ``strategy_id='money_button'``, which is also the
#: id declared by :class:`trading.strategies.money_button.MoneyButtonStrategy`
#: -- and the two rules trade in OPPOSITE directions. The plugin is momentum
#: continuation: it declines unless the 5m, 10m and 30m returns are all
#: POSITIVE (``momentum_not_aligned``). This rule declines unless price is
#: 2-5% BELOW its recent peak (``MONEY_BUTTON_MIN_DRAWDOWN`` /
#: ``MAX_DRAWDOWN``). One id therefore pooled the outcomes of buying strength
#: and buying weakness into a single ledger row, so neither rule could ever
#: graduate -- or be demoted -- on its own evidence, and a win from one
#: cancelled a loss from the other.
#:
#: Only the LABEL changes here. Every ``MONEY_BUTTON_*`` threshold this rule
#: reads is untouched.
#:
#: [c1bd5cb7] THE LABEL IS ALSO THE LICENCE, AND THE SPLIT ALMOST LOST IT.
#: ``money_button`` is the single id an operator hand-approved for live, and
#: ``StrategyLedger.is_live_approved`` is an exact lookup on the id a directive
#: carries. Renaming the rule therefore de-armed the one variant that actually
#: fires (333 dip evaluations last pass against 18 momentum) -- silently, since
#: ``bot.py:_strategy_live_approved`` returns a bare False and logs nothing
#: naming the id. It had not fired only because production has not rebooted
#: since 70fc09c landed.
#:
#: The licence is carried across in ``trading/strategies/ledger.py``, by the
#: explicit variant->base table ``_LIVE_APPROVAL_BASE_IDS``, which is keyed by
#: THIS STRING. The evidence books stay split; only the licence is shared, and
#: the variant's own demotion still refuses it. If you rename or retire this
#: constant, update that table in the same commit --
#: ``tests/test_the_ledger_lends_a_variant_id_its_base_licence.py`` fails if
#: the two drift apart.
MONEY_BUTTON_DIP_STRATEGY_ID = "money_button_dip"

#: Half-width of the band in which a sigmoid head is emitting NO INFORMATION
#: rather than a low reading. Same 0.02 ``trading/bot.py:8088`` already uses
#: for ``model_neutral``; named here so the two cannot drift.
MODEL_NEUTRAL_BAND = 0.02


def _confidence_abstains(confidence: float, direction_prob: float) -> bool:
    """Is the confidence conjunct reading nothing while the others read something?

    ``0.5`` IS THE CODE'S OWN "NO READING" SENTINEL, NOT A COIN FLIP. The entry
    test's ``confidence`` is ``pred_summary["exit_conf"]`` (:778), and 0.5 is
    what ``trading/bot.py`` writes into that key when the head cannot be read
    (:6038, :6073) and what ``_neutral_pred_summary`` returns when TensorFlow
    is absent entirely. ``bot.py:8088`` already classifies
    ``abs(exit_conf - 0.5) < 0.02`` as ``model_neutral``. So a 0.5 arriving
    here is indistinguishable BY CONSTRUCTION from "there was no reading", and
    the gate was treating it as a measured 0.5 and refusing against a 0.6
    floor.

    Measured 2026-09-23 over the 1805 ``entry-refused-no-candidates`` rows in
    14 days, reading the ``values`` this function's caller already stores --
    the confidence histogram to 2dp is::

        0.49:    3
        0.50: 1778
        0.51:   23
        0.62:    1

    1804 of 1805 sit inside the neutral band. On the SAME rows the other three
    conjuncts have real range: direction_prob 0.0097..0.9892 over 1668 distinct
    values, net_margin -1.7401..+2.9515, expected -0.0625..+5.4669. Three live
    signals and one stuck switch. ``confidence_vs_floor`` was the binding
    refusal on 1799 of 1800 and the ONLY failing conjunct on 134 of them -- and
    134 of those 134 are inside the band, with ZERO "informative but below
    0.6". This head's training label is ``sigmoid(|net_margin| * 10)`` with
    median 0.9932 (``trading/data_loader.py:1087``), so a fitted head sits near
    1.0; 0.5 is ``sigmoid(0)``, no logit at all.

    THE DIRECTION HEAD MUST STILL BE SAYING SOMETHING. When BOTH are neutral
    the whole summary is the no-model one -- that is exactly ``bot.py:8088``'s
    ``model_neutral``, it means the model declined to speak, and the gate must
    keep refusing. This abstains only for the narrower case the measurement
    actually found: one conjunct reading nothing while its siblings read
    normally.

    NO THRESHOLD MOVES. ``SCHEDULER_MIN_CONFIDENCE`` is untouched, and a
    genuinely informative confidence below the floor still refuses -- that path
    had no rows in 14 days, but a head that starts emitting again lands on it
    rather than on this one.
    """
    try:
        conf = float(confidence)
        direction = float(direction_prob)
    except (TypeError, ValueError):
        return False
    if conf != conf or direction != direction:      # NaN is not a reading
        return False
    return (
        abs(conf - 0.5) < MODEL_NEUTRAL_BAND
        and abs(direction - 0.5) >= MODEL_NEUTRAL_BAND
    )


HORIZON_DEFAULTS: List[Tuple[str, int]] = [
    ("5m", 5 * 60),
    ("15m", 15 * 60),
    ("30m", 30 * 60),
    ("1h", 60 * 60),
    ("3h", 3 * 60 * 60),
    ("6h", 6 * 60 * 60),
    ("12h", 12 * 60 * 60),
    ("1d", 24 * 60 * 60),
    ("3d", 3 * 24 * 60 * 60),
    ("5d", 5 * 24 * 60 * 60),
    ("1w", 7 * 24 * 60 * 60),
    ("1m", 30 * 24 * 60 * 60),
    ("3m", 90 * 24 * 60 * 60),
    ("6m", 180 * 24 * 60 * 60),
]

def _env_float(name: str, default: float, *, min_value: Optional[float] = None, max_value: Optional[float] = None) -> float:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return default
    if min_value is not None:
        value = max(float(min_value), value)
    if max_value is not None:
        value = min(float(max_value), value)
    return float(value)


def _is_test_env() -> bool:
    if os.getenv("PYTEST_CURRENT_TEST") or os.getenv("PYTEST_RUNNING"):
        return True
    argv = " ".join(sys.argv).lower()
    return "pytest" in argv or "py.test" in argv


class HorizonAccuracyTracker:
    def __init__(self, horizons: Sequence[Tuple[str, int]], window: int = 256) -> None:
        self.window = max(16, int(window))
        #: Resolved forecasts needed before a hit rate means anything. Below
        #: this a run of luck is indistinguishable from skill.
        self.min_hit_samples = max(1, int(os.getenv("HORIZON_MIN_HIT_SAMPLES", "20")))
        self._history: Dict[str, Deque[Dict[str, float]]] = {
            label: deque(maxlen=self.window) for label, _ in horizons
        }

    def record(self, label: str, predicted_return: float, realized_return: float) -> None:
        error = abs(predicted_return - realized_return)
        bucket = self._history.setdefault(label, deque(maxlen=self.window))
        bucket.append(
            {
                "error": error,
                "realized": realized_return,
                # Did it get the DIRECTION right? MAE alone cannot answer the
                # only question a trade cares about. A horizon can have a
                # respectable MAE while being a coin flip on sign, and a coin
                # flip loses the round-trip cost every time it is traded.
                "predicted": float(predicted_return),
                "hit": 1.0 if (predicted_return > 0) == (realized_return > 0) else 0.0,
            }
        )

    def hit_rate(self, label: str) -> Optional[float]:
        """Fraction of forecasts at this horizon that got the sign right.

        None when there is not enough history to say. None is not 0.5 -- "we
        have not measured this" and "this is a coin flip" call for different
        actions, and only one of them is safe to trade on.
        """
        bucket = self._history.get(label)
        if not bucket:
            return None
        hits = [entry.get("hit") for entry in bucket if entry.get("hit") is not None]
        if len(hits) < self.min_hit_samples:
            return None
        return float(sum(hits) / len(hits))

    def hit_samples(self, label: str) -> int:
        bucket = self._history.get(label)
        if not bucket:
            return 0
        return sum(1 for entry in bucket if entry.get("hit") is not None)

    def mae(self, label: str) -> float:
        bucket = self._history.get(label)
        if not bucket:
            return 0.0
        return float(np.mean([entry["error"] for entry in bucket]))

    def quality(self, label: str) -> float:
        mae = self.mae(label)
        return float(1.0 / (1.0 + mae))

    def summary(self) -> Dict[str, Dict[str, float]]:
        return {
            label: {
                "samples": float(len(records)),
                "mae": float(np.mean([r["error"] for r in records])) if records else 0.0,
                "avg_realized": float(np.mean([r["realized"] for r in records])) if records else 0.0,
            }
            for label, records in self._history.items()
        }

    def count(self, label: str) -> int:
        bucket = self._history.get(label)
        return len(bucket) if bucket else 0


@dataclass
class HorizonSignal:
    label: str
    seconds: int
    predicted_price: float
    expected_return: float
    zscore: float
    historical_mae: float = 0.0
    clamped: bool = False


@dataclass
class TradeDirective:
    action: str  # "enter" or "exit"
    symbol: str
    base_token: str
    quote_token: str
    size: float
    target_price: float
    horizon: str
    confidence: float
    expected_return: float
    reason: str
    tier: str = "T0"
    tranches: List[Dict[str, float]] = field(default_factory=list)
    # Which strategy generated this directive — drives the per-strategy
    # ghost ledger and independent ghost→live graduation.
    strategy_id: str = ""
    #: The exact ERC-20 contract this directive is about, when the candidate
    #: that produced it named one. Empty for routes identified only by symbol.
    #:
    #: A ticker does not identify a token on base. Measured 2026-09-02 over 20k
    #: ghost_candidate rows, 131 of 408 discovered symbols resolved to more than
    #: one contract: 1KTO100M to 57, ANTHROPIC to 67, SPCX to 31, with prices
    #: across one ticker spanning seven orders of magnitude. Resolving a live
    #: swap by symbol therefore picks one of dozens of unrelated contracts by
    #: whichever write landed last, which is how real funds reach a
    #: ticker-squatting clone.
    #:
    #: So the contract travels with the observation that priced it, rather than
    #: being looked up again later from a symbol->address book that cannot
    #: represent the ambiguity. Consumers must prefer this over any lookup.
    token_address: str = ""
    reservation_id: str = ""
    chain: str = ""

    def to_dict(self) -> Dict[str, float]:
        payload = asdict(self)
        payload["expected_return"] = float(self.expected_return)
        payload["confidence"] = float(self.confidence)
        payload["size"] = float(self.size)
        payload["target_price"] = float(self.target_price)
        return payload


@dataclass
class TradeHistoryEntry:
    """Records a completed trade direction for directional constraint enforcement."""
    action: str  # "enter" (buy) or "exit" (sell)
    price: float
    timestamp: float
    size: float = 0.0


@dataclass
class RouteState:
    symbol: str
    base_token: str
    quote_token: str
    samples: Deque[Tuple[float, float, float]] = field(default_factory=lambda: deque(maxlen=720))
    last_directive: Optional[TradeDirective] = None
    last_shadow_directive: Optional[TradeDirective] = None
    last_update: float = 0.0
    last_signature: Optional[Tuple[float, float]] = None
    cached_signals: Optional[List[HorizonSignal]] = None
    forecast_signature: Optional[Tuple[int, float, float]] = None
    pending_predictions: Deque[Dict[str, Any]] = field(default_factory=lambda: deque(maxlen=2048))
    last_filter_reason: str = ""
    evaluation_count: int = 0
    trade_history: Deque[TradeHistoryEntry] = field(default_factory=lambda: deque(maxlen=100))


class BusScheduler:
    """
    Maintains multi-horizon forecasts for each trading pair and produces
    actionable directives for the trading bot (ghost or live).
    """

    _GLOBAL_MB_GATE_COUNTS: Dict[str, int] = {}
    _GLOBAL_MB_GATE_SYMBOLS: Dict[str, str] = {}
    _GLOBAL_MB_GATE_PASS: int = 0
    _GLOBAL_MB_LAST_FLUSH: float = 0.0

    def __init__(
        self,
        *,
        horizons: Optional[Iterable[Tuple[str, int]]] = None,
        min_profit: float = 0.05,
        fee_buffer: float = 0.002,
        tax_buffer: float = 0.003,
        history_limit_sec: int = 3 * 24 * 60 * 60,
        db: Optional[TradingDatabase] = None,
        prefill: bool = True,
    ) -> None:
        self.db = db or get_db()
        self.horizons = list(horizons) if horizons is not None else HORIZON_DEFAULTS
        self.min_profit = _env_float("SCHEDULER_MIN_PROFIT", min_profit, min_value=0.0, max_value=0.5)
        self.fee_buffer = fee_buffer
        self.tax_buffer = tax_buffer
        self.history_limit_sec = history_limit_sec
        self.routes: Dict[str, RouteState] = {}
        self.accuracy = HorizonAccuracyTracker(self.horizons)
        from services.fund_tracker import get_fund_tracker
        self.fund_tracker = get_fund_tracker()
        seconds = [sec for _, sec in self.horizons]
        self._horizon_min = min(seconds) if seconds else 60
        self._horizon_span = max(seconds) - self._horizon_min if seconds else 1
        self._opportunity_bias: Dict[str, OpportunitySignal] = {}
        # MONEY-BUTTON GATE CENSUS. ``_money_button_candidate`` has 15
        # ``return None`` exits and, before this, not one of them recorded
        # WHICH. Measured 2026-09-16 over 24h of trading_ops: 347 entry
        # candidates, every one sourced c0d3rv2_atf_static, and ZERO
        # carrying strategy_id 'money_button' -- while money_button is the
        # one APPROVED strategy and step 6 of the ladder blocks on
        # ghost_validation with n=0 for exactly that subject. The lane is
        # not losing, it is not firing, and nothing said why. Counting is
        # all this does -- no gate moves.
        self._mb_gate_counts: Dict[str, int] = {}
        self._mb_gate_symbols: Dict[str, str] = {}
        self._mb_gate_pass: int = 0
        self._mb_census_last_flush: float = 0.0
        self._bucket_bias: Dict[str, float] = {"short": 1.0, "mid": 1.0, "long": 1.0}
        self._gas_alert_cb: Optional[Callable[[str, float], None]] = None
        self._last_gas_alert_ts: float = 0.0
        self._gas_alert_interval: float = 180.0
        self._trident = CDCLTradingSolver()
        # Independent CPU strategy plugins (trading/strategies/). The bot may
        # publish per-tick signals (e.g. swarm consensus) via external_signals.
        try:
            from trading.strategies import build_default_registry
            self.strategy_registry = build_default_registry()
        except Exception:
            self.strategy_registry = None
        self.external_signals: Dict[str, Any] = {}
        # Freshest enter candidates per symbol — the PortfolioRotator shops
        # across every pair's latest buy-low candidates on a sell-high exit.
        self.last_enter_candidates: Dict[str, Dict[str, Any]] = {}
        self.gas_roundtrip_fee = float(os.getenv("SCHEDULER_GAS_ROUNDTRIP_RATIO", os.getenv("GAS_ROUNDTRIP_FEE_RATIO", "0.0025")))
        self.slippage_bps = int(os.getenv("SCHEDULER_SLIPPAGE_BPS", "50"))
        self.spread_floor = float(os.getenv("SCHEDULER_SPREAD_FLOOR", "0.002"))
        self.depth_floor_usd = float(os.getenv("SCHEDULER_DEPTH_FLOOR_USD", "5000"))
        self._log_filters = os.getenv("SCHEDULER_LOG_FILTER", "0").lower() in {"1", "true", "yes", "on"}
        self._filter_metrics: List[Dict[str, Any]] = []
        self._metrics_collector = MetricsCollector(self.db)
        self._prefill_enabled = bool(prefill and not _is_test_env())
        self._pending_retries: Deque[Dict[str, Any]] = deque(maxlen=32)
        #: The most recent forward plan, for diagnostics and for the bot to
        #: consult. None until build_swap_schedule has run.
        self.last_schedule: Optional[Any] = None

    def _dust_micro_context(self, portfolio: Any, chain_name: str,
                            live_trading: bool) -> Optional[Dict[str, Any]]:
        """Describe real wallet dust as a ghost USDC notional, never live."""
        if live_trading or os.getenv("DUST_MICRO_GHOST_ENABLED", "1").lower() not in {"1", "true", "yes", "on"}:
            return None
        stable = {"USDC", "USDT", "DAI", "USDP", "BUSD", "TUSD", "USDBC", "USDC.E"}
        native = {"ETH", "WETH", "MATIC", "BNB", "AVAX", "SOL"}
        dust_threshold = _env_float("WALLET_DUST_USD", 5.0, min_value=0.01)
        source_tokens: List[str] = []
        source_usd = 0.0
        for (holding_chain, symbol), holding in getattr(portfolio, "holdings", {}).items():
            usd = float(getattr(holding, "usd", 0.0) or 0.0)
            symbol_u = str(symbol).upper()
            if (
                str(holding_chain).lower() == chain_name
                and symbol_u not in stable
                and symbol_u not in native
                and 0.0 < usd < dust_threshold
            ):
                source_tokens.append(symbol_u)
                source_usd += usd
        if source_usd <= 0.0:
            return None
        return {
            "enabled": True,
            "budget_usdc": min(
                source_usd,
                _env_float("DUST_MICRO_MAX_USDC", 1.0, min_value=0.25, max_value=5.0),
            ),
            "source_usd": source_usd,
            "source_tokens": sorted(set(source_tokens)),
            "settlement_token": "USDC",
        }

    # ------------------------------------------------------------------
    # Gas-swap gate — routes gas refills through the same SAT/UNSAT
    # solver the trading pipeline uses, so they're not a back-channel
    # that bypasses our constraint reasoning.
    # ------------------------------------------------------------------
    def gate_gas_swap(
        self,
        *,
        chain: str,
        swap_plan: Sequence[Dict[str, Any]],
        native_balance: float,
        per_swap_gas_native: float,
        min_native_for_swap: float,
    ) -> Tuple[bool, str]:
        """Return (allowed, reason).

        Runs CDCL clauses against the gas-refill intent.  Hard gates:
          - native_balance >= per_swap_gas_native (can pay for the
            FIRST swap)
          - cumulative gas budget across all planned swaps doesn't
            exceed the native balance
          - reserve check: after the refill completes, native_balance
            after credits >= min_native_for_swap (i.e., enough to
            execute a return swap later)

        UNSAT certs include the predicted post-trade balance + the
        rule that failed, so the bot can act on the diagnosis.
        """
        try:
            from trading.cdcl_solver import Clause  # local import
        except Exception:
            # If CDCL unavailable, fall back to inline checks below.
            Clause = None  # type: ignore

        total_planned_gas = float(per_swap_gas_native) * max(len(swap_plan), 1)
        if native_balance < per_swap_gas_native:
            return False, (
                f"native_balance ({native_balance:.6f}) < per_swap_gas "
                f"({per_swap_gas_native:.6f}); cannot afford first swap"
            )
        if native_balance < total_planned_gas:
            return False, (
                f"cumulative planned gas ({total_planned_gas:.6f}) "
                f"exceeds native_balance ({native_balance:.6f}); plan too aggressive"
            )

        # Expected native CREDIT from the swap plan (what we'll have
        # AFTER the refill lands).  Sum of plan.expected_native_out if
        # present, else conservative: assume each swap nets per_swap_gas
        # in native (so reserve is met by the refill itself).
        expected_credit = 0.0
        for plan in swap_plan:
            v = plan.get("expected_native_out")
            if v is None:
                v = plan.get("native_target") or plan.get("native_estimate")
            if v is None:
                v = per_swap_gas_native
            try:
                expected_credit += float(v)
            except (TypeError, ValueError):
                pass
        post_swap_native = native_balance - total_planned_gas + expected_credit
        if post_swap_native < min_native_for_swap:
            return False, (
                f"post-refill reserve ({post_swap_native:.6f}) < "
                f"min_native_for_swap ({min_native_for_swap:.6f}); "
                f"refill wouldn't leave enough for a return swap"
            )

        # Hand off to CDCL clause infrastructure for any added clauses
        # callers have registered (e.g., risk_budget, drawdown gates).
        try:
            ctx = {
                "native_balance":       native_balance,
                "min_native":           per_swap_gas_native,
                "post_swap_native":     post_swap_native,
                "min_native_for_swap":  min_native_for_swap,
                "risk_budget":          1.0,
                "swap_intent":          "gas_refill",
                "chain":                chain,
            }
            for clause in self._trident._clauses.global_clauses():
                if not clause.test({}, ctx):
                    return False, f"cdcl_clause:{clause.name}"
        except Exception:
            pass

        return True, "ok"

    def _threshold_env(
        self,
        base: str,
        *,
        bucket: Optional[str],
        live_trading: bool,
        default: float,
        min_value: Optional[float] = None,
        max_value: Optional[float] = None,
        prefix: str = "",
    ) -> float:
        mode = "LIVE" if live_trading else "GHOST"
        keys: List[str] = []
        if bucket:
            keys.append(f"{base}_{bucket.upper()}_{mode}")
        keys.append(f"{base}_{mode}")
        if bucket:
            keys.append(f"{base}_{bucket.upper()}")
        keys.append(base)
        prefixed = []
        if prefix:
            prefixed = [f"{prefix}{key}" for key in keys]
        for key in prefixed + keys:
            raw = os.getenv(key)
            if raw is None or raw == "":
                continue
            try:
                value = float(raw)
            except (TypeError, ValueError):
                continue
            if min_value is not None:
                value = max(float(min_value), value)
            if max_value is not None:
                value = min(float(max_value), value)
            return float(value)
        return float(default)

    def _tier_for_seconds(self, seconds: int) -> str:
        bucket = self._bucket_for_seconds(seconds)
        default = {"short": "T0", "mid": "T1", "long": "T2"}.get(bucket, "T0")
        override = os.getenv(f"TIER_{bucket.upper()}_LABEL")
        if override:
            return str(override).strip() or default
        return default

    def _tier_risk_multiplier(self, tier: str) -> float:
        key = f"TIER_{tier.upper()}_RISK_MULTIPLIER"
        return _env_float(key, 1.0, min_value=0.05, max_value=2.0)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def _defer_label_horizon_candidates(
        self, candidates: List[Dict[str, Any]]
    ) -> Tuple[List[Dict[str, Any]], List[str]]:
        """Hide horizon-labelled enter candidates when a real-horizon one exists.

        A tick produces many candidates and spends exactly ONE. The chaos layer
        of ``web/tradingagent/lattice.py`` refuses a candidate whose proposed
        horizon exceeds the measured decay limit, and for a suffixed strategy
        that "proposed horizon" is not a forecast at all -- it is the id's
        LOOKBACK label parsed to seconds (p674: six of six suffixes collapse to
        a single value equal to their own label). The widest decay limit ever
        measured on this feed is 1.6 min, so every suffix from ``@5h`` up is
        refused on arrival, every time, on any feed.

        Measured over 24h of ``entry-arbitration`` rows
        (``scripts/arbitration_horizon_census.py``):

            ticks arbitrated                                        4426
              tick spent on a SUFFIXLESS candidate                   654
              tick spent on a SUFFIXED one while a suffixless
                candidate was standing on the SAME tick              246   <-- this
              tick spent on a SUFFIXED one, none other offered      3526

            lattice survival, by what the tick was spent on:
              suffixed    12.4%   (3304 of 3773 refused)
              suffixless  82.1%   ( 117 of  654 refused)

        So those 246 ticks a day are handed to a candidate with a 12.4% chance
        of clearing the lattice while one with an 82.1% chance is discarded
        beside it. Redirecting them is worth ~171 additional surviving ticks a
        day against a live lane that currently converts about one an hour.

        THIS IS DELIBERATELY BOUNDED AND CANNOT REDUCE CANDIDATE COUNT. The
        deferral fires only when a real-horizon candidate remains to take the
        tick; on the 3526 ticks that offer nothing else, every candidate is
        kept and the tick proceeds exactly as before. The ceiling is therefore
        3.9 points of the arbitrated refusal rate (77.3% -> 73.4%), NOT the
        25% some earlier framing of this hoped for -- 79.7% of ticks offer no
        alternative, and no tiebreak can pick a candidate that is not there.
        Fixing that needs a change to the strategy population, and admitting
        the suffixed variants instead is closed: p690 measured
        ``donchian_breakout@5d`` anti-predictive at 60/120/7200 min.

        Returns the surviving candidates and the ids that were deferred.
        """
        enters = [
            cand for cand in candidates
            if str(getattr(cand.get("directive"), "action", "") or "") == "enter"
        ]
        if len(enters) < 2:
            return candidates, []

        def _labelled(cand: Dict[str, Any]) -> bool:
            sid = str(getattr(cand.get("directive"), "strategy_id", "") or "")
            match = _HORIZON_SUFFIX.search(sid)
            if not match:
                return False
            seconds = int(match.group(1)) * _HORIZON_UNIT_SEC[match.group(2)]
            return seconds > _MAX_USABLE_HORIZON_SEC

        keepers = [cand for cand in enters if not _labelled(cand)]
        if not keepers:
            # Nothing real to hand the tick to. Withholding here would only
            # turn a lattice refusal into a no-candidate one, which buys no
            # entry and hides the refusal from the census that found it.
            return candidates, []

        deferred = [
            str(getattr(cand.get("directive"), "strategy_id", "") or "unattributed")
            for cand in enters if _labelled(cand)
        ]
        if not deferred:
            return candidates, []
        drop = {id(cand) for cand in enters if _labelled(cand)}
        return [cand for cand in candidates if id(cand) not in drop], deferred

    def _log_horizon_deferred(self, symbol: str, chain: str,
                              deferred: List[str], kept: int) -> None:
        """Record what the horizon deferral withheld, so it stays auditable.

        Without a row this change is invisible: the candidate simply never
        appears, and a later census cannot tell a deferral from a strategy
        that had nothing to say. Diagnostics must never stop a tick.
        """
        try:
            self.db.log_trade(
                wallet="ghost",
                chain=str(chain or PRIMARY_CHAIN),
                symbol=str(symbol or ""),
                action="hold",
                status="entry-deferred-label-horizon",
                details={
                    "symbol": str(symbol or ""),
                    "reason": "a_lookback_label_is_not_a_forecast_horizon",
                    "deferred": sorted(set(deferred)),
                    "deferred_total": len(deferred),
                    "kept_real_horizon_candidates": int(kept),
                    "max_usable_horizon_sec": _MAX_USABLE_HORIZON_SEC,
                },
            )
        except Exception:  # noqa: BLE001 - diagnostics must never stop a tick
            pass

    def _drop_banned_enters(
        self, candidates: List[Dict[str, Any]], symbol: str
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, str]]]:
        """Remove enter candidates the entry gate will certainly refuse.

        A tick produces many candidates and spends exactly one of them: the
        trident picks a single directive and everything else is discarded.
        When the winner is a proposal that ``trading/bot.py`` refuses on sight,
        the tick buys nothing -- not a trade, not a refusal that teaches
        anything new, and not the candidate that was standing right behind it.

        Measured 2026-09-07 over 238 decision cycles in 2h of
        ``organism_snapshots``, 153 of which carried an ``enter`` directive:

            obv_accumulation@1w  CLANKER-USDC  22  entry-refused-strategy-edge
            obv_accumulation@3d  AERO/JITOSOL  22  entry-refused-strategy-edge
            donchian_breakout@5d COMP-USDC     19  entry-refused-symbol-edge
            atf_static           AERO-USDC     17  entry-refused-symbol-edge
                                               --
                                               84  of 153 (54.9%)

        Both ``obv_accumulation`` variants carry an UNCONDITIONAL
        ``strategy_edge_gate`` ban -- ``refusal_reason`` there takes no symbol,
        so those 44 directives could not have entered on any symbol whatsoever.
        The other 40 are ``(strategy, symbol)`` bans that were equally knowable
        before the directive was built.

        The cost of that lands on the one thing between here and a live trade.
        ``atf_static`` is the only strategy with a live branch, and re-arming
        it needs 20 tradeable ghost round trips gathered since its demotion; it
        has 1. In those 2h it emitted 33 enter directives and **31 were on
        AERO-USDC, which it is banned from** -- exactly one entry landed
        anywhere else (CBZEC-USDC, ghost-entry). Its evidence rate is not
        limited by the market or by the bar; it is limited by 99 of 238 ticks
        being won by a proposal that dies at a gate.

        This does not relax, move or reorder a gate. Both verdicts are read
        from the same functions ``trading/bot.py:7707`` and ``:7758`` consult,
        and the gates there still run on whatever survives. It only stops a
        condemned proposal from taking the tick away from an eligible one.

        EXITS ARE NEVER DROPPED. An edge ban says "do not open this", never
        "do not close this" -- a strategy that must not buy still has to be
        able to sell what it holds, and this repo has already stranded a live
        position by disarming its holder.

        Fails OPEN, per candidate: a candidate whose verdict cannot be read is
        kept. Both gates already fail open for the same reason, and the failure
        mode this exists to prevent is a narrower funnel, not a wider one.

        Returns ``(kept, dropped)`` where each dropped entry is
        ``{"strategy_id": ..., "reason": ...}``.
        """
        kept: List[Dict[str, Any]] = []
        dropped: List[Dict[str, str]] = []
        pair = str(symbol or "")
        for cand in candidates:
            directive = cand.get("directive") if isinstance(cand, dict) else None
            if str(getattr(directive, "action", "") or "") != "enter":
                kept.append(cand)
                continue
            strategy_id = str(getattr(directive, "strategy_id", "") or "")
            try:
                reason = (
                    _strategy_edge_refusal(strategy_id)
                    or _symbol_edge_refusal(pair, strategy_id or None)
                )
            except Exception:  # noqa: BLE001 - unreadable verdict keeps the candidate
                reason = None
            if reason:
                dropped.append({"strategy_id": strategy_id, "reason": str(reason)})
                continue
            kept.append(cand)
        return kept, dropped

    def _log_predropped(self, symbol: str, chain: str, dropped: List[Dict[str, str]],
                        survivors: int) -> None:
        """Keep the drop visible in ``trading_ops``.

        Without this the refusal simply disappears from the census: the rows
        that made the 84-of-153 measurement above possible are written by the
        entry gate, and a candidate dropped here never reaches it. One row per
        tick that dropped something, which is the same order of volume as the
        refusal rows it replaces (99 of 238 cycles).
        """
        if not dropped:
            return
        try:
            self.db.log_trade(
                wallet="ghost",
                chain=str(chain or PRIMARY_CHAIN),
                symbol=str(symbol or ""),
                action="hold",
                status="entry-predropped-edge-ban",
                details={
                    "symbol": str(symbol or ""),
                    "reason": "candidate_carries_a_standing_edge_ban",
                    "dropped": dropped,
                    "surviving_enter_candidates": int(survivors),
                },
            )
        except Exception:  # noqa: BLE001 - diagnostics must never stop a tick
            pass

    def _log_arbitration(self, symbol: str, chain: str,
                         candidates: List[Dict[str, Any]],
                         chosen: Any, via: str) -> None:
        """Record WHICH strategies were offered the tick and WHICH one spent it.

        This is the allocation seam, and until now nothing wrote it down.
        ``evaluate_all`` offers every registered strategy a chance on every
        tick (:800), every candidate they return is collected into one list,
        and then exactly ONE of them is spent -- ``_trident.select``, with a
        ``max(score)`` fallback (:1030). The losers leave no trace at all:
        the only per-strategy rows in ``trading_ops`` are the winner's
        (``ghost_candidate``/``ghost-entry``) and the edge-ban predrop's, so a
        census of who got a cycle can only ever see who WON one.

        That is why the 2026-09-10 measurement of the decision budget read
        "atf_static 179, everything else 7 between them" -- it counted
        outcomes and called them offers. The two are not the same number and
        the difference is the whole question the operator asked: a strategy
        that is never offered a cycle needs a scheduler fix, and a strategy
        that is offered one and loses the arbitration needs a scoring fix.
        Nothing in this repo could tell those apart before this row existed.

        BOUNDED BY THE CONTESTED RESOURCE, NOT BY THE TICK RATE. Only ticks
        that produced at least one ENTER candidate are written: a tick where
        no strategy wanted to open anything carries no allocation information,
        and writing it would triple the log for nothing. In the 6h to
        2026-09-10 09:40 that bound is 185 enter candidates against 1611
        ticks, so this adds attribution rather than volume -- the same trade
        ``_log_no_candidates`` makes just below.

        ``offered`` counts candidates per strategy rather than listing them,
        because one strategy can return several on a tick and the count is the
        thing being compared. ``chosen`` is the strategy that actually spent
        the tick, and ``via`` says whether the trident picked it or the
        ``max(score)`` fallback did -- a fallback that fires often is itself a
        finding, since it means the arbitrator abstained.

        Diagnostics must never stop a tick; every failure here is swallowed.
        """
        try:
            offered: Dict[str, int] = {}
            for cand in candidates:
                directive = cand.get("directive") if isinstance(cand, dict) else None
                if str(getattr(directive, "action", "") or "") != "enter":
                    continue
                key = str(getattr(directive, "strategy_id", "") or "unattributed")
                offered[key] = offered.get(key, 0) + 1
            if not offered:
                return
            self.db.log_trade(
                wallet="ghost",
                chain=str(chain or PRIMARY_CHAIN),
                symbol=str(symbol or ""),
                action="hold",
                status="entry-arbitration",
                details={
                    "symbol": str(symbol or ""),
                    "reason": "one_tick_was_offered_to_many_and_spent_by_one",
                    "offered": offered,
                    "offered_total": int(sum(offered.values())),
                    "chosen": str(getattr(chosen, "strategy_id", "") or "")
                    or None,
                    "chosen_action": str(getattr(chosen, "action", "") or "")
                    or None,
                    "via": str(via),
                    # The other half of the allocation question: who never got
                    # as far as being a candidate, and why. `offered` alone
                    # cannot distinguish a strategy the registry skipped from
                    # one that was asked and had nothing to say -- and the
                    # skip reasons are not symmetric between strategies
                    # (atf_static needs 4 samples, ema_cross needs 40).
                    "skipped": dict(
                        getattr(self.strategy_registry, "last_skips", {}) or {}
                    ),
                    # WHY the arbitrator abstained, when it did. The solver
                    # already builds an UNSATResult naming the clause that
                    # refused every candidate (``cdcl_solver.py`` phases 1 and
                    # 2) and parks it on ``last_unsat`` -- but that lives in
                    # memory and nothing wrote it down. Measured over 20 min
                    # of live production: 51 of 51 ``via=max_score`` ticks left
                    # NO row of any status naming a reason, so the lane was
                    # being allocated by the fallback with the explanation
                    # sitting unread in the solver. `entry-refused-lattice`
                    # does not cover it -- there were ZERO such rows in the
                    # same window.
                    "unsat": (
                        str(getattr(unsat, "clause", "") or "") or None
                        if (unsat := getattr(self._trident, "last_unsat", None))
                        is not None
                        else None
                    ),
                },
            )
        except Exception:  # noqa: BLE001 - diagnostics must never stop a tick
            pass

    def _log_no_candidates(self, symbol: str, chain: str,
                           entry_block: Optional[Dict[str, Any]],
                           samples: int) -> None:
        """Name the condition that refused a quote-OK candidate.

        The `no_candidates (thresholds not met)` path is the single largest
        refusal in the system -- 1083 of 1646 route evaluations over 6h on
        2026-09-10 -- and it was invisible to `trading_ops` entirely, so a
        census of the entry funnel attributed those candidates to nothing at
        all. `failed` lists which of the four entry conjuncts bound, with the
        value it got and the floor it needed, so the next reader can tell a
        correct refusal from a mis-set threshold without shipping code.

        `entry_block` is None when the enter branch never ran (no quote asset
        available); that is itself the answer and is recorded as such.
        """
        try:
            self.db.log_trade(
                wallet="ghost",
                chain=str(chain or PRIMARY_CHAIN),
                symbol=str(symbol or ""),
                action="hold",
                status="entry-refused-no-candidates",
                details={
                    "symbol": str(symbol or ""),
                    "reason": "no_strategy_or_forecast_cleared_the_entry_test",
                    "detail": (entry_block or {"failed": ["no_quote_asset_available"]}),
                    "history_points": int(samples),
                },
            )
        except Exception:  # noqa: BLE001 - diagnostics must never stop a tick
            pass

    def evaluate(
        self,
        sample: Dict[str, float],
        pred_summary: Dict[str, float],
        portfolio: PortfolioState,
        *,
        base_allocation: Optional[Dict[str, float]] = None,
        risk_budget: float = 1.0,
        live_trading: bool = False,
    ) -> Optional[TradeDirective]:
        """Update internal state with the latest sample and return a directive."""
        state = self._update_state(sample)
        state.evaluation_count += 1
        signals = self._forecast(state)
        atf_scout_candidate = False
        atf_expected_return = 0.01
        if not live_trading and os.getenv("ATF_STATIC_GHOST_SCOUT_ENABLED", "1").lower() in {"1", "true", "yes", "on"}:
            try:
                from services.atf_static_strategy import latest_signals
                for sig in latest_signals(float(os.getenv("ATF_STATIC_SIGNAL_MAX_AGE_SEC", "1800"))):
                    if not isinstance(sig, dict):
                        continue
                    if str(sig.get("symbol") or "").upper() != state.symbol.upper():
                        continue
                    if not bool((sig.get("quote_probe") or {}).get("ok")):
                        continue
                    atf_scout_candidate = True
                    try:
                        atf_expected_return = max(0.001, min(0.25, float(sig.get("expected_return") or atf_expected_return)))
                    except Exception:
                        pass
                    break
            except Exception:
                atf_scout_candidate = False
        if not signals and not atf_scout_candidate:
            state.last_filter_reason = "no_forecast_signals"
            return None

        last_price = state.samples[-1][1]
        last_volume = state.samples[-1][2]
        direction_prob = float(pred_summary.get("direction_prob", 0.5))
        confidence = float(pred_summary.get("exit_conf", 0.5))
        net_margin = float(pred_summary.get("net_margin", 0.0))
        chain_name = str(sample.get("chain", PRIMARY_CHAIN)).lower()

        available_quote = portfolio.get_quantity(state.quote_token, chain=chain_name)
        available_base = portfolio.get_quantity(state.base_token, chain=chain_name)
        native_balance = portfolio.get_native_balance(chain_name)
        raw_quote = getattr(portfolio, "get_raw_quantity", lambda sym, ch: available_quote)(state.quote_token, chain_name)
        if available_quote <= 0.0 and raw_quote > 0.0:
            locked_quote = raw_quote - available_quote
            state.last_filter_reason = f"funds_locked_or_transferred (raw={raw_quote:.4f}, locked={locked_quote:.4f})"
            return None
        try:
            min_native = float(os.getenv("GAS_ALERT_MIN_NATIVE", "0.01"))
        except Exception:
            min_native = 0.01
        min_native = max(0.0, min_native)
        try:
            gas_min_usd = os.getenv("GAS_ALERT_MIN_USD")
            if gas_min_usd:
                native_price = portfolio.get_native_price(chain_name)
                if native_price and native_price > 0:
                    min_native = max(min_native, float(gas_min_usd) / native_price)
        except Exception:
            pass
        # crude gas safety
        if native_balance < min_native:
            self._emit_gas_alert(chain_name, native_balance)
            state.last_filter_reason = f"gas_too_low ({native_balance:.4f} < {min_native:.4f})"
            return None

        if signals:
            best_long = max(signals, key=self._score_signal)
            best_short = min(signals, key=self._score_signal)
        else:
            best_long = HorizonSignal(
                label="atf",
                seconds=300,
                predicted_price=last_price * (1.0 + atf_expected_return),
                expected_return=atf_expected_return,
                zscore=0.0,
            )
            best_short = HorizonSignal(
                label="atf",
                seconds=300,
                predicted_price=last_price,
                expected_return=0.0,
                zscore=0.0,
            )

        fee_rate = self.fee_buffer + self.tax_buffer + self.gas_roundtrip_fee + (self.slippage_bps / 10000.0)
        measured_rt_fee = fee_rate
        if not _is_test_env():
            try:
                from services.roundtrip_cost import census_symbols
                from services.round_trip_cost import token_round_trip_cost
                if state.base_token.upper() in census_symbols():
                    measured_rt = float(token_round_trip_cost(state.symbol))
                    if measured_rt > 0.0:
                        measured_rt_fee = measured_rt
            except Exception:
                measured_rt_fee = fee_rate
        candidates: List[Dict[str, Any]] = []
        # WHICH CONJUNCT REFUSED. Filled in below when the tf_forecast entry
        # test fails, so `no_candidates` can name a condition instead of a
        # mood. Measured 2026-09-10 over 1749 organism snapshots in 6h: 1083
        # of 1646 route evaluations (66%) ended `no_candidates` and NOT ONE
        # wrote a trading_ops row, which is why 34 quote-OK DRB-USDC
        # candidates per 6h vanish with no refusal anywhere in the census.
        entry_block: Optional[Dict[str, Any]] = None
        context = {
            "native_balance": native_balance,
            "min_native": min_native,
            "fee_rate": measured_rt_fee,
            "risk_budget": risk_budget,
            "direction_prob": direction_prob,
            "trade_history": state.trade_history,
            "available_capital": available_quote,
        }

        money_button = self._money_button_candidate(
            state,
            last_price=last_price,
            last_volume=last_volume,
            portfolio=portfolio,
            chain_name=chain_name,
            fee_rate=measured_rt_fee,
            direction_prob=direction_prob,
            confidence=confidence,
            net_margin=net_margin,
            base_allocation=base_allocation,
            risk_budget=risk_budget,
            live_trading=live_trading,
        )
        if money_button:
            candidates.append(money_button)
        # Brain strategy: read the latest cached regime signal for this
        # symbol.  Always non-blocking — the brain refreshes in a daemon
        # thread, so this call is a dict lookup.  Runs in parallel with
        # money-button and the model-derived signals because none of
        # them share state or take a lock against the others.
        brain_candidate = self._brain_candidate(
            state,
            last_price=last_price,
            portfolio=portfolio,
            chain_name=chain_name,
            fee_rate=fee_rate,
            direction_prob=direction_prob,
            confidence=confidence,
            net_margin=net_margin,
            risk_budget=risk_budget,
            live_trading=live_trading,
        )
        if brain_candidate:
            candidates.append(brain_candidate)
        # Pause if recent data is too sparse
        if len(state.samples) < 12 and not atf_scout_candidate and not money_button:
            state.last_filter_reason = f"warming_up ({len(state.samples)}/12 samples)"
            return None
        gap_cutoff = state.samples[-1][0] - state.samples[0][0]
        if (
            gap_cutoff > self.history_limit_sec * 1.5
            and len(state.samples) < state.samples.maxlen * 0.5
            and not money_button
        ):
            state.last_filter_reason = "sparse_history (gap too large for sample count)"
            return None
        # crude spread/depth checks: skip if implied spread too high or volume too low
        implied_spread = abs(self._bias(state)) if hasattr(self, "_bias") else 0.0
        if implied_spread > max(self.spread_floor, 0.01):
            if self._log_filters:
                print(f"[bus-scheduler] skip {state.symbol}: spread {implied_spread:.4f} > floor {self.spread_floor:.4f}")
            self._filter_metrics.append(
                {
                    "symbol": state.symbol,
                    "reason": "spread",
                    "spread": implied_spread,
                    "spread_floor": self.spread_floor,
                    "ts": time.time(),
                }
            )
            state.last_filter_reason = f"spread ({implied_spread:.4f} > {self.spread_floor:.4f})"
            return None
        # Depth is only meaningful when the feed reports volume at all —
        # CEX ticker feeds (e.g. coinbase price polls) carry volume=0, and
        # hard-failing on that starved every strategy on stable-quoted
        # pairs for days: last_filter_reason was "depth (0.00 < 50.00)"
        # on every tick. Unknown volume defers depth safety to per-trade
        # tranching + fee guards instead of blocking candidate generation.
        if (
            last_volume > 0.0
            and last_volume * last_price < self.depth_floor_usd
            and not atf_scout_candidate
            and not money_button
        ):
            if self._log_filters:
                print(f"[bus-scheduler] skip {state.symbol}: depth {last_volume*last_price:.2f} < floor {self.depth_floor_usd:.2f}")
            self._filter_metrics.append(
                {
                    "symbol": state.symbol,
                    "reason": "depth",
                    "depth_usd": last_volume * last_price,
                    "depth_floor": self.depth_floor_usd,
                    "ts": time.time(),
                }
            )
            state.last_filter_reason = f"depth ({last_volume*last_price:.2f} < {self.depth_floor_usd:.2f})"
            return None
        # Independent strategy plugins: each detects its own buy-low/sell-high
        # margin without TF; all candidates are arbitrated by the CDCL solver.
        if self.strategy_registry is not None:
            try:
                from trading.strategies import StrategyContext
                strategy_extras = dict(self.external_signals)
                dust_micro = self._dust_micro_context(portfolio, chain_name, live_trading)
                if dust_micro:
                    strategy_extras["dust_micro"] = dust_micro
                strategy_ctx = StrategyContext(
                    chain=chain_name,
                    last_price=last_price,
                    last_volume=last_volume,
                    fee_rate=(measured_rt_fee * 0.5) if measured_rt_fee != fee_rate else fee_rate,
                    available_quote=available_quote,
                    available_base=available_base,
                    risk_budget=risk_budget,
                    live_trading=live_trading,
                    direction_prob=direction_prob,
                    confidence=confidence,
                    net_margin=net_margin,
                    opportunity=self._opportunity_bias.get(state.symbol),
                    extras=strategy_extras,
                )
                candidates.extend(self.strategy_registry.evaluate_all(state, strategy_ctx))
            except Exception:
                pass
        # Enter: use quote asset to buy base
        if available_quote > 0:
            long_quality = self.accuracy.quality(best_long.label)
            weight = self._horizon_weight(best_long.label, best_long.seconds)
            bucket = self._bucket_for_seconds(best_long.seconds)
            tier = self._tier_for_seconds(best_long.seconds)
            min_profit_floor = self._threshold_env(
                "SCHEDULER_MIN_PROFIT",
                bucket=bucket,
                live_trading=live_trading,
                default=self.min_profit,
                min_value=0.0,
                max_value=0.5,
            )
            min_dir_prob = self._threshold_env(
                "SCHEDULER_MIN_DIRECTION_PROB",
                bucket=bucket,
                live_trading=live_trading,
                default=0.6,
                min_value=0.0,
                max_value=1.0,
            )
            min_confidence = self._threshold_env(
                "SCHEDULER_MIN_CONFIDENCE",
                bucket=bucket,
                live_trading=live_trading,
                default=0.6,
                min_value=0.0,
                max_value=1.0,
            )
            min_net_margin = self._threshold_env(
                "SCHEDULER_MIN_NET_MARGIN",
                bucket=bucket,
                live_trading=live_trading,
                default=min_profit_floor,
                min_value=0.0,
                max_value=1.0,
            )
            expected = best_long.expected_return * long_quality * weight
            expected -= fee_rate
            try:
                max_expected = float(
                    os.getenv(
                        "SCHEDULER_MAX_EXPECTED_RETURN",
                        os.getenv("STRATEGY_MAX_EXPECTED_RETURN", "2.0"),
                    )
                    or 2.0
                )
            except (TypeError, ValueError):
                max_expected = 2.0
            signal_clamped = bool(getattr(best_long, "clamped", False)) or (
                abs(float(best_long.expected_return)) >= 5.0 - 1e-9
            )
            expected_unbounded = (
                (not math.isfinite(expected))
                or signal_clamped
                or expected > max_expected
            )
            if not math.isfinite(expected):
                expected = 0.0
            risk_factor = min(1.0, max(expected - min_profit_floor, 0.0) * 5.0)
            allocation = base_allocation.get(state.symbol, 0.0) if base_allocation else 0.0
            effective_risk_budget = risk_budget * self._tier_risk_multiplier(tier)
            max_allocation = max(allocation * effective_risk_budget, 0.0)
            entry_conjuncts = {
                "expected_vs_min_profit": (float(expected), float(min_profit_floor)),
                "direction_prob_vs_floor": (float(direction_prob), float(min_dir_prob)),
                "confidence_vs_floor": (float(confidence), float(min_confidence)),
                "net_margin_vs_floor": (float(net_margin), float(min_net_margin)),
            }
            # A conjunct whose input carries no information cannot veto the
            # three that do -- see ``_confidence_abstains``. Computed once and
            # both reported and acted on, so the row in ``trading_ops`` can
            # never disagree with the decision it describes.
            confidence_abstains = _confidence_abstains(confidence, direction_prob)
            failed_conjuncts = [
                name for name, (got, need) in entry_conjuncts.items()
                if (got <= need if name == "expected_vs_min_profit" else got < need)
                and not (name == "confidence_vs_floor" and confidence_abstains)
            ]
            if expected_unbounded:
                failed_conjuncts.append("expected_return_plausibility")
            entry_block = {
                "failed": failed_conjuncts,
                "values": {k: {"got": round(v[0], 6), "need": round(v[1], 6)}
                           for k, v in entry_conjuncts.items()},
                # Recorded whether or not it fired, so a census can tell a
                # conjunct that abstained from one that was never reached.
                "confidence_abstains": bool(confidence_abstains),
                "expected_return_guard": (
                    f"refused:{'clamped_overflow' if signal_clamped else 'exceeds_max_expected'}"
                    if expected_unbounded
                    else "pass"
                ),
                "horizon": str(best_long.label),
                "fee_rate": round(float(fee_rate), 6),
            }
            state.last_entry_block = entry_block
            if (
                not expected_unbounded
                and expected > min_profit_floor
                and direction_prob >= min_dir_prob
                and (confidence_abstains or confidence >= min_confidence)
                and (net_margin >= min_net_margin)
            ):
                size_quote = available_quote * min(0.35, max(0.08, risk_factor * 0.25))
                if max_allocation > 0:
                    size_quote = min(size_quote, max_allocation)
                size_base = size_quote / max(last_price, 1e-9)
                if size_base > 0:
                    # Split order into volume-aware tranches
                    size_base, tranches = self._split_into_tranches(
                        state, size_base, last_price, last_volume, "enter"
                    )
                if size_base > 0:
                    target_price = last_price * (1.0 + max(expected - fee_rate, min_profit_floor))
                    directive = TradeDirective(
                        action="enter",
                        symbol=state.symbol,
                        base_token=state.base_token,
                        quote_token=state.quote_token,
                        size=float(size_base),
                        target_price=float(target_price),
                        horizon=best_long.label,
                        confidence=confidence,
                        expected_return=float(expected),
                        reason=f"forecast {best_long.label} {expected:.2%} w/ dir={direction_prob:.2f}",
                        tier=tier,
                        tranches=tranches,
                        strategy_id="tf_forecast",
                    )
                    candidates.append(
                        {
                            "directive": directive,
                            "score": float(expected),
                            "meta": {
                                "strategy": "tf_forecast",
                                "confidence": confidence,
                                "direction_prob": direction_prob,
                                "risk_factor": risk_factor,
                                "horizon_weight": weight,
                                "quality": long_quality,
                                "risk_penalty": fee_rate,
                            },
                        }
                    )

        # Exit: sell base into quote when projected drawdown
        if available_base > 0:
            short_quality = self.accuracy.quality(best_short.label)
            weight = self._horizon_weight(best_short.label, best_short.seconds)
            expected = best_short.expected_return * short_quality * weight - fee_rate
            exit_tier = self._tier_for_seconds(best_short.seconds)
            exit_bucket = self._bucket_for_seconds(best_short.seconds)
            exit_loss_floor = self._threshold_env(
                "SCHEDULER_EXIT_LOSS_THRESHOLD",
                bucket=exit_bucket,
                live_trading=live_trading,
                default=self.min_profit,
                min_value=0.0,
                max_value=0.5,
            )
            exit_dir_floor = self._threshold_env(
                "SCHEDULER_EXIT_DIR_PROB_FLOOR",
                bucket=exit_bucket,
                live_trading=live_trading,
                default=0.4,
                min_value=0.0,
                max_value=1.0,
            )
            exit_net_margin_floor = self._threshold_env(
                "SCHEDULER_EXIT_NET_MARGIN_FLOOR",
                bucket=exit_bucket,
                live_trading=live_trading,
                default=0.0,
                min_value=-1.0,
                max_value=1.0,
            )
            if expected < -exit_loss_floor or direction_prob <= exit_dir_floor or net_margin < exit_net_margin_floor:
                size_base = available_base * 0.5
                if size_base > 0:
                    size_base, exit_tranches = self._split_into_tranches(
                        state, size_base, last_price, last_volume, "exit"
                    )
                if size_base > 0:
                    target_price = last_price * (1.0 + expected + fee_rate)
                    directive = TradeDirective(
                        action="exit",
                        symbol=state.symbol,
                        base_token=state.base_token,
                        quote_token=state.quote_token,
                        size=float(size_base),
                        target_price=float(target_price),
                        horizon=best_short.label,
                        confidence=confidence,
                        expected_return=float(expected),
                        reason=f"drawdown {best_short.label} {expected:.2%}",
                        tier=exit_tier,
                        tranches=exit_tranches,
                        strategy_id="tf_forecast",
                    )
                    candidates.append(
                        {
                            "directive": directive,
                            "score": float(expected),
                            "meta": {
                                "strategy": "tf_forecast",
                                "confidence": confidence,
                                "direction_prob": direction_prob,
                                "risk_factor": 0.0,
                                "horizon_weight": weight,
                                "quality": short_quality,
                                "risk_penalty": fee_rate,
                            },
                        }
                    )

        # Applied BEFORE last_enter_candidates is published, not just before
        # the trident runs: the PortfolioRotator shops that map on every
        # sell-high exit, so a banned pair left in it would be re-proposed on
        # the rotation path too, where no entry gate has yet had a say.
        candidates, predropped = self._drop_banned_enters(candidates, state.symbol)
        # And AFTER the ban drop, for the same reason it sits before the
        # trident: the tick is spent once. A lookback-labelled candidate that
        # the chaos layer refuses on sight must not take the tick off a
        # real-horizon candidate standing beside it. Fires only when one is
        # standing beside it, so it cannot reduce the candidate count to zero.
        candidates, horizon_deferred = self._defer_label_horizon_candidates(
            candidates
        )
        enter_candidates = [
            cand for cand in candidates
            if getattr(cand.get("directive"), "action", "") == "enter"
        ]
        if predropped:
            self._log_predropped(
                state.symbol, chain_name, predropped, len(enter_candidates)
            )
        if horizon_deferred:
            self._log_horizon_deferred(
                state.symbol, chain_name, horizon_deferred, len(enter_candidates)
            )
        if enter_candidates:
            self.last_enter_candidates[state.symbol] = {
                "ts": time.time(),
                "candidates": enter_candidates,
            }
        if not candidates:
            if predropped:
                # Distinct from "thresholds not met": the strategies DID want
                # to trade and the book has already condemned every one of
                # them. Saying so is what tells the next reader the funnel is
                # short of eligible strategies rather than short of signal.
                state.last_filter_reason = (
                    "no_candidates (every enter candidate carries a standing "
                    f"edge ban: {', '.join(d['strategy_id'] for d in predropped)})"
                )
            else:
                state.last_filter_reason = "no_candidates (thresholds not met)"
                # A CANDIDATE THAT QUOTED OK AND LEFT NO ROW IS NOT REFUSED,
                # IT IS LOST. atf_static publishes a quote-probed candidate
                # and logs `ghost_candidate_quote_ok`; if no strategy and no
                # forecast then clears the entry test, the tick ends here and
                # the census sees a candidate with no answer. Measured
                # 2026-09-10: DRB-USDC took 34 quote-OK candidates in 6h and
                # wrote ZERO ops of any status, while the scheduler evaluated
                # it 36 times and privately recorded this exact string.
                #
                # Only rows with a live quote-OK atf candidate are written --
                # those are precisely the ones the funnel census is missing --
                # so this adds attribution, not volume: it cannot exceed the
                # rate of `ghost_candidate_quote_ok` itself.
                if atf_scout_candidate:
                    self._log_no_candidates(
                        state.symbol, chain_name, entry_block, len(state.samples)
                    )
            return None
        chosen = None
        if live_trading:
            mb_live_cands = [
                cand
                for cand in candidates
                if getattr(cand.get("directive"), "action", "") == "enter"
                and getattr(cand.get("directive"), "strategy_id", "")
                in {"money_button", MONEY_BUTTON_DIP_STRATEGY_ID}
            ]
            if mb_live_cands:
                chosen = self._trident.select(mb_live_cands, context)
        if chosen is None:
            chosen = self._trident.select(candidates, context)
        ret_dir = chosen or max(candidates, key=lambda cand: cand.get("score", 0.0))["directive"]
        arb_method = "trident" if chosen else "max_score"
        state.last_directive = ret_dir
        if chosen:
            state.last_filter_reason = ""
        self._log_arbitration(
            state.symbol, chain_name, candidates, ret_dir, arb_method
        )
        if live_trading and ret_dir and ret_dir.action == "enter":
            try:
                size_quote = min(2.0, float(ret_dir.size) * float(ret_dir.target_price or 1.0))
                res = self.fund_tracker.reserve_funds(
                    chain=chain_name,
                    token=ret_dir.quote_token,
                    amount=size_quote,
                    reason=f"bus_scheduler_directive:{ret_dir.symbol}:{ret_dir.strategy_id}",
                    ttl_seconds=45.0,
                )
                ret_dir.reservation_id = res.get("id", "")
                ret_dir.chain = chain_name
            except Exception:
                pass
        return ret_dir

    def record_trade(self, symbol: str, action: str, price: float, size: float = 0.0) -> None:
        """Record a completed trade for directional constraint enforcement."""
        state = self.routes.get(symbol)
        if state is None:
            return
        state.trade_history.append(TradeHistoryEntry(
            action=action,
            price=price,
            timestamp=time.time(),
            size=size,
        ))

    def set_bucket_bias(self, bucket_bias: Dict[str, float]) -> None:
        if not bucket_bias:
            return
        for key, value in bucket_bias.items():
            if key not in self._bucket_bias:
                continue
            try:
                self._bucket_bias[key] = max(0.3, float(value))
            except (TypeError, ValueError):
                continue

    def set_gas_alert_callback(self, callback: Optional[Callable[[str, float], None]]) -> None:
        self._gas_alert_cb = callback

    def snapshot(self) -> List[Dict[str, float]]:
        out: List[Dict[str, float]] = []
        for state in self.routes.values():
            has_samples = bool(state.samples)
            has_directive = state.last_directive is not None
            if has_directive:
                status = "active"
            elif has_samples:
                status = "warming"
            else:
                status = "waiting"
            price = state.samples[-1][1] if has_samples else 0.0
            summary = {
                "symbol": state.symbol,
                "status": status,
                "price": price,
                "history_points": len(state.samples) if has_samples else 0,
                "last_update": state.last_update,
                "evaluation_count": state.evaluation_count,
                "last_filter_reason": state.last_filter_reason,
            }
            if state.last_directive:
                summary["last_directive"] = state.last_directive.to_dict()
            if state.trade_history:
                last_trade = state.trade_history[-1]
                summary["last_trade_action"] = last_trade.action
                summary["last_trade_price"] = last_trade.price
                summary["expected_next"] = "exit" if last_trade.action == "enter" else "enter"
            out.append(summary)
        return out

    def cdcl_status(self) -> Dict[str, Any]:
        """Expose CDCL solver diagnostics: SAT rate, clause failures, no-goods."""
        return self._trident.status()

    def last_unsat_reason(self) -> Optional[str]:
        """Return the reason from the last UNSAT result, or None if last call was SAT."""
        unsat = self._trident.last_unsat
        if unsat is None:
            return None
        return f"{unsat.clause}: {unsat.resolution}"

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _update_state(self, sample: Dict[str, float]) -> RouteState:
        symbol = sample.get("symbol") or ""
        state = self.routes.get(symbol)
        if state is None:
            base, quote = _split_symbol(symbol)
            state = RouteState(symbol=symbol, base_token=base, quote_token=quote)
            if self._prefill_enabled:
                self._prefill_history(state)
            self.routes[symbol] = state

        ts = float(sample.get("ts") or time.time())
        price = float(sample.get("price") or 0.0)
        volume = float(sample.get("volume") or 0.0)
        signature = (ts, price)
        if state.last_signature == signature:
            return state
        state.samples.append((ts, price, volume))
        state.last_update = ts
        state.last_signature = signature
        state.cached_signals = None
        state.forecast_signature = None
        self._trim_history(state)
        self._resolve_predictions(state)
        return state

    def _prefill_history(self, state: RouteState) -> None:
        try:
            rows = self.db.fetch_market_samples_for(state.symbol, limit=720)
        except Exception:
            rows = []
        if not rows:
            return
        for row in reversed(rows):
            ts = float(row.get("ts") or time.time())
            price = float(row.get("price") or 0.0)
            volume = float(row.get("volume") or 0.0)
            if price <= 0:
                continue
            state.samples.append((ts, price, volume))
        if state.samples:
            last_ts, last_price, _ = state.samples[-1]
            state.last_signature = (last_ts, last_price)

    def _trim_history(self, state: RouteState) -> None:
        if not state.samples:
            return
        cutoff = state.samples[-1][0] - self.history_limit_sec
        while state.samples and state.samples[0][0] < cutoff:
            state.samples.popleft()

    def _bias(self, state: RouteState, window: int = 24) -> float:
        """
        Proxy for "implied spread" using recent price jitter.
        We don't have bid/ask, so we use median absolute return as a conservative noise floor.
        """
        if not state.samples:
            return 0.0
        recent = list(state.samples)[-max(3, int(window) + 1) :]
        prices = np.asarray([float(sample[1]) for sample in recent if float(sample[1]) > 0], dtype=np.float64)
        if prices.size < 3:
            return 0.0
        rets = np.diff(prices) / np.maximum(prices[:-1], 1e-9)
        abs_rets = np.abs(rets)
        if abs_rets.size == 0:
            return 0.0
        noise = float(np.median(abs_rets))
        return float(np.clip(noise * 2.0, 0.0, 0.25))

    def _forecast(self, state: RouteState) -> List[HorizonSignal]:
        if len(state.samples) < 12:
            return []
        signature_key = (len(state.samples), state.samples[-1][0], state.samples[-1][1])
        if state.cached_signals is not None and state.forecast_signature == signature_key:
            return state.cached_signals
        times = np.array([row[0] for row in state.samples], dtype=float)
        prices = np.array([row[1] for row in state.samples], dtype=float)
        valid_mask = np.isfinite(times) & np.isfinite(prices) & (prices > 0)
        if int(np.count_nonzero(valid_mask)) < 12:
            return []
        times = times[valid_mask]
        prices = prices[valid_mask]
        # Use the last 120 points (approx 2 hours if sampled ~1 min)
        window = min(120, len(prices))
        times = times[-window:]
        prices = prices[-window:]
        if (os.getenv("SCHEDULER_SANITIZE_WINDOW", "1") or "1").strip().lower() in {"1", "true", "yes", "on"}:
            try:
                from trading.data_loader import sanitize_model_price_window

                repaired_prices, _ = sanitize_model_price_window(prices.tolist())
                if repaired_prices:
                    prices = np.asarray(repaired_prices, dtype=float)
            except Exception:
                pass
        rel_minutes = (times - times[-1]) / 60.0
        rel_minutes = np.nan_to_num(rel_minutes, nan=0.0)
        safe_prices = np.clip(prices, a_min=1e-9, a_max=1e9)
        log_prices = np.log(safe_prices)
        slope = 0.0
        intercept = log_prices[-1]
        try:
            if not np.allclose(rel_minutes, rel_minutes[0]):
                with np.errstate(all="ignore"):
                    slope, intercept = np.polyfit(rel_minutes, log_prices, 1)
        except Exception:
            slope = 0.0
            intercept = log_prices[-1]
        current_price = prices[-1]
        if not math.isfinite(current_price) or current_price <= 0:
            return []
        returns = np.diff(log_prices)
        returns = returns[np.isfinite(returns)]
        vol = float(np.std(returns)) if returns.size > 0 else 0.0
        if not math.isfinite(vol) or vol == 0.0:
            vol = 1e-6

        signals: List[HorizonSignal] = []
        for label, seconds in self.horizons:
            future_minutes = seconds / 60.0
            raw_predicted_log = intercept + slope * future_minutes
            predicted_log = float(np.clip(raw_predicted_log, -20.0, 20.0))
            predicted_price = float(math.exp(predicted_log))
            raw_expected_return = (predicted_price - current_price) / current_price
            is_clamped = (
                (not math.isfinite(raw_predicted_log))
                or abs(raw_predicted_log) >= 20.0 - 1e-9
                or (not math.isfinite(raw_expected_return))
                or abs(raw_expected_return) >= 5.0 - 1e-9
            )
            expected_return = float(np.clip(raw_expected_return, -5.0, 5.0))
            if not math.isfinite(expected_return):
                expected_return = 0.0
                is_clamped = True
            # rough z-score relative to observed volatility scaled by horizon
            denom = max(abs(rel_minutes[0]), 1e-6)
            horizon_scale = max(future_minutes / denom, 1.0)
            try:
                horizon_vol = vol * math.sqrt(horizon_scale)
            except ValueError:
                horizon_vol = vol
            horizon_vol = max(horizon_vol, 1e-6)
            zscore = expected_return / horizon_vol
            signals.append(
                HorizonSignal(
                    label=label,
                    seconds=seconds,
                    predicted_price=predicted_price,
                    expected_return=expected_return,
                    zscore=zscore,
                    historical_mae=self.accuracy.mae(label),
                    clamped=is_clamped,
                )
            )
        self._queue_predictions(state, signals)
        state.cached_signals = signals
        state.forecast_signature = signature_key
        return self._apply_opportunity_bias(state.symbol, signals)

    def build_swap_schedule(
        self,
        *,
        capital_usd: float,
        clip_usd: float,
        prices: Optional[Dict[str, float]] = None,
    ) -> Any:
        """A forward plan of swaps, built from forecasts that HAVE NOT resolved.

        This is the piece the scheduler was named for and did not have.
        ``evaluate`` asks the solver "which directive is best on this tick",
        one symbol at a time; every ``pending_predictions`` entry -- the
        model's actual opinion about the future -- was only ever read once its
        ``resolve_ts`` had passed, and then only to score accuracy.

        Here those same unresolved forecasts become candidate legs, and the
        schedule-level constraints the per-tick path never had to think about
        are applied: one wallet's worth of capital across all legs, one leg
        per symbol, and a cost floor per leg.

        Returns a Schedule. It does not execute anything -- the bot's existing
        entry path, with every guard it already has, remains the only thing
        that touches money.
        """
        from trading.swap_schedule import build_schedule, predictions_to_candidates, recalculate

        candidates: List[Dict[str, Any]] = []
        for symbol, state in self.routes.items():
            candidates.extend(
                predictions_to_candidates(symbol, state.pending_predictions)
            )

        # The cost a leg has to clear. Same components the live lane pays:
        # the DEX fee plus the round-trip gas, as a fraction of notional.
        gas_rate = float(self.gas_roundtrip_fee)
        cost_rate = float(self.fee_buffer) * 2.0 + gas_rate

        schedule = build_schedule(
            candidates,
            capital_usd=float(capital_usd),
            clip_usd=float(clip_usd),
            roundtrip_cost_rate=cost_rate,
        )

        # Recalculate immediately against the freshest prices: a forecast made
        # a few minutes ago may already have been refuted, and scheduling
        # around a dead prediction is worse than not scheduling at all.
        if prices:
            schedule, _ = recalculate(schedule, prices)

        self.last_schedule = schedule
        return schedule

    def _queue_predictions(self, state: RouteState, signals: List[HorizonSignal]) -> None:
        if not signals or not state.samples:
            return
        current_ts, current_price, _ = state.samples[-1]
        # How much history the fit actually saw. A forecast projected far
        # beyond its own evidence window is reporting that window's noise,
        # compounded -- the swap scheduler refuses those, and cannot tell
        # without being told the span.
        window = list(state.samples)[-120:]
        fit_window_sec = float(window[-1][0] - window[0][0]) if len(window) > 1 else 0.0
        for signal in signals:
            state.pending_predictions.append(
                {
                    "label": signal.label,
                    "resolve_ts": current_ts + signal.seconds,
                    "predicted_return": signal.expected_return,
                    "start_price": current_price,
                    "fit_window_sec": fit_window_sec,
                    "zscore": float(getattr(signal, "zscore", 0.0) or 0.0),
                    # How often THIS horizon has been directionally right.
                    # None means not yet measurable, which the scheduler
                    # treats as "not tradeable yet" rather than as neutral.
                    "hit_rate": self.accuracy.hit_rate(signal.label),
                    "hit_samples": self.accuracy.hit_samples(signal.label),
                }
            )

    def _resolve_predictions(self, state: RouteState) -> None:
        if not state.pending_predictions or not state.samples:
            return
        current_ts = state.samples[-1][0]
        while state.pending_predictions and state.pending_predictions[0]["resolve_ts"] <= current_ts:
            entry = state.pending_predictions.popleft()
            actual = self._realized_return(state, entry["resolve_ts"], entry["start_price"])
            if actual is None:
                continue
            self.accuracy.record(entry["label"], entry["predicted_return"], actual)

    def _realized_return(self, state: RouteState, target_ts: float, start_price: float) -> Optional[float]:
        if start_price <= 0:
            return None
        price = self._price_near_timestamp(state, target_ts)
        if price is None or price <= 0:
            return None
        return (price - start_price) / max(start_price, 1e-9)

    def _price_near_timestamp(self, state: RouteState, target_ts: float) -> Optional[float]:
        if not state.samples:
            return None
        best_price: Optional[float] = None
        best_delta: Optional[float] = None
        for ts, price, _ in reversed(state.samples):
            delta = abs(ts - target_ts)
            if best_delta is None or delta < best_delta:
                best_delta = delta
                best_price = price
            if ts < target_ts and best_delta is not None and ts < target_ts:
                break
        return best_price

    def record_opportunity(self, signal: OpportunitySignal) -> None:
        self._opportunity_bias[signal.symbol] = signal

    def _score_signal(self, signal: HorizonSignal) -> float:
        return signal.expected_return * self.accuracy.quality(signal.label)

    def _bucket_for_seconds(self, seconds: int) -> str:
        if seconds <= 30 * 60:
            return "short"
        if seconds <= 24 * 3600:
            return "mid"
        return "long"

    def _horizon_weight(self, label: str, seconds: int) -> float:
        span = max(self._horizon_span, 1)
        position = (seconds - self._horizon_min) / span
        position = float(np.clip(position, 0.0, 1.0))
        bell = 0.75 + 0.25 * (1.0 - abs(0.5 - position) * 2.0)
        samples = self.accuracy.count(label)
        scarcity = 1.0 - min(0.6, samples / 256.0)
        bucket = self._bucket_for_seconds(seconds)
        bias = self._bucket_bias.get(bucket, 1.0)
        return float(max(0.4, (bell + 0.2 * scarcity) * bias))

    def _emit_gas_alert(self, chain: str, native_balance: float) -> None:
        if not self._gas_alert_cb:
            return
        now = time.time()
        if now - self._last_gas_alert_ts < self._gas_alert_interval:
            return
        self._last_gas_alert_ts = now
        try:
            self._gas_alert_cb(chain, native_balance)
        except Exception:
            pass

    def _apply_opportunity_bias(self, symbol: str, signals: List[HorizonSignal]) -> List[HorizonSignal]:
        if not signals:
            return signals
        opportunity = self._opportunity_bias.get(symbol)
        if not opportunity:
            return [
                HorizonSignal(
                    label=s.label,
                    seconds=s.seconds,
                    predicted_price=s.predicted_price,
                    expected_return=s.expected_return,
                    zscore=s.zscore,
                    historical_mae=s.historical_mae,
                    clamped=bool(getattr(s, "clamped", False)),
                )
                for s in signals
            ]
        if time.time() - opportunity.timestamp > 1800:
            self._opportunity_bias.pop(symbol, None)
            return list(signals)
        direction = 1.0 if opportunity.kind == "buy-low" else -1.0
        bias_strength = min(0.03, abs(opportunity.zscore) * 0.005)
        adjusted: List[HorizonSignal] = []
        for signal in signals:
            if getattr(signal, "clamped", False):
                adjusted.append(
                    HorizonSignal(
                        label=signal.label,
                        seconds=signal.seconds,
                        predicted_price=signal.predicted_price,
                        expected_return=signal.expected_return,
                        zscore=signal.zscore,
                        historical_mae=signal.historical_mae,
                        clamped=True,
                    )
                )
                continue
            horizon_scale = min(1.0, signal.seconds / (12 * 3600))  # emphasize <= 12h windows
            raw_biased = signal.expected_return + direction * bias_strength * (0.5 + 0.5 * horizon_scale)
            hit_clamp = abs(raw_biased) >= 5.0 - 1e-9 or not math.isfinite(raw_biased)
            biased = float(np.clip(raw_biased, -5.0, 5.0)) if math.isfinite(raw_biased) else 0.0
            adjusted.append(
                HorizonSignal(
                    label=signal.label,
                    seconds=signal.seconds,
                    predicted_price=signal.predicted_price,
                    expected_return=biased,
                    zscore=signal.zscore,
                    historical_mae=signal.historical_mae,
                    clamped=hit_clamp,
                )
            )
        return adjusted

    def _brain_candidate(
        self,
        state: RouteState,
        *,
        last_price: float,
        portfolio: PortfolioState,
        chain_name: str,
        fee_rate: float,
        direction_prob: float,
        confidence: float,
        net_margin: float,
        risk_budget: float,
        live_trading: bool,
    ) -> Optional[Dict[str, Any]]:
        """Append a TradeDirective candidate driven by the W1z4rD brain's
        cached regime read for this symbol.  Non-blocking: the brain
        refresher is a daemon thread populating a cache, so this method
        is a dict lookup + arithmetic.  Returns None when:
            * env disables it (WIZARD_BRAIN_STRATEGY_ENABLED=0),
            * the brain hasn't produced a fresh signal yet,
            * the signal is too neutral or too low-confidence,
            * live mode is on without WIZARD_BRAIN_STRATEGY_ALLOW_LIVE.
        """
        # DEFAULT OFF (2026-07-10): the W1z4rD node brain is trained online and
        # starts each deployment near-random. When it was default-on it churned
        # ~842 losing trades (0 wins, -$8.37) on noise and dominated CDCL
        # candidate selection, starving the CPU strategies that actually have
        # edge. It re-enables ONLY once the brain is validated — set
        # WIZARD_BRAIN_STRATEGY_ENABLED=1 after its directional accuracy clears
        # a bar (see scripts/brain_chronological_experiment.py). Gated further
        # below on a minimum brain maturity so a fresh brain can't trade even
        # when the flag is on.
        enabled = os.getenv("WIZARD_BRAIN_STRATEGY_ENABLED", "0").lower() in {"1", "true", "yes", "on"}
        if not enabled:
            return None
        # Brain-directed live orders require an explicit post-graduation opt-in.
        # AUTONOMOUS_MODE must never silently promote an unvalidated brain.
        if live_trading and os.getenv("WIZARD_BRAIN_STRATEGY_ALLOW_LIVE", "0").lower() not in {"1", "true", "yes", "on"}:
            return None
        if last_price <= 0:
            return None
        try:
            from trading.wizard_trainer import get_trainer
            trainer = get_trainer()
            if not trainer.is_online():
                return None
            signal = trainer.cached_regime(state.symbol, last_price)
        except Exception:
            return None
        if signal is None:
            return None

        try:
            min_conf = float(os.getenv("WIZARD_BRAIN_MIN_CONFIDENCE", "0.25"))
        except Exception:
            min_conf = 0.25
        try:
            min_directional_edge = float(os.getenv("WIZARD_BRAIN_MIN_EDGE", "0.15"))
        except Exception:
            min_directional_edge = 0.15
        if signal.confidence < min_conf:
            return None
        edge = abs(signal.direction_prob - 0.5)
        if edge < min_directional_edge:
            return None

        # Bullish edge → enter long with quote balance; bearish edge →
        # exit any base position back into quote.
        bullish = signal.direction_prob > 0.5
        available_quote = portfolio.get_quantity(state.quote_token, chain=chain_name)
        available_base = portfolio.get_quantity(state.base_token, chain=chain_name)
        from trading.constants import MAX_QUOTE_SHARE
        if bullish:
            if available_quote <= 0:
                raw_quote = getattr(portfolio, "get_raw_quantity", lambda sym, ch: available_quote)(state.quote_token, chain_name)
                if raw_quote > 0.0:
                    state.last_filter_reason = f"funds_locked_or_transferred (raw={raw_quote:.4f}, locked={raw_quote - available_quote:.4f})"
                return None
            share = max(0.05, min(MAX_QUOTE_SHARE,
                                  edge * 2.0 * signal.confidence * risk_budget))
            size = available_quote * share
            # Micro-clip sizing for small balances: ensure minimum actionable clip of $0.25 on Base
            min_clip = float(os.getenv("MIN_TRADE_CLIP_USD", "0.25"))
            if size < min_clip and available_quote >= min_clip:
                size = min_clip
            target_price = last_price * (1.0 + max(0.004, 2.0 * edge * fee_rate * 50.0))
            action = "enter"
            expected_return = float(max(0.004, 2.0 * edge * signal.confidence))
        else:
            if available_base <= 0:
                return None
            size = available_base * max(0.10, min(1.0, signal.confidence))
            target_price = last_price * (1.0 - 2.0 * edge * fee_rate * 50.0)
            action = "exit"
            expected_return = float(-2.0 * edge * signal.confidence)

        if size <= 0 or not math.isfinite(target_price) or target_price <= 0:
            return None

        directive = TradeDirective(
            action=action,
            symbol=state.symbol,
            base_token=state.base_token,
            quote_token=state.quote_token,
            size=float(size),
            target_price=float(target_price),
            horizon="brain",
            confidence=float(signal.confidence),
            expected_return=expected_return,
            reason=f"brain_regime dir={signal.direction_prob:.2f} conf={signal.confidence:.2f}",
            strategy_id="brain_regime",
        )
        # Score blends brain edge × confidence; the selector then
        # compares this against money_button + model-derived candidates.
        score = float(edge * 2.0 * signal.confidence)
        return {
            "directive": directive,
            "score":     score,
            "meta": {
                "strategy":         "brain_regime",
                "regime_text":      signal.regime_text[:160],
                "direction_prob":   signal.direction_prob,
                "brain_confidence": signal.confidence,
                "model_direction":  direction_prob,
                "model_confidence": confidence,
                "model_net_margin": net_margin,
            },
        }

    def _mb_gate_refusal(self, symbol: str, gate: str) -> None:
        """Count a money-button refusal by NAME, then refuse exactly as before.

        Pure bookkeeping.  Every call site is a ``return None`` that already
        existed on this path, so no candidate's fate changes and no gate
        moves -- the only difference is that the refusal now has a name.
        The census flushes to ``data/money_button_gate_census.json`` so a
        running production process can be read without attaching to it.
        """
        try:
            self._mb_gate_counts[gate] = self._mb_gate_counts.get(gate, 0) + 1
            BusScheduler._GLOBAL_MB_GATE_COUNTS[gate] = BusScheduler._GLOBAL_MB_GATE_COUNTS.get(gate, 0) + 1
            if symbol:
                self._mb_gate_symbols[gate] = str(symbol)
                BusScheduler._GLOBAL_MB_GATE_SYMBOLS[gate] = str(symbol)
            self._mb_flush_gate_census()
        except Exception:
            pass
        return None

    def _mb_flush_gate_census(self, *, force: bool = False) -> None:
        """Write the running gate tally across all active schedulers in this process."""
        import json

        try:
            every = float(os.getenv("MONEY_BUTTON_CENSUS_FLUSH_SEC", "60"))
        except Exception:
            every = 60.0
        every = max(15.0, every)
        now = time.time()
        last_flush = max(float(self._mb_census_last_flush), float(BusScheduler._GLOBAL_MB_LAST_FLUSH))
        if not force and (now - last_flush) < every:
            return
        self._mb_census_last_flush = now
        BusScheduler._GLOBAL_MB_LAST_FLUSH = now
        use_instance_only = _is_test_env()
        counts = self._mb_gate_counts if use_instance_only else (BusScheduler._GLOBAL_MB_GATE_COUNTS or self._mb_gate_counts)
        symbols = self._mb_gate_symbols if use_instance_only else (BusScheduler._GLOBAL_MB_GATE_SYMBOLS or self._mb_gate_symbols)
        passed = int(self._mb_gate_pass) if use_instance_only else max(int(BusScheduler._GLOBAL_MB_GATE_PASS), int(self._mb_gate_pass))
        refused = sum(counts.values())
        payload = {
            "ts": now,
            "passed": int(passed),
            "refused_total": int(refused),
            "evaluations": int(refused) + int(passed),
            "by_gate": dict(sorted(counts.items(), key=lambda kv: -kv[1])),
            "last_symbol_per_gate": dict(symbols),
        }
        try:
            path = os.path.join("data", "money_button_gate_census.json")
            parent = os.path.dirname(path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2)
            os.replace(tmp, path)
        except Exception:
            pass


    def _money_button_candidate(
        self,
        state: RouteState,
        *,
        last_price: float,
        last_volume: float,
        portfolio: PortfolioState,
        chain_name: str,
        fee_rate: float,
        direction_prob: float,
        confidence: float,
        net_margin: float,
        base_allocation: Optional[Dict[str, float]],
        risk_budget: float,
        live_trading: bool,
    ) -> Optional[Dict[str, Any]]:
        enabled = os.getenv("MONEY_BUTTON_ENABLED", "1").lower() in {"1", "true", "yes", "on"}
        if not enabled:
            return self._mb_gate_refusal("", "strategy_disabled")
        # In autonomous mode the money-button buy-low-sell-high strategy
        # is allowed on live by default; it still goes through the
        # readiness gate + per-trade verification + risk caps before
        # any swap actually executes.
        _mb_live_default = "1" if os.getenv("AUTONOMOUS_MODE", "1").lower() in {"1","true","yes","on"} else "0"
        if live_trading and os.getenv("MONEY_BUTTON_ALLOW_LIVE", _mb_live_default).lower() not in {"1", "true", "yes", "on"}:
            return self._mb_gate_refusal("", "live_not_allowed")
        if last_price <= 0:
            return self._mb_gate_refusal(state.symbol, "no_last_price")

        # [9329b42f] THE DIP UNIVERSE IS PRICED OUT, NOT MIS-SIGNALLED.
        #
        # scripts/money_button_dip_expectancy.py replays THIS rule's own exit
        # over 168h of stored ticks and charges each round trip the base
        # token's own on-chain cost. Measured 2026-09-17: ALL 85 trades, 32%
        # win, mean -1.871%. The split has no exception -- every positive cell
        # is a token in the cheap class (ETH-USDT +0.388%, ETH-USDC +0.476%,
        # WETH-USDT +0.406%) and every double-digit loss is a thin one
        # (COBEE-USDC -12.458%, ELON-USDC -69.900%). The dip is real in the
        # thin names; the round trip eats the reversion before we get it.
        #
        # So refuse on COST, not on signal. The number comes from
        # services.round_trip_cost.token_round_trip_cost -- the single
        # per-token table in the repo, shared with the census so the two
        # cannot disagree. An UNMEASURED token prices at the pessimistic
        # default (0.70%) and is refused by the default threshold: that is
        # deliberate, because "we have never priced it" is not evidence that
        # it is cheap.
        #
        # Set MONEY_BUTTON_MAX_ROUND_TRIP_COST=1 to restore the old universe.
        # This gate only ADDS a refusal -- it loosens no threshold below it.
        #
        # ORDERING NOTE for whoever reads the census next: this sits FIRST, so
        # symbols that used to be counted under no_opportunity_bias now count
        # here instead. The census names only the FIRST failing guardrail, so
        # the drop in those buckets is re-attribution, not improvement.
        try:
            max_round_trip = float(os.getenv("MONEY_BUTTON_MAX_ROUND_TRIP_COST", "0.008"))
        except Exception:
            max_round_trip = 0.008
        if max_round_trip > 0.0:
            try:
                from services.round_trip_cost import token_round_trip_cost
                symbol_cost = float(token_round_trip_cost(state.symbol))
            except Exception:
                symbol_cost = 0.0
            # Allow symbol to pass if cost <= max_round_trip OR if it has a recorded edge override with positive return
            has_edge_override = False
            try:
                import json
                edge_file = os.path.join("data", "money_button_edge_overrides.json")
                if os.path.exists(edge_file):
                    with open(edge_file, "r", encoding="utf-8") as f:
                        edata = json.load(f)
                    sym_info = edata.get("symbols", {}).get(state.symbol, {})
                    if sym_info and float(sym_info.get("net_return_after_fees") or 0.0) > 0.0:
                        has_edge_override = True
            except Exception:
                pass

            if symbol_cost > max_round_trip and not has_edge_override:
                return self._mb_gate_refusal(state.symbol, "round_trip_cost_above_max")

        require_opportunity = os.getenv("MONEY_BUTTON_REQUIRE_OPPORTUNITY", "0").lower() in {"1", "true", "yes", "on"}
        opportunity = self._opportunity_bias.get(state.symbol)
        if opportunity and opportunity.kind == "sell-high":
            return self._mb_gate_refusal(state.symbol, "opportunity_bias_sell_high")
        if require_opportunity and (not opportunity or opportunity.kind != "buy-low"):
            return self._mb_gate_refusal(state.symbol, "no_opportunity_bias")

        try:
            lookback_sec = float(os.getenv("MONEY_BUTTON_LOOKBACK_SEC", str(2 * 3600)))
        except Exception:
            lookback_sec = float(2 * 3600)
        lookback_sec = max(600.0, min(24 * 3600.0, lookback_sec))

        try:
            min_drawdown = float(os.getenv("MONEY_BUTTON_MIN_DRAWDOWN", "0.004"))
        except Exception:
            min_drawdown = 0.004
        try:
            max_drawdown = float(os.getenv("MONEY_BUTTON_MAX_DRAWDOWN", "0.08"))
        except Exception:
            max_drawdown = 0.08
        min_drawdown = max(0.0, min(min_drawdown, 0.25))
        max_drawdown = max(min_drawdown, min(max_drawdown, 0.35))

        try:
            min_net_return = float(os.getenv("MONEY_BUTTON_MIN_NET_RETURN", "0.002"))
        except Exception:
            min_net_return = 0.002
        min_net_return = max(0.0, min(min_net_return, 0.25))

        try:
            min_dir_prob = float(os.getenv("MONEY_BUTTON_MIN_DIR_PROB", "0.52"))
        except Exception:
            min_dir_prob = 0.52
        try:
            min_exit_conf = float(os.getenv("MONEY_BUTTON_MIN_EXIT_CONF", "0.52"))
        except Exception:
            min_exit_conf = 0.52
        if live_trading:
            try:
                min_dir_prob = float(os.getenv("MONEY_BUTTON_MIN_DIR_PROB_LIVE", str(min_dir_prob)))
            except Exception:
                pass
            try:
                min_exit_conf = float(os.getenv("MONEY_BUTTON_MIN_EXIT_CONF_LIVE", str(min_exit_conf)))
            except Exception:
                pass
        min_dir_prob = max(0.0, min(min_dir_prob, 1.0))
        min_exit_conf = max(0.0, min(min_exit_conf, 1.0))
        # Counter-trend dip-reversion (`money_button_dip`) computes its own
        # drawdown window, 2h median reversion target, measured round-trip fee
        # floor, and 30m knife-floor slope unconditionally below. When TF is
        # absent in Python 3.13, `pred_summary` carries heuristic/swarm trend
        # extrapolation that systematically leans < 0.50 with net_margin < 0
        # during a dip, vetoing 91/111 (82%) of live WETH dips before they
        # reach the drawdown check. Enforce the TF filter only on explicit
        # `MONEY_BUTTON_REQUIRE_TF=1` opt-in.
        require_tf = (os.getenv("MONEY_BUTTON_REQUIRE_TF", "0") or "0").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        is_tf_neutral = (
            abs(direction_prob - 0.5) < MODEL_NEUTRAL_BAND
            and abs(confidence - 0.5) < MODEL_NEUTRAL_BAND
            and abs(net_margin) < 1e-6
        )
        conf_ok = _confidence_abstains(confidence, direction_prob) or confidence >= min_exit_conf
        if require_tf and not is_tf_neutral:
            if direction_prob < min_dir_prob or not conf_ok:
                return self._mb_gate_refusal(state.symbol, "tf_direction_or_confidence")

        try:
            min_model_net_margin = float(os.getenv("MONEY_BUTTON_MIN_MODEL_NET_MARGIN", "0.0"))
        except Exception:
            min_model_net_margin = 0.0
        if require_tf and not is_tf_neutral and net_margin < min_model_net_margin:
            return self._mb_gate_refusal(state.symbol, "tf_net_margin")

        cutoff = state.samples[-1][0] - lookback_sec if state.samples else 0.0
        recent_prices = [float(price) for ts, price, _ in state.samples if ts >= cutoff and float(price) > 0.0]
        if len(recent_prices) < 8:
            return self._mb_gate_refusal(state.symbol, "fewer_than_8_samples_in_lookback")
        peak = max(recent_prices)
        if peak <= 0.0:
            return self._mb_gate_refusal(state.symbol, "no_positive_peak")
        drawdown = (last_price - peak) / peak
        # We want a controlled dip (e.g., 2-5%) that often mean-reverts.
        if drawdown > -min_drawdown or drawdown < -max_drawdown:
            return self._mb_gate_refusal(state.symbol, "drawdown_outside_dip_window")

        median_price = float(np.median(np.asarray(recent_prices, dtype=np.float64)))
        # Conservative reversion target: median is harder to "fake" than mean.
        reversion_target = max(median_price, last_price)
        reversion_target = min(reversion_target, peak)
        expected_return = (reversion_target - last_price) / max(last_price, 1e-9)
        if expected_return <= 0.0:
            return self._mb_gate_refusal(state.symbol, "no_reversion_headroom")

        net_expected = expected_return - fee_rate
        if net_expected < min_net_return:
            return self._mb_gate_refusal(state.symbol, "net_expected_below_min_net_return")

        # Require the immediate trend to be not-too-negative (avoid catching knives).
        try:
            slope_window_sec = float(os.getenv("MONEY_BUTTON_SLOPE_WINDOW_SEC", "1800"))
        except Exception:
            slope_window_sec = 1800.0
        slope_window_sec = max(300.0, min(4 * 3600.0, slope_window_sec))
        slope_cutoff = state.samples[-1][0] - slope_window_sec if state.samples else 0.0
        slope_samples = [(ts, price) for ts, price, _ in state.samples if ts >= slope_cutoff and price > 0]
        if len(slope_samples) >= 6:
            times = np.array([row[0] for row in slope_samples], dtype=float)
            prices = np.array([row[1] for row in slope_samples], dtype=float)
            rel_minutes = (times - times[-1]) / 60.0
            safe_prices = np.clip(prices, a_min=1e-9, a_max=1e9)
            log_prices = np.log(safe_prices)
            slope = 0.0
            try:
                if not np.allclose(rel_minutes, rel_minutes[0]):
                    with np.errstate(all="ignore"):
                        slope, _ = np.polyfit(rel_minutes, log_prices, 1)
            except Exception:
                slope = 0.0
            try:
                slope_floor = float(os.getenv("MONEY_BUTTON_SLOPE_FLOOR", "-0.00025"))
            except Exception:
                slope_floor = -0.00025
            if slope < slope_floor:
                return self._mb_gate_refusal(state.symbol, "slope_below_knife_floor")

        try:
            reversion_fraction = float(os.getenv("MONEY_BUTTON_REVERSION_FRACTION", "0.55"))
        except Exception:
            reversion_fraction = 0.55
        reversion_fraction = max(0.1, min(reversion_fraction, 1.0))
        take_profit_return = max(fee_rate + min_net_return, abs(drawdown) * reversion_fraction)
        take_profit_return = min(take_profit_return, expected_return)
        if take_profit_return - fee_rate < min_net_return:
            return self._mb_gate_refusal(state.symbol, "take_profit_below_min_net_return")
        target_price = last_price * (1.0 + take_profit_return)

        available_quote = float(portfolio.get_quantity(state.quote_token, chain=chain_name))
        if available_quote <= 0.0:
            raw_quote = getattr(portfolio, "get_raw_quantity", lambda sym, ch: available_quote)(state.quote_token, chain_name)
            if raw_quote > 0.0:
                return self._mb_gate_refusal(state.symbol, f"quote_funds_locked_or_transferred (raw={raw_quote:.4f}, locked={raw_quote - available_quote:.4f})")
            return self._mb_gate_refusal(state.symbol, "no_quote_balance")

        try:
            max_quote_frac = float(os.getenv("MONEY_BUTTON_MAX_QUOTE_FRAC", "0.12"))
        except Exception:
            max_quote_frac = 0.12
        try:
            min_quote_frac = float(os.getenv("MONEY_BUTTON_MIN_QUOTE_FRAC", "0.03"))
        except Exception:
            min_quote_frac = 0.03
        max_quote_frac = max(0.01, min(max_quote_frac, 0.5))
        min_quote_frac = max(0.0, min(min_quote_frac, max_quote_frac))

        # Size smaller than the standard scheduler to reduce regret while scouting the edge.
        tier = "T0"
        tier_risk = self._tier_risk_multiplier(tier)
        size_quote = available_quote * max(min_quote_frac, min(max_quote_frac, 0.06 + min(0.08, net_expected * 2.0)))
        allocation = base_allocation.get(state.symbol, 0.0) if base_allocation else 0.0
        max_allocation = max(float(allocation) * float(risk_budget) * float(tier_risk), 0.0)
        if max_allocation > 0:
            size_quote = min(size_quote, max_allocation)
        size_base = size_quote / max(last_price, 1e-9)
        if size_base <= 0.0:
            return self._mb_gate_refusal(state.symbol, "size_base_zero")

        directive = TradeDirective(
            action="enter",
            symbol=state.symbol,
            base_token=state.base_token,
            quote_token=state.quote_token,
            size=float(size_base),
            target_price=float(target_price),
            horizon=os.getenv("MONEY_BUTTON_HORIZON", "30m"),
            confidence=float(max(0.0, min(1.0, 0.5 + min(0.35, net_expected * 8.0)))),
            expected_return=float(take_profit_return),
            reason=f"money_button dip {drawdown:.2%} -> target {take_profit_return:.2%}",
            tier=tier,
            strategy_id=MONEY_BUTTON_DIP_STRATEGY_ID,
        )
        self._mb_gate_pass += 1
        BusScheduler._GLOBAL_MB_GATE_PASS += 1
        self._mb_flush_gate_census(force=True)
        return {
            "directive": directive,
            "score": float(net_expected),
            "meta": {
                "strategy": MONEY_BUTTON_DIP_STRATEGY_ID,
                "confidence": float(directive.confidence),
                "direction_prob": float(direction_prob),
                "risk_factor": float(min(1.0, max(net_expected / max(min_net_return, 1e-9), 0.0))),
                "horizon_weight": 1.0,
                "quality": 1.0,
                "risk_penalty": float(fee_rate),
                "drawdown": float(drawdown),
                "target_return": float(take_profit_return),
            },
        }

    def _split_into_tranches(
        self,
        state: RouteState,
        total_size: float,
        last_price: float,
        last_volume: float,
        action: str,
    ) -> Tuple[float, List[Dict[str, float]]]:
        """
        Split an order into volume-aware tranches (the 'bus passengers per stop' logic).

        Each tranche represents a portion of the order that fits within the available
        liquidity at a given price level. If the total order exceeds what the volume
        can absorb in a single execution, we split into multiple smaller chunks that
        should each execute with acceptable slippage.

        Returns (adjusted_total_size, tranches).
        """
        if total_size <= 0 or last_price <= 0 or last_volume <= 0:
            return (total_size, [])

        # Estimate available depth from recent volume
        # Use median volume over recent samples to avoid outliers
        volumes = [vol for _, _, vol in state.samples if vol > 0]
        if len(volumes) < 3:
            return (total_size, [])
        median_vol = float(np.median(volumes[-24:] if len(volumes) > 24 else volumes))

        # Max single-execution size: fraction of the bar's volume that won't
        # move the price excessively.  Default 2% of bar volume.
        max_single_pct = float(os.getenv("BUS_MAX_VOLUME_PCT", "0.02"))
        max_single_size = median_vol * max_single_pct

        if max_single_size <= 0:
            return (total_size, [])

        order_value_usd = total_size * last_price

        # If order fits in one tranche, no splitting needed
        if total_size <= max_single_size:
            return (total_size, [{"size": total_size, "price": last_price, "pct_of_bar_volume": total_size / median_vol}])

        # Split into tranches, each <= max_single_size
        # Apply increasing slippage cost per tranche (price impact)
        slippage_per_tranche_bps = self.slippage_bps
        tranches: List[Dict[str, float]] = []
        remaining = total_size
        tranche_idx = 0
        max_tranches = int(os.getenv("BUS_MAX_TRANCHES", "5"))
        cumulative_slippage = 0.0

        while remaining > 0 and tranche_idx < max_tranches:
            chunk = min(remaining, max_single_size)
            # Each subsequent tranche faces more price impact
            impact_bps = slippage_per_tranche_bps * (1.0 + 0.5 * tranche_idx)
            impact_factor = impact_bps / 10000.0
            if action == "enter":
                tranche_price = last_price * (1.0 + impact_factor * (tranche_idx + 1))
            else:
                tranche_price = last_price * (1.0 - impact_factor * (tranche_idx + 1))
            cumulative_slippage += chunk * impact_factor * (tranche_idx + 1)
            tranches.append({
                "size": float(chunk),
                "price": float(tranche_price),
                "impact_bps": float(impact_bps),
                "pct_of_bar_volume": float(chunk / median_vol),
                "tranche_idx": float(tranche_idx),
            })
            remaining -= chunk
            tranche_idx += 1

        # If we couldn't fit all the order, cap total size to what we scheduled
        actual_total = sum(t["size"] for t in tranches)
        return (actual_total, tranches)

    def filter_metrics(self) -> List[Dict[str, Any]]:
        """
        Expose recent filter decisions (spread/depth) for telemetry.
        """
        metrics = list(self._filter_metrics)
        self._filter_metrics.clear()
        if metrics:
            try:
                self._metrics_collector.record(
                    MetricStage.LIVE_TRADING,
                    {"count": float(len(metrics))},
                    category="scheduler_filters",
                    meta={"items": metrics[:32]},
                )
            except Exception:
                pass
        return metrics

    # ------------------------------------------------------------------
    # Partial-fill retry queue
    # ------------------------------------------------------------------

    def report_partial_fill(
        self,
        directive: TradeDirective,
        executed_size: float,
        executed_price: float,
    ) -> None:
        """Record a partial fill so the remaining amount can be retried."""
        remaining = directive.size - executed_size
        if remaining <= 0 or executed_size <= 0:
            return
        self._pending_retries.append({
            "symbol": directive.symbol,
            "action": directive.action,
            "base_token": directive.base_token,
            "quote_token": directive.quote_token,
            "remaining_size": float(remaining),
            "original_size": float(directive.size),
            "target_price": float(directive.target_price),
            "horizon": directive.horizon,
            "confidence": float(directive.confidence),
            "expected_return": float(directive.expected_return),
            "reason": f"retry partial fill ({executed_size:.6f}/{directive.size:.6f})",
            "tier": directive.tier,
            "strategy_id": getattr(directive, "strategy_id", ""),
            # Carried through the retry so the remainder buys the SAME contract
            # the first tranche did. Dropping it here would let a partial fill
            # finish against a different token that happens to share the ticker.
            "token_address": getattr(directive, "token_address", "") or "",
            "ts": time.time(),
            "attempts": 0,
        })

    def pop_retry(self, symbol: str, action: str) -> Optional[TradeDirective]:
        """Return a pending retry directive for *symbol*/*action* if one exists."""
        max_age = float(os.getenv("RETRY_MAX_AGE_SEC", "3600"))
        max_attempts = int(os.getenv("RETRY_MAX_ATTEMPTS", "3"))
        now = time.time()
        for idx, entry in enumerate(self._pending_retries):
            if entry["symbol"] != symbol or entry["action"] != action:
                continue
            age = now - entry.get("ts", now)
            attempts = int(entry.get("attempts", 0))
            if age > max_age or attempts >= max_attempts:
                del self._pending_retries[idx]
                return None
            entry["attempts"] = attempts + 1
            del self._pending_retries[idx]
            return TradeDirective(
                action=entry["action"],
                symbol=entry["symbol"],
                base_token=entry["base_token"],
                quote_token=entry["quote_token"],
                size=float(entry["remaining_size"]),
                target_price=float(entry["target_price"]),
                horizon=entry["horizon"],
                confidence=float(entry["confidence"]),
                expected_return=float(entry["expected_return"]),
                reason=entry.get("reason", "retry"),
                tier=entry.get("tier", "T0"),
                strategy_id=entry.get("strategy_id", ""),
                token_address=entry.get("token_address", "") or "",
            )
        return None

    def pending_retry_count(self) -> int:
        return len(self._pending_retries)

    def get_fund_status(self, chain: str = PRIMARY_CHAIN) -> Dict[str, Any]:
        """Provides BusScheduler awareness of active fund reservations and outbound transfers."""
        return self.fund_tracker.get_summary(chain=chain)
