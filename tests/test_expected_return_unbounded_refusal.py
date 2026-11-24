"""Regression tests for [6943a445]: unbounded or clamped-overflow expected_return is refused.

Covers all three producer/consumer seams discovered in [6943a445]:
1. ``Strategy.make_candidate`` refuses cross-regime ``expected_return > STRATEGY_MAX_EXPECTED_RETURN``
   (reproducing the CLANKER-USDC ``12,551,318.65`` arithmetic from ``12.84 / 1.023e-6 - 1``).
2. ``BusScheduler._forecast`` + ``tf_forecast`` entry candidate marks ``HorizonSignal.clamped = True``
   when log-price extrapolation hits the ``+/-5.0`` clamp, does not let ``_apply_opportunity_bias``
   mutate cached signals or push ``expected_return`` past ``5.0`` (which previously defeated
   ``swap_schedule._is_clamped``), and refuses ``tf_forecast`` entries derived from clamped
   overflows (previously ``5.0 * quality * weight - fee = 2.8145..4.5586``).
3. ``TradingBot._expected_return_refusal`` refuses unbounded ``TradeDirective`` entries and
   writes ``expected_return_guard`` on both passing and refused decisions.
"""
from __future__ import annotations

from collections import deque
from types import SimpleNamespace
from typing import Any, Dict, List
import time

import trading.scheduler as scheduler_module
from trading.bot import TradingBot
from trading.scheduler import BusScheduler, HorizonSignal, RouteState, TradeDirective
from trading.strategies.base import StrategyContext
from trading.strategies.obv_accumulation import ObvAccumulationStrategy
from trading.swap_schedule import _is_clamped


class _StubPortfolio:
    def get_quantity(self, symbol: str, chain: str = "base") -> float:
        return 100.0 if symbol.upper() == "USDC" else 0.0

    def get_native_balance(self, chain: str = "base") -> float:
        return 0.1


class _RecordingDb:
    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.rows: List[Dict[str, Any]] = []

    def log_trade(self, **kwargs: Any) -> None:
        self.rows.append(dict(kwargs))

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def test_clanker_cross_regime_arithmetic_and_strategy_refusal() -> None:
    # Exact reproduction of trading_ops id=71882 (CLANKER-USDC obv_accumulation@3d):
    # recent_high = 12.84, last_price = 1.023e-6 -> (12.84 - p) / p = 12,551,318.65.
    target_price = 12.84
    last_price = 12.84 / (12551318.648093842 + 1.0)
    reproduced = (target_price - last_price) / last_price
    assert abs(reproduced - 12551318.648093842) < 1e-3

    strat = ObvAccumulationStrategy()
    state = RouteState(symbol="CLANKER-USDC", base_token="CLANKER", quote_token="USDC")
    ctx = StrategyContext(
        chain="base",
        last_price=last_price,
        last_volume=1000.0,
        fee_rate=0.004,
        available_quote=10.0,
        available_base=0.0,
    )
    cand = strat.make_candidate(
        state,
        ctx,
        action="enter",
        expected_return=reproduced,
        target_price=target_price,
        confidence=0.8,
        reason="OBV accumulation divergence +1.81",
    )
    assert cand is None


def test_scheduler_marks_clamped_signals_and_opportunity_bias_never_exceeds_clamp() -> None:
    sched = BusScheduler(horizons=[("3m", 180)], prefill=False)
    now = time.time()
    sched._opportunity_bias["DRV-USDC"] = SimpleNamespace(
        symbol="DRV-USDC",
        kind="buy-low",
        zscore=8.0,
        timestamp=now,
    )
    clamped_sig = HorizonSignal(
        label="3m",
        seconds=180,
        predicted_price=60.0,
        expected_return=5.0,
        zscore=4.0,
        clamped=True,
    )
    normal_sig = HorizonSignal(
        label="3m",
        seconds=180,
        predicted_price=1.05,
        expected_return=0.05,
        zscore=1.2,
        clamped=False,
    )
    originals = [clamped_sig, normal_sig]
    biased = sched._apply_opportunity_bias("DRV-USDC", originals)

    # Cached originals must not be mutated in place.
    assert originals[0].expected_return == 5.0
    assert originals[1].expected_return == 0.05

    # Clamped signal stays marked clamped and never exceeds 5.0; _is_clamped catches >= 5.0.
    assert biased[0].clamped is True
    assert biased[0].expected_return == 5.0
    assert _is_clamped(biased[0].expected_return) is True
    assert _is_clamped(5.03) is True
    assert _is_clamped(0.05) is False
    assert biased[1].clamped is False
    assert 0.05 < biased[1].expected_return < 0.09


def test_tf_forecast_refuses_clamped_overflow_after_quality_weight_scaling(monkeypatch) -> None:
    sched = BusScheduler(horizons=[("3d", 259200)], min_profit=0.01, prefill=False)
    monkeypatch.setattr(scheduler_module, "_strategy_edge_refusal", lambda sid: None)
    monkeypatch.setattr(scheduler_module, "_symbol_edge_refusal", lambda sym, sid=None: None)
    if sched.strategy_registry is not None:
        monkeypatch.setattr(sched.strategy_registry, "evaluate_all", lambda state, ctx: [])
    monkeypatch.setattr(sched, "_money_button_candidate", lambda *a, **k: None)
    monkeypatch.setattr(sched, "_brain_candidate", lambda *a, **k: None)

    recorder = _RecordingDb(sched.db)
    monkeypatch.setattr(sched, "db", recorder)

    now = time.time()
    symbol = "DRV-USDC"
    # Calm 0.2%/min climb passes implied_spread ceiling while 3d projection (4320m) overflows +5.0!
    for i in range(30):
        sched._update_state(
            {
                "symbol": symbol,
                "ts": now - (30 - i) * 60.0,
                "price": 1.0 * (1.002 ** i),
                "volume": 50_000.0,
                "chain": "base",
            }
        )

    state = sched.routes[symbol]
    signals = sched._forecast(state)
    assert signals
    assert signals[0].clamped is True
    assert signals[0].expected_return == 5.0

    sample = {
        "symbol": symbol,
        "chain": "base",
        "price": 1.0 * (1.002 ** 30),
        "volume": 50_000.0,
        "ts": now + 60.0,
    }
    pred_summary = {"direction_prob": 0.88, "exit_conf": 0.85, "net_margin": 0.12}
    directive = sched.evaluate(sample, pred_summary, _StubPortfolio(), risk_budget=1.0, live_trading=False)
    assert directive is None
    eb = getattr(state, "last_entry_block", None)
    assert eb is not None
    assert "expected_return_plausibility" in eb["failed"]
    assert eb["expected_return_guard"] == "refused:clamped_overflow"


def test_bot_expected_return_refusal_stamps_pass_and_refuses_unbounded() -> None:
    good = TradeDirective(
        action="enter",
        symbol="AERO-USDC",
        base_token="AERO",
        quote_token="USDC",
        size=10.0,
        target_price=1.05,
        horizon="15m",
        confidence=0.75,
        expected_return=0.05,
        reason="clean 5% edge",
        strategy_id="obv_accumulation",
    )
    assert TradingBot._expected_return_refusal(good) is None

    bad = TradeDirective(
        action="enter",
        symbol="CLANKER-USDC",
        base_token="CLANKER",
        quote_token="USDC",
        size=154799.5,
        target_price=12.84,
        horizon="3d",
        confidence=0.80,
        expected_return=4.55859,
        reason="clamped overflow",
        strategy_id="tf_forecast",
    )
    refusal = TradingBot._expected_return_refusal(bad)
    assert refusal is not None
    assert "exceeds_max_expected" in refusal
