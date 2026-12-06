import time
import numpy as np
import pytest

from trading.strategies.base import StrategyContext
from trading.strategies.promoted_ensemble import (
    VAR_NAMES,
    VectorizedPromotedEdgeEnsemble,
)


class MockRouteState:
    def __init__(self, symbol: str = "WETH-USDC", chain: str = "base"):
        self.symbol = symbol
        self.chain = chain
        parts = symbol.split("-")
        self.base_token = parts[0] if len(parts) > 1 else "WETH"
        self.quote_token = parts[1] if len(parts) > 1 else "USDC"
        now = time.time()
        self.samples = [(now - 3600.0 + i * 60.0, 2500.0 + i * 0.5, 10.0) for i in range(40)]


def test_promoted_ensemble_initialization():
    ensemble = VectorizedPromotedEdgeEnsemble()
    assert ensemble.strategy_id == "edgeforge_promoted_ensemble"
    assert ensemble.enabled() is True
    assert isinstance(ensemble.matrices_by_symbol, dict)


def test_promoted_ensemble_vectorized_evaluation_speed():
    ensemble = VectorizedPromotedEdgeEnsemble()

    # Create synthetic test matrix with 1,000 promoted genomes
    from trading.strategies.promoted_ensemble import SymbolVectorMatrix

    k = 1000
    mat = SymbolVectorMatrix(
        symbol="WETH-USDC",
        count=k,
        v1_idx=np.zeros(k, dtype=np.int16),
        v2_idx=np.ones(k, dtype=np.int16) * 3,
        v3_idx=np.ones(k, dtype=np.int16) * 9,
        w1=np.ones(k, dtype=np.float64) * 1.5,
        w2=np.ones(k, dtype=np.float64) * 0.8,
        w3=np.ones(k, dtype=np.float64) * 0.5,
        op_type=np.zeros(k, dtype=np.int8), # linear_comb
        threshold=np.full(k, -5.0, dtype=np.float64),
        regime_idx=np.full(k, -1, dtype=np.int16),
        regime_min_z=np.full(k, -0.5, dtype=np.float64),
        expected_return=np.linspace(0.005, 0.015, k),
        holdout_t=np.linspace(2.0, 3.5, k),
        oos_win_rate=np.ones(k, dtype=np.float64) * 0.65,
        signatures=[f"sig_{i}" for i in range(k)],
        formulas=[f"formula_{i}" for i in range(k)],
        chains=["base"] * k,
    )
    ensemble._last_reload_check = time.time() + 9999.0
    ensemble.matrices_by_symbol["WETH-USDC"] = mat
    ensemble.total_promoted_count = k

    state = MockRouteState("WETH-USDC", "base")
    ctx = StrategyContext(
        chain="base",
        last_price=2500.0,
        last_volume=10.0,
        fee_rate=0.001,
        available_quote=100.0,
        available_base=0.0,
        live_trading=False,
    )

    # Warmup
    _ = ensemble.evaluate(state, ctx)

    t0 = time.perf_counter()
    cand = ensemble.evaluate(state, ctx)
    t1 = time.perf_counter()
    duration_ms = (t1 - t0) * 1000.0

    print(f"Vectorized evaluation of 1,000 genomes took {duration_ms:.3f} ms")
    assert duration_ms < 50.0  # Must be fast and cooperative (< 50ms)
    assert cand is not None
    assert cand["directive"].action == "enter"
    assert cand["directive"].expected_return > ctx.fee_rate
    assert "EdgeForge Promoted" in cand["directive"].reason
    assert cand["meta"]["promoted_ensemble"] is True


def test_promoted_ensemble_priority_order():
    ensemble = VectorizedPromotedEdgeEnsemble()
    from trading.strategies.promoted_ensemble import SymbolVectorMatrix

    # Strategy 0 has higher expected return and holdout_t than Strategy 1
    mat = SymbolVectorMatrix(
        symbol="ARB-USDC",
        count=2,
        v1_idx=np.array([0, 0], dtype=np.int16),
        v2_idx=np.array([3, 3], dtype=np.int16),
        v3_idx=np.array([9, 9], dtype=np.int16),
        w1=np.array([1.0, 1.0]),
        w2=np.array([1.0, 1.0]),
        w3=np.array([1.0, 1.0]),
        op_type=np.array([0, 0], dtype=np.int8),
        threshold=np.array([-5.0, -5.0]), # both pass
        regime_idx=np.array([-1, -1], dtype=np.int16),
        regime_min_z=np.array([-0.5, -0.5]),
        expected_return=np.array([0.020, 0.005]), # idx 0 is top priority
        holdout_t=np.array([3.8, 1.9]),
        oos_win_rate=np.array([0.75, 0.55]),
        signatures=["top_tier_signature", "lower_tier_signature"],
        formulas=["top_formula", "lower_formula"],
        chains=["arbitrum", "arbitrum"],
    )
    ensemble._last_reload_check = time.time() + 9999.0
    ensemble.matrices_by_symbol["ARB-USDC"] = mat

    state = MockRouteState("ARB-USDC", "arbitrum")
    ctx = StrategyContext(
        chain="arbitrum",
        last_price=1.25,
        last_volume=100.0,
        fee_rate=0.001,
        available_quote=50.0,
        available_base=0.0,
        live_trading=False,
    )

    cand = ensemble.evaluate(state, ctx)
    assert cand is not None
    # Must award candidate to the top-priority strategy
    assert cand["directive"].expected_return == 0.020
    assert cand["meta"]["signature"] == "top_tier_signature"
    assert cand["meta"]["holdout_t"] == 3.8
