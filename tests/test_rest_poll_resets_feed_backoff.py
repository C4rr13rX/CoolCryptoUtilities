"""Regression tests for [5cd3dd65]: feed backoff resets on live REST ticks only.

Prior to [5cd3dd65], ``MarketDataStream.start()`` initialized ``backoff = 5.0``
once outside its ``while`` loop and multiplied ``backoff = min(backoff * 1.2, 300.0)``
on every iteration of ``_rest_only_active``, ``_ws_disabled``, and ``network_outage``
while ``_poll_rest_data`` returned ``None``. Only a websocket recovery could reset
``backoff``, so whenever websockets were disabled or unavailable, ``backoff``
ratcheted to 300s even while REST polls were actively producing live ticks.

Conversely, an empty or offline-snapshot-only poll that merely raises no exception
must NOT reset ``backoff``, or a dead endpoint would be hammered in a tight loop.
"""
from __future__ import annotations

import asyncio
import time
from typing import List

from trading.data_stream import Endpoint, MarketDataStream, RestFetchResult


class _DummySession:
    async def close(self) -> None:
        return None


def _build_rest_stream(symbol: str = "WETH-USDC") -> MarketDataStream:
    stream = MarketDataStream(symbol=symbol)
    stream._http_session = _DummySession()
    stream._offline_enabled = False
    stream._offline_store = None
    stream.consensus_timeout = 1.0
    stream.rest_poll_interval = 0.01
    return stream


def test_poll_rest_data_returns_tick_count_only_on_live_dispatch(monkeypatch) -> None:
    stream = _build_rest_stream()
    ep = Endpoint(
        name="dexscreener",
        ws_template=None,
        subscribe_template=None,
        rest_template="https://api.dexscreener.example/pair",
    )
    stream.endpoints = [ep]
    stream._endpoint_scores = {"dexscreener": 0.0}
    stream._endpoint_order = {"dexscreener": 0}

    dispatched_samples: List[dict] = []

    async def fake_dispatch(sample: dict) -> None:
        dispatched_samples.append(sample)

    async def fast_sleep(_: float) -> None:
        stream._stop_event.set()

    async def fake_fetch_live(batch, base, quote, end_time=None):
        return [(ep, RestFetchResult(price=2500.0, error=None), 0.01)]

    monkeypatch.setattr(stream, "_eligible_rest_endpoints", lambda: [ep])
    monkeypatch.setattr(stream, "_fetch_batch_past_local_stalls", fake_fetch_live)
    monkeypatch.setattr(stream, "_confirm_consensus", lambda name, price: (True, False, price, 1.0))
    monkeypatch.setattr(stream, "_accept_consensus_price", lambda *a, **k: True)
    monkeypatch.setattr(stream, "_dispatch", fake_dispatch)
    monkeypatch.setattr("trading.data_stream.asyncio.sleep", fast_sleep)

    ticks = asyncio.run(stream._poll_rest_data(0.05))
    assert ticks == 1
    assert len(dispatched_samples) == 1

    # Converse: an empty/error poll that raises NO exception must return 0 ticks.
    stream._stop_event.clear()

    async def fake_fetch_empty(batch, base, quote, end_time=None):
        return [(ep, RestFetchResult(price=None, error="empty"), 0.01)]

    async def fake_consensus_fail(cooldown_only: bool = False) -> bool:
        return False

    monkeypatch.setattr(stream, "_fetch_batch_past_local_stalls", fake_fetch_empty)
    monkeypatch.setattr(stream, "_handle_consensus_failure", fake_consensus_fail)

    ticks_empty = asyncio.run(stream._poll_rest_data(0.05))
    assert ticks_empty == 0
    assert len(dispatched_samples) == 1


def test_rest_only_loop_keeps_backoff_at_floor_when_polls_produce_ticks(monkeypatch) -> None:
    stream = _build_rest_stream()
    now = time.time()
    stream._rest_only_mode = True
    stream._rest_only_last_check = now
    stream._rest_only_retry = 3600.0

    observed_durations: List[float] = []

    async def fake_poll_with_ticks(duration: float) -> int:
        observed_durations.append(duration)
        if len(observed_durations) >= 30:
            stream._stop_event.set()
        return 2

    async def noop() -> None:
        return None

    async def fast_sleep(_: float) -> None:
        return None

    monkeypatch.setattr(stream, "_poll_rest_data", fake_poll_with_ticks)
    monkeypatch.setattr(stream, "_refresh_reference_price", noop)
    monkeypatch.setattr("trading.data_stream.asyncio.sleep", fast_sleep)

    async def runner() -> None:
        try:
            await stream.start()
        finally:
            await stream.stop()

    asyncio.run(runner())
    assert len(observed_durations) == 30
    assert all(d == 5.0 for d in observed_durations), f"Expected flat 5.0s floor, got {observed_durations}"


def test_rest_only_loop_grows_backoff_to_300s_cap_when_polls_produce_zero_ticks(monkeypatch) -> None:
    stream = _build_rest_stream()
    now = time.time()
    stream._rest_only_mode = True
    stream._rest_only_last_check = now
    stream._rest_only_retry = 3600.0

    observed_durations: List[float] = []

    async def fake_poll_zero_ticks(duration: float) -> int:
        observed_durations.append(duration)
        if len(observed_durations) >= 28:
            stream._stop_event.set()
        return 0

    async def noop() -> None:
        return None

    async def fast_sleep(_: float) -> None:
        return None

    monkeypatch.setattr(stream, "_poll_rest_data", fake_poll_zero_ticks)
    monkeypatch.setattr(stream, "_refresh_reference_price", noop)
    monkeypatch.setattr("trading.data_stream.asyncio.sleep", fast_sleep)

    async def runner() -> None:
        try:
            await stream.start()
        finally:
            await stream.stop()

    asyncio.run(runner())
    assert len(observed_durations) == 28
    assert observed_durations[0] == 5.0
    assert observed_durations[1] > observed_durations[0]
    assert observed_durations[-1] == 300.0
