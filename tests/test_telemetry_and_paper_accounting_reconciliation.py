"""Discriminating tests for telemetry, paper-accounting, and UI dollar reconciliation.

Uses isolated SQLite/in-memory stubs, fake credentials, and mocked SwapService execution only.
Never places, signs, routes, or schedules real orders or mutates production books.
"""
from __future__ import annotations

import json
import sqlite3
import sys
import time
from types import SimpleNamespace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WEB_ROOT = ROOT / "web"
for p in (str(ROOT), str(WEB_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)


def test_check_ghost_excludes_entry_arbitration_audit_rows_from_top_refusal(tmp_path, monkeypatch) -> None:
    """Step 3 GHOST must name the real gate refusing entries, not entry-arbitration audit traces."""
    from scripts import live_path_check as lpc

    db_file = tmp_path / "ops.db"
    con = sqlite3.connect(str(db_file))
    now = 1_800_000_000.0
    con.execute("CREATE TABLE trading_ops (ts REAL, action TEXT, status TEXT)")
    rows = (
        [(now - 60, "enter", "ghost_candidate_quote_ok")] * 20
        + [(now - 50, "hold", "entry-arbitration")] * 36
        + [(now - 40, "hold", "entry-predropped-edge-ban")] * 31
        + [(now - 30, "hold", "entry-refused-lattice")] * 4
    )
    con.executemany("INSERT INTO trading_ops(ts, action, status) VALUES (?, ?, ?)", rows)
    con.commit()
    con.close()

    monkeypatch.setattr(lpc, "_db", lambda: sqlite3.connect(f"file:{db_file.as_posix()}?mode=ro", uri=True))
    link = lpc.check_ghost(now)

    assert link.ok is False
    assert "entry-arbitration" not in link.detail
    assert "top refusal entry-predropped-edge-ban x31" in link.detail


def test_bus_schedule_omits_fake_licensed_clips_when_halted_and_filters_edge_banned_routes(monkeypatch) -> None:
    """BusScheduleView must not fabricate $1.10 licensed live routes while halted or include symbol-edge-banned pairs."""
    import os
    import django

    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "coolcrypto_dashboard.settings")
    django.setup()

    from rest_framework.test import APIRequestFactory
    from services import symbol_edge_gate
    from telemetry import views as tv

    monkeypatch.setenv("PYTEST_CURRENT_TEST", "bus_schedule_test")
    monkeypatch.setattr(tv, "_recent_live_swaps_fast", lambda db=None: [])
    monkeypatch.setattr(tv, "_cached_state_positions", lambda db=None: {})
    monkeypatch.setattr(tv, "_ro_sqlite_json_kv", lambda db, key, default: default)
    monkeypatch.setattr(
        tv,
        "_cached_accounting",
        lambda db=None: {"ghost": {"closed": 722, "net_profit": -7.2457}, "live": {"closed": 21, "net_profit": -0.1782}},
    )
    monkeypatch.setattr(tv, "_load_report", lambda path: {"ghost_collection_ready": True})

    # Case A: Live lane halted with $0.00 recommended_live_usd and 0 approved strategies
    halted_snapshot = {
        "timestamp": 1_800_000_000.0,
        "scheduler": [],
        "positions": {},
        "transition_plan": {
            "risk_flags": {
                "halt_live": True,
                "halt_reason": "ghost_validation_block",
                "recommended_live_usd": 0.0,
                "min_clip_usd": 0.25,
            },
            "bus_actions": [{"action": "freeze_live", "reason": "no_wins", "usd_value": 0.0}],
        },
    }
    monkeypatch.setattr(tv, "_cached_latest_snapshot", lambda db=None: halted_snapshot)
    monkeypatch.setattr(
        tv,
        "strategy_readiness",
        lambda include_lifetime=False: {
            "strategies": [],
            "ghost_ready_ids": ["atf_static"],
            "live_ready_ids": [],
            "ghost_ready": True,
            "live_ready": False,
            "is_live_trading": False,
            "counts": {"total": 1, "ghost_ready": 1, "live_ready": 0},
        },
    )
    monkeypatch.setattr(tv, "get_db", lambda: SimpleNamespace())

    req = APIRequestFactory().get("/api/telemetry/bus/schedule/")
    resp_halted = tv.BusScheduleView.as_view()(req)
    assert resp_halted.status_code == 200
    live_halted = resp_halted.data["live"]
    assert live_halted["halted"] is True
    assert live_halted["recommended_live_usd"] == 0.0
    licensed_when_halted = [
        item for item in live_halted["schedule"] if item.get("action") == "licensed_live_route"
    ]
    assert licensed_when_halted == [], (
        f"Halted live lane with $0.00 recommended_live_usd fabricated active licensed routes: {licensed_when_halted}"
    )

    # Case B: Live lane unhalted with an approved strategy, MORPHO-USDC banned by symbol_edge_gate
    active_snapshot = {
        "timestamp": 1_800_000_010.0,
        "scheduler": [
            {"symbol": "WETH-USDC", "status": "active", "price": 1700.0},
            {"symbol": "WETH-USDT", "status": "active", "price": 1701.0},
            {"symbol": "MORPHO-USDC", "status": "active", "price": 1.25},
        ],
        "positions": {},
        "transition_plan": {
            "risk_flags": {
                "halt_live": False,
                "halt_reason": None,
                "recommended_live_usd": 1.25,
                "min_clip_usd": 0.50,
            },
            "bus_actions": [],
        },
    }
    monkeypatch.setattr(tv, "_cached_latest_snapshot", lambda db=None: active_snapshot)
    monkeypatch.setattr(
        tv,
        "strategy_readiness",
        lambda include_lifetime=False: {
            "strategies": [],
            "ghost_ready_ids": ["money_button_dip"],
            "live_ready_ids": ["money_button_dip"],
            "ghost_ready": True,
            "live_ready": True,
            "is_live_trading": False,
            "counts": {"total": 1, "ghost_ready": 1, "live_ready": 1},
        },
    )
    monkeypatch.setattr(
        symbol_edge_gate,
        "refusal_reason",
        lambda sym, strategy_id=None: "t=-3.44 on excess return" if str(sym).upper() == "MORPHO-USDC" else None,
    )

    resp_active = tv.BusScheduleView.as_view()(req)
    assert resp_active.status_code == 200
    sched_syms = {item["symbol"]: item for item in resp_active.data["live"]["schedule"] if item.get("symbol")}
    assert "MORPHO-USDC" not in sched_syms, "Symbol-edge-banned MORPHO-USDC must not be advertised as gate-clean"
    assert "WETH-USDT" in sched_syms
    assert sched_syms["WETH-USDT"]["usd_value"] == pytest.approx(1.25)


def test_multi_wallet_single_fallback_and_readiness_reconcile_stablecoin_usd(monkeypatch) -> None:
    """MultiWalletListView single-wallet fallback and telemetry wallet_state must reconcile frozen USDC / 0-USD USDT marks."""
    import os
    import django

    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "coolcrypto_dashboard.settings")
    django.setup()

    from django.contrib.auth import get_user_model
    from rest_framework.test import APIRequestFactory, force_authenticate
    from services import wallet_reconciliation
    from telemetry import views as tv
    from walletpanel import views as wv

    now_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    raw_snapshot = {
        "wallet": "0x291c854811e92906a658Fb94Aa511bF919f968ad",
        "updated_at": now_iso,
        "totals": {"usd": 23.6557},
        "balances": [
            {"chain": "base", "token": "0x833", "symbol": "USDC", "quantity": "4.033782", "usd": 18.1865},
            {"chain": "base", "token": "0xfde", "symbol": "USDT", "quantity": "5.009428", "usd": 0.0},
            {"chain": "base", "token": "0x000", "symbol": "ETH", "quantity": "0.00321468", "usd": 5.4692},
        ],
        "transfers": {},
        "nfts": [],
    }
    monkeypatch.setattr(wv, "load_wallet_state", lambda *a, **kw: dict(raw_snapshot))
    monkeypatch.setattr(wallet_reconciliation, "load_wallet_state", lambda: dict(raw_snapshot))
    monkeypatch.setattr(wallet_reconciliation, "_prefer_fresher_db_balances", lambda snap, addr: snap)
    monkeypatch.setattr(wv.multi_wallet_manager, "load_wallets", lambda user=None: [])

    User = get_user_model()
    user = SimpleNamespace(is_authenticated=True, pk=1, id=1, username="fake_op")
    req = APIRequestFactory().get("/api/wallet/wallets/")
    force_authenticate(req, user=user)
    resp = wv.MultiWalletListView.as_view()(req)

    expected_total = 4.033782 + 5.009428 + 5.4692
    assert resp.status_code == 200
    assert resp.data["totals"]["usd"] == pytest.approx(expected_total, abs=0.02)
    assert resp.data["wallets"][0]["usd"] == pytest.approx(expected_total, abs=0.02)
    by_sym = {row["symbol"]: row for row in resp.data["balances"]}
    assert by_sym["USDC"]["usd"] == pytest.approx(4.033782, abs=1e-4)
    assert by_sym["USDT"]["usd"] == pytest.approx(5.009428, abs=1e-4)

    # Also verify telemetry readiness wallet_state reconciliation removes bogus USDT dust classification
    stale_ws = {
        "wallet": "guardian",
        "focus_chain": "base",
        "stable_usd": 18.18649773,
        "stable_usd_total": 18.18649773,
        "capital_total_usd": 23.65569773,
        "dust_tokens": ["USDT"],
        "dust_threshold_usd": 0.05,
    }
    reconciled_snap = wallet_reconciliation.reconciled_wallet_snapshot("guardian")
    fixed_ws = tv.reconcile_readiness_wallet_state(stale_ws, reconciled_snap)
    assert fixed_ws["stable_usd"] == pytest.approx(4.033782 + 5.009428, abs=1e-4)
    assert fixed_ws["capital_total_usd"] == pytest.approx(expected_total, abs=0.02)
    assert "USDT" not in (fixed_ws.get("dust_tokens") or [])


@pytest.mark.django_db
def test_agent_research_get_is_read_only_and_separates_unverified_tx_hashes_and_synthetic_bars(
    tmp_path, monkeypatch
) -> None:
    """AgentResearch GET endpoints must not write to SQLite, must flag non-66-char tx hashes, and must block synthetic-bar live graduation."""
    import os
    import django

    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "coolcrypto_dashboard.settings")
    django.setup()

    from rest_framework.test import APIRequestFactory
    from agentresearch import engine as ar_engine
    from agentresearch import views as ar_views
    from services.swap_service import SwapOutcome

    # 1. GET handlers must not call write-seeding helpers
    def _forbid_seed(*_a, **_kw):
        raise AssertionError("HTTP GET must not execute get_or_create seeding writes")

    monkeypatch.setattr(ar_engine.RESEARCH_COORDINATOR, "ensure_default_agents", _forbid_seed)
    monkeypatch.setattr(ar_engine.VaultManager, "ensure_default_settlement_wallets", _forbid_seed)
    monkeypatch.setattr(ar_engine.AlphaWalletResearcher, "ensure_default_alpha_wallets", _forbid_seed)

    req_status = APIRequestFactory().get("/api/agent-research/status/")
    resp_status = ar_views.AgentResearchStatusView.as_view()(req_status)
    assert resp_status.status_code == 200

    req_alpha = APIRequestFactory().get("/api/agent-research/alpha-wallets/")
    resp_alpha = ar_views.AlphaWalletsView.as_view()(req_alpha)
    assert resp_alpha.status_code == 200

    # Default alpha wallet templates must never fabricate active live mirroring or fake realized live PnL
    for item in ar_engine.AlphaWalletResearcher.DEFAULT_ALPHA_WALLETS:
        assert not item.get("is_mirror_active"), f"Default alpha wallet fabricated is_mirror_active=True: {item}"
        assert float(item.get("live_confirm_net_pnl_usd") or 0.0) == 0.0

    # 2. _trade_dict must distinguish 34-char UUID fake hashes from 66-char settled swap hashes
    now_dt = django.utils.timezone.now()
    fake_trade = SimpleNamespace(
        pk=1,
        agent_id="agy_market_trader",
        agent=SimpleNamespace(name="Trader"),
        strategy=None,
        strategy_id="",
        trade_mode="live",
        chain="arbitrum",
        symbol="WETH-USDC",
        side="buy",
        notional_usd=0.25,
        entry_price=2850.0,
        exit_price=2861.4,
        quantity=0.000088,
        gross_pnl_usd=0.0414,
        fees_usd=0.0015,
        net_pnl_usd=0.0399,
        return_pct=0.1596,
        status="closed",
        tx_hash="0x82e6a29a66d3441fa49b4a250e24fe8f",  # 34-char UUID fake hash
        entry_time=now_dt,
        exit_time=now_dt,
        exit_reason="alpha_wallet_follow_sync",
        metadata={},
    )
    mocked_swap = SwapOutcome(
        ok=True,
        broadcast=True,
        tx_hash="0x" + ("ab" * 32),
        route="UniswapV3",
        confirmed=True,
    )
    real_trade = SimpleNamespace(**{**fake_trade.__dict__, "pk": 2, "tx_hash": mocked_swap.tx_hash})

    d_fake = ar_views._trade_dict(fake_trade)
    d_real = ar_views._trade_dict(real_trade)
    assert d_fake["tx_verified"] is False
    assert d_real["tx_verified"] is True

    # 3. Synthetic O-U fallback bars must be explicitly tagged synthetic and ineligible for live graduation
    monkeypatch.setattr(ar_engine, "HISTORICAL_ROOT", tmp_path / "empty_ohlcv")
    bars = ar_engine.GhostResearchSimulator.load_historical_bars("base", "NONEXISTENT-USDC", limit=60)
    assert bars and all(b.get("synthetic") is True for b in bars)
    assert ar_engine.GraduationCoordinator.bars_are_corroborated(bars) is False


@pytest.mark.django_db
def test_trading_agent_separates_unexecuted_proposals_from_closed_outcomes_and_dedups_constraints(monkeypatch) -> None:
    """TradingAgent performance_snapshot / PromoteView must not count unexecuted JSON proposals as closed trades, and _record_decision must deduplicate."""
    import os
    import django

    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "coolcrypto_dashboard.settings")
    django.setup()

    from rest_framework.test import APIRequestFactory, force_authenticate
    from tradingagent import engine as ta_engine
    from tradingagent import views as ta_views
    from tradingagent.models import AgentConfig, AgentRun, Constraint, Experiment, RiskTier

    AgentRun.objects.all().delete()
    Constraint.objects.all().delete()
    Experiment.objects.all().delete()

    cfg = AgentConfig.load()
    cfg.tier = RiskTier.GHOST
    cfg.save()

    # Create a completed run with 25 unexecuted LLM exit proposals and 0 actual executed trades
    run = AgentRun.objects.create(
        agent="agy",
        status=AgentRun.Status.COMPLETED,
        trades_opened=5,
        trades_closed=25,
        net_pl=0.0,
    )

    perf = ta_engine.performance_snapshot()
    assert perf["proposed_trades_opened"] == 5
    assert perf["proposed_trades_closed"] == 25
    assert perf["trades_opened"] == 0
    assert perf["trades_closed"] == 0

    req = APIRequestFactory().post("/api/trading-agent/promote/", {"direction": "up"}, format="json")
    force_authenticate(req, user=SimpleNamespace(is_authenticated=True, pk=1, id=1, username="fake_op"))
    resp = ta_views.PromoteView.as_view()(req)
    assert resp.status_code == 409
    assert "0 closed trades" in str(resp.data.get("detail") or "")

    # Duplicate constraints / experiments across repeated passes must not multiply rows
    decision = {
        "new_constraints": [{"kind": "entry", "rule": "EDGEFORGE GA [BASE:WETH-USDC]: Z > 1.5", "rationale": "r1"}],
        "new_experiments": [{"hypothesis": "WETH dip reverts in 15m", "metric": "net_pl", "target": 0.05, "min_trades": 20}],
    }
    ta_engine._record_decision(run, decision, cfg)
    ta_engine._record_decision(run, decision, cfg)
    assert Constraint.objects.filter(rule="EDGEFORGE GA [BASE:WETH-USDC]: Z > 1.5").count() == 1
    assert Experiment.objects.filter(hypothesis="WETH dip reverts in 15m").count() == 1


def test_duplicate_committed_ghost_outcome_evicts_zombie_slot_without_double_counting_or_touching_live(
    monkeypatch,
) -> None:
    """When record_trade_outcome returns False (outcome_id_already_committed), ghost slots must be evicted without double-counting P/L or evicting live positions."""
    import asyncio
    from unittest import mock
    from trading.bot import TradingBot

    class _DupDb:
        def __init__(self) -> None:
            self.logged: list[dict] = []
            self.saved_states: list[dict] = []

        def record_trade_outcome(self, **kwargs) -> bool:
            return False  # Already committed by peer bot / prior run

        def log_trade(self, **kwargs) -> bool:
            self.logged.append(kwargs)
            return True

        def load_state(self) -> dict:
            return {"ghost_trading": {"positions": {}}}

        def save_state(self, state: dict) -> None:
            self.saved_states.append(state)

        def get_pair_adjustment(self, symbol: str) -> dict:
            return {}

        def fetch_market_samples_for(self, *a, **kw) -> list:
            return []

        def fetch_trade_fills(self, *a, **kw) -> list:
            return []

    class _Noop:
        def __getattr__(self, _name: str):
            return lambda *a, **kw: None

    ledger_records: list = []
    bot = TradingBot.__new__(TradingBot)
    TradingBot._ensure_runtime_state(bot)
    bot.db = _DupDb()
    bot.strategy_ledger = SimpleNamespace(
        is_live_approved=lambda _sid: False,
        may_place_live_order=lambda _sid: False,
        record=lambda *a, **kw: ledger_records.append((a, kw)),
    )
    bot.portfolio = SimpleNamespace(
        holdings={},
        get_quantity=lambda *a, **kw: 100.0,
        get_native_balance=lambda *a, **kw: 0.01,
    )
    bot.swap_validator = SimpleNamespace(validate=lambda **kw: (True, {}, []))
    bot.pipeline = SimpleNamespace(decision_threshold=0.58)
    bot.metrics = _Noop()
    bot.scheduler = _Noop()
    bot.memory = _Noop()
    bot.graph = _Noop()
    bot.rotator = _Noop()
    bot.equilibrium = SimpleNamespace(observe=lambda **kw: None, is_equilibrium=lambda: False, score=lambda: 0.0)
    bot._buffer = _Noop()
    bot.positions = {}
    bot.active_exposure = {"WETH-USDT": 0.50}
    bot.bus_routes = {}
    bot.sim_native_balances = {}
    bot.sim_quote_balances = {("base", "USDT"): 24.50}
    bot.stable_tokens = {"USDC", "USDT"}
    bot.primary_chain = "base"
    bot.live_trading_enabled = False
    bot.ghost_session_id = 2
    bot._ghost_trade_counter = 0
    bot.max_trade_share = 0.5
    bot.gas_buffer_multiplier = 1.5
    bot.total_trades = 0
    bot.wins = 0
    bot.total_profit = 0.0
    bot.realized_profit = 0.0
    bot.stable_bank = 0.0
    bot._bridge = None
    bot._reflex_block_reason = None
    bot._reflex_blocked_until = 0.0
    bot._live_total_pnl = 0.0
    bot._live_peak_pnl = 0.0
    bot._live_consecutive_losses = 0
    bot._circuit_breaker_max_losses = 99
    bot._circuit_breaker_max_drawdown = 1e9
    bot._auto_execute_approved = False
    bot._nash_equilibrium_reached = False
    bot._insufficient_quote_last_ts = {}

    now = 1_800_000_000.0
    bot.positions["WETH-USDT"] = {
        "symbol": "WETH-USDT",
        "chain": "base",
        "mode": "ghost",
        "strategy_id": "atf_static",
        "size": 0.0003,
        "entry_price": 1700.0,
        "target_price": 1710.0,
        "entry_ts": now - 96_000.0,
        "ts": now - 96_000.0,
        "trade_id": "2:WETH-USDT:already_closed",
        "exit_sequence": 0,
        "entry_confidence": 0.8,
    }

    async def _no_sync(self, *a, **kw):
        return None

    with mock.patch.object(TradingBot, "_run_wallet_sync", _no_sync):
        dec = asyncio.run(
            bot._interpret_predictions(
                None,
                {"symbol": "WETH-USDT", "price": 1715.0, "ts": now, "chain": "base", "volume": 100.0},
                None,
                pred_summary={"exit_conf": 0.8, "direction_prob": 0.5, "delta": 0.0, "net_margin": 0.0, "net_pnl": 0.0},
                brain_summary={},
            )
        )

    assert dec["status"] == "duplicate-outcome"
    assert dec["reason"] == "outcome_id_already_committed"
    assert "WETH-USDT" not in bot.positions, "Already-committed ghost position must be evicted from self.positions"
    assert "WETH-USDT" not in bot.active_exposure
    assert bot.total_trades == 0
    assert bot.total_profit == 0.0
    assert ledger_records == []


def test_bus_schedule_drops_already_closed_zombie_ghost_positions_and_orphan_exit_directives(
    tmp_path, monkeypatch
) -> None:
    """BusScheduleView must not display zombie ghost positions already closed in trade_outcomes or orphan ghost exit directives."""
    import os
    import django

    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "coolcrypto_dashboard.settings")
    django.setup()

    from rest_framework.test import APIRequestFactory
    from telemetry import views as tv

    db_file = tmp_path / "bus_zombie.db"
    con = sqlite3.connect(str(db_file))
    con.execute("CREATE TABLE trading_ops (id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, wallet TEXT, chain TEXT, symbol TEXT, action TEXT, status TEXT, details TEXT)")
    con.execute("CREATE TABLE kv_store (key TEXT PRIMARY KEY, value TEXT)")
    con.execute("INSERT INTO kv_store(key, value) VALUES ('state', ?)", (json.dumps({"ghost_trading": {"positions": {}}}),))
    con.execute(
        "CREATE TABLE trade_outcomes ("
        "outcome_id TEXT PRIMARY KEY, trade_id TEXT, ts REAL, wallet TEXT, chain TEXT, symbol TEXT, "
        "session_id INTEGER, base_token TEXT, quote_token TEXT, pnl_currency TEXT, "
        "entry_price REAL, exit_price REAL, quantity REAL, gross_profit REAL, fee_cost REAL, "
        "checkpoint REAL, net_profit REAL, status TEXT, details TEXT)"
    )
    con.execute(
        "INSERT INTO trade_outcomes VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            "2:WETH-USDT:zombie1:exit:1", "2:WETH-USDT:zombie1", 1_800_000_000.0, "ghost", "base", "WETH-USDT",
            2, "WETH", "USDT", "USD", 1700.0, 1699.0, 0.0003, -0.0003, 0.0076, 0.0, -0.0079, "closed",
            json.dumps({"mode": "ghost", "strategy_id": "atf_static"}),
        ),
    )
    con.commit()
    con.close()

    zombie_snapshot = {
        "timestamp": 1_800_000_050.0,
        "scheduler": [
            {
                "symbol": "ETH-USDT",
                "status": "active",
                "price": 1700.0,
                "last_update": 1_800_000_050.0,
                "last_directive": {
                    "action": "exit",
                    "size": 0.001607,
                    "target_price": 1700.0,
                    "horizon": "10m",
                    "confidence": 0.7,
                    "reason": "orphan exit with zero open ghost positions",
                    "strategy_id": "tf_forecast",
                },
            },
            {
                "symbol": "VVV-USDC",
                "status": "active",
                "price": 2.50,
                "last_update": 1_800_000_050.0,
                "last_directive": {
                    "action": "enter",
                    "size": 0.20,
                    "target_price": 2.60,
                    "horizon": "15m",
                    "confidence": 0.75,
                    "reason": "valid ghost entry candidate",
                    "strategy_id": "atf_static",
                },
            },
        ],
        "positions": {
            "WETH-USDT": {
                "symbol": "WETH-USDT",
                "mode": "ghost",
                "size": 0.0003,
                "entry_price": 1700.0,
                "trade_id": "2:WETH-USDT:zombie1",
                "strategy_id": "atf_static",
                "entry_ts": 1_799_900_000.0,
            }
        },
        "transition_plan": {"risk_flags": {"halt_live": True, "halt_reason": "ghost_validation_block"}},
    }

    monkeypatch.setenv("PYTEST_CURRENT_TEST", "bus_zombie_test")
    monkeypatch.setenv("TRADING_DB_PATH", str(db_file))
    monkeypatch.setattr(tv, "_cached_latest_snapshot", lambda db=None: zombie_snapshot)
    monkeypatch.setattr(tv, "_recent_live_swaps_fast", lambda db=None: [])
    monkeypatch.setattr(tv, "_STATE_POSITIONS_CACHE_TIME", 0.0)
    monkeypatch.setattr(tv, "_ACCOUNTING_CACHE_TIME", 0.0)
    monkeypatch.setattr(tv, "get_db", lambda: SimpleNamespace(path=str(db_file)))
    monkeypatch.setattr(
        tv,
        "strategy_readiness",
        lambda include_lifetime=False: {
            "strategies": [],
            "ghost_ready_ids": ["atf_static"],
            "live_ready_ids": [],
            "ghost_ready": True,
            "live_ready": False,
            "is_live_trading": False,
            "counts": {"total": 1, "ghost_ready": 1, "live_ready": 0},
        },
    )

    req = APIRequestFactory().get("/api/telemetry/bus/schedule/")
    resp = tv.BusScheduleView.as_view()(req)
    assert resp.status_code == 200
    assert resp.data["accounting"]["ghost"]["open"] == 0
    ghost_items = resp.data["ghost"]["schedule"]
    ghost_pairs = {(item["symbol"], item["action"]) for item in ghost_items}
    assert ("WETH-USDT", "hold") not in ghost_pairs, f"Closed zombie ghost position leaked into ghost.schedule: {ghost_items}"
    assert ("ETH-USDT", "exit") not in ghost_pairs, f"Orphan ghost exit directive leaked into ghost.schedule: {ghost_items}"
    assert ("VVV-USDC", "enter") in ghost_pairs


def test_strategy_readiness_reconciles_settled_live_outcomes_and_bounds_is_live_trading_to_approved(
    tmp_path, monkeypatch
) -> None:
    """strategy_readiness must reconcile settled live trades/profit from trade_outcomes when ledger/registry are zero/NUL and keep is_live_trading False when unapproved."""
    import os
    import django

    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "coolcrypto_dashboard.settings")
    django.setup()

    from services import strategy_registry
    from telemetry import views as tv
    from trading.strategies import ledger as ledger_mod

    db_file = tmp_path / "readiness_live.db"
    con = sqlite3.connect(str(db_file))
    con.execute("CREATE TABLE trading_ops (id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, status TEXT, details TEXT)")
    con.execute(
        "CREATE TABLE trade_outcomes ("
        "outcome_id TEXT PRIMARY KEY, trade_id TEXT, ts REAL, wallet TEXT, status TEXT, "
        "entry_price REAL, exit_price REAL, quantity REAL, gross_profit REAL, fee_cost REAL, net_profit REAL, details TEXT)"
    )
    valid_tx = "0x" + ("cd" * 32)
    con.execute(
        "INSERT INTO trading_ops(ts, status, details) VALUES (?, 'live-exit', ?)",
        (1_788_400_000.0, json.dumps({"outcome_id": "live1", "trade_id": "t1", "tx_hash": valid_tx})),
    )
    con.execute(
        "INSERT INTO trade_outcomes VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            "live1", "t1", 1_788_400_000.0, "live", "closed",
            1700.0, 1690.0, 0.01, -0.10, 0.086371, -0.186371,
            json.dumps({"mode": "live", "strategy_id": "atf_static"}),
        ),
    )
    # Annulled row must never be counted
    con.execute(
        "INSERT INTO trade_outcomes VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            "annul1", "t2", 1_788_400_100.0, "live", "annulled",
            1700.0, 1680.0, 0.01, -0.20, 0.01, -0.21,
            json.dumps({"mode": "live", "strategy_id": "atf_static"}),
        ),
    )
    con.commit()
    con.close()

    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    ledger_file = data_dir / "strategy_ledger.json"
    ledger_file.write_text(
        json.dumps(
            {
                "atf_static": {
                    "ghost": {"trades": 6, "wins": 0, "total_profit": -0.0519},
                    "live": {"trades": 0, "wins": 0, "total_profit": 0.0},
                    "live_approved": False,
                }
            }
        ),
        encoding="utf-8",
    )
    nul_reg = data_dir / "strategy_registry.json"
    nul_reg.write_bytes(b"\x00" * 8192)

    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setenv("TRADING_DB_PATH", str(db_file))
    monkeypatch.setattr(tv, "ROOT", tmp_path)
    monkeypatch.setattr(tv, "_STRATEGY_READINESS_CACHE_TIME", 0.0)
    monkeypatch.setattr(tv, "_STRATEGY_READINESS_MTIME_NS", -1)
    monkeypatch.setattr(strategy_registry, "REGISTRY_PATH", nul_reg)
    monkeypatch.setattr(ledger_mod.StrategyLedger, "DEFAULT_PATH", ledger_file)

    res = tv.strategy_readiness(include_lifetime=True)
    by_sid = {r["strategy_id"]: r for r in res["strategies"]}
    assert "atf_static" in by_sid
    assert by_sid["atf_static"]["live_approved"] is False
    assert by_sid["atf_static"]["live_trades"] == 1
    assert by_sid["atf_static"]["live_profit"] == pytest.approx(-0.186371)
    assert by_sid["atf_static"]["lifetime"]["live"]["trades"] == 1
    assert res["is_live_trading"] is False, "Demoted historical live trades must not report halted lane as actively live-trading"


def test_live_path_check_ranks_active_non_flood_ledger_and_falls_back_on_unreadable_registry(
    tmp_path, monkeypatch
) -> None:
    """check_ledger must rank active non-flood strategies first, and check_profit must fall back to settled trade_outcomes when strategy_registry.json is unreadable."""
    from scripts import live_path_check as lpc
    from services import strategy_registry
    from trading.strategies import ledger as ledger_mod

    fake_ledger_data = {
        "grad_ar_bas_baseca": {"ghost": {"trades": 0, "wins": 0}},
        "discovered_edgeforge_abcdef123456_112233": {"ghost": {"trades": 3, "wins": 0}},
        "rsi_reversal@1w": {"ghost": {"trades": 27, "wins": 0}},
        "atf_static": {"ghost": {"trades": 6, "wins": 0}},
    }
    monkeypatch.setattr(ledger_mod, "StrategyLedger", lambda: SimpleNamespace(_data=fake_ledger_data))
    ledger_link = lpc.check_ledger()
    assert ledger_link.ok is True
    assert ledger_link.detail.startswith("rsi_reversal@1w 0/27; atf_static 0/6")

    db_file = tmp_path / "profit_fallback.db"
    con = sqlite3.connect(str(db_file))
    con.execute("CREATE TABLE trading_ops (id INTEGER PRIMARY KEY AUTOINCREMENT, status TEXT, details TEXT)")
    con.execute(
        "CREATE TABLE trade_outcomes ("
        "outcome_id TEXT PRIMARY KEY, trade_id TEXT, wallet TEXT, status TEXT, "
        "entry_price REAL, exit_price REAL, quantity REAL, gross_profit REAL, fee_cost REAL, net_profit REAL, details TEXT)"
    )
    tx1 = "0x" + ("11" * 32)
    tx2 = "0x" + ("22" * 32)
    con.execute("INSERT INTO trading_ops(status, details) VALUES ('live-exit', ?)", (json.dumps({"outcome_id": "o1", "tx_hash": tx1}),))
    con.execute("INSERT INTO trading_ops(status, details) VALUES ('live-exit', ?)", (json.dumps({"outcome_id": "o2", "tx_hash": tx2}),))
    con.execute("INSERT INTO trade_outcomes VALUES ('o1','t1','live','closed',100,99,1,-0.05,0.05,-0.10,'{\"mode\":\"live\"}')")
    con.execute("INSERT INTO trade_outcomes VALUES ('o2','t2','live','closed',100,99.5,1,-0.0154,0.0628,-0.0782,'{\"mode\":\"live\"}')")
    con.execute("INSERT INTO trade_outcomes VALUES ('o3','t3','live','annulled',100,90,1,-0.13,0.0156,-0.1456,'{\"mode\":\"live\"}')")
    con.commit()
    con.close()

    def _unreadable_reg():
        raise OSError("could not read strategy_registry.json")

    monkeypatch.setattr(strategy_registry, "list_strategies", _unreadable_reg)
    monkeypatch.setenv("TRADING_DB_PATH", str(db_file))
    profit_link = lpc.check_profit()
    assert profit_link.ok is False
    assert "-0.1782" in profit_link.detail
    assert "2 settled trades" in profit_link.detail

