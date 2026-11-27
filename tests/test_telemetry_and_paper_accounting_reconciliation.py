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

_DJANGO_MIGRATED = False


def _ensure_django_tables() -> None:
    """Ensure Django tables exist in :memory: when running under bare pytest without pytest-django."""
    global _DJANGO_MIGRATED
    if _DJANGO_MIGRATED:
        return
    from django.core.management import call_command
    from django.db import connection

    if "tradingagent_agentrun" not in set(connection.introspection.table_names()):
        call_command("migrate", verbosity=0, interactive=False)
    _DJANGO_MIGRATED = True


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
    _ensure_django_tables()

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
    _ensure_django_tables()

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


def test_check_ghost_excludes_horizon_deferral_and_bot_logs_ghost_micro_profit_refusal(
    tmp_path, monkeypatch
) -> None:
    """Step 3 GHOST must exclude entry-deferred-label-horizon tiebreak traces, and TradingBot must log ghost micro-profit and implausible-basis refusals to trading_ops."""
    import asyncio
    from unittest import mock
    from scripts import live_path_check as lpc
    from trading.bot import TradingBot
    from trading.scheduler import TradeDirective

    # Part A: check_ghost excludes entry-deferred-label-horizon alongside entry-arbitration
    db_file = tmp_path / "ops_p7.db"
    con = sqlite3.connect(str(db_file))
    now = 1_800_000_000.0
    con.execute("CREATE TABLE trading_ops (ts REAL, action TEXT, status TEXT)")
    rows = (
        [(now - 60, "enter", "ghost_candidate_quote_ok")] * 25
        + [(now - 55, "hold", "entry-arbitration")] * 31
        + [(now - 50, "hold", "entry-deferred-label-horizon")] * 21
        + [(now - 45, "hold", "entry-refused-strategy-edge")] * 6
    )
    con.executemany("INSERT INTO trading_ops(ts, action, status) VALUES (?, ?, ?)", rows)
    con.commit()
    con.close()

    monkeypatch.setattr(lpc, "_db", lambda: sqlite3.connect(f"file:{db_file.as_posix()}?mode=ro", uri=True))
    link = lpc.check_ghost(now)
    assert link.ok is False
    assert "entry-deferred-label-horizon" not in link.detail
    assert "top refusal entry-refused-strategy-edge x6" in link.detail

    # Part B: TradingBot logs entry-refused-micro-profit on simulated entry without emitting live rows
    class _LogDb:
        def __init__(self) -> None:
            self.logged: list[dict] = []

        def log_trade(self, **kwargs) -> bool:
            self.logged.append(kwargs)
            return True

        def get_pair_adjustment(self, _symbol: str) -> dict:
            return {"size_multiplier": 1.0}

        def fetch_market_samples_for(self, *a, **kw) -> list:
            return []

        def fetch_trade_fills(self, *a, **kw) -> list:
            return []

    class _Noop:
        def __getattr__(self, _name: str):
            return lambda *a, **kw: None

    def _make_bot() -> TradingBot:
        bot = TradingBot.__new__(TradingBot)
        TradingBot._ensure_runtime_state(bot)
        bot.db = _LogDb()
        bot.strategy_ledger = SimpleNamespace(
            is_live_approved=lambda _sid: False,
            may_place_live_order=lambda _sid: False,
        )
        bot.portfolio = SimpleNamespace(
            holdings={},
            get_quantity=lambda *a, **kw: 9.0,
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
        bot.active_exposure = {}
        bot.bus_routes = {}
        bot.sim_native_balances = {}
        bot.sim_quote_balances = {("base", "USDC"): 17.71}
        bot.stable_tokens = {"USDC", "USDT"}
        bot.primary_chain = "base"
        bot.live_trading_enabled = True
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
        bot._transition_plan = {"capital_plan": {"recommended_live_usd": 0.0, "min_clip_usd": 0.25}}
        return bot

    monkeypatch.setattr("trading.bot.symbol_edge_refusal", lambda _s, _sid=None: None)
    monkeypatch.setattr("trading.bot.strategy_edge_refusal", lambda _sid: None)
    monkeypatch.setattr("trading.bot.symbol_motion_refusal", lambda _s: None)
    monkeypatch.setattr("trading.bot.stop_survivability_refusal", lambda _s: None)

    bot = _make_bot()
    low_edge_dir = TradeDirective(
        action="enter",
        symbol="VIRTUAL-USDC",
        base_token="VIRTUAL",
        quote_token="USDC",
        size=0.0085,
        target_price=28.50 * 1.001,  # 10bp, below variable cost
        horizon="atf",
        confidence=0.8,
        expected_return=0.001,
        reason="ATF candidate",
        strategy_id="atf_static",
    )

    async def _no_sync(self, *a, **kw):
        return None

    with mock.patch.object(TradingBot, "_run_wallet_sync", _no_sync):
        dec = asyncio.run(
            bot._interpret_predictions(
                None,
                {"symbol": "VIRTUAL-USDC", "price": 28.50, "ts": now, "chain": "base", "volume": 100.0},
                low_edge_dir,
                pred_summary={"exit_conf": 0.8, "direction_prob": 0.8, "delta": 0.001, "net_margin": 0.001, "net_pnl": 0.0},
                brain_summary={},
            )
        )

    assert dec["action"] == "hold"
    assert dec["status"] == "entry-refused-micro-profit"
    assert str(dec.get("reason") or "").startswith("micro-profit-blocked:")
    assert not [r for r in bot.db.logged if r.get("status") == "live-entry-below-profit-floor"]
    mp_rows = [r for r in bot.db.logged if r.get("status") == "entry-refused-micro-profit"]
    assert len(mp_rows) == 1
    assert mp_rows[0]["wallet"] == "ghost"
    assert mp_rows[0]["action"] == "hold"
    assert mp_rows[0]["details"]["strategy_id"] == "atf_static"

    # Part C: Contaminated ghost basis refusal logs entry-refused-implausible-basis without releasing held slot
    bot2 = _make_bot()
    bot2._transition_plan = {"capital_plan": {"recommended_live_usd": 2.0, "min_clip_usd": 2.0}}
    monkeypatch.setattr(bot2, "_lattice_refusal", lambda *a, **kw: None)
    monkeypatch.setattr(bot2, "_expected_return_refusal", lambda *a, **kw: None)
    monkeypatch.setattr(
        "services.entry_price_corroboration.book_disagreement",
        lambda *a, **kw: {"disagrees": True, "reason": "price_above_2.5x_book_median"},
    )
    good_edge_dir = TradeDirective(
        action="enter",
        symbol="VIRTUAL-USDC",
        base_token="VIRTUAL",
        quote_token="USDC",
        size=0.10,
        target_price=28.50 * 1.04,
        horizon="15m",
        confidence=0.85,
        expected_return=0.04,
        reason="valid target",
        strategy_id="atf_static",
    )
    with mock.patch.object(TradingBot, "_run_wallet_sync", _no_sync):
        dec2 = asyncio.run(
            bot2._interpret_predictions(
                None,
                {"symbol": "VIRTUAL-USDC", "price": 28.50, "ts": now, "chain": "base", "volume": 100.0},
                good_edge_dir,
                pred_summary={"exit_conf": 0.85, "direction_prob": 0.85, "delta": 0.04, "net_margin": 0.04, "net_pnl": 0.04},
                brain_summary={},
            )
        )
    assert dec2["action"] == "hold"
    assert dec2["status"] == "entry-refused-implausible-basis"
    basis_rows = [r for r in bot2.db.logged if r.get("status") == "entry-refused-implausible-basis"]
    assert len(basis_rows) == 1
    assert basis_rows[0]["wallet"] == "ghost"


def test_trading_accounting_and_loop_status_exclude_already_closed_zombie_ghost_positions(
    tmp_path, monkeypatch
) -> None:
    """Closed ghost trade_ids lingering in state['ghost_trading']['positions'] must not double-deduct cash_balance or inflate open_positions."""
    from db import TradingDatabase
    from scripts import loop_status
    from services.trading_accounting import QueryOnlyAccountingDb, trading_accounting_snapshot

    db_file = tmp_path / "zombie_equity.db"
    tdb = TradingDatabase(str(db_file))
    tdb.save_state(
        {
            "ghost_trading": {
                "accounting_version": 2,
                "initial_bankroll": 25.0,
                "total_profit": -0.50,
                "stable_bank": 0.0,
                "positions": {
                    "WETH-USDT": {
                        "symbol": "WETH-USDT",
                        "mode": "ghost",
                        "size": 0.001,
                        "entry_price": 2000.0,  # $2.00 notional already closed!
                        "mark_price": 2100.0,   # +$0.10 fake unrealized if not filtered!
                        "trade_id": "2:WETH-USDT:closed_zombie",
                        "strategy_id": "atf_static",
                    }
                },
            }
        }
    )
    with tdb._conn:
        tdb._conn.execute(
            "INSERT INTO trade_outcomes ("
            "outcome_id, trade_id, ts, wallet, chain, symbol, session_id, "
            "base_token, quote_token, pnl_currency, entry_price, exit_price, quantity, "
            "gross_profit, fee_cost, checkpoint, net_profit, status, details"
            ") VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                "2:WETH-USDT:closed_zombie:exit:1",
                "2:WETH-USDT:closed_zombie",
                1_800_000_000.0,
                "ghost",
                "base",
                "WETH-USDT",
                2,
                "WETH",
                "USDT",
                "USD",
                2000.0,
                1955.0,
                0.01,
                -0.45,
                0.05,
                0.0,
                -0.50,
                "closed",
                json.dumps({"mode": "ghost", "strategy_id": "atf_static"}),
            ),
        )

    for adapter in (QueryOnlyAccountingDb(db_file), tdb):
        snap = trading_accounting_snapshot(adapter)
        ghost = snap["ghost"]
        assert ghost["closed"] == 1
        assert ghost["open"] == 0, f"Closed zombie ghost position counted open in {type(adapter).__name__}: {ghost}"
        assert ghost["exposure"] == pytest.approx(0.0)
        assert ghost["unrealized_pnl"] == pytest.approx(0.0)
        assert ghost["cash_balance"] == pytest.approx(24.50)
        assert ghost["simulated_equity"] == pytest.approx(24.50)

    monkeypatch.setattr(loop_status, "DB", db_file)
    monkeypatch.setattr(loop_status, "_processes", lambda: {"production": True, "web": True})
    ls = loop_status.collect()
    assert ls["open_positions"] == 0
    assert ls["open_symbols"] == []
    tdb._conn.close()


def test_dashboard_context_scrub_json_recurses_into_dicts_and_preserves_bools_and_ints() -> None:
    """DashboardContextMixin._scrub_json must recurse into nested dicts/lists to scrub NaN/Inf/Decimal while keeping bool and int types intact."""
    import os
    from decimal import Decimal
    import django

    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "coolcrypto_dashboard.settings")
    django.setup()

    from core.views import DashboardContextMixin

    mixin = DashboardContextMixin()
    payload = {
        "accounting": {
            "ghost": {"closed": 727, "net_profit": Decimal("-7.289193")},
            "integrity": {"valid": False, "legacy_quarantined": True},
        },
        "latest_metrics": [
            {"name": "sharpe", "value": float("nan"), "upper": float("inf"), "str_nan": "-Infinity"},
        ],
    }
    scrubbed = mixin._scrub_json(payload)
    encoded = json.dumps(scrubbed, allow_nan=False)
    decoded = json.loads(encoded)

    assert decoded["accounting"]["ghost"]["closed"] == 727
    assert type(scrubbed["accounting"]["ghost"]["closed"]) is int
    assert decoded["accounting"]["ghost"]["net_profit"] == pytest.approx(-7.289193)
    assert scrubbed["accounting"]["integrity"]["valid"] is False
    assert type(scrubbed["accounting"]["integrity"]["valid"]) is bool
    assert scrubbed["accounting"]["integrity"]["legacy_quarantined"] is True
    assert decoded["latest_metrics"][0]["value"] is None
    assert decoded["latest_metrics"][0]["upper"] is None
    assert decoded["latest_metrics"][0]["str_nan"] is None


def test_code_staleness_fails_to_unknown_never_fresh_when_git_fails(monkeypatch) -> None:
    """_code_staleness must return CODE: UNKNOWN (never CODE: FRESH with HEAD ?) when git fails, and render() must flag unreadable commissioned registry."""
    from scripts import graduation_status as gs

    def _fake_run(args, capture_output=True, text=True, timeout=6.0, **kwargs):
        if args and args[0] == "powershell":
            return SimpleNamespace(returncode=0, stdout="2026-11-25 23:09:12\n", stderr="")
        return SimpleNamespace(returncode=128, stdout="", stderr="fatal: git error")

    monkeypatch.setattr("subprocess.run", _fake_run)
    banner = gs._code_staleness()
    assert "CODE: UNKNOWN" in banner, f"Broken git lookup falsely reported FRESH: {banner}"
    assert "CODE: FRESH" not in banner
    assert "HEAD ?" not in banner

    monkeypatch.setattr(gs, "_code_staleness", lambda: "  CODE: UNKNOWN -- test")
    monkeypatch.setattr(gs, "_tradeable_median_from_store", lambda: None)
    monkeypatch.setattr(gs, "_live_refusal_arithmetic", lambda: [])
    rendered = gs.render(
        {
            "criteria": {"min_trades": 20, "min_winrate": 0.55, "min_profit": 0.0, "enforced": "1"},
            "totals": {"strategies": 154, "ledger_span_days": 5.6, "ghost_trades": 219, "pooled_trades": 222},
            "populations": {
                "counts": {"offered": 101, "commissioned": 0, "evidenced": 154, "known": 246},
                "ok": {"offered": True, "commissioned": False, "evidenced": True},
            },
            "strategies": [],
            "live_path": [
                {
                    "step": 3,
                    "name": "GHOST",
                    "ok": False,
                    "detail": "26 candidates in 1h, 0 converted to ghost-entry; top refusal entry-refused-strategy-edge x6",
                }
            ],
            "first_failing_link": {"step": 3, "name": "GHOST"},
        }
    )
    assert "commissioned 0 (registry unreadable)" in rendered
    assert "entry-refused-strategy-edge x6" in rendered


def test_strategy_population_and_pass_gate_reconcile_settled_live_outcomes_when_registry_unreadable(
    tmp_path, monkeypatch
) -> None:
    """services.strategy_population.collect and scripts.pass_gate._profit_numbers must fall back to tx-verified trade_outcomes when strategy_registry.json is unreadable."""
    from scripts import pass_gate
    from services import strategy_population, strategy_registry

    db_file = tmp_path / "pop_live_fallback.db"
    con = sqlite3.connect(str(db_file))
    con.execute("CREATE TABLE trading_ops (id INTEGER PRIMARY KEY AUTOINCREMENT, status TEXT, details TEXT)")
    con.execute(
        "CREATE TABLE trade_outcomes ("
        "outcome_id TEXT PRIMARY KEY, trade_id TEXT, ts REAL, wallet TEXT, status TEXT, "
        "entry_price REAL, exit_price REAL, quantity REAL, gross_profit REAL, fee_cost REAL, net_profit REAL, details TEXT)"
    )
    tx1 = "0x" + ("aa" * 32)
    tx2 = "0x" + ("bb" * 32)
    con.execute("INSERT INTO trading_ops(status, details) VALUES ('live-exit', ?)", (json.dumps({"outcome_id": "o1", "tx_hash": tx1}),))
    con.execute("INSERT INTO trading_ops(status, details) VALUES ('live-exit', ?)", (json.dumps({"outcome_id": "o2", "tx_hash": tx2}),))
    con.execute(
        "INSERT INTO trade_outcomes VALUES ('o1','t1',1788400000.0,'live','closed',100,99,1,-0.10,0.086371,-0.186371,?)",
        (json.dumps({"mode": "live", "strategy_id": "atf_static"}),),
    )
    con.execute(
        "INSERT INTO trade_outcomes VALUES ('o2','t2',1795058969.0,'live','closed',100,100.1,1,0.02,0.011844,0.008156,?)",
        (json.dumps({"mode": "live", "strategy_id": "discovered_edgeforge_test"}),),
    )
    con.execute(
        "INSERT INTO trade_outcomes VALUES ('o3','t3',1788400100.0,'live','annulled',100,90,1,-0.13,0.0156,-0.1456,?)",
        (json.dumps({"mode": "live", "strategy_id": "atf_static"}),),
    )
    con.commit()
    con.close()

    ledger_file = tmp_path / "strategy_ledger.json"
    ledger_file.write_text(
        json.dumps(
            {
                "atf_static": {
                    "ghost": {"trades": 6, "wins": 0, "total_profit": -0.0519, "tradeable": {"trades": 5, "wins": 0, "total_profit": -0.0428}},
                    "live": {"trades": 0, "wins": 0, "total_profit": 0.0},
                    "live_approved": False,
                },
                "discovered_edgeforge_test": {
                    "ghost": {"trades": 3, "wins": 0, "total_profit": -0.02, "tradeable": {"trades": 3, "wins": 0, "total_profit": -0.02}},
                    "live": {"trades": 0, "wins": 0, "total_profit": 0.0},
                    "live_approved": False,
                },
            }
        ),
        encoding="utf-8",
    )
    nul_reg = tmp_path / "strategy_registry.json"
    nul_reg.write_bytes(b"\x00" * 8192)

    monkeypatch.setenv("TRADING_DB_PATH", str(db_file))
    monkeypatch.setattr(strategy_registry, "REGISTRY_PATH", nul_reg)
    monkeypatch.setattr(strategy_registry, "_cache_key", None)
    monkeypatch.setattr(strategy_registry, "_cached_data", None)

    pop_payload = strategy_population.collect(now=1_800_000_000.0, ledger_path=ledger_file)
    assert pop_payload["registry_ok"] is False
    assert pop_payload["totals"]["live_trades"] == 2
    assert pop_payload["totals"]["live_profit"] == pytest.approx(-0.178215, abs=1e-6)
    by_id = {r["id"]: r for r in pop_payload["strategies"]}
    assert by_id["atf_static"]["live"]["trades"] == 1
    assert by_id["atf_static"]["live"]["profit"] == pytest.approx(-0.186371, abs=1e-6)
    assert by_id["discovered_edgeforge_test"]["live"]["trades"] == 1
    assert by_id["discovered_edgeforge_test"]["live"]["wins"] == 1

    pnums = pass_gate._profit_numbers()
    assert pnums["live_trades"] == 2
    assert pnums["net_pl"] == pytest.approx(-0.178215, abs=1e-5)


def test_payouts_realised_profit_uses_tx_verified_trade_outcomes_and_reconciles_stable_marks(
    tmp_path, monkeypatch
) -> None:
    """payouts.engine.realised_profit_since must read tx-verified closed live trade_outcomes (not pre-fix trading_ops artifacts or double-counted swap rows), and wallet_usd must scope Base stablecoins cleanly."""
    import os
    from decimal import Decimal
    import django

    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "coolcrypto_dashboard.settings")
    django.setup()

    from payouts import engine as pay_engine
    from services import wallet_reconciliation

    db_file = tmp_path / "payouts_reconcile.db"
    con = sqlite3.connect(str(db_file))
    con.execute("CREATE TABLE trading_ops (ts REAL, status TEXT, details TEXT)")
    con.execute(
        "CREATE TABLE trade_outcomes ("
        "outcome_id TEXT PRIMARY KEY, trade_id TEXT, ts REAL, wallet TEXT, status TEXT, "
        "net_profit REAL, details TEXT)"
    )
    tx_real = "0x" + ("aa" * 32)
    tx_fake = "0x1234567890abcdef1234567890abcdef"  # 34-char fake hash

    # Pre-fix trading_ops carried -0.4177 on both live-exit and live-swap-settled while receipt outcome is -0.0169
    con.execute(
        "INSERT INTO trading_ops VALUES (1000.0, 'live-exit', ?)",
        (json.dumps({"outcome_id": "o1", "trade_id": "t1", "tx_hash": tx_real, "profit": -0.4177}),),
    )
    con.execute(
        "INSERT INTO trading_ops VALUES (1000.5, 'live-swap-settled', ?)",
        (json.dumps({"outcome_id": "o1", "trade_id": "t1", "tx_hash": tx_real, "profit": -0.4177}),),
    )
    con.execute(
        "INSERT INTO trading_ops VALUES (1100.0, 'live-exit', ?)",
        (json.dumps({"outcome_id": "o2", "trade_id": "t2", "tx_hash": tx_fake, "profit": 0.05}),),
    )
    con.execute(
        "INSERT INTO trade_outcomes VALUES ('o1','t1',1000.0,'live','closed',-0.0169,'{\"mode\":\"live\"}')"
    )
    con.execute(
        "INSERT INTO trade_outcomes VALUES ('o2','t2',1100.0,'live','closed',0.0500,'{\"mode\":\"live\"}')"
    )
    con.execute(
        "INSERT INTO trade_outcomes VALUES ('o3','t3',1200.0,'ghost','closed',5.0000,'{\"mode\":\"ghost\"}')"
    )
    con.execute(
        "INSERT INTO trade_outcomes VALUES ('o4','t4',1300.0,'live','annulled',2.0000,'{\"mode\":\"live\",\"annulled\":true}')"
    )
    con.commit()
    con.close()

    monkeypatch.setattr(pay_engine, "DB_PATH", db_file)
    net, count, end_ts = pay_engine.realised_profit_since(0.0, 2000.0)
    assert count == 1, f"Expected 1 tx-verified closed live trade, got {count} (net={net})"
    assert net == Decimal("-0.0169")
    assert end_ts == 2000.0

    monkeypatch.setattr(
        wallet_reconciliation,
        "reconciled_wallet_snapshot",
        lambda *a, **kw: {
            "fresh": True,
            "status": "current",
            "balances": [
                {"chain": "base", "symbol": "USDC", "quantity": "4.0338", "usd_amount": 18.1865},
                {"chain": "base", "symbol": "USDT", "quantity": "5.0094", "usd_amount": 0.0},
                {"chain": "arbitrum", "symbol": "USDC", "quantity": "1.5000", "usd_amount": 1.50},
            ],
        },
    )
    assert pay_engine.wallet_usd(chain="base") == Decimal("9.0432")


def test_mathaudit_and_theorems_exclude_synthetic_flood_fix_units_and_expose_mathview_keys(
    tmp_path, monkeypatch
) -> None:
    """mathaudit.full_audit, theorems.trades_with_features, and features.closed_round_trips must exclude synthetic tid_ghost_grad_* rows, compute fractional returns and USD notional size_usd, and expose MathView flat keys."""
    import os
    import django

    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "coolcrypto_dashboard.settings")
    django.setup()

    from tradingagent import features as ta_features
    from tradingagent import mathaudit as ta_mathaudit
    from tradingagent import theorems as ta_theorems

    now = time.time()
    db_file = tmp_path / "math_reconcile.db"
    con = sqlite3.connect(str(db_file))
    con.execute("CREATE TABLE market_stream (ts REAL, symbol TEXT, price REAL)")
    con.execute("CREATE TABLE trading_ops (ts REAL, symbol TEXT, action TEXT, status TEXT, details TEXT)")
    con.execute(
        "CREATE TABLE trade_outcomes ("
        "outcome_id TEXT PRIMARY KEY, trade_id TEXT, ts REAL, wallet TEXT, chain TEXT, symbol TEXT, "
        "quote_token TEXT, entry_price REAL, exit_price REAL, quantity REAL, "
        "gross_profit REAL, fee_cost REAL, net_profit REAL, status TEXT, details TEXT)"
    )
    con.execute("INSERT INTO market_stream VALUES (?, 'CRV-USDC', 0.201)", (now - 30,))
    con.execute("INSERT INTO market_stream VALUES (?, 'WETH-USDC', 2020.0)", (now - 20,))

    # 40 synthetic GraduationCoordinator flood pairs (+$600 fake profit) that contaminated trading_ops
    for i in range(40):
        tid = f"tid_ghost_grad_{i:04d}"
        con.execute(
            "INSERT INTO trading_ops VALUES (?, 'WETH-USDC', 'enter', 'ghost-entry', ?)",
            (now - 500 + i, json.dumps({"trade_id": tid, "size": 100.0})),
        )
        con.execute(
            "INSERT INTO trading_ops VALUES (?, 'WETH-USDC', 'exit', 'ghost-exit', ?)",
            (now - 499 + i, json.dumps({"trade_id": tid, "profit": 15.0})),
        )

    tx_live = "0x" + ("cc" * 32)
    con.execute("INSERT INTO trading_ops VALUES (?, 'CRV-USDC', 'hold', 'entry-refused-strategy-edge', '{}')", (now - 200,))
    con.execute("INSERT INTO trading_ops VALUES (?, 'WETH-USDC', 'swap', 'live-swap-settled', ?)", (now - 100, json.dumps({"tx_hash": tx_live})))
    con.execute("INSERT INTO trading_ops VALUES (?, 'WETH-USDC', 'exit', 'live-exit', ?)", (now - 99, json.dumps({"outcome_id": "live_o1", "tx_hash": tx_live, "profit": 0.006})))

    # Real closed outcomes: CRV-USDC (1.25 tokens @ $0.20 = $0.25 USD notional, net -$0.007 = -2.8%)
    # and VIRTUAL-USDC (0.50 tokens @ $0.50 = $0.25 USD notional, net -$0.008 = -3.2%)
    con.execute(
        "INSERT INTO trade_outcomes VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            "ghost_o1", "2:CRV-USDC:g1", now - 120, "ghost", "base", "CRV-USDC", "USDC",
            0.20, 0.201, 1.25, 0.00125, 0.00825, -0.00700, "closed",
            json.dumps({"mode": "ghost", "strategy_id": "atf_static", "entry_ts": now - 1020}),
        ),
    )
    con.execute(
        "INSERT INTO trade_outcomes VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            "ghost_o2", "2:VIRTUAL-USDC:g2", now - 110, "ghost", "base", "VIRTUAL-USDC", "USDC",
            0.50, 0.500, 0.50, 0.00000, 0.00800, -0.00800, "closed",
            json.dumps({"mode": "ghost", "strategy_id": "atf_static", "entry_ts": now - 1010}),
        ),
    )
    con.execute(
        "INSERT INTO trade_outcomes VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            "live_o1", "1:WETH-USDC:l1", now - 99, "live", "base", "WETH-USDC", "USDC",
            2000.0, 2020.0, 0.0005, 0.0100, 0.0040, 0.0060, "closed",
            json.dumps({"mode": "live", "strategy_id": "atf_static", "entry_ts": now - 699}),
        ),
    )
    con.commit()
    con.close()

    monkeypatch.setattr(ta_mathaudit, "DB", db_file)
    monkeypatch.setattr(ta_features, "DB", db_file)
    monkeypatch.setenv("TRADING_DB_PATH", str(db_file))

    audit = ta_mathaudit.full_audit(3600)
    assert audit["ghost"]["n"] == 2, f"Synthetic tid_ghost_grad_* leaked into mathaudit or flat 'n' missing: {audit['ghost']}"
    assert audit["live"]["n"] == 1
    assert audit["algebra"]["actions"] == audit["algebra"]["actions_total"]
    assert audit["algebra"]["settled"] == 1
    assert "open_positions" in audit["algebra"]
    assert audit["algebra"]["net"] == pytest.approx(-0.009, abs=1e-5)
    assert audit["ghost"]["statistics"]["mean"] == pytest.approx(-0.030, abs=1e-4)

    f_rows = ta_features.closed_round_trips(3600, with_chaos=False)
    assert len(f_rows) == 3
    crv_f = next(r for r in f_rows if r["symbol"] == "CRV-USDC")
    assert crv_f["size_usd"] == pytest.approx(0.25), f"features.py put base quantity ({crv_f['size_usd']}) into size_usd instead of $0.25 notional"
    assert crv_f["return"] == pytest.approx(-0.028, abs=1e-4)

    t_rows = ta_theorems.trades_with_features(3600)
    assert len(t_rows) == 3, f"theorems.trades_with_features included synthetic rows: len={len(t_rows)}"
    crv_t = next(r for r in t_rows if r["symbol"] == "CRV-USDC")
    assert crv_t["size_usd"] == pytest.approx(0.25)
    assert crv_t["return"] == pytest.approx(-0.028, abs=1e-4)


def test_bus_bridge_reads_ghost_trading_positions_and_excludes_closed_zombies(
    tmp_path, monkeypatch
) -> None:
    """bus_bridge.scheduled_commitments must filter against state['ghost_trading']['positions'] (excluding closed zombie trade_ids), not non-existent state['positions']."""
    import os
    import django

    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "coolcrypto_dashboard.settings")
    django.setup()

    from tradingagent import bus_bridge

    now = time.time()
    db_file = tmp_path / "bus_bridge.db"
    con = sqlite3.connect(str(db_file))
    con.execute("CREATE TABLE kv_store (key TEXT PRIMARY KEY, value TEXT)")
    con.execute("CREATE TABLE trading_ops (ts REAL, symbol TEXT, status TEXT, details TEXT)")
    con.execute("CREATE TABLE trade_outcomes (trade_id TEXT, wallet TEXT, status TEXT)")

    con.execute(
        "INSERT INTO kv_store VALUES ('state', ?)",
        (
            json.dumps(
                {
                    "ghost_trading": {
                        "positions": {
                            "SOL-USDC": {"symbol": "SOL-USDC", "mode": "ghost", "trade_id": "open_tid"},
                            "WETH-USDC": {"symbol": "WETH-USDC", "mode": "ghost", "trade_id": "closed_tid"},
                        }
                    }
                }
            ),
        ),
    )
    con.execute("INSERT INTO trade_outcomes VALUES ('closed_tid', 'ghost', 'closed')")
    con.execute("INSERT INTO trading_ops VALUES (?, 'SOL-USDC', 'ghost-entry', '{\"horizon\":\"30m\",\"trade_id\":\"open_tid\"}')", (now - 300,))
    con.execute("INSERT INTO trading_ops VALUES (?, 'WETH-USDC', 'ghost-entry', '{\"horizon\":\"30m\",\"trade_id\":\"closed_tid\"}')", (now - 400,))
    con.execute("INSERT INTO trading_ops VALUES (?, 'ORPHAN-USDC', 'ghost-entry', '{\"horizon\":\"30m\"}')", (now - 500,))
    con.commit()
    con.close()

    monkeypatch.setenv("TRADING_DB_PATH", str(db_file))
    commits = bus_bridge.scheduled_commitments(3600)
    assert [c["symbol"] for c in commits] == ["SOL-USDC"]


@pytest.mark.django_db
def test_bus_schedule_falls_back_to_confusion_transition_plan_and_reconciles_readonly_and_agent_runs(
    monkeypatch
) -> None:
    """BusScheduleView must fall back to confusion_matrices.json transition_plan when top snapshot lacks one, REVENIR_READ_ONLY=1 must skip wallet refresh threads, and performance_snapshot must count non-zero net_pl AgentRuns."""
    import os
    import django

    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "coolcrypto_dashboard.settings")
    django.setup()
    _ensure_django_tables()

    from rest_framework.test import APIRequestFactory
    from services import wallet_reconciliation
    from telemetry import views as tv
    from tradingagent import engine as ta_engine
    from tradingagent.models import AgentRun, Constraint, Experiment

    # 1. REVENIR_READ_ONLY=1 must prevent request_wallet_refresh from spawning background bridge threads
    monkeypatch.setenv("REVENIR_READ_ONLY", "1")
    monkeypatch.setattr(wallet_reconciliation, "_refresh_last_attempt", 0.0)
    assert wallet_reconciliation.request_wallet_refresh(minimum_interval_seconds=5.0) is False

    # 2. BusScheduleView must fall back to confusion_matrices.json transition_plan when snapshot lacks transition_plan
    monkeypatch.setenv("PYTEST_CURRENT_TEST", "bus_tp_fallback")
    monkeypatch.setattr(tv, "_recent_live_swaps_fast", lambda db=None: [])
    monkeypatch.setattr(tv, "_cached_state_positions", lambda db=None: {})
    monkeypatch.setattr(tv, "_ro_sqlite_json_kv", lambda db, key, default: default)
    monkeypatch.setattr(
        tv,
        "_cached_accounting",
        lambda db=None: {"ghost": {"closed": 728, "open": 0, "net_profit": -7.297}, "live": {"closed": 21, "open": 0, "net_profit": -0.178}},
    )
    # Snapshot has empty transition_plan, while confusion_matrices.json says halt_live=True
    monkeypatch.setattr(tv, "_cached_latest_snapshot", lambda db=None: {"timestamp": 1_800_000_000.0, "scheduler": [], "positions": {}})

    def _fake_load_report(path: Path):
        if path.name == "confusion_matrices.json":
            return {
                "transition_plan": {
                    "risk_flags": {
                        "halt_live": True,
                        "halt_reason": "ghost_validation_block",
                        "recommended_live_usd": 0.0,
                        "min_clip_usd": 0.25,
                    },
                    "bus_swap_actions": [{"action": "freeze_live", "reason": "no_wins", "usd_value": 0.0}],
                }
            }
        return {"ghost_collection_ready": True}

    monkeypatch.setattr(tv, "_load_report", _fake_load_report)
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
    resp = tv.BusScheduleView.as_view()(req)
    assert resp.status_code == 200
    assert resp.data["live"]["halted"] is True, f"Missing snapshot transition_plan dropped halt_live: {resp.data['live']}"
    assert [x for x in resp.data["live"]["schedule"] if x.get("action") == "licensed_live_route"] == []

    # 3. performance_snapshot counts completed AgentRuns with realized non-zero net_pl while keeping net_pl==0 proposals separate
    AgentRun.objects.all().delete()
    Constraint.objects.all().delete()
    Experiment.objects.all().delete()
    AgentRun.objects.create(agent="t", status=AgentRun.Status.COMPLETED, net_pl=0.5, trades_opened=2, trades_closed=1)
    AgentRun.objects.create(agent="t", status=AgentRun.Status.COMPLETED, net_pl=0.0, trades_opened=5, trades_closed=25)
    perf = ta_engine.performance_snapshot()
    assert perf["net_pl"] == pytest.approx(0.5)
    assert perf["trades_opened"] == 2
    assert perf["trades_closed"] == 1
    assert perf["proposed_trades_opened"] == 7
    assert perf["proposed_trades_closed"] == 26


@pytest.mark.parametrize("target_check", ["features", "theorems", "mathaudit", "bus_bridge", "payouts"])
def test_theorems_features_mathaudit_bus_and_payouts_avoid_cold_trading_ops_overflow_scans(
    tmp_path, monkeypatch, target_check: str
) -> None:
    """theorems.trades_with_features, features.closed_round_trips, mathaudit.full_audit, bus_bridge.scheduled_commitments, and payouts.realised_profit_since must resolve hold_sec/counts via trade_fills + trade_outcomes + kv_store without scanning trading_ops overflow pages."""
    import os
    from decimal import Decimal
    import django

    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "coolcrypto_dashboard.settings")
    django.setup()

    from payouts import engine as pay_engine
    from tradingagent import bus_bridge
    from tradingagent import features as ta_features
    from tradingagent import mathaudit as ta_mathaudit
    from tradingagent import theorems as ta_theorems

    now = 1_800_000_000.0
    db_file = tmp_path / f"cold_overflow_guard_{target_check}.db"
    con = sqlite3.connect(str(db_file))
    con.execute("CREATE TABLE kv_store (key TEXT PRIMARY KEY, value TEXT)")
    con.execute("CREATE TABLE market_stream (ts REAL, symbol TEXT, chain TEXT, price REAL)")
    con.execute("CREATE INDEX idx_market_stream_symbol_chain_ts ON market_stream(symbol, chain, ts)")
    con.execute("CREATE TABLE trading_ops (id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, wallet TEXT, chain TEXT, symbol TEXT, action TEXT, status TEXT, details TEXT)")
    con.execute("CREATE INDEX idx_trading_ops_status_ts ON trading_ops(status, ts)")
    con.execute("CREATE INDEX idx_trading_ops_ts ON trading_ops(ts)")
    con.execute("CREATE TABLE trade_fills (id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, chain TEXT, symbol TEXT, details TEXT)")
    con.execute(
        "CREATE TABLE trade_outcomes ("
        "outcome_id TEXT PRIMARY KEY, trade_id TEXT, ts REAL, wallet TEXT, chain TEXT, symbol TEXT, "
        "quote_token TEXT, entry_price REAL, exit_price REAL, quantity REAL, "
        "gross_profit REAL, fee_cost REAL, net_profit REAL, status TEXT, details TEXT)"
    )
    con.execute("CREATE INDEX idx_trade_outcomes_ts ON trade_outcomes(ts)")
    con.execute("CREATE INDEX idx_trade_outcomes_wallet_ts ON trade_outcomes(wallet, ts)")

    con.execute("INSERT INTO kv_store VALUES ('state', ?)", (json.dumps({"ghost_trading": {"positions": {}}}),))
    con.execute("INSERT INTO market_stream VALUES (?, 'WETH-USDT', 'base', 1750.0)", (now - 30,))

    con.execute(
        "INSERT INTO trade_fills(ts, chain, symbol, details) VALUES (?, 'base', 'WETH-USDT', ?)",
        (now - 1020.0, json.dumps({"mode": "ghost_entry", "leg": "buy", "trade_id": "2:WETH-USDT:g_fill_1", "notional_usd": 0.25})),
    )
    con.execute(
        "INSERT INTO trade_fills(ts, chain, symbol, details) VALUES (?, 'base', 'WETH-USDT', ?)",
        (now - 120.0, json.dumps({"mode": "ghost_exit", "leg": "sell", "trade_id": "2:WETH-USDT:g_fill_1", "notional_usd": 0.242})),
    )
    con.execute(
        "INSERT INTO trade_outcomes VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            "2:WETH-USDT:g_fill_1:exit:1", "2:WETH-USDT:g_fill_1", now - 120.0, "ghost", "base", "WETH-USDT", "USDT",
            1750.0, 1744.4, 0.000142857, -0.0008, 0.0072, -0.0080, "closed",
            json.dumps({"reason": "timed-exit", "mode": "ghost", "strategy_id": "atf_static", "accounting_version": 2}),
        ),
    )

    for i in range(60):
        tid = f"tid_ghost_grad_flood_{i:04d}"
        con.execute(
            "INSERT INTO trading_ops(ts, wallet, chain, symbol, action, status, details) VALUES (?, 'ghost', 'base', 'APE-USDC', 'enter', 'ghost-entry', ?)",
            (now - 500 + i, json.dumps({"trade_id": tid, "entry_ts": now - 500 + i})),
        )
        con.execute(
            "INSERT INTO trading_ops(ts, wallet, chain, symbol, action, status, details) VALUES (?, 'ghost', 'base', 'APE-USDC', 'exit', 'ghost-exit', ?)",
            (now - 499 + i, json.dumps({"trade_id": tid, "profit": 12.5})),
        )
    con.execute(
        "INSERT INTO trading_ops(ts, wallet, chain, symbol, action, status, details) VALUES (?, 'ghost', 'base', 'WETH-USDT', 'enter', 'ghost-entry', ?)",
        (now - 1020.0, json.dumps({"trade_id": "2:WETH-USDT:g_fill_1"})),
    )
    con.execute(
        "INSERT INTO trading_ops(ts, wallet, chain, symbol, action, status, details) VALUES (?, 'ghost', 'base', 'WETH-USDT', 'exit', 'ghost-exit', ?)",
        (now - 120.0, json.dumps({"trade_id": "2:WETH-USDT:g_fill_1", "profit": -0.008})),
    )
    tx_live = "0x" + ("dd" * 32)
    con.execute(
        "INSERT INTO trading_ops(ts, wallet, chain, symbol, action, status, details) VALUES (?, 'live', 'base', 'WETH-USDC', 'exit', 'live-exit', ?)",
        (now - 5000.0, json.dumps({"outcome_id": "old_live", "tx_hash": tx_live, "profit": -0.01})),
    )
    con.commit()
    con.close()

    executed_sql: list[str] = []
    real_connect = sqlite3.connect

    def _traced_connect(*args, **kwargs):
        c = real_connect(*args, **kwargs)
        c.set_trace_callback(executed_sql.append)
        return c

    monkeypatch.setattr("sqlite3.connect", _traced_connect)
    monkeypatch.setattr(ta_features, "DB", db_file)
    monkeypatch.setattr(ta_mathaudit, "DB", db_file)
    monkeypatch.setattr(bus_bridge, "DB", db_file)
    monkeypatch.setattr(pay_engine, "DB_PATH", db_file)
    monkeypatch.setenv("TRADING_DB_PATH", str(db_file))
    monkeypatch.setattr("time.time", lambda: now)

    if target_check == "features":
        f_rows = ta_features.closed_round_trips(3600, with_chaos=True)
        assert len(f_rows) == 1
        assert f_rows[0]["hold_sec"] == pytest.approx(900.0), f"features.closed_round_trips missed trade_fills hold_sec: {f_rows[0]}"
        assert not any("FROM trading_ops" in q for q in executed_sql), f"features scanned trading_ops unnecessarily: {executed_sql}"
    elif target_check == "theorems":
        t_rows = ta_theorems.trades_with_features(3600)
        assert len(t_rows) == 1
        assert t_rows[0]["hold_sec"] == pytest.approx(900.0)
        assert not any("FROM trading_ops" in q for q in executed_sql), f"theorems scanned trading_ops overflow pages: {executed_sql}"
    elif target_check == "mathaudit":
        audit = ta_mathaudit.full_audit(3600)
        assert audit["ghost"]["n"] == 1
        assert audit["algebra"]["by_status"].get("ghost-entry") == 1
        assert audit["algebra"]["by_status"].get("ghost-exit") == 1
        assert not any("NOT LIKE '%tid_ghost_grad_%'" in q for q in executed_sql), (
            f"mathaudit executed cold NOT LIKE overflow scan on trading_ops: {executed_sql}"
        )
    elif target_check == "bus_bridge":
        assert bus_bridge.scheduled_commitments(86400 * 30) == []
        assert not any("FROM trading_ops" in q for q in executed_sql), (
            f"bus_bridge scanned trading_ops despite 0 open positions in kv_store: {executed_sql}"
        )
    elif target_check == "payouts":
        net, cnt, _ = pay_engine.realised_profit_since(now - 3600, now)
        assert (net, cnt) == (Decimal("0"), 0)
        assert not any("FROM trading_ops" in q for q in executed_sql), (
            f"payouts scanned trading_ops live-exit on empty trade_outcomes window: {executed_sql}"
        )


@pytest.mark.django_db
def test_tradingagent_excludes_edgeforge_backtest_flood_from_executed_performance_and_promotion(tmp_path, monkeypatch) -> None:
    """EdgeForge OOS backtest ventures must never inflate performance_snapshot net_pl/trades_closed or unlock PromoteView risk tiers."""
    import os
    import django

    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "coolcrypto_dashboard.settings")
    django.setup()
    _ensure_django_tables()

    from rest_framework.test import APIRequestFactory, force_authenticate
    from django.contrib.auth import get_user_model
    from edgeforge import engine as ef_engine
    from edgeforge import views as ef_views
    from edgeforge.models import StrategyVenture
    from services import strategy_registry
    from tradingagent import engine as ta_engine
    from tradingagent import views as ta_views
    from tradingagent.models import AgentConfig, AgentRun, Constraint, Experiment, RiskTier

    AgentRun.objects.all().delete()
    Constraint.objects.all().delete()
    Experiment.objects.all().delete()
    cfg = AgentConfig.load()
    cfg.tier = RiskTier.GHOST
    cfg.save()

    # 1. Existing backtest-seeded EdgeForge Experiment & Constraint rows (like the 282,542 rows in trading_cache.db)
    Experiment.objects.create(
        hypothesis="EdgeForge nonlinear_chaos on arbitrum:ARB-USDC (7d81dd9d39) nets > +0.36%/trade after fees",
        metric="net_pl",
        target=2.0,
        min_trades=20,
        status=Experiment.Status.CONFIRMED,
        tier=RiskTier.GHOST,
        ghost_trades=673,
        ghost_net_pl=4.7896,
    )
    Constraint.objects.create(
        kind=Constraint.Kind.ENTRY,
        status=Constraint.Status.ACTIVE,
        rule="EDGEFORGE GA [ARBITRUM:ARB-USDC]: Enter rapid Money-Button trade when Z > 1.5",
        trades_under=673,
        net_pl_under=4.7896,
        win_rate_under=0.61,
    )

    perf = ta_engine.performance_snapshot()
    assert perf["trades_closed"] == 0, f"Backtest-seeded EdgeForge Experiment inflated trades_closed: {perf}"
    assert perf["net_pl"] == pytest.approx(0.0), f"Backtest-seeded EdgeForge Experiment inflated net_pl: {perf}"
    assert perf["active_constraints"] == 0, f"Backtest-seeded EDGEFORGE GA Constraint inflated active_constraints: {perf}"
    assert perf["backtest_seeded_experiments_excluded"] == 1

    # PromoteView must refuse promotion (409) when only EdgeForge backtests exist
    User = get_user_model()
    user, _ = User.objects.get_or_create(username="promo_guard_user")
    req_up = APIRequestFactory().post("/api/trading-agent/promote/", {"direction": "up"}, format="json")
    force_authenticate(req_up, user=user)
    resp_up = ta_views.PromoteView.as_view()(req_up)
    assert resp_up.status_code == 409, f"PromoteView unlocked live tier off EdgeForge backtest OOS rows: {resp_up.data}"
    assert AgentConfig.load().tier == RiskTier.GHOST

    # 2. Newly promoted EdgeForge venture must initialize Experiment with 0 executed ghost trades and PROPOSED Constraint
    venture = StrategyVenture.objects.create(
        signature="ef_sig_isolated_001",
        worker_slot=1,
        lineage_code="W1-G1",
        generation=1,
        variable_collection="micro_flow",
        tactic_mode="rapid_reversion",
        chains_tested=["base"],
        best_chain="base",
        best_symbol="WETH-USDC",
        profitable_symbols=["WETH-USDC"],
        formula_human="Z[micro_dip_rebound] > 1.5",
        genome_payload={"vars": ["micro_dip_rebound"]},
        is_profitable=True,
        status=StrategyVenture.Status.PROFITABLE,
        clip_usd=0.50,
        hold_bars=3,
        estimated_hold_seconds=180,
        take_profit_pct=0.012,
        stop_loss_pct=0.008,
        money_button_compatible=True,
        roundtrip_fee_pct=0.004,
        train_trades=40,
        oos_trades=32,
        oos_win_rate=0.65,
        gross_return_mean=0.008,
        net_return_after_fees=0.004,
        net_profit_usd=0.64,
        profit_factor=1.8,
        sharpe_ratio=2.1,
        max_drawdown_pct=0.02,
        holdout_t_stat=2.4,
    )
    monkeypatch.setattr(strategy_registry, "REGISTRY_PATH", tmp_path / "reg.json")
    monkeypatch.setattr(ef_engine, "DISCOVERED_RULES_PATH", tmp_path / "disc.json")
    monkeypatch.setattr(ef_engine, "MONEY_BUTTON_OVERRIDES_PATH", tmp_path / "mb.json")
    targets = ef_engine.promote_venture_to_pipeline(venture)
    assert "tradingagent:Experiment" in targets
    new_exp = Experiment.objects.filter(hypothesis__contains="ef_sig_iso").first()
    assert new_exp is not None
    assert new_exp.ghost_trades == 0, f"promote_venture_to_pipeline stamped OOS backtest trades into ghost_trades: {new_exp.ghost_trades}"
    assert new_exp.ghost_net_pl == pytest.approx(0.0)

    # 3. EdgeSearchStatusView GET under REVENIR_READ_ONLY=1 must not spawn workers or create lineage rows
    monkeypatch.setenv("REVENIR_READ_ONLY", "1")
    spawned = []
    monkeypatch.setattr(ef_views.COORDINATOR, "ensure_worker_lineages", lambda: spawned.append("lineages"))
    req_ef = APIRequestFactory().get("/api/edge-search/status/")
    resp_ef = ef_views.EdgeSearchStatusView.as_view()(req_ef)
    assert resp_ef.status_code == 200
    assert spawned == [], f"EdgeSearchStatusView mutated lineages under REVENIR_READ_ONLY=1: {spawned}"


def test_bus_schedule_surfaces_state_ghost_positions_with_market_marks_and_reconciles_transition_plan_wallet(
    tmp_path, monkeypatch
) -> None:
    """BusScheduleView must merge open ghost positions from kv_store state when missing from newest 12 organism_snapshots, price them at market_stream mark, and reconcile stale $18.1865 transition_plan deployable_stable_usd."""
    import os
    import django

    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "coolcrypto_dashboard.settings")
    django.setup()

    from rest_framework.test import APIRequestFactory
    from telemetry import views as tv

    monkeypatch.setenv("PYTEST_CURRENT_TEST", "bus_state_pos_and_tp_wallet")
    monkeypatch.setattr(tv, "_recent_live_swaps_fast", lambda db=None: [])
    monkeypatch.setattr(tv, "_ro_sqlite_json_kv", lambda db, key, default: default)
    monkeypatch.setattr(tv, "_load_report", lambda path: {"ghost_collection_ready": True})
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
    # Snapshot is from another symbol's bot: positions={} (missing BANK-USDC), and transition_plan carries stale $18.1865 USDC / USDT dust
    stale_tp = {
        "wallet_state": {
            "wallet": "guardian",
            "focus_chain": "base",
            "dust_threshold_usd": 0.05,
            "stable_usd": 18.18649773,
            "stable_usd_total": 18.18649773,
            "capital_total_usd": 23.78159773,
            "cached_capital_total_usd": 24.13789773,
            "dust_tokens": ["USDT"],
            "stable_deficit_usd": 0.0,
            "native_buffer_gap_usd": 0.0,
        },
        "risk_flags": {
            "halt_live": True,
            "halt_reason": "ghost_validation_block",
            "recommended_live_usd": 0.0,
            "min_clip_usd": 0.25,
            "deployable_stable_usd": 18.18649773,
        },
        "capital_plan": {
            "wallet_stable_usd": 18.18649773,
            "safe_live_bankroll_usd": 18.18649773,
            "deployable_stable_usd": 18.18649773,
            "live_ramp_schedule": {
                "first_tranche_usd": 0.0,
                "max_live_usd": 2.0,
                "deployable_stable_usd": 18.18649773,
                "first_tranche_cap_usd": 0.5,
            },
        },
    }
    monkeypatch.setattr(
        tv,
        "_cached_latest_snapshot",
        lambda db=None: {
            "timestamp": 1_800_000_000.0,
            "scheduler": [
                {
                    "symbol": "BANK-USDC",
                    "status": "active",
                    "price": 0.0,
                    "last_directive": {"action": "enter", "size": 100.0, "target_price": 0.000004, "strategy_id": "atf_static", "horizon": "5m"},
                }
            ],
            "positions": {},
            "transition_plan": stale_tp,
        },
    )
    monkeypatch.setattr(
        tv,
        "_cached_state_positions",
        lambda db=None: {
            "BANK-USDC": {
                "symbol": "BANK-USDC",
                "mode": "ghost",
                "strategy_id": "atf_static",
                "horizon": "10m",
                "entry_price": 0.00000400,
                "size": 60000.0,
                "entry_ts": 1_799_999_900.0,
                "trade_id": "2:BANK-USDC:open_1",
            }
        },
    )
    monkeypatch.setattr(
        tv,
        "_cached_accounting",
        lambda db=None: {
            "ghost": {
                "closed": 734,
                "open": 1,
                "exposure": 0.24,
                "open_mark_value": 0.252,
                "active_exposure": {"BANK-USDC": 0.24},
                "active_mark_value": {"BANK-USDC": 0.252},
                "unrealized_pnl": 0.012,
                "net_profit": -7.3485,
            },
            "live": {"closed": 21, "open": 0, "net_profit": -0.1782},
        },
    )
    monkeypatch.setattr(
        tv,
        "reconciled_wallet_snapshot",
        lambda alias="guardian": {
            "fresh": True,
            "total_usd": 14.99461,
            "cached_total_usd": 14.99461,
            "balances": [
                {"chain": "base", "symbol": "USDC", "quantity": "4.033782", "usd_amount": 4.033782},
                {"chain": "base", "symbol": "USDT", "quantity": "5.009428", "usd_amount": 5.009428},
                {"chain": "base", "symbol": "ETH", "quantity": "0.003214", "usd_amount": 5.5951},
            ],
        },
    )
    monkeypatch.setattr(tv, "get_db", lambda: SimpleNamespace())

    resp = tv.BusScheduleView.as_view()(APIRequestFactory().get("/api/telemetry/bus/schedule/"))
    assert resp.status_code == 200
    ghost_sched = resp.data["ghost"]["schedule"]
    hold_cards = [c for c in ghost_sched if c.get("symbol") == "BANK-USDC" and c.get("action") == "hold"]
    assert len(hold_cards) == 1, f"Open state_positions BANK-USDC missing from BusScheduleView ghost.schedule: {ghost_sched}"
    assert hold_cards[0]["usd_value"] == pytest.approx(0.252)
    assert hold_cards[0]["pnl_pct"] == pytest.approx(5.0)
    enter_dup = [c for c in ghost_sched if c.get("symbol") == "BANK-USDC" and c.get("action") == "enter"]
    assert enter_dup == [], f"Duplicate enter directive kept alongside open BANK-USDC hold card: {enter_dup}"
    assert resp.data["live"]["ramp"]["deployable_stable_usd"] == pytest.approx(9.04321), (
        f"Stale $18.1865 deployable_stable_usd leaked into BusScheduleView live.ramp: {resp.data['live']['ramp']}"
    )


def test_accounting_skips_live_exit_scan_when_empty_excludes_json_annulled_and_graduation_uses_no_optional_locks(
    tmp_path, monkeypatch
) -> None:
    """QueryOnlyAccountingDb must not scan trading_ops when no live outcomes need tx lookup, must exclude JSON-annulled live outcomes, and graduation_status._code_staleness must pass --no-optional-locks to git."""
    import datetime as _dt
    import subprocess
    from scripts import graduation_status as gs
    from services.trading_accounting import QueryOnlyAccountingDb

    db_file = tmp_path / "acct_guard.db"
    con = sqlite3.connect(str(db_file))
    con.execute("CREATE TABLE kv_store (key TEXT PRIMARY KEY, value TEXT)")
    con.execute("CREATE TABLE trading_ops (ts REAL, status TEXT, details TEXT)")
    con.execute(
        "CREATE TABLE trade_outcomes ("
        "outcome_id TEXT PRIMARY KEY, trade_id TEXT, ts REAL, wallet TEXT, status TEXT, "
        "entry_price REAL, exit_price REAL, quantity REAL, gross_profit REAL, fee_cost REAL, checkpoint REAL, net_profit REAL, details TEXT)"
    )
    tx_good = "0x" + ("ab" * 32)
    tx_annulled = "0x" + ("cd" * 32)
    # 1 settled live row carrying direct tx_hash, plus 1 closed row marked annulled=true in details JSON
    con.execute(
        "INSERT INTO trade_outcomes VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        ("oid_good", "tid_good", 1000.0, "live", "closed", 100.0, 101.0, 0.01, 0.01, 0.002, 0.0, 0.008, json.dumps({"tx_hash": tx_good})),
    )
    con.execute(
        "INSERT INTO trade_outcomes VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        ("oid_ann", "tid_ann", 1005.0, "live", "closed", 100.0, 250.0, 0.01, 1.50, 0.002, 0.0, 1.498, json.dumps({"tx_hash": tx_annulled, "annulled": True})),
    )
    con.commit()
    con.close()

    executed_sql: list[str] = []
    real_connect = sqlite3.connect

    def _traced_connect(*args, **kwargs):
        c = real_connect(*args, **kwargs)
        c.set_trace_callback(executed_sql.append)
        return c

    monkeypatch.setattr("sqlite3.connect", _traced_connect)
    qdb = QueryOnlyAccountingDb(db_file)
    settled = qdb.settled_live_outcome_summary()
    assert settled["settled_closed"] == 1, f"JSON-annulled live row was counted in settled_closed: {settled}"
    assert settled["settled_net_profit"] == pytest.approx(0.008)
    assert not any("FROM trading_ops" in q for q in executed_sql), (
        f"settled_live_outcome_summary scanned trading_ops even though all non-annulled live rows had direct tx_hash: {executed_sql}"
    )

    # Check graduation_status._code_staleness passes --no-optional-locks and retries once on transient git lock rc!=0
    git_calls: list[list[str]] = []

    def _fake_run(args, **kwargs):
        if args[0] == "powershell":
            return subprocess.CompletedProcess(args, 0, stdout="2026-11-25 23:09:12\n", stderr="")
        git_calls.append(list(args))
        if len(git_calls) == 1:
            return subprocess.CompletedProcess(args, 128, stdout="", stderr="fatal: Unable to create '.git/index.lock': File exists.")
        if "rev-parse" in args:
            return subprocess.CompletedProcess(args, 0, stdout="13c6e67\n", stderr="")
        return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_run)
    banner = gs._code_staleness()
    assert "CODE: FRESH" in banner, f"Transient git index.lock caused _code_staleness UNKNOWN: {banner}"
    assert all("--no-optional-locks" in call for call in git_calls), f"git calls missing --no-optional-locks: {git_calls}"


def test_portfolio_state_reconciles_stable_marks_and_does_not_double_count_native_eth(monkeypatch) -> None:
    """PortfolioState.refresh() must reconcile frozen/zero USD stablecoin marks ($18.1865 USDC / $0 USDT) and total_value_usd() must not double-count native ETH."""
    from trading import portfolio as pf_mod

    fake_rows = [
        {"chain": "base", "token": "0x0000000000000000000000000000000000000000", "symbol": "ETH", "quantity": "0.00321468", "usd": "5.5613"},
        {"chain": "base", "token": "0x833589fcd6edb6e08f4c7c32d4f71b54bda02913", "symbol": "USDC", "quantity": "4.033782", "usd": "18.18649773"},
        {"chain": "base", "token": "0xfde4c96c8593536e31f229ea8f37b2ada2699bb2", "symbol": "USDT", "quantity": "5.009428", "usd": "0.0"},
    ]

    class _FakeCache:
        def __init__(self, db=None) -> None:
            pass

        def load(self, *, wallet=None, chains=None, include_zero=False):
            return list(fake_rows)

    monkeypatch.setattr(pf_mod, "get_db", lambda: SimpleNamespace())
    monkeypatch.setattr(pf_mod, "CacheBalances", _FakeCache)
    monkeypatch.setattr(pf_mod, "get_fund_tracker", lambda: SimpleNamespace(
        reconcile_with_cache=lambda *a, **kw: None,
        get_locked_amount=lambda *a, **kw: 0.0,
    ))

    pf = pf_mod.PortfolioState(wallet="0x291c854811e92906a658Fb94Aa511bF919f968ad", chains=("base",))
    pf.refresh(force=True)

    assert pf.holdings[("base", "USDC")].usd == pytest.approx(4.033782, abs=1e-5), (
        f"Frozen $18.1865 USDC mark leaked into PortfolioState.holdings: {pf.holdings[('base', 'USDC')]}"
    )
    assert pf.holdings[("base", "USDT")].usd == pytest.approx(5.009428, abs=1e-5), (
        f"Zero USDT mark leaked into PortfolioState.holdings: {pf.holdings[('base', 'USDT')]}"
    )
    expected_total = 5.5613 + 4.033782 + 5.009428
    assert pf.total_value_usd() == pytest.approx(expected_total, abs=1e-4), (
        f"PortfolioState.total_value_usd() double-counted native ETH or mispriced stables: got {pf.total_value_usd()} vs {expected_total}"
    )


@pytest.mark.django_db
def test_organism_latest_history_and_dashboard_reconcile_halted_mode_equity_portfolio_and_nested_plans(
    tmp_path, monkeypatch
) -> None:
    """OrganismLatestView, OrganismHistoryView, build_dashboard_summary, and build_snapshot must reconcile mode='ghost' when halted/unapproved, simulated equity, portfolio holdings USD, nested transition plans, zombie positions, and orphan exit directives."""
    import os
    import django

    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "coolcrypto_dashboard.settings")
    django.setup()
    _ensure_django_tables()

    from rest_framework.test import APIRequestFactory
    from services.organism_state import build_snapshot
    from telemetry import views as tv

    # 1. Direct build_snapshot check when bot.live_trading_enabled=True (from ENABLE_LIVE_TRADING=1)
    #    while strategy_ledger has 0 approved strategies and transition_plan has halt_live=True
    fake_bot = SimpleNamespace(
        live_trading_enabled=True,
        ghost_session_id=2,
        positions={},
        active_exposure={},
        queue=[],
        _pending_queue=[],
        _sim_initial_pool=25.0,
        stable_bank=0.040938,
        total_profit=-7.432132,
        realized_profit=-7.391194,
        total_trades=739,
        wins=123,
        strategy_ledger=SimpleNamespace(approved_ids=lambda: []),
        _transition_plan={"risk_flags": {"halt_live": True, "halt_reason": "ghost_validation_block"}},
        portfolio=SimpleNamespace(
            holdings={
                ("base", "ETH"): SimpleNamespace(quantity=0.00321468, usd=5.5613),
                ("base", "USDC"): SimpleNamespace(quantity=4.033782, usd=18.18649773),
                ("base", "USDT"): SimpleNamespace(quantity=5.009428, usd=0.0),
            },
            native_balances={"base": 0.00321468},
            summary=lambda: {"wallet": "0x291c", "chain": "base", "stable_usd": 9.04321, "native_eth": 0.00321468, "holdings": 3},
        ),
        scheduler=SimpleNamespace(snapshot=lambda: []),
        graph=None,
        db=None,
        current_equity=lambda: 22.16253137,  # Mixed live+ghost bug from bot._current_equity
    )
    direct_snap = build_snapshot(
        bot=fake_bot,
        sample={"symbol": "WETH-USDT", "chain": "base", "price": 1730.0, "volume": 0.0, "ts": 1_800_000_000.0},
        pred_summary={},
        brain_summary={"transition_plan": {"risk_flags": {"halt_live": True}}},
        directive=None,
        decision={},
        latency_s=0.01,
        latency_window=[0.01],
        pending_depth=0,
        discovery_snapshot={},
        last_windows={},
    )
    assert direct_snap["mode"] == "ghost", f"build_snapshot reported mode='live' with 0 approved strategies & halt_live=True: {direct_snap['mode']}"
    assert direct_snap["portfolio"]["holdings"]["base:USDC"]["usd"] == pytest.approx(4.033782, abs=1e-5)
    assert direct_snap["portfolio"]["holdings"]["base:USDT"]["usd"] == pytest.approx(5.009428, abs=1e-5)
    assert direct_snap["totals"]["equity"] == pytest.approx(25.0 + 0.040938 - 7.432132, abs=1e-4), (
        f"build_snapshot leaked $22.16 mixed live+ghost equity into ghost mode totals: {direct_snap['totals']}"
    )

    # 2. OrganismLatestView, OrganismHistoryView, and build_dashboard_summary against isolated SQLite
    db_file = tmp_path / "org_reconcile.db"
    con = sqlite3.connect(str(db_file))
    con.execute("CREATE TABLE organism_snapshots (ts REAL PRIMARY KEY, payload TEXT)")
    con.execute("CREATE TABLE kv_store (key TEXT PRIMARY KEY, value TEXT)")
    con.execute("CREATE TABLE market_stream (ts REAL, symbol TEXT, chain TEXT, price REAL)")
    con.execute("CREATE TABLE trading_ops (id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, wallet TEXT, chain TEXT, symbol TEXT, action TEXT, status TEXT, details TEXT)")
    con.execute(
        "CREATE TABLE trade_outcomes ("
        "outcome_id TEXT PRIMARY KEY, trade_id TEXT, ts REAL, wallet TEXT, chain TEXT, symbol TEXT, "
        "session_id INTEGER, base_token TEXT, quote_token TEXT, pnl_currency TEXT, "
        "entry_price REAL, exit_price REAL, quantity REAL, gross_profit REAL, fee_cost REAL, "
        "checkpoint REAL, net_profit REAL, status TEXT, details TEXT)"
    )
    con.execute(
        "INSERT INTO kv_store VALUES ('state', ?)",
        (
            json.dumps(
                {
                    "ghost_trading": {
                        "positions": {
                            "BANK-USDC": {
                                "symbol": "BANK-USDC",
                                "mode": "ghost",
                                "strategy_id": "atf_static",
                                "entry_price": 0.000004,
                                "size": 60000.0,
                                "entry_ts": 1_799_999_900.0,
                                "trade_id": "2:BANK-USDC:open_1",
                            }
                        }
                    }
                }
            ),
        ),
    )
    con.execute("INSERT INTO market_stream VALUES (?, 'BANK-USDC', 'base', 0.0000042)", (1_799_999_990.0,))
    con.execute(
        "INSERT INTO trade_outcomes VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            "2:WETH-USDT:closed_z:exit:1", "2:WETH-USDT:closed_z", 1_799_999_800.0, "ghost", "base", "WETH-USDT",
            2, "WETH", "USDT", "USD", 1700.0, 1690.0, 0.00014, -0.0014, 0.0070, 0.040938, -0.0084, "closed",
            json.dumps({"mode": "ghost", "strategy_id": "atf_static"}),
        ),
    )
    stale_ws = {
        "wallet": "guardian",
        "focus_chain": "base",
        "dust_threshold_usd": 0.05,
        "stable_usd": 18.18649773,
        "stable_usd_total": 18.18649773,
        "capital_total_usd": 23.74779773,
        "cached_capital_total_usd": 24.10409773,
        "dust_tokens": ["USDT"],
    }
    stale_plan = {
        "wallet_state": dict(stale_ws),
        "risk_flags": {"halt_live": True, "halt_reason": "ghost_validation_block", "deployable_stable_usd": 18.18649773, "recommended_live_usd": 0.0},
        "capital_plan": {"wallet_stable_usd": 18.18649773, "deployable_stable_usd": 18.18649773, "safe_live_bankroll_usd": 18.18649773, "live_ramp_schedule": {"deployable_stable_usd": 18.18649773}},
    }
    stored_snap = {
        "timestamp": 1_800_000_000.0,
        "mode": "live",
        "directive": {"action": "exit", "symbol": "WETH-USDT", "strategy_id": "tf_forecast"},
        "positions": {
            "WETH-USDT": {"symbol": "WETH-USDT", "mode": "ghost", "size": 0.00014, "entry_price": 1700.0, "trade_id": "2:WETH-USDT:closed_z"}
        },
        "exposure": {"WETH-USDT": 0.238},
        "portfolio": {
            "summary": {"wallet": "0x291c", "chain": "base", "stable_usd": 9.04321, "native_eth": 0.00321468, "holdings": 3},
            "holdings": {
                "base:ETH": {"quantity": 0.00321468, "usd": 5.5613},
                "base:USDC": {"quantity": 4.033782, "usd": 18.18649773},
                "base:USDT": {"quantity": 5.009428, "usd": 0.0},
            },
            "native_balances": {"base": 0.00321468},
        },
        "totals": {
            "stable_bank": 0.040938,
            "total_profit": -7.179802,
            "realized_profit": -7.179802,
            "equity": 22.16253137,
            "wins": 123,
            "total_trades": 710,
        },
        "brain": {
            "transition_plan": dict(stale_plan),
            "live_transition": {"wallet_state": dict(stale_ws), "plan": dict(stale_plan)},
        },
        "pipeline": {"transition_plan": dict(stale_plan)},
        "transition_plan": dict(stale_plan),
        "scheduler": [],
    }
    con.execute("INSERT INTO organism_snapshots(ts, payload) VALUES (?, ?)", (1_800_000_000.0, json.dumps(stored_snap)))
    con.commit()
    con.close()

    wallet_rec_stub = {
        "fresh": True,
        "total_usd": 14.60451,
        "cached_total_usd": 14.60451,
        "balances": [
            {"chain": "base", "symbol": "USDC", "quantity": "4.033782", "usd_amount": 4.033782},
            {"chain": "base", "symbol": "USDT", "quantity": "5.009428", "usd_amount": 5.009428},
            {"chain": "base", "symbol": "ETH", "quantity": "0.00321468", "usd_amount": 5.5613},
        ],
    }
    monkeypatch.setenv("TRADING_DB_PATH", str(db_file))
    monkeypatch.setattr(tv, "_SNAPSHOT_CACHE_TIME", 0.0)
    monkeypatch.setattr(tv, "_ACCOUNTING_CACHE_TIME", 0.0)
    monkeypatch.setattr(tv, "_STATE_POSITIONS_CACHE_TIME", 0.0)
    monkeypatch.setattr(tv, "reconciled_wallet_snapshot", lambda alias="guardian": dict(wallet_rec_stub))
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

    class _StubDb:
        path = str(db_file)

        def fetch_latest_organism_snapshot(self):
            return json.loads(json.dumps(stored_snap))

        def fetch_organism_history(self, **kw):
            return [json.loads(json.dumps(stored_snap))]

        def load_state(self):
            return {"ghost_trading": {"positions": {"BANK-USDC": {"symbol": "BANK-USDC", "mode": "ghost", "entry_price": 0.000004, "size": 60000.0, "trade_id": "2:BANK-USDC:open_1"}}}}

    monkeypatch.setattr(tv, "get_db", lambda: _StubDb())

    resp_latest = tv.OrganismLatestView.as_view()(APIRequestFactory().get("/api/telemetry/organism/latest/"))
    assert resp_latest.status_code == 200
    s_lat = resp_latest.data["snapshot"]
    assert s_lat["mode"] == "ghost", f"OrganismLatestView kept mode='live' while halted: {s_lat['mode']}"
    assert s_lat["portfolio"]["holdings"]["base:USDC"]["usd"] == pytest.approx(4.033782, abs=1e-5)
    assert s_lat["portfolio"]["holdings"]["base:USDT"]["usd"] == pytest.approx(5.009428, abs=1e-5)
    assert s_lat["totals"]["total_trades"] == 1
    assert s_lat["totals"]["realized_profit"] == pytest.approx(-0.0084)
    # Bankroll 25.0 - 0.0084 realized - 0.24 cost + 0.252 mark = 25.0036 simulated_equity
    assert s_lat["totals"]["equity"] == pytest.approx(25.0 - 0.0084 - 0.24 + 0.252, abs=1e-4)
    assert "WETH-USDT" not in s_lat["positions"], f"Closed zombie WETH-USDT kept in OrganismLatestView positions: {s_lat['positions']}"
    assert "BANK-USDC" in s_lat["positions"], f"Open kv_store BANK-USDC missing from OrganismLatestView positions: {s_lat['positions']}"
    assert s_lat["directive"] is None, f"Orphan WETH-USDT exit directive kept in OrganismLatestView: {s_lat['directive']}"
    assert s_lat["brain"]["transition_plan"]["risk_flags"]["deployable_stable_usd"] == pytest.approx(9.04321, abs=1e-5)
    assert s_lat["brain"]["live_transition"]["wallet_state"]["stable_usd"] == pytest.approx(9.04321, abs=1e-5)
    assert s_lat["pipeline"]["transition_plan"]["risk_flags"]["deployable_stable_usd"] == pytest.approx(9.04321, abs=1e-5)

    resp_hist = tv.OrganismHistoryView.as_view()(APIRequestFactory().get("/api/telemetry/organism/history/?limit=5"))
    assert resp_hist.status_code == 200
    assert resp_hist.data["count"] == 1
    s_hist = resp_hist.data["snapshots"][0]
    assert s_hist["mode"] == "ghost"
    assert s_hist["portfolio"]["holdings"]["base:USDC"]["usd"] == pytest.approx(4.033782, abs=1e-5)
    assert s_hist["brain"]["transition_plan"]["risk_flags"]["deployable_stable_usd"] == pytest.approx(9.04321, abs=1e-5)

    dash = tv.build_dashboard_summary(request_refresh=False)
    assert dash["operational_state"]["mode"] == "ghost", (
        f"build_dashboard_summary reported operational_state.mode='live' while halted: {dash['operational_state']['mode']}"
    )


def test_dashboard_summary_avoids_full_table_metrics_and_feedback_scans_on_large_db(tmp_path, monkeypatch) -> None:
    """_fast_dashboard_counts must bound >50k-row metrics/feedback_events tables via indexed skip-scan / 24h ts window instead of full-table GROUP BY scans."""
    import os
    import django

    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "coolcrypto_dashboard.settings")
    django.setup()

    from telemetry import views as tv

    now = 1_800_000_000.0
    db_file = tmp_path / "large_dash_counts.db"
    con = sqlite3.connect(str(db_file))
    con.execute("CREATE TABLE metrics (id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, stage TEXT, category TEXT, name TEXT, value REAL, meta TEXT)")
    con.execute("CREATE INDEX idx_metrics_ts ON metrics(ts)")
    con.execute("CREATE INDEX idx_metrics_stage_ts ON metrics(stage, ts)")
    con.execute("CREATE TABLE feedback_events (id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, source TEXT, severity TEXT, label TEXT, details TEXT)")
    con.execute("CREATE INDEX idx_feedback_ts ON feedback_events(ts)")

    # Seed >50,000 max rowid via explicit id=60000 ancient rows (30 days old), plus recent 24h rows
    con.execute("INSERT INTO metrics(id, ts, stage, category, name, value) VALUES (60000, ?, 'ancient_stage', 'c', 'n', 1.0)", (now - 30 * 86400,))
    con.execute("INSERT INTO metrics(ts, stage, category, name, value) VALUES (?, 'ghost_trading', 'c', 'n', 1.0)", (now - 600,))
    con.execute("INSERT INTO metrics(ts, stage, category, name, value) VALUES (?, 'ghost_trading', 'c', 'n', 2.0)", (now - 300,))
    con.execute("INSERT INTO metrics(ts, stage, category, name, value) VALUES (?, 'data_stream', 'c', 'n', 1.0)", (now - 120,))

    con.execute("INSERT INTO feedback_events(id, ts, source, severity, label) VALUES (60000, ?, 'old', 'critical', 'old_err')", (now - 30 * 86400,))
    con.execute("INSERT INTO feedback_events(ts, source, severity, label) VALUES (?, 'bot', 'warning', 'w1')", (now - 500,))
    con.execute("INSERT INTO feedback_events(ts, source, severity, label) VALUES (?, 'bot', 'info', 'i1')", (now - 200,))
    con.commit()
    con.close()

    executed_sql: list[str] = []
    real_connect = sqlite3.connect

    def _traced_connect(*args, **kwargs):
        c = real_connect(*args, **kwargs)
        c.set_trace_callback(executed_sql.append)
        return c

    monkeypatch.setattr("sqlite3.connect", _traced_connect)
    monkeypatch.setattr(tv, "_DASHBOARD_COUNTS_CACHE_TIME", 0.0, raising=False)
    m_counts, f_counts = tv._fast_dashboard_counts(db_file, now=now, force_refresh=True)

    m_map = {r["stage"]: r["total"] for r in m_counts}
    f_map = {r["severity"]: r["total"] for r in f_counts}
    assert m_map == {"data_stream": 1, "ghost_trading": 2}, f"Unexpected 24h metrics stage counts: {m_counts}"
    assert f_map == {"info": 1, "warning": 1}, f"Ancient 30d feedback row leaked via full-table scan: {f_counts}"
    assert not any("FROM feedback_events GROUP BY" in q for q in executed_sql), (
        f"Unbounded full-table GROUP BY executed on feedback_events: {executed_sql}"
    )


def test_live_path_check_uses_wal_safe_query_only_db_and_code_staleness_ignores_inherited_git_env(
    tmp_path, monkeypatch
) -> None:
    """live_path_check._db() must honor TRADING_DB_PATH with WAL-safe PRAGMA query_only=ON (not ?mode=ro), and graduation_status._code_staleness() must strip inherited GIT_* env vars."""
    import subprocess
    from scripts import graduation_status as gs
    from scripts import live_path_check as lpc

    db_file = tmp_path / "wal_ro_guard.db"
    con = sqlite3.connect(str(db_file))
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("CREATE TABLE balances (wallet TEXT, chain TEXT, symbol TEXT, quantity REAL)")
    con.execute("INSERT INTO balances VALUES ('guardian', 'base', 'USDC', 4.033782)")
    con.execute("INSERT INTO balances VALUES ('guardian', 'base', 'USDT', 5.009428)")
    con.commit()
    con.close()

    connect_Targets: list[str] = []
    real_connect = sqlite3.connect

    def _spy_connect(target, *args, **kwargs):
        connect_Targets.append(str(target))
        return real_connect(target, *args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", _spy_connect)
    monkeypatch.setenv("TRADING_DB_PATH", str(db_file))

    ro_con = lpc._db()
    try:
        assert not any("mode=ro" in t for t in connect_Targets), f"live_path_check._db() still used WAL-blocking ?mode=ro URI: {connect_Targets}"
        with pytest.raises(sqlite3.OperationalError):
            ro_con.execute("INSERT INTO balances VALUES ('guardian', 'base', 'DAI', 1.0)")
    finally:
        ro_con.close()

    w_link = lpc.check_wallet()
    assert w_link.ok is True
    assert "$9.04 deployable stable" in w_link.detail

    # Poison GIT_DIR / GIT_WORK_TREE / GIT_INDEX_FILE to simulate ContinuousRefinement parent git context
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "nonexistent_foreign.git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(tmp_path))
    monkeypatch.setenv("GIT_INDEX_FILE", str(tmp_path / "nonexistent_index"))

    real_run = subprocess.run

    def _mock_ps_only(args, **kwargs):
        if args and args[0] == "powershell":
            return subprocess.CompletedProcess(args, 0, stdout="2026-11-25 23:09:12\n", stderr="")
        return real_run(args, **kwargs)

    monkeypatch.setattr(subprocess, "run", _mock_ps_only)
    banner = gs._code_staleness()
    assert "CODE: UNKNOWN" not in banner, (
        f"Inherited GIT_* env vars broke graduation_status._code_staleness(): {banner}"
    )
    assert ("CODE: **STALE**" in banner) or ("CODE: FRESH" in banner)






