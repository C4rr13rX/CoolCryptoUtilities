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
