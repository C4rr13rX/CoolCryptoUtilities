"""Commission, decommission, and re-experiment on strategies.

The lifecycle surface behind the strategies screen:

  * see every strategy, discovered or hand-written, with its live record
  * commission one (allow it to trade) or decommission it (stop it)
  * run a GA search for NEW strategies under a chosen objective
  * know which AI model/brain every strategy was derived from
  * re-run an existing strategy's experiment against a DIFFERENT model and
    compare, without losing the original

OBJECTIVES
----------
"Best" is not one number, so the objective is a parameter. Net profit,
inference accuracy, expectancy, consistency, and drawdown-adjusted return
optimise for genuinely different strategies, and a caller may also scope a
search to a metric window (a symbol set, a date range, a horizon).

Every objective is still computed OUT-OF-SAMPLE. Choosing "prioritise net
profit" changes what the search rewards; it does not license rewarding a
number the strategy never earned on held-out data.
"""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from services.atomic_json import file_lock, read_json, write_json

# Anchored to the repo root: web workers run from web/ while the trading
# process runs from the repo root, so a relative default silently split
# these files in two and the dashboard read an empty one.
_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_REGISTRY_PATH = _ROOT / "data" / "strategy_registry.json"
REGISTRY_PATH = Path(os.getenv("STRATEGY_REGISTRY_PATH", str(_DEFAULT_REGISTRY_PATH)))

MAX_EXPERIMENTS_PER_STRATEGY = 50
MAX_CORRECTIONS_PER_STRATEGY = 50

_lock = threading.RLock()


# --------------------------------------------------------------------------
# Objectives
# --------------------------------------------------------------------------

def _obj_net_profit(g: Any) -> float:
    return float(getattr(g, "oos_expectancy", 0.0)) * float(getattr(g, "oos_trades", 0))


def _obj_accuracy(g: Any) -> float:
    """Inference accuracy, credited only above the majority-class baseline."""
    return max(0.0, float(getattr(g, "oos_edge", 0.0)))


def _obj_expectancy(g: Any) -> float:
    return float(getattr(g, "oos_expectancy", 0.0))


def _obj_consistency(g: Any) -> float:
    """Edge scaled by sample size: rewards an edge that keeps showing up."""
    import math
    n = float(getattr(g, "oos_trades", 0))
    return max(0.0, float(getattr(g, "oos_edge", 0.0))) * math.sqrt(min(1.0, n / 300.0))


def _obj_balanced(g: Any) -> float:
    return float(getattr(g, "fitness", 0.0))


OBJECTIVES: Dict[str, Callable[[Any], float]] = {
    "net_profit": _obj_net_profit,
    "accuracy": _obj_accuracy,
    "expectancy": _obj_expectancy,
    "consistency": _obj_consistency,
    "balanced": _obj_balanced,
}

OBJECTIVE_LABELS = {
    "net_profit": "Prioritise net profit (expectancy x trade count)",
    "accuracy": "Prioritise inference accuracy (edge over baseline)",
    "expectancy": "Prioritise per-trade expectancy",
    "consistency": "Prioritise a repeatable edge (sample-weighted)",
    "balanced": "Balanced (edge x expectancy x confidence)",
}


def score(genome: Any, objective: str = "balanced") -> float:
    """Objective score. A genome with no out-of-sample edge scores zero under
    EVERY objective -- the choice reweights real performance, it never
    substitutes for it."""
    if float(getattr(genome, "oos_edge", 0.0)) <= 0.0:
        return 0.0
    return OBJECTIVES.get(objective, _obj_balanced)(genome)


# --------------------------------------------------------------------------
# Persistence
# --------------------------------------------------------------------------

_cache_key: Optional[tuple[str, int]] = None
_cached_data: Optional[Dict[str, Any]] = None


def _load(*, bypass_cache: bool = False) -> Dict[str, Any]:
    """Read the registry, with (path, mtime_ns) caching for read-only callers.

    Writers holding ``file_lock(REGISTRY_PATH)`` MUST pass ``bypass_cache=True``
    so another process's write inside the same timestamp tick is never clobbered
    by this process's cached dict, and an unreadable file always raises rather
    than returning stale memory.
    """
    global _cache_key, _cached_data
    if not bypass_cache:
        try:
            if REGISTRY_PATH.exists():
                key = (str(REGISTRY_PATH), REGISTRY_PATH.stat().st_mtime_ns)
                if _cached_data is not None and key == _cache_key:
                    return _cached_data
        except OSError:
            pass

    raw, ok = read_json(REGISTRY_PATH, default=None)
    if not ok:
        raise OSError(f"could not read {REGISTRY_PATH}")
    if raw is None:
        raw = {"strategies": {}}
    elif not isinstance(raw, dict):
        raise ValueError(f"{REGISTRY_PATH} is not a registry")

    try:
        _cache_key = (str(REGISTRY_PATH), REGISTRY_PATH.stat().st_mtime_ns) if REGISTRY_PATH.exists() else None
    except OSError:
        _cache_key = None
    _cached_data = raw
    return raw


def _under_test() -> bool:
    """Is this a test run writing to the PRODUCTION registry?

    Tests that forget to patch REGISTRY_PATH silently write fabricated
    strategies into the real lifetime record. Observed 2026-08-27: a strategy
    literally named "s" with 360 ghost and 108 live trades, and an
    rsi_reversal live record of 9 losses of exactly -0.5, both from test
    fixtures -- while the database held ZERO live rows. The live-path check
    then reported "live P/L -3.84 over 117 trades" for trades that never
    happened.

    Fabricated performance data is the one thing this file must never hold, so
    a write from a test run to the default path is refused rather than trusted.
    """
    if "PYTEST_CURRENT_TEST" not in os.environ:
        return False
    return REGISTRY_PATH == _DEFAULT_REGISTRY_PATH


def _save(state: Dict[str, Any]) -> None:
    if _under_test():
        raise RuntimeError(
            "refusing to write the production strategy registry from a test; "
            "patch services.strategy_registry.REGISTRY_PATH to a temp file"
        )
    # Unique temp name + retried rename. Every writer used to build the same
    # "strategy_registry.tmp" and call os.replace once, so concurrent saves
    # overwrote each other's half-written file, and on Windows the rename fails
    # outright while any other handle holds the destination open. The identical
    # defect in the ledger lost 95% of recorded outcomes; see
    # services/atomic_json.py for the measurement.
    if not write_json(REGISTRY_PATH, state):
        raise OSError(f"could not persist {REGISTRY_PATH}")
    global _cache_key, _cached_data
    _cached_data = state
    try:
        _cache_key = (str(REGISTRY_PATH), REGISTRY_PATH.stat().st_mtime_ns)
    except OSError:
        _cache_key = None


# --------------------------------------------------------------------------
# Lifecycle
# --------------------------------------------------------------------------

def register_strategy(
    *,
    name: str,
    kind: str = "genome",
    genes: Optional[Dict[str, Any]] = None,
    run_id: str = "",
    objective: str = "balanced",
    model_id: str = "",
    model_name: str = "",
    metrics: Optional[Dict[str, Any]] = None,
    commissioned: bool = False,
    strategy_id: str = "",
) -> Dict[str, Any]:
    """Add a strategy, stamped with the model it was derived from.

    ``model_id``/``model_name`` are the provenance Adam asked for: a strategy
    found using one brain must be labelled as such, so a later run on a
    different brain is a comparison rather than a silent overwrite.
    """
    with _lock, file_lock(REGISTRY_PATH):
        state = _load(bypass_cache=True)
        strategies = state.setdefault("strategies", {})
        resolved_id = (strategy_id or "").strip()
        if not resolved_id and name:
            for existing_id, existing in strategies.items():
                if (
                    isinstance(existing, dict)
                    and existing.get("kind") == kind
                    and existing.get("name") == name
                    and existing.get("model_id", "") == model_id
                ):
                    resolved_id = existing_id
                    break
        if not resolved_id:
            resolved_id = "%s_%s" % (kind, uuid.uuid4().hex[:10])
        prev = strategies.get(resolved_id) if isinstance(strategies.get(resolved_id), dict) else {}
        entry = {
            "strategy_id": resolved_id,
            "name": name or resolved_id,
            "kind": kind,
            "genes": genes or prev.get("genes") or {},
            "run_id": run_id or prev.get("run_id") or "",
            "objective": objective,
            "objective_label": OBJECTIVE_LABELS.get(objective, objective),
            "model_id": model_id,
            "model_name": model_name or model_id or "(no brain)",
            "metrics": metrics if metrics is not None else (prev.get("metrics") or {}),
            "commissioned": bool(commissioned),
            "created_at": prev.get("created_at") or time.time(),
            "experiments": list(prev.get("experiments") or [])[-MAX_EXPERIMENTS_PER_STRATEGY:],
        }
        if prev.get("lifetime"):
            entry["lifetime"] = prev["lifetime"]
        if prev.get("corrections"):
            entry["corrections"] = list(prev["corrections"])[-MAX_CORRECTIONS_PER_STRATEGY:]
        strategies[resolved_id] = entry
        _save(state)
    return entry


def list_strategies(include_decommissioned: bool = True) -> List[Dict[str, Any]]:
    out = list(_load().get("strategies", {}).values())
    if not include_decommissioned:
        out = [s for s in out if s.get("commissioned")]
    out.sort(key=lambda s: (not s.get("commissioned"), -float(s.get("created_at", 0))))
    return out


def get_strategy(strategy_id: str) -> Optional[Dict[str, Any]]:
    return _load().get("strategies", {}).get(strategy_id)


def set_commissioned(strategy_id: str, commissioned: bool) -> Optional[Dict[str, Any]]:
    """Commission or decommission. Decommissioning is always allowed;
    commissioning requires a real out-of-sample edge."""
    with _lock, file_lock(REGISTRY_PATH):
        state = _load(bypass_cache=True)
        entry = state.get("strategies", {}).get(strategy_id)
        if not entry:
            return None
        if commissioned:
            edge = float((entry.get("metrics") or {}).get("oos_edge", 0.0) or 0.0)
            if edge <= 0.0:
                entry["commission_error"] = (
                    "refused: no out-of-sample edge over the baseline"
                )
                state["strategies"][strategy_id] = entry
                _save(state)
                return entry
        entry["commissioned"] = bool(commissioned)
        entry.pop("commission_error", None)
        entry["commission_changed_at"] = time.time()
        state["strategies"][strategy_id] = entry
        _save(state)
    return entry


def add_experiment(
    strategy_id: str,
    *,
    run_id: str,
    model_id: str,
    model_name: str,
    objective: str,
    metrics: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Record a re-run of this strategy against a (possibly different) model.

    Appends rather than replaces, so the same strategy evaluated on two brains
    keeps both results side by side for comparison.
    """
    with _lock, file_lock(REGISTRY_PATH):
        state = _load(bypass_cache=True)
        entry = state.get("strategies", {}).get(strategy_id)
        if not entry:
            return None
        exps = entry.setdefault("experiments", [])
        exps.append({
            "experiment_id": uuid.uuid4().hex[:10],
            "run_id": run_id,
            "model_id": model_id,
            "model_name": model_name or model_id or "(no brain)",
            "objective": objective,
            "metrics": metrics,
            "ts": time.time(),
        })
        if len(exps) > MAX_EXPERIMENTS_PER_STRATEGY:
            entry["experiments"] = exps[-MAX_EXPERIMENTS_PER_STRATEGY:]
        state["strategies"][strategy_id] = entry
        _save(state)
    return entry


def compare_experiments(strategy_id: str) -> List[Dict[str, Any]]:
    """This strategy's results across every model it was tested on."""
    entry = get_strategy(strategy_id)
    if not entry:
        return []
    rows = [{
        "model_id": entry.get("model_id", ""),
        "model_name": entry.get("model_name", "(no brain)"),
        "objective": entry.get("objective", ""),
        "metrics": entry.get("metrics", {}),
        "origin": True,
    }]
    for exp in entry.get("experiments", []):
        rows.append({
            "model_id": exp.get("model_id", ""),
            "model_name": exp.get("model_name", "(no brain)"),
            "objective": exp.get("objective", ""),
            "metrics": exp.get("metrics", {}),
            "experiment_id": exp.get("experiment_id"),
            "origin": False,
        })
    rows.sort(key=lambda r: float((r.get("metrics") or {}).get("oos_edge", 0.0) or 0.0), reverse=True)
    return rows


def _new_stats(now: float) -> Dict[str, Any]:
    """A lifetime block with nothing folded into it yet."""
    return {
        "trades": 0, "wins": 0, "losses": 0,
        "gross_win": 0.0, "gross_loss": 0.0, "total_profit": 0.0,
        "best": 0.0, "worst": 0.0,
        "peak_profit": 0.0, "max_drawdown": 0.0,
        "consecutive_losses": 0, "max_consecutive_losses": 0,
        "first_ts": now, "last_ts": now, "symbols": {},
    }


def _fold(stats: Dict[str, Any], profit: float, symbol: str, now: float) -> None:
    """Fold one outcome into ``stats`` in place.

    Shared by ``record_outcome`` (one new trade) and ``rebuild_lifetime``
    (replay of a corrected history) so the two can never compute a lifetime
    block differently. ``peak_profit``, ``max_drawdown`` and the consecutive
    loss counters are path-dependent -- they cannot be reversed by subtracting
    a struck trade, which is exactly why a correction has to replay.
    """
    p = float(profit)
    stats["trades"] += 1
    stats["total_profit"] = float(stats["total_profit"]) + p
    if p > 0:
        stats["wins"] += 1
        stats["gross_win"] = float(stats["gross_win"]) + p
        stats["consecutive_losses"] = 0
        stats["best"] = max(float(stats["best"]), p)
    else:
        stats["losses"] += 1
        stats["gross_loss"] = float(stats["gross_loss"]) + abs(p)
        stats["consecutive_losses"] = int(stats["consecutive_losses"]) + 1
        stats["max_consecutive_losses"] = max(
            int(stats["max_consecutive_losses"]), int(stats["consecutive_losses"])
        )
        stats["worst"] = min(float(stats["worst"]), p)
    stats["peak_profit"] = max(float(stats["peak_profit"]), float(stats["total_profit"]))
    stats["max_drawdown"] = max(
        float(stats["max_drawdown"]),
        float(stats["peak_profit"]) - float(stats["total_profit"]),
    )
    stats["last_ts"] = now
    if symbol:
        stats["symbols"][symbol] = int(stats["symbols"].get(symbol, 0)) + 1


def _blank_entry(strategy_id: str, now: float) -> Dict[str, Any]:
    """Auto-registration stub. Strategies that predate this registry (or are
    hand-written rather than GA-discovered) still need a lifetime record --
    dropping their outcomes would leave the screen blank for exactly the
    strategies that have been trading longest."""
    return {
        "strategy_id": strategy_id,
        "name": strategy_id,
        "kind": "builtin",
        "genes": {},
        "objective": "",
        "model_id": "",
        "model_name": "(no brain)",
        "metrics": {},
        "commissioned": True,
        "created_at": now,
        "experiments": [],
        "auto_registered": True,
    }


def rebuild_lifetime(
    strategy_id: str,
    *,
    mode: str,
    outcomes: List[Dict[str, Any]],
    reason: str,
    struck: Optional[List[Dict[str, Any]]] = None,
) -> Optional[Dict[str, Any]]:
    """Replace one lifetime block with a replay of ``outcomes``.

    The counterpart to ``record_outcome`` for CORRECTIONS. ``StrategyLedger.record``
    mirrors every new outcome into this registry, so the two books stay in step
    during normal operation -- but a correction applied to only one of them makes
    them disagree silently. Observed 2026-09-03: four live exits with no settling
    ERC-20 Transfer were annulled in ``data/strategy_ledger.json`` and in
    ``trade_outcomes.status``, but not here, so ``scripts/live_path_check.py``
    link 10 (which reads THIS file) went on reporting a live P/L of -0.1405 over
    7 trades while the chain and the ledger both said +0.0052 over 3.

    ``outcomes`` is the ordered surviving history: dicts of ``profit`` (float),
    ``symbol`` (str) and ``ts`` (epoch seconds, float). It is replayed through
    the same ``_fold`` ``record_outcome`` uses, so a rebuild and an equivalent
    sequence of records produce byte-identical blocks.

    Returns the updated entry, or ``None`` if the strategy is not registered --
    a correction must never invent the strategy it is correcting.
    """
    key = "live" if str(mode).lower().startswith("live") else "ghost"
    ordered = sorted(outcomes, key=lambda o: float(o.get("ts") or 0.0))
    with _lock, file_lock(REGISTRY_PATH):
        state = _load(bypass_cache=True)
        entry = state.get("strategies", {}).get(strategy_id)
        if not entry:
            return None
        now = float(ordered[0]["ts"]) if ordered else time.time()
        stats = _new_stats(now)
        for o in ordered:
            _fold(stats, float(o.get("profit") or 0.0), str(o.get("symbol") or ""),
                  float(o.get("ts") or now))
        lifetime = entry.setdefault("lifetime", {})
        was = dict(lifetime.get(key) or {})
        lifetime[key] = stats
        corrs = entry.setdefault("corrections", [])
        corrs.append({
            "ts": time.time(),
            "mode": key,
            "reason": reason,
            "was": {k: was.get(k) for k in ("trades", "wins", "losses", "total_profit")},
            "now": {k: stats.get(k) for k in ("trades", "wins", "losses", "total_profit")},
            "struck": struck or [],
        })
        if len(corrs) > MAX_CORRECTIONS_PER_STRATEGY:
            entry["corrections"] = corrs[-MAX_CORRECTIONS_PER_STRATEGY:]
        state["strategies"][strategy_id] = entry
        _save(state)
    return entry


def record_outcome(
    strategy_id: str,
    *,
    profit: float,
    mode: str = "ghost",
    symbol: str = "",
    ts: Optional[float] = None,
) -> Dict[str, Any]:
    """Fold one closed trade into a strategy's LIFETIME record.

    Deliberately separate from ``StrategyLedger``. That ledger is a rolling
    promotion window and gets reset -- observed 2026-08-26, a reset left 18
    trades on record against 245 actual exits, which made the strategy's real
    history unreadable. Lifetime counters are append-only and survive every
    ledger reset, so "how has this strategy ever actually done" always has an
    answer.

    Ghost and live are tracked separately: simulated profit and realised
    profit are not the same claim and must never be summed into one number.
    """
    now = float(ts if ts is not None else time.time())
    key = "live" if str(mode).lower().startswith("live") else "ghost"
    with _lock, file_lock(REGISTRY_PATH):
        state = _load(bypass_cache=True)
        entry = state.get("strategies", {}).get(strategy_id)
        if not entry:
            entry = _blank_entry(strategy_id, now)
            state.setdefault("strategies", {})[strategy_id] = entry
        lifetime = entry.setdefault("lifetime", {})
        stats = lifetime.setdefault(key, _new_stats(now))
        _fold(stats, profit, symbol, now)
        state["strategies"][strategy_id] = entry
        _save(state)
    return entry


def lifetime_metrics(strategy_id: str) -> Dict[str, Any]:
    """Derived lifetime performance, ghost and live reported separately."""
    entry = get_strategy(strategy_id) or {}
    lifetime = entry.get("lifetime", {}) or {}
    out: Dict[str, Any] = {}
    for key in ("ghost", "live"):
        s = lifetime.get(key)
        if not s:
            out[key] = {"trades": 0}
            continue
        trades = int(s.get("trades", 0))
        wins = int(s.get("wins", 0))
        gross_win = float(s.get("gross_win", 0.0))
        gross_loss = float(s.get("gross_loss", 0.0))
        total = float(s.get("total_profit", 0.0))
        avg_win = gross_win / wins if wins else 0.0
        losses = int(s.get("losses", 0))
        avg_loss = gross_loss / losses if losses else 0.0
        out[key] = {
            "trades": trades,
            "wins": wins,
            "losses": losses,
            "win_rate": (wins / trades) if trades else 0.0,
            "total_profit": total,
            "avg_profit": (total / trades) if trades else 0.0,
            "profit_factor": (gross_win / gross_loss) if gross_loss > 0 else (999.0 if gross_win > 0 else 0.0),
            "payoff_ratio": (avg_win / avg_loss) if avg_loss > 0 else 0.0,
            "best": float(s.get("best", 0.0)),
            "worst": float(s.get("worst", 0.0)),
            "max_drawdown": float(s.get("max_drawdown", 0.0)),
            "max_consecutive_losses": int(s.get("max_consecutive_losses", 0)),
            "first_ts": float(s.get("first_ts", 0.0)),
            "last_ts": float(s.get("last_ts", 0.0)),
            "active_days": max(0.0, (float(s.get("last_ts", 0.0)) - float(s.get("first_ts", 0.0))) / 86400.0),
            "distinct_symbols": len(s.get("symbols", {}) or {}),
            "top_symbols": sorted(
                (s.get("symbols", {}) or {}).items(), key=lambda kv: -kv[1]
            )[:5],
        }
    return out


def delete_strategy(strategy_id: str) -> bool:
    with _lock, file_lock(REGISTRY_PATH):
        state = _load(bypass_cache=True)
        if strategy_id not in state.get("strategies", {}):
            return False
        del state["strategies"][strategy_id]
        _save(state)
    return True
