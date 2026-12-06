import json
import os
from pathlib import Path

path = Path("web/edgeforge/views.py")
content = path.read_text(encoding="utf-8")

# 1. Update the cache declaration and getter
target1 = """# High-performance asynchronous cache for 435,000+ row SQLite venture counts.
# Guarantees HTTP GET handlers NEVER block on multi-second table scans.
_STATUS_CACHE_LOCK = threading.RLock()
_COUNTS_CACHE_FILE = Path(__file__).resolve().parents[2] / "data" / "edgeforge_counts_cache.json"
_STATUS_CACHE: Dict[str, Any] = {
    "cached_at": 0.0,
    "profitable_count": 0,
    "skipped_no_profit_count": 0,
    "promoted_count": 0,
    "skip_breakdown": [],
}
_IS_REFRESHING = False"""

replacement1 = """# High-performance asynchronous cache for 435,000+ row SQLite venture counts.
# Guarantees HTTP GET handlers NEVER block on multi-second table scans.
_STATUS_CACHE_LOCK = threading.RLock()
_COUNTS_CACHE_FILE = Path(__file__).resolve().parents[2] / "data" / "edgeforge_counts_cache.json"

def _load_initial_cache() -> Dict[str, Any]:
    if _COUNTS_CACHE_FILE.is_file():
        try:
            loaded = json.loads(_COUNTS_CACHE_FILE.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and loaded.get("profitable_count"):
                return loaded
        except Exception:
            pass
    return {
        "cached_at": 0.0,
        "profitable_count": 0,
        "skipped_no_profit_count": 0,
        "promoted_count": 0,
        "skip_breakdown": [],
    }

_STATUS_CACHE: Dict[str, Any] = _load_initial_cache()
_IS_REFRESHING = False

_TOP_VENTURES_LOCK = threading.RLock()
_TOP_VENTURES_CACHE: List[Dict[str, Any]] = []
_TOP_VENTURES_CACHED_AT: float = 0.0

_AGENT_PASSES_LOCK = threading.RLock()
_AGENT_PASSES_CACHE: List[Dict[str, Any]] = []
_AGENT_PASSES_CACHED_AT: float = 0.0

_AGY_EXE_CACHE: Tuple[Optional[str], float] = (None, 0.0)"""

assert target1 in content, "target1 not found"
content = content.replace(target1, replacement1, 1)

# 2. Update atomic writing in _refresh_counts_worker
target2 = """        try:
            _COUNTS_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
            _COUNTS_CACHE_FILE.write_text(json.dumps(data), encoding="utf-8")
        except Exception:
            pass"""

replacement2 = """        try:
            _COUNTS_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = _COUNTS_CACHE_FILE.with_suffix(".tmp")
            tmp_path.write_text(json.dumps(data), encoding="utf-8")
            os.replace(tmp_path, _COUNTS_CACHE_FILE)
        except Exception:
            pass"""

assert target2 in content, "target2 not found"
content = content.replace(target2, replacement2, 1)

# 3. Update _get_cached_db_counts so profitable_count == 0 reloads file
target3 = """        # Load persisted counts file on cold start
        if _STATUS_CACHE["cached_at"] == 0.0 and _COUNTS_CACHE_FILE.is_file():
            try:
                loaded = json.loads(_COUNTS_CACHE_FILE.read_text(encoding="utf-8"))
                if isinstance(loaded, dict) and loaded.get("profitable_count"):
                    _STATUS_CACHE = loaded
            except Exception:
                pass"""

replacement3 = """        # Load persisted counts file on cold start or zero
        if _STATUS_CACHE.get("profitable_count", 0) == 0 and _COUNTS_CACHE_FILE.is_file():
            try:
                loaded = json.loads(_COUNTS_CACHE_FILE.read_text(encoding="utf-8"))
                if isinstance(loaded, dict) and loaded.get("profitable_count"):
                    _STATUS_CACHE = loaded
            except Exception:
                pass"""

assert target3 in content, "target3 not found"
content = content.replace(target3, replacement3, 1)

# 4. In EdgeSearchStatusView: cache top ventures, agent passes, and AGY exe
target4 = """        profitable_qs = StrategyVenture.objects.filter(
            is_profitable=True, status=StrategyVenture.Status.PROFITABLE
        ).order_by("-net_profit_usd", "-holdout_t_stat")[:100]

        recent_agent_passes = [
            {
                "id": p.pk,
                "agent_name": p.agent_name,
                "trigger_reason": p.trigger_reason,
                "status": p.status,
                "skipped_ventures_count": p.skipped_ventures_count,
                "profitable_ventures_reviewed": p.profitable_ventures_reviewed,
                "summary": p.summary,
                "directives_applied": p.directives_applied,
                "promoted_ventures": p.promoted_ventures,
                "duration_sec": p.duration_sec,
                "created_at": p.created_at.isoformat(),
            }
            for p in ResearchAgentPass.objects.all()[:10]
        ]

        from tools.agy_session import resolve_agy_executable

        agy_exe = resolve_agy_executable()"""

replacement4 = """        global _TOP_VENTURES_CACHE, _TOP_VENTURES_CACHED_AT, _AGENT_PASSES_CACHE, _AGENT_PASSES_CACHED_AT, _AGY_EXE_CACHE
        now = time.time()

        # Cache top 100 profitable ventures for 15s to eliminate 0.81s SQLite filesort on 195k rows
        with _TOP_VENTURES_LOCK:
            if (now - _TOP_VENTURES_CACHED_AT) >= 15.0 or not _TOP_VENTURES_CACHE:
                try:
                    qs = StrategyVenture.objects.filter(
                        is_profitable=True, status=StrategyVenture.Status.PROFITABLE
                    ).order_by("-net_profit_usd", "-holdout_t_stat")[:100]
                    _TOP_VENTURES_CACHE = [_venture_dict(v) for v in qs]
                    _TOP_VENTURES_CACHED_AT = now
                except Exception:
                    pass
            serialized_profitable = list(_TOP_VENTURES_CACHE)

        # Cache agent passes for 15s
        with _AGENT_PASSES_LOCK:
            if (now - _AGENT_PASSES_CACHED_AT) >= 15.0 or not _AGENT_PASSES_CACHE:
                try:
                    _AGENT_PASSES_CACHE = [
                        {
                            "id": p.pk,
                            "agent_name": p.agent_name,
                            "trigger_reason": p.trigger_reason,
                            "status": p.status,
                            "skipped_ventures_count": p.skipped_ventures_count,
                            "profitable_ventures_reviewed": p.profitable_ventures_reviewed,
                            "summary": p.summary,
                            "directives_applied": p.directives_applied,
                            "promoted_ventures": p.promoted_ventures,
                            "duration_sec": p.duration_sec,
                            "created_at": p.created_at.isoformat(),
                        }
                        for p in ResearchAgentPass.objects.all()[:10]
                    ]
                    _AGENT_PASSES_CACHED_AT = now
                except Exception:
                    pass
            recent_agent_passes = list(_AGENT_PASSES_CACHE)

        # Cache AGY executable path for 60s
        cached_exe, exe_time = _AGY_EXE_CACHE
        if (now - exe_time) >= 60.0 or cached_exe is None:
            try:
                from tools.agy_session import resolve_agy_executable
                cached_exe = resolve_agy_executable()
                _AGY_EXE_CACHE = (cached_exe, now)
            except Exception:
                cached_exe = None
        agy_exe = cached_exe"""

assert target4 in content, "target4 not found"
content = content.replace(target4, replacement4, 1)

# 5. Use serialized_profitable in response
target5 = '"findings": [_venture_dict(v) for v in profitable_qs],'
replacement5 = '"findings": serialized_profitable,'
assert target5 in content, "target5 not found"
content = content.replace(target5, replacement5, 1)

path.write_text(content, encoding="utf-8")
print("SUCCESS: web/edgeforge/views.py successfully patched!")
