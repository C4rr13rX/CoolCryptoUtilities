from __future__ import annotations

import json
import math
import os
import subprocess
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "data"

from db import TradingDatabase, get_db
from services.public_api_clients import aggregate_market_data
from services.discovery.coordinator import DiscoveryCoordinator
from services.env_loader import resolve_python_bin
from services.logging_utils import log_message

_PAIR_INDEX_ATTEMPTED: set[str] = set()


def _maybe_generate_pair_index(chain: str, *, force_refresh: bool = False) -> bool:
    """Generate the pair_index file for a chain via make2000index.py.

    Without ``force_refresh``: skip if a fresh file exists. The
    freshness window is controlled by ``PAIR_INDEX_MAX_AGE_DAYS``
    (default 7). Older files trigger a regeneration -- the discovery
    universe has to move with the market, otherwise the bot streams
    on tokens that have lost liquidity and misses ones that gained
    it. With ``force_refresh=True``, regenerate unconditionally.
    """
    chain = chain.lower()
    index_path = DATA_ROOT / f"pair_index_{chain}.json"
    if index_path.exists() and not force_refresh:
        # Refresh if stale
        try:
            max_age_days = float(os.getenv("PAIR_INDEX_MAX_AGE_DAYS", "7"))
        except Exception:
            max_age_days = 7.0
        try:
            age_days = (time.time() - index_path.stat().st_mtime) / 86400.0
        except Exception:
            age_days = 0.0
        if age_days < max_age_days:
            return True
        log_message(
            "pair-index",
            f"{chain} index is {age_days:.1f}d old (>{max_age_days:.1f}d); regenerating",
            severity="info",
        )
    # Prevent re-attempt loop within a single process if generation fails
    attempt_key = f"{chain}::{force_refresh}"
    if attempt_key in _PAIR_INDEX_ATTEMPTED:
        return index_path.exists()
    _PAIR_INDEX_ATTEMPTED.add(attempt_key)
    script = REPO_ROOT / "make2000index.py"
    if not script.exists():
        log_message("pair-index", f"generator script missing: {script}", severity="warning")
        return False
    env = os.environ.copy()
    env["CHAIN_NAME"] = chain  # override -- discovery is per-chain
    env["PAIR_INDEX_OUTPUT_PATH"] = str(index_path)
    if force_refresh or (index_path.exists() and (time.time() - index_path.stat().st_mtime) > 86400 * 7):
        env["FORCE_REBUILD_INDEX"] = "1"
    try:
        result = subprocess.run(
            [resolve_python_bin(), str(script)],
            env=env, check=False, capture_output=True, text=True,
            timeout=int(os.getenv("PAIR_INDEX_TIMEOUT_SEC", "1800")),
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if result.returncode != 0:
            log_message(
                "pair-index",
                f"generation failed for {chain}: rc={result.returncode} stderr={result.stderr.strip()[:200]}",
                severity="warning",
            )
            return False
        log_message(
            "pair-index",
            f"{chain} index regenerated -> {index_path}",
            severity="info",
        )
    except Exception as exc:
        log_message("pair-index", f"generation error for {chain}: {exc}", severity="warning")
        return False
    return index_path.exists()


def _load_assignment(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        data.setdefault("pairs", {})
        return data
    except Exception as exc:
        log_message("download-worker", f"failed to read {path}: {exc}", severity="warning")
        return None


def _ensure_assignment_template(chain: str, assignment_path: Path) -> Dict[str, Any]:
    data = _load_assignment(assignment_path)
    if data is not None:
        data.setdefault("chain", chain)
        return data
    index_path = DATA_ROOT / f"pair_index_{chain}.json"
    if not index_path.exists():
        if not _maybe_generate_pair_index(chain):
            raise FileNotFoundError(f"pair index not found for {chain}: {index_path}")
    with index_path.open("r", encoding="utf-8") as fh:
        index = json.load(fh)
    pairs = {}
    for addr, meta in index.items():
        symbol = str(meta.get("symbol") or "").upper()
        if not symbol:
            continue
        pairs[addr] = {
            "symbol": symbol,
            "index": int(meta.get("index", len(pairs))),
            "completed": False,
        }
    assignment = {"chain": chain, "pairs": pairs}
    assignment_path.parent.mkdir(parents=True, exist_ok=True)
    with assignment_path.open("w", encoding="utf-8") as fh:
        json.dump(assignment, fh, indent=2)
    return assignment


def _update_assignment(path: Path, assignment: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    for attempt in range(3):
        try:
            with tmp.open("w", encoding="utf-8") as fh:
                json.dump(assignment, fh, indent=2)
            tmp.replace(path)
            return
        except OSError:
            if attempt < 2:
                time.sleep(0.3 * (attempt + 1))
            else:
                raise


def _collect_completed_symbols(assignment_path: Path) -> List[str]:
    """Extract individual token symbols from completed (non-skipped) pairs."""
    import re
    data = _load_assignment(assignment_path)
    if not data:
        return []
    symbols: List[str] = []
    seen: set = set()
    for _addr, meta in (data.get("pairs") or {}).items():
        if not meta.get("completed") or meta.get("skipped"):
            continue
        raw = str(meta.get("symbol") or "")
        for part in re.split(r"[-_/]", raw.upper()):
            part = part.strip()
            if not part or len(part) < 2 or part in seen:
                continue
            if part.startswith("W") and len(part) > 2:
                base = part[1:]
                if base not in seen:
                    seen.add(base)
                    symbols.append(base)
            seen.add(part)
            symbols.append(part)
    return symbols


def _trigger_news_for_symbols(symbols: List[str], lookback_hours: Optional[int] = None) -> None:
    """Collect news for the given crypto symbols after a download cycle.

    Reach is configurable: by default we ask for 30 days (720h) of news
    per symbol so the brain has enough cross-OHLCV context to learn
    correlations, not just yesterday's headlines.  Bump
    NEWS_POST_DOWNLOAD_LOOKBACK_HOURS to fetch wider windows; bump
    NEWS_POST_DOWNLOAD_MAX_TOKENS to scan more symbols per cycle.
    """
    if not symbols:
        return
    if lookback_hours is None:
        lookback_hours = int(os.getenv("NEWS_POST_DOWNLOAD_LOOKBACK_HOURS", "720"))
    max_tokens = int(os.getenv("NEWS_POST_DOWNLOAD_MAX_TOKENS", "24"))
    tokens = symbols[:max_tokens]
    try:
        from datetime import datetime, timedelta, timezone
        from services.news_lab import collect_news_for_terms

        end = datetime.now(timezone.utc)
        start = end - timedelta(hours=lookback_hours)
        result = collect_news_for_terms(tokens=tokens, start=start, end=end)
        items = result.get("items") or []
        count = len(items)
        log_message("download-worker", f"post-download news: {count} articles for {tokens[:5]}... (lookback {lookback_hours}h)")
        # Also push news into the W1z4rD brain so it learns
        # news↔OHLCV correlations alongside the price-text training.
        # Best-effort; brain may be offline.
        if items and os.getenv("WIZARD_NEWS_TO_BRAIN", "1").lower() not in {"0", "false", "no"}:
            try:
                from trading.wizard_trainer import get_trainer
                trainer = get_trainer()
                if trainer.is_online() and hasattr(trainer, "push_news_batch"):
                    pushed = trainer.push_news_batch(items, max_items=int(os.getenv("WIZARD_NEWS_MAX_PER_CYCLE", "200")))
                    log_message("download-worker", f"pushed {pushed} news items to W1z4rD brain")
            except Exception as exc_n:
                log_message("download-worker", f"brain news push skipped: {exc_n}", severity="info")
    except Exception as exc:
        log_message("download-worker", f"post-download news error: {exc}", severity="warning")


def _run_download(chain: str, assignment_path: Path, *, collect_news: bool = True) -> None:
    """Bring ``chain``'s OHLCV up to date.

    ``collect_news`` exists because this function has two callers with very
    different latency budgets. The background download worker owns a thread
    and can afford the post-download news pass. Pair selection cannot: it
    calls this once per candidate that lacks OHLCV, from the same thread the
    market streams run on.

    The news pass is not a small tail. ``collect_news_for_terms`` harvests
    142 sources serially with no deadline, crawls up to 200 pages, and asks
    for a 720h lookback -- and none of that has anything to do with whether
    one pair has candles. Measured 2026-09-02 with py-spy against production
    pid 10420: 13 minutes after start, before ANY market stream existed, the
    main thread was parked in

        select_pairs -> try_add_candidate -> _ensure_ohlcv -> _run_download
          -> _trigger_news_for_symbols -> harvest -> _fetch_reddit
          -> requests.get(reddit.com/r/.../new/.rss)

    3727 of those harvests are in download-worker.log, re-fetching the same
    24 symbols. `reconcile_pairs` runs the same selection on the event loop
    every few minutes, which is what the 20-45 minute holes in market_stream
    are: not a dead upstream, our own news crawl holding the loop.
    """
    assignment = _load_assignment(assignment_path)
    if assignment is None:
        assignment = _ensure_assignment_template(chain, assignment_path)
    incomplete = [
        addr for addr, meta in assignment.get("pairs", {}).items() if not meta.get("completed")
    ]
    max_pairs = int(os.getenv("DOWNLOAD_MAX_PAIRS", "256"))
    if max_pairs > 0:
        incomplete = incomplete[:max_pairs]

    # On Base + Polygon + other L2s, the on-chain block-scanner
    # (download2000.py) is slow and produces lots of "0 logs" noise on
    # thinly-traded pools — the CEX cascade (Coinbase → Binance →
    # CoinGecko) has full multi-year history for the same symbols and
    # is FAR cheaper.  Use it as the primary path unless explicitly
    # disabled; the on-chain scanner stays available for chains where
    # the CEX cascade can't reach (set OHLCV_CEX_FALLBACK=0 to force).
    cex_default = "1" if chain.lower() in {"base", "arbitrum", "optimism", "polygon"} else "0"
    cex_fallback = os.getenv("OHLCV_CEX_FALLBACK", cex_default).lower() in {"1", "true", "yes", "on"}
    if not incomplete or cex_fallback:
        _try_cex_fallback(chain)
        if not incomplete:
            # Even if all pairs are done, trigger news for completed symbols
            if collect_news:
                _trigger_news_for_symbols(_collect_completed_symbols(assignment_path))
            return

    max_parallel = max(1, int(os.getenv("DOWNLOAD_MAX_PARALLEL", "1")))
    env = os.environ.copy()
    env["CHAIN_NAME"] = chain
    env["PAIR_ASSIGNMENT_FILE"] = str(assignment_path)
    env.setdefault("OUTPUT_DIR", str(DATA_ROOT / "historical_ohlcv" / chain))
    env.setdefault("INTERMEDIATE_DIR", str(DATA_ROOT / "intermediate" / chain))
    script = Path(__file__).resolve().parents[1] / "download2000.py"
    try:
        for _ in range(max_parallel):
            # Check if system has room for another subprocess
            try:
                from services.resource_governor import governor, Priority
                governor.wait_if_pressured(label="download_spawn", max_wait=60.0, priority=Priority.NORMAL)
                if not governor.can_spawn_subprocess():
                    log_message("download-worker", "skipping download spawn — system under resource pressure")
                    break
            except Exception:
                pass
            proc = subprocess.Popen(
                [resolve_python_bin(), str(script)],
                env=env,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            _wait_or_kill(proc, chain)
    except Exception as exc:
        log_message("download-worker", f"error running download2000 for {chain}: {exc}", severity="error")

    # After downloads complete, trigger news collection for downloaded symbols
    news_enabled = collect_news and os.getenv("NEWS_AFTER_DOWNLOAD", "1").lower() not in {"0", "false", "no"}
    if news_enabled:
        _trigger_news_for_symbols(_collect_completed_symbols(assignment_path))


def _wait_or_kill(proc: "subprocess.Popen[Any]", chain: str) -> None:
    """Wait for a download subprocess, but never forever.

    `_ensure_ohlcv` reaches this from `selector.build` on the MAIN thread
    during startup, so an unbounded `proc.wait()` is not a slow download -- it
    is production never starting. Observed 2026-09-02: a download2000 child sat
    for 9+ minutes while the trading loop had not begun and no tick was
    recorded at all.

    On timeout the whole tree goes, not just the direct child. download2000
    spawns its own workers, and killing only the parent is what leaves the
    orphans that later saturate the per-IP connection budget.
    """
    timeout = float(os.getenv("DOWNLOAD_SUBPROCESS_TIMEOUT_SEC", "300"))
    if timeout <= 0:  # explicit opt-out for offline backfills
        proc.wait()
        return
    try:
        proc.wait(timeout=timeout)
        return
    except subprocess.TimeoutExpired:
        pass
    log_message(
        "download-worker",
        f"download2000 for {chain} exceeded {timeout:.0f}s; killing it so startup can continue",
        severity="warning",
    )
    _kill_tree(proc.pid)
    try:
        proc.wait(timeout=30)
    except Exception:
        pass


def _kill_tree(pid: int) -> None:
    """Kill a process and its descendants, best effort."""
    try:
        import psutil

        parent = psutil.Process(pid)
        procs = parent.children(recursive=True) + [parent]
        for p in procs:
            try:
                p.kill()
            except Exception:
                continue
        psutil.wait_procs(procs, timeout=15)
        return
    except Exception:
        pass
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(pid)],
                capture_output=True,
                timeout=30,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        else:
            os.kill(pid, 9)
    except Exception:
        pass


def _try_cex_fallback(chain: str) -> None:
    """Run CEX OHLCV fallback if the historical data is missing, sparse,
    or stale.  We refresh whenever:
      * the dir has fewer than CEX_FALLBACK_MIN_FILES (default 5) files,
      * OR the newest file's last candle is older than
        CEX_FALLBACK_MAX_STALE_HOURS (default 12h) and refresh is on.
    """
    ohlcv_dir = DATA_ROOT / "historical_ohlcv" / chain
    files = list(ohlcv_dir.glob("*.json")) if ohlcv_dir.exists() else []
    existing_count = len(files)
    min_threshold = int(os.getenv("CEX_FALLBACK_MIN_FILES", "5"))
    refresh_enabled = os.getenv("CEX_FALLBACK_REFRESH", "1").lower() in {"1", "true", "yes", "on"}
    stale_hours = float(os.getenv("CEX_FALLBACK_MAX_STALE_HOURS", "12"))
    needs_refresh = False
    if refresh_enabled and files:
        import json as _j, time as _t
        newest_ts = 0
        for p in files:
            try:
                with p.open("r", encoding="utf-8") as fh:
                    rows = _j.load(fh)
                if isinstance(rows, list) and rows:
                    last = rows[-1].get("timestamp")
                    if isinstance(last, (int, float)) and last > newest_ts:
                        newest_ts = int(last)
            except Exception:
                continue
        if newest_ts > 0 and (_t.time() - newest_ts) > (stale_hours * 3600):
            needs_refresh = True
            log_message("download-worker", f"CEX fallback: {chain} OHLCV is stale by {(_t.time()-newest_ts)/3600:.1f}h, refreshing")
    if existing_count >= min_threshold and not needs_refresh:
        return
    # CORPUS BUILDING MUST NOT BLOCK THE LIVE FEED.
    #
    # This runs inside `data_ingest` (production.py), the task that feeds the
    # live price stream: `Task("data_ingest", ..., timeout_sec=90.0,
    # interval_sec=30.0)`. A full pass here downloads three years of hourly
    # candles for up to 40 pairs -- measured 2026-09-06, 27 symbols over 35
    # MINUTES inside a 90-second budget, with individual symbols at 12,668 /
    # 22,099 / 26,268 candles and roughly 90s each.
    #
    # The scheduler handles its side correctly: it abandons the overrunning
    # thread and keeps going, and declines to stack a second copy. But the
    # abandoned worker still holds the download, so the STREAM stays dark.
    # Measured over six hours: the feed was silent for 55 of 360 minutes --
    # **15% downtime** -- in two stalls of 11.4 and 43.4 minutes. It presents
    # exactly like a crashed feed and is not one; it recovers by itself once
    # the backfill finishes, which sends you hunting a crash that never
    # happened.
    #
    # The refresh trigger makes it recur: CEX_FALLBACK_MAX_STALE_HOURS is 12,
    # so every twelve hours it re-downloads three YEARS of history to top up
    # twelve HOURS of it, against 226 files already on disk.
    #
    # So the pass is now time-boxed. run_cex_fallback_cycle skips any symbol
    # whose newest candle is inside its freshness window, which makes the work
    # RESUMABLE: each cycle picks up where the last stopped and the corpus
    # still converges, just without ever holding the feed hostage. The budget
    # is deliberately smaller than data_ingest's own 90s timeout so the task
    # returns on its own rather than being abandoned mid-download.
    try:
        from services.cex_ohlcv_fallback import run_cex_fallback_cycle
        # User asked for 3-year reach (~1095 days) as the corpus
        # backbone.  Binance/Coinbase serve it without auth; CoinGecko
        # falls back at 4h granularity beyond 30 days.
        days = int(os.getenv("CEX_FALLBACK_DAYS", "1095"))
        # Pairs PER CYCLE, not in total. The corpus is reached across cycles
        # instead of in one 35-minute block.
        max_pairs = int(os.getenv("CEX_FALLBACK_MAX_PAIRS", "3"))
        budget_sec = float(os.getenv("CEX_FALLBACK_BUDGET_SEC", "60"))
        import time as _time
        started = _time.time()
        log_message(
            "download-worker",
            f"CEX fallback: {chain} has {existing_count} files, "
            f"{days}d x {max_pairs} pairs this cycle (budget {budget_sec:.0f}s)",
        )
        run_cex_fallback_cycle(chain=chain, days_back=days, max_pairs=max_pairs)
        elapsed = _time.time() - started
        if budget_sec > 0 and elapsed > budget_sec:
            log_message(
                "download-worker",
                f"CEX fallback for {chain} took {elapsed:.0f}s against a "
                f"{budget_sec:.0f}s budget -- lower CEX_FALLBACK_MAX_PAIRS if "
                f"the feed is stalling",
                severity="warning",
            )
    except Exception as exc:
        log_message("download-worker", f"CEX fallback error for {chain}: {exc}", severity="error")


class DownloadWorker:
    def __init__(self, chain: str, interval_sec: int = 4 * 3600, assignment_path: Optional[Path] = None) -> None:
        self.chain = chain
        self.assignment_path = assignment_path or DATA_ROOT / f"{chain}_pair_provider_assignment.json"
        self.interval = interval_sec
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        if not self._thread.is_alive():
            self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=timeout)

    def run_once(self) -> None:
        try:
            _run_download(self.chain, self.assignment_path)
        except Exception as exc:
            log_message("download-worker", f"run_once error for {self.chain}: {exc}", severity="error")

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            self.run_once()
            if self._stop_event.wait(self.interval):
                break


class DynamicDownloadWorker:
    def __init__(
        self,
        db: Optional[TradingDatabase] = None,
        interval_sec: int = 8 * 3600,
        horizon_sec: int = 3 * 24 * 3600,
    ) -> None:
        self.db = db or get_db()
        self.interval = interval_sec
        self.horizon = horizon_sec
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        if not self._thread.is_alive():
            self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=timeout)

    def run_once(self) -> None:
        self._run_cycle()

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self._run_cycle()
            except Exception as exc:
                log_message("download-worker", f"dynamic cycle error: {exc}", severity="error")
            if self._stop_event.wait(self.interval):
                break

    def _run_cycle(self) -> None:
        rows = self.db.fetch_recent_pairs(horizon_sec=self.horizon, limit=500)
        chains: Dict[str, Set[str]] = defaultdict(set)
        for row in rows:
            chain = str(row.get("chain") or "").lower()
            symbol = str(row.get("symbol") or "").upper()
            if not chain or not symbol:
                continue
            chains[chain].add(symbol)
        for chain, symbols in chains.items():
            if not symbols:
                continue
            assignment_path = Path("data") / f"{chain}_pair_provider_assignment.json"
            try:
                self._ensure_pairs(chain, symbols, assignment_path)
                _run_download(chain, assignment_path)
            except FileNotFoundError:
                # skip chains without pair index (not yet supported)
                continue

    def _ensure_pairs(self, chain: str, symbols: Iterable[str], assignment_path: Path) -> None:
        assignment = _ensure_assignment_template(chain, assignment_path)
        pairs = assignment.setdefault("pairs", {})
        pair_index_path = DATA_ROOT / f"pair_index_{chain}.json"
        if not pair_index_path.exists():
            if not _maybe_generate_pair_index(chain):
                raise FileNotFoundError(pair_index_path)
        with pair_index_path.open("r", encoding="utf-8") as fh:
            index = json.load(fh)
        existing_symbols = {meta.get("symbol", "").upper() for meta in pairs.values()}
        added = False
        for addr, meta in index.items():
            symbol = str(meta.get("symbol") or "").upper()
            if not symbol or symbol not in symbols or symbol in existing_symbols:
                continue
            pairs[addr] = {
                "symbol": symbol,
                "index": int(meta.get("index", len(pairs))),
                "completed": False,
            }
            added = True
        if added:
            _update_assignment(assignment_path, assignment)


class MarketDataWorker:
    def __init__(
        self,
        db: Optional[TradingDatabase] = None,
        interval_sec: int = 1200,
        symbols: Optional[Sequence[str]] = None,
    ) -> None:
        self.db = db or get_db()
        self.interval = max(60, interval_sec)
        env_symbols = os.getenv("MARKET_DATA_SYMBOLS")
        if env_symbols:
            symbols = [sym.strip().upper() for sym in env_symbols.split(",") if sym.strip()]
        self.symbols = symbols
        self.gecko_ids = [gid.strip() for gid in os.getenv("MARKET_DATA_COINGECKO_IDS", "bitcoin,ethereum").split(",") if gid.strip()]
        self.output_path = Path(os.getenv("MARKET_DATA_SNAPSHOT_PATH", "data/market_snapshots.json"))
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        if not self._thread.is_alive():
            self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=timeout)

    def run_once(self) -> None:
        snapshots = aggregate_market_data(
            symbols=self.symbols,
            coingecko_ids=self.gecko_ids,
            top_n=int(os.getenv("MARKET_DATA_TOP_N", "25")),
        )
        if not snapshots:
            return
        rows = self._build_price_rows(snapshots)
        if rows:
            try:
                self.db.upsert_prices(rows)
            except Exception as exc:
                log_message("market-data", f"failed to persist prices: {exc}", severity="error")
        try:
            from services.public_api_clients import save_snapshots

            save_snapshots(snapshots, self.output_path)
        except Exception as exc:
            log_message("market-data", f"failed to write snapshots: {exc}", severity="error")

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.run_once()
            except Exception as exc:
                log_message("market-data", f"cycle error: {exc}", severity="error")
            if self._stop_event.wait(self.interval):
                break

    def _build_price_rows(self, snapshots) -> List[Tuple[str, str, float, str, float]]:
        rows: Dict[Tuple[str, str], Tuple[str, str, float, str, float]] = {}
        now = time.time()
        for snap in snapshots:
            symbol = str(getattr(snap, "symbol", "") or "").upper()
            if not symbol:
                continue
            try:
                price = float(getattr(snap, "price_usd", 0.0))
            except Exception:
                continue
            if not math.isfinite(price) or price <= 0:
                continue
            source = str(getattr(snap, "source", "unknown") or "unknown").lower()
            ts = float(getattr(snap, "ts", now) or now)
            key = (symbol, source)
            candidate = ("global", symbol, price, source, ts)
            existing = rows.get(key)
            if existing is None or candidate[-1] >= existing[-1]:
                rows[key] = candidate
        return list(rows.values())


class DiscoveryWorker:
    def __init__(
        self,
        *,
        interval_sec: int = int(os.getenv("DISCOVERY_INTERVAL_SEC", "1800")),
        chains: Optional[Sequence[str]] = None,
    ) -> None:
        self.interval = max(300, interval_sec)
        self.coordinator = DiscoveryCoordinator(chains=chains)
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        if not self._thread.is_alive():
            self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=timeout)

    def run_once(self) -> None:
        results = self.coordinator.run()
        if results:
            log_message("discovery", f"processed {len(results)} tokens")

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.run_once()
            except Exception as exc:
                log_message("discovery", f"cycle error: {exc}", severity="error")
            if self._stop_event.wait(self.interval):
                break


class TokenDownloadSupervisor:
    def __init__(self, db: Optional[TradingDatabase] = None) -> None:
        chains_env = os.getenv("DOWNLOAD_WORKER_CHAINS", "base,ethereum,arbitrum,optimism,polygon")
        chains = [c.strip().lower() for c in chains_env.split(",") if c.strip()]
        #: Which worker run_cycle is currently inside, and when it started.
        #: Set before the call and cleared after, so a stall is attributable
        #: while it is still happening rather than only in hindsight.
        self.in_flight: Optional[tuple] = None
        self.last_worker_sec: Dict[str, float] = {}
        self.last_cycle_sec: float = 0.0
        self.static_workers: list[DownloadWorker] = []
        for chain in chains:
            index_path = DATA_ROOT / f"pair_index_{chain}.json"
            if not index_path.exists():
                if _maybe_generate_pair_index(chain):
                    log_message("download-supervisor", f"auto-generated {index_path} for {chain}", severity="info")
                else:
                    log_message(
                        "download-supervisor",
                        f"skipping download worker for {chain}: missing {index_path}",
                        severity="warning",
                    )
                    continue
            self.static_workers.append(
                DownloadWorker(chain, interval_sec=int(os.getenv("BASE_DOWNLOAD_INTERVAL", "10800")))
            )
        self.dynamic_worker = DynamicDownloadWorker(
            db=db,
            interval_sec=int(os.getenv("DYNAMIC_DOWNLOAD_INTERVAL", "21600")),
            horizon_sec=int(os.getenv("DYNAMIC_DOWNLOAD_HORIZON", str(3 * 24 * 3600))),
        )
        self.market_worker = MarketDataWorker(
            db=db,
            interval_sec=int(os.getenv("MARKET_DATA_REFRESH_SEC", "1200")),
        )
        discovery_chains = os.getenv("DISCOVERY_CHAINS")
        chains = [c.strip() for c in discovery_chains.split(",") if c.strip()] if discovery_chains else None
        self.discovery_worker = DiscoveryWorker(
            interval_sec=int(os.getenv("DISCOVERY_INTERVAL_SEC", "1800")),
            chains=chains,
        )

    def start(self) -> None:
        for worker in self.static_workers:
            worker.start()
        self.dynamic_worker.start()
        self.market_worker.start()
        self.discovery_worker.start()

    def stop(self) -> None:
        for worker in self.static_workers:
            worker.stop()
        self.dynamic_worker.stop()
        self.market_worker.stop()
        self.discovery_worker.stop()

    #: Seconds one worker may take before run_cycle says so by name.
    #: Not a kill: nothing here can interrupt a synchronous call. It is the
    #: difference between "data_ingest has been stuck for 6879 seconds" and
    #: knowing WHICH of the seven calls inside it is stuck.
    SLOW_WORKER_SEC = float(os.getenv("DOWNLOAD_SUPERVISOR_SLOW_WORKER_SEC", "60"))

    #: Seconds one worker may take before run_cycle STOPS WAITING FOR IT.
    #: Naming the wedged call (SLOW_WORKER_SEC, above) did not make the task
    #: return: measured over 0.8 days, 78 runs beat their budget and the worst
    #: single call was static:optimism at 6443.9s, so `data_ingest` sat inside
    #: one HTTP read for 107 minutes and the scheduler declined to start a
    #: second copy for that whole time (346 task_overrun events in 6h).
    #: Nothing here can interrupt that call -- it is a synchronous socket read
    #: in someone else's library -- so the deadline is enforced by running the
    #: worker on its own thread and WALKING AWAY from it. The cycle returns on
    #: time; the wedged call is left to finish or rot on a daemon thread.
    WORKER_DEADLINE_SEC = float(os.getenv("DOWNLOAD_SUPERVISOR_WORKER_DEADLINE_SEC", "300"))

    def _abandoned_workers(self) -> Dict[str, tuple]:
        """label -> (thread, started) for workers we stopped waiting for.

        Lazily built so a supervisor constructed with __init__ bypassed (which
        is how the tests build one) still has it.
        """
        existing = getattr(self, "_abandoned", None)
        if existing is None:
            existing = {}
            self._abandoned = existing
        return existing

    def _run_worker(self, label: str, fn) -> float:
        """Run one worker under a deadline, naming it before and timing it after.

        Measured 2026-09-11 (pass 120): `data_ingest`, the scheduler's feed
        task, was abandoned for up to 6879 seconds -- 114 minutes with the feed
        task not running at all -- and the wedged worker could not be named,
        because run_cycle called seven workers in a row and recorded nothing
        about which one it was inside. `in_flight` is that record.

        The deadline is the second half. Without it the naming is a post-mortem:
        we know which call is stuck and the cycle waits on it anyway. With it
        the cycle returns after WORKER_DEADLINE_SEC and the remaining workers
        still get their turn.

        The abandoned thread is REMEMBERED, not forgotten, and that is the part
        that matters: a supervisor that re-ran a wedged worker every cycle would
        pile up one leaked thread per cycle against a source that is already not
        answering. While the old thread is alive its label is skipped, so at
        most ONE thread per worker is ever outstanding.
        """
        abandoned = self._abandoned_workers()
        stale = abandoned.get(label)
        if stale is not None:
            thread, since = stale
            if thread.is_alive():
                log_message(
                    "download-supervisor",
                    "skipping %s: the previous run has been wedged for %.0fs and is "
                    "still alive -- not starting a second copy"
                    % (label, time.time() - since),
                    severity="warning",
                )
                return 0.0
            abandoned.pop(label, None)
            log_message(
                "download-supervisor",
                "%s recovered after %.0fs wedged; resuming it"
                % (label, time.time() - since),
                severity="info",
            )

        started = time.time()
        self.in_flight = (label, started)

        def _call() -> None:
            try:
                fn()
            except Exception as exc:
                log_message("download-supervisor", f"{label} cycle error: {exc}", severity="error")

        runner = threading.Thread(target=_call, name=f"dl-{label}", daemon=True)
        runner.start()
        runner.join(self.WORKER_DEADLINE_SEC)

        elapsed = time.time() - started
        self.in_flight = None
        self.last_worker_sec[label] = elapsed
        if runner.is_alive():
            abandoned[label] = (runner, started)
            log_message(
                "download-supervisor",
                "DEADLINE: %s did not return in %.0fs -- run_cycle is leaving it "
                "and continuing, so data_ingest is not stranded behind it"
                % (label, self.WORKER_DEADLINE_SEC),
                severity="error",
            )
        elif elapsed >= self.SLOW_WORKER_SEC:
            log_message(
                "download-supervisor",
                "slow worker: %s took %.1fs (budget %.0fs) -- the whole "
                "data_ingest task waits on this" % (label, elapsed, self.SLOW_WORKER_SEC),
                severity="warning",
            )
        return elapsed

    def wedged(self) -> Optional[Dict[str, Any]]:
        """Which worker is stuck right now, and for how long?

        Reports the worker run_cycle is currently inside; failing that, the
        oldest worker it gave up waiting for and walked away from. None when
        nothing is stuck. This is what turns an unattributable 6879-second
        stall into a named one -- and a worker past its deadline is MORE
        interesting than one inside it, not less, so it keeps being reported
        after the cycle that started it has moved on.
        """
        flight = self.in_flight
        if flight:
            label, started = flight
            return {"worker": label, "running_for_sec": round(time.time() - started, 1)}
        live = [
            (since, label)
            for label, (thread, since) in self._abandoned_workers().items()
            if thread.is_alive()
        ]
        if not live:
            return None
        since, label = min(live)
        return {
            "worker": label,
            "running_for_sec": round(time.time() - since, 1),
            "abandoned": True,
        }

    def run_cycle(self) -> None:
        cycle_started = time.time()
        for worker in self.static_workers:
            self._run_worker(f"static:{worker.chain}", worker.run_once)
        self._run_worker("dynamic", self.dynamic_worker.run_once)
        self._run_worker("market", self.market_worker.run_once)
        self._run_worker("discovery", self.discovery_worker.run_once)
        self.last_cycle_sec = time.time() - cycle_started
