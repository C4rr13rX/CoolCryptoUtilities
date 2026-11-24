from __future__ import annotations

import logging
import os
import random
import time
from datetime import datetime, timezone
from typing import Callable, Iterable, List, Optional, TypeVar

from django.db import OperationalError, close_old_connections, connection, transaction

from discovery.models import (
    DiscoveredToken,
    DiscoveryEvent,
    HoneypotCheck,
    SwapProbe,
)
from services.discovery.security_checks import goplus_token_security, heuristic_screen
from services.discovery.trending_fetcher import TrendingToken, fetch_trending_tokens


logger = logging.getLogger(__name__)


_T = TypeVar("_T")


def _run_db_write_with_retry(fn: Callable[[], _T], *, max_attempts: int = 4) -> _T:
    """Execute a pure-DB discovery write with IMMEDIATE locking and lock retry [75391f05].

    ``storage/trading_cache.db`` is shared with ``TradingDatabase`` (``db.py``).
    Running external HTTP security checks outside ``transaction.atomic()`` avoids
    holding the single SQLite WAL writer lock across network I/O, and retrying
    transient ``database is locked`` errors prevents dropping discovery audit rows.
    """
    last_exc: Optional[OperationalError] = None
    for attempt in range(max(1, max_attempts)):
        try:
            close_old_connections()
            if connection.vendor == "sqlite" and not connection.in_atomic_block:
                connection.ensure_connection()
                with connection.cursor() as cur:
                    cur.execute("PRAGMA busy_timeout=30000;")
            with transaction.atomic():
                return fn()
        except OperationalError as exc:
            msg = str(exc).lower()
            if "locked" not in msg and "busy" not in msg:
                raise
            last_exc = exc
            if attempt + 1 >= max_attempts:
                raise
            time.sleep(0.05 * (2 ** attempt) + random.uniform(0.0, 0.03))
    assert last_exc is not None
    raise last_exc


class DiscoveryCoordinator:
    """Orchestrates token discovery, security screening, and persistence."""

    def __init__(
        self,
        *,
        chains: Optional[Iterable[str]] = None,
        limit: Optional[int] = None,
    ) -> None:
        self.chains = list(chains) if chains else None
        default_limit = int(os.getenv("DISCOVERY_TRENDING_LIMIT", "25"))
        self.limit = limit or default_limit

    def run(self) -> List[DiscoveredToken]:
        tokens = fetch_trending_tokens(limit=self.limit, chains=self.chains)
        logger.info("[discovery] fetched %d trending tokens", len(tokens))
        processed: List[DiscoveredToken] = []
        for trending in tokens:
            try:
                record = self._process_token(trending)
                processed.append(record)
            except Exception as exc:  # pragma: no cover - defensive
                logger.exception("[discovery] failed to process %s: %s", trending.symbol, exc)
        self._promote_to_stream_watchlist(tokens)
        return processed

    def _promote_to_stream_watchlist(self, tokens) -> None:
        """Put the movers where pair selection will actually see them.

        Discovery wrote only to its own ``DiscoveredToken``/``DiscoveryEvent``
        tables, and nothing under ``trading/`` reads those -- so a token could
        be discovered, recorded, and still never be streamed. Pair selection
        promotes symbols from the ``stream`` watchlist, which is the one place
        an outside process can inject a pair, so that is where these belong.

        Filtered rather than dumped in wholesale: a trending list includes
        things that are trending *downward*, and illiquid pools whose quoted
        move is noise. Only pairs that are rising and deep enough to trade get
        promoted, and the list is capped so a burst of discoveries cannot
        crowd out the existing universe.
        """
        try:
            from services.watchlists import load_watchlists, save_watchlists
        except Exception:
            return

        min_liquidity = float(os.getenv("DISCOVERY_MIN_LIQUIDITY_USD", "50000"))
        min_change = float(os.getenv("DISCOVERY_MIN_CHANGE_PCT", "1.0"))
        max_promoted = int(os.getenv("DISCOVERY_MAX_PROMOTED", "12"))

        promoted = []
        for token in tokens:
            try:
                change = float(token.price_change_1h or 0.0)
                liquidity = float(token.liquidity_usd or 0.0)
            except (TypeError, ValueError):
                continue
            if change < min_change or liquidity < min_liquidity:
                continue
            symbol = str(token.symbol or "").upper()
            # Only USD-quoted pairs, and only well-formed ones.
            #
            # `endswith("-USDC")` alone is not enough: a symbol like
            # BASECAT-ETH-USDC passes it while being nonsense. Those appear
            # because GeckoTerminal lists the same token against several
            # quotes ("BASECAT / ETH 0.3%"), the pair symbol becomes
            # BASECAT-ETH, and a downstream consumer then appends its own
            # quote. Streaming one means requesting a pair that does not
            # exist, so require exactly BASE-QUOTE.
            parts = [p for p in symbol.split("-") if p]
            if len(parts) != 2:
                continue
            base_sym, quote_sym = parts
            if quote_sym not in {"USDC", "USDT", "DAI"}:
                continue
            # A stable-stable pair never moves enough to clear fees.
            if base_sym in {"USDC", "USDT", "DAI", "USDBC", "BUSD"}:
                continue
            promoted.append(symbol)

        if not promoted:
            return

        try:
            watchlists = load_watchlists()
            existing = list(watchlists.get("stream") or [])
            merged = list(dict.fromkeys(existing + promoted))[-max_promoted * 4:]
            if merged == existing:
                return
            watchlists["stream"] = merged
            save_watchlists(watchlists)
            logger.info(
                "[discovery] promoted %d trending pairs to the stream watchlist: %s",
                len(promoted), ", ".join(promoted[:8]),
            )
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("[discovery] could not update stream watchlist: %s", exc)

    def _process_token(self, trending: TrendingToken) -> DiscoveredToken:
        symbol = trending.symbol.upper()
        chain = trending.chain.lower() if trending.chain else None

        # Run external HTTP/security screening BEFORE opening any SQLite transaction
        # so GoPlus network latency never holds a write lock on storage/trading_cache.db [75391f05].
        reports: List[str] = []
        goplus_report = goplus_token_security(trending.pair_address, chain or "unknown")
        if goplus_report:
            reports.append(goplus_report.verdict)

        heuristic_report = heuristic_screen(
            tax_buy=(goplus_report.details.get("buy_tax", 0) if goplus_report else 0.0),
            tax_sell=(goplus_report.details.get("sell_tax", 0) if goplus_report else 0.0),
            liquidity_usd=trending.liquidity_usd,
            price_change_24h=trending.price_change_24h,
        )
        reports.append(heuristic_report.verdict)

        verdict = "honeypot" if "honeypot" in reports else "validated"
        status = verdict if verdict == "honeypot" else "validated"

        def _persist() -> DiscoveredToken:
            token, _ = DiscoveredToken.objects.get_or_create(
                symbol=symbol,
                defaults={"chain": chain or "unknown"},
            )

            DiscoveryEvent.objects.create(
                symbol=symbol,
                chain=chain,
                source=trending.dex_id,
                bull_score=trending.price_change_1h,
                bear_score=trending.price_change_24h,
                liquidity_usd=trending.liquidity_usd,
                volume_24h=trending.volume_24h_usd,
                price_change_24h=trending.price_change_24h,
                metadata={
                    "pair_address": trending.pair_address,
                    "metadata": trending.metadata,
                },
            )

            if goplus_report:
                HoneypotCheck.objects.create(
                    symbol=symbol,
                    chain=chain,
                    verdict=goplus_report.verdict,
                    confidence=goplus_report.confidence,
                    details=goplus_report.details,
                )

            HoneypotCheck.objects.create(
                symbol=symbol,
                chain=chain,
                verdict=heuristic_report.verdict,
                confidence=heuristic_report.confidence,
                details=heuristic_report.details,
            )

            token_metadata = dict(token.metadata or {})
            token_metadata["trending"] = {
                "dex_id": trending.dex_id,
                "pair_address": trending.pair_address,
                "price_usd": trending.price_usd,
                "volume_24h_usd": trending.volume_24h_usd,
                "liquidity_usd": trending.liquidity_usd,
                "price_change_24h": trending.price_change_24h,
            }
            if goplus_report:
                token_metadata.setdefault("security_reports", {})["goplus"] = goplus_report.details
            token_metadata.setdefault("security_reports", {})["heuristic"] = heuristic_report.details

            if status == "validated":
                probe = self._run_swap_probe(token, trending)
                if probe:
                    token_metadata["last_probe"] = {
                        "success": probe.success,
                        "failure_reason": probe.failure_reason,
                        "metadata": probe.metadata,
                        "created_at": probe.created_at.isoformat(),
                    }

            token.status = status
            token.metadata = token_metadata
            token.last_updated = datetime.now(timezone.utc)
            token.save(update_fields=["status", "last_updated", "metadata"])
            return token

        return _run_db_write_with_retry(_persist)

    def _run_swap_probe(self, token: DiscoveredToken, trending: TrendingToken) -> Optional[SwapProbe]:
        chain = token.chain
        symbol = token.symbol
        try:
            min_liquidity = float(os.getenv("DISCOVERY_MIN_LIQUIDITY", "25000"))
        except Exception:
            min_liquidity = 25000.0
        try:
            min_volume = float(os.getenv("DISCOVERY_MIN_VOLUME", "50000"))
        except Exception:
            min_volume = 50000.0
        probe_defaults = {
            "success": False,
            "failure_reason": "probe_pending",
            "metadata": {"note": "initialising"},
        }
        probe, _ = SwapProbe.objects.get_or_create(
            symbol=symbol,
            chain=chain,
            defaults=probe_defaults,
        )
        if probe.success and probe.metadata:
            return probe

        metadata = dict(probe.metadata or {})
        metadata.update(
            {
                "pair_address": trending.pair_address,
                "dex_id": trending.dex_id,
                "price_usd": trending.price_usd,
                "volume_24h_usd": trending.volume_24h_usd,
                "liquidity_usd": trending.liquidity_usd,
            }
        )
        liquidity = trending.liquidity_usd or 0.0
        volume = trending.volume_24h_usd or 0.0

        simulated_success = False
        # Keep prior failure_reason until we have a definitive probe result so dashboards
        # can distinguish between "never tried" and "failed due to metrics".
        failure_reason = probe.failure_reason or "probe_pending"
        if liquidity >= min_liquidity and volume >= min_volume:
            simulated_success = True
            failure_reason = None
            metadata["mode"] = "virtual"
            metadata["slippage_buffer"] = float(os.getenv("DISCOVERY_PROBE_SLIPPAGE", "0.12"))
        else:
            failure_flags = []
            if liquidity < min_liquidity:
                failure_flags.append("liquidity")
                metadata["liquidity_gap"] = float(min_liquidity - liquidity)
            if volume < min_volume:
                failure_flags.append("volume")
                metadata["volume_gap"] = float(min_volume - volume)
            failure_reason = "insufficient_" + "+".join(failure_flags) if failure_flags else "insufficient_data"

        probe.success = simulated_success
        probe.failure_reason = failure_reason
        probe.metadata = metadata
        probe.save(update_fields=["success", "failure_reason", "metadata"])
        return probe
