from __future__ import annotations

import asyncio
import json
import math
import os
import socket
import threading
import time
import weakref
from dataclasses import dataclass
import statistics
from urllib.parse import quote_plus, urlsplit
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple, Union, Set, Sequence
from collections import deque

import aiohttp

from services.adaptive_control import APIRateLimiter
from services.logging_utils import log_message
from services.offline_market import OfflinePriceStore, OfflineSnapshot

try:  # pragma: no cover - optional dependency may fail at import time
    from services.onchain_feed import OnChainPairFeed
except Exception:  # pragma: no cover - graceful fallback
    OnChainPairFeed = None  # type: ignore

from db import get_db
from trading.metrics import FeedbackSeverity, MetricStage, MetricsCollector
from trading.constants import PRIMARY_CHAIN, PRIMARY_SYMBOL


CallbackType = Union[Callable[[Dict[str, Any]], Awaitable[None]], Callable[[Dict[str, Any]], None]]


def _safe_float(value: Any) -> float:
    try:
        if value is None:
            return 0.0
        return float(value)
    except Exception:
        return 0.0
    except ValueError:
        try:
            return float(str(value))
        except Exception:
            return 0.0


_DNS_ERROR_HINTS = (
    "name resolution",
    "temporary failure in name resolution",
    "nodename nor servname",
    "no address associated with hostname",
    "name or service not known",
)
_DNS_ERRNOS = {
    value
    for value in (
        getattr(socket, "EAI_AGAIN", None),
        getattr(socket, "EAI_NONAME", None),
        getattr(socket, "EAI_NODATA", None),
        getattr(socket, "EAI_FAIL", None),
    )
    if value is not None
}
try:
    BaseExceptionGroup
except NameError:
    _BASE_EXCEPTION_GROUP = ()
else:
    _BASE_EXCEPTION_GROUP = (BaseExceptionGroup,)


def _iter_error_chain(exc: BaseException) -> List[BaseException]:
    chain: List[BaseException] = []
    seen: set[int] = set()
    pending: List[BaseException] = [exc]
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        chain.append(current)
        if _BASE_EXCEPTION_GROUP and isinstance(current, _BASE_EXCEPTION_GROUP):
            for grouped in current.exceptions:
                if isinstance(grouped, BaseException) and id(grouped) not in seen:
                    pending.append(grouped)
        for attr in ("__cause__", "__context__", "os_error", "reason"):
            nested = getattr(current, attr, None)
            if isinstance(nested, BaseException) and id(nested) not in seen:
                pending.append(nested)
        for arg in getattr(current, "args", ()):
            if isinstance(arg, BaseException) and id(arg) not in seen:
                pending.append(arg)
    return chain


def _is_dns_error(exc: BaseException) -> bool:
    for current in _iter_error_chain(exc):
        if isinstance(current, aiohttp.ClientConnectorDNSError):
            return True
        if "dns" in current.__class__.__name__.lower():
            return True
        if isinstance(current, socket.gaierror):
            return True
        errno = getattr(current, "errno", None)
        if errno in _DNS_ERRNOS:
            return True
        message = str(current).lower()
        if any(hint in message for hint in _DNS_ERROR_HINTS):
            return True
    return False


def _classify_network_error(exc: BaseException) -> str:
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
        return "timeout"
    if _is_dns_error(exc):
        return "dns"
    return "network"


def _extract_host(url: Optional[str]) -> Optional[str]:
    if not url:
        return None
    try:
        return urlsplit(url).hostname
    except Exception:
        return None


def _domain_key(host: Optional[str]) -> Optional[str]:
    if not host:
        return None
    host = host.lower()
    parts = host.split(".")
    if len(parts) >= 2:
        return ".".join(parts[-2:])
    return host


TOKEN_NORMALIZATION = {
    "WETH": "ETH",
    "WBTC": "BTC",
    "WBNB": "BNB",
    "MOG": "MOG",
    "USDC": "USDC",
    "USDT": "USDT",
    "DAI": "DAI",
    "SPX": "SPX",
    "USDBC": "USDC",
    "USDCE": "USDC",
    "USDC.E": "USDC",
}

_STABLE_TOKEN_PRICE = {
    "USD": 1.0,
    "USDC": 1.0,
    "USDC.E": 1.0,
    "USDBC": 1.0,
    "USDCE": 1.0,
    "USDT": 1.0,
    "DAI": 1.0,
    "BUSD": 1.0,
}

_HIGH_VALUE_TOKENS = {
    "BTC",
    "ETH",
    "WETH",
    "WBTC",
    "WSTETH",
    "STETH",
    "WBETH",
    "BNB",
}

COINGECKO_IDS = {
    "ETH": "ethereum",
    "BTC": "bitcoin",
    "BNB": "binancecoin",
    "WBTC": "wrapped-bitcoin",
    "USDC": "usd-coin",
    "USDT": "tether",
    "DAI": "dai",
    "SPX": "spx6900",
    "UNI": "uniswap",
    "PEPE": "pepe",
    "LINK": "chainlink",
    "SHIB": "shiba-inu",
    "AAVE": "aave",
    "MATIC": "matic-network",
    "ARB": "arbitrum",
    "OP": "optimism",
    "SOL": "solana",
    "DOGE": "dogecoin",
    "AVAX": "avalanche-2",
    "CRV": "curve-dao-token",
    "MKR": "maker",
    "COMP": "compound-governance-token",
    "SNX": "havven",
    "SUSHI": "sushi",
    "LDO": "lido-dao",
    "RPL": "rocket-pool",
    "CBBTC": "coinbase-wrapped-btc",
}

BINANCE_MARKETS: Set[Tuple[str, str]] = {
    ("ETH", "USDT"),
    ("ETH", "USDC"),
    ("BTC", "USDT"),
    ("BTC", "USDC"),
    ("ETH", "BTC"),
    ("LINK", "USDT"),
    ("LINK", "USDC"),
    ("LINK", "ETH"),
    ("SHIB", "USDT"),
    ("UNI", "USDT"),
    ("UNI", "ETH"),
    ("AAVE", "USDT"),
    ("AAVE", "ETH"),
    ("DOGE", "USDT"),
    ("SOL", "USDT"),
    ("AVAX", "USDT"),
    ("ARB", "USDT"),
    ("OP", "USDT"),
    ("PEPE", "USDT"),
    ("MKR", "ETH"),
    ("COMP", "ETH"),
    ("SNX", "ETH"),
    ("SUSHI", "ETH"),
    ("CRV", "ETH"),
}

# Kraken uses X-prefixed tickers for legacy assets
_KRAKEN_SYMBOL_MAP = {
    "ETH": "ETH", "BTC": "XBT", "LINK": "LINK", "SHIB": "SHIB",
    "DOGE": "XDG", "SOL": "SOL", "AVAX": "AVAX", "UNI": "UNI",
    "AAVE": "AAVE", "PEPE": "PEPE", "ARB": "ARB", "OP": "OP",
    "MKR": "MKR", "COMP": "COMP", "SNX": "SNX", "LDO": "LDO",
    "SUSHI": "SUSHI", "CRV": "CRV", "MATIC": "MATIC",
}
_KRAKEN_QUOTE_MAP = {"USD": "USD", "USDT": "USDT", "USDC": "USDC", "ETH": "ETH", "BTC": "XBT"}

# Endpoint controls (env override; defaults exclude noisiest WS providers).
#
# dexscreener is NOT excluded by default any more. Excluding it starved the
# only price source that covers the Base-chain DEX tokens this bot actually
# trades: of 94 streamed symbols only 12 are listed on MEXC, so the other 82
# subscribed to a centralised feed that has never heard of them, received
# nothing, and held a frozen seed price. 43 symbols ended up with a single
# distinct price, 43% of ghost trades exited at exactly their entry, and the
# median 5-minute move measured 0.000% -- not because the market was quiet,
# but because the feed was blind. The same tokens on dexscreener move 1-7% in
# five minutes.
_DEFAULT_ENDPOINT_EXCLUDE: Set[str] = set()
_ENV_ENDPOINT_INCLUDE: Set[str] = {
    name.strip().lower()
    for name in (os.getenv("MARKET_ENDPOINT_INCLUDE") or "").split(",")
    if name.strip()
}
_ENV_ENDPOINT_EXCLUDE: Set[str] = {
    name.strip().lower()
    for name in (os.getenv("MARKET_ENDPOINT_EXCLUDE") or "").split(",")
    if name.strip()
}


def _endpoint_allowed(name: str) -> bool:
    lname = name.lower()
    # Read the env DYNAMICALLY, not from the import-time module constants:
    # EnvLoader hydrates MARKET_ENDPOINT_EXCLUDE after this module is imported,
    # so caching the set at import froze it empty and the exclude never applied
    # (binance kept getting tried despite being geo-blocked). Fall back to the
    # import-time sets when the env isn't set.
    include = {
        n.strip().lower()
        for n in (os.getenv("MARKET_ENDPOINT_INCLUDE") or "").split(",")
        if n.strip()
    } or _ENV_ENDPOINT_INCLUDE
    if include:
        return lname in include
    exclude = set(_DEFAULT_ENDPOINT_EXCLUDE)
    env_excl = {
        n.strip().lower()
        for n in (os.getenv("MARKET_ENDPOINT_EXCLUDE") or "").split(",")
        if n.strip()
    }
    exclude.update(env_excl or _ENV_ENDPOINT_EXCLUDE)
    return lname not in exclude


def _token_synonyms(token: str) -> set[str]:
    token_u = token.upper()
    synonyms = {token_u}
    normalized = TOKEN_NORMALIZATION.get(token_u)
    if normalized and normalized.upper() != token_u:
        synonyms.add(normalized.upper())
    for original, normalized in TOKEN_NORMALIZATION.items():
        if normalized.upper() == token_u:
            synonyms.add(original.upper())
    return synonyms


def _pair_symbol_variants(symbol: str) -> List[str]:
    symbol_upper = symbol.upper()
    symbol_dash = symbol_upper.replace("/", "-")
    parts = [part for part in symbol_dash.split("-") if part]
    if len(parts) < 2:
        return [symbol_upper] if symbol_upper else []
    base_raw, quote_raw = parts[0], parts[1]
    base_norm, quote_norm = _split_symbol(symbol)
    base_options = set(_token_synonyms(base_norm))
    quote_options = set(_token_synonyms(quote_norm))
    base_options.update({base_raw, base_norm})
    quote_options.update({quote_raw, quote_norm})
    variants: List[str] = []

    def _push(label: str) -> None:
        if label and label not in variants:
            variants.append(label)

    _push(symbol_upper)
    if symbol_dash != symbol_upper:
        _push(symbol_dash)
    for base in sorted(base_options):
        for quote in sorted(quote_options):
            if not base or not quote or base == quote:
                continue
            _push(f"{base}-{quote}")
            _push(f"{quote}-{base}")
    return variants


def _preferred_market_pair(base: str, quote: str) -> Tuple[str, str, bool]:
    base_u = base.upper()
    quote_u = quote.upper()
    base_stable = base_u in _STABLE_TOKEN_PRICE
    quote_stable = quote_u in _STABLE_TOKEN_PRICE
    base_high = base_u in _HIGH_VALUE_TOKENS
    quote_high = quote_u in _HIGH_VALUE_TOKENS
    if base_stable and not quote_stable:
        return quote_u, base_u, True
    if quote_stable and not base_stable:
        return base_u, quote_u, False
    if base_high and not quote_high and not quote_stable:
        return quote_u, base_u, True
    if quote_high and not base_high and not base_stable:
        return base_u, quote_u, False
    return base_u, quote_u, False


@dataclass
class Endpoint:
    name: str
    ws_template: Optional[str]
    subscribe_template: Optional[str]
    rest_template: Optional[str]
    headers: Optional[Dict[str, str]] = None


@dataclass(frozen=True)
class RestFetchResult:
    price: Optional[float]
    error: Optional[str] = None
    status: Optional[int] = None


#: How long a REST price fetch is given before it is called a timeout.
REST_FETCH_TIMEOUT = float(os.getenv("REST_FETCH_TIMEOUT", "10") or 10.0)

#: A timeout only stops being evidence about the ENDPOINT once our own event
#: loop was blocked for this fraction of the request budget. At the 0.5 default
#: and a 10s budget, the loop has to have been stalled >=5s -- half the time we
#: claimed to be waiting on the network -- before the endpoint is excused.
#: Ordinary scheduling jitter is nowhere near that and is still charged.
LOOP_STALL_FRACTION = float(os.getenv("FEED_LOOP_STALL_FRACTION", "0.5") or 0.5)


class _EventLoopLagMonitor:
    """How late is this event loop running its own callbacks?

    A TIMEOUT IS NOT EVIDENCE ABOUT AN ENDPOINT WHEN THE LOOP WAS BLOCKED.

    ``_poll_rest_data`` charged every ``timeout`` to the endpoint that "caused"
    it, and ``outage_detected`` fires when EVERY endpoint failed -- so the
    clearer the evidence that the fault was local, the harder this file punished
    the upstreams. Measured 2026-09-07 over 6h of production feedback_events:

        4551 REST timeouts; of the 430 distinct seconds containing one, 351
        (82%) had 2+ DISTINCT endpoints time out in the SAME second, up to 5.
        dexscreener/geckoterminal/coingecko/mexc sit on different CDNs and do
        not fail in the same second. A direct probe of all three answered
        HTTP 200 in 0.07-0.37s, nine times out of nine, while production was
        logging them dead.

    The loop itself is what stalls. Same window, gaps between this stream's own
    feedback_events: p50 0.011s, p99 39.3s, max 2601s, and 89.7% of the six
    hours sat inside a gap longer than 5s -- then 37 events landed in a single
    0.1s bucket. That is a blocked loop catching up, and it is the exact
    signature ``_fetch_rest_price`` already documents from 2026-09-01.

    The cost of the misattribution is the feed itself: a timeout escalates
    endpoint backoff 15s -> 64s -> 98s and then ``block_rest`` for 426s, so a
    local stall buys a seven-minute self-inflicted blackout on a healthy
    upstream. Ticks fell 91 -> 33 per 10m over four days, candidates 1019 ->
    130, ghost entries 863 -> 14, ghost exits 53 -> 10 -- and ghost exits are
    the only currency that re-arms a demoted strategy for live.

    This measures the loop directly rather than guessing from the failure
    pattern, which keeps a REAL outage fully punished: packets blackholed by a
    dead upstream time out while the loop stays responsive, lag reads ~0, and
    every existing penalty applies unchanged. Only a timeout that coincides
    with our own loop being blocked is withheld.
    """

    #: Sampling period. Also the resolution of the lag estimate.
    _INTERVAL = 0.25
    #: Samples older than this are dropped; far longer than any request budget.
    _RETENTION = 300.0

    def __init__(self) -> None:
        self._samples: deque = deque()
        self._task: Optional[asyncio.Task] = None

    def ensure_started(self) -> None:
        """Idempotent, and safe to call off-loop (it simply does nothing)."""
        if self._task is not None and not self._task.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        try:
            self._task = loop.create_task(self._run())
        except Exception:  # noqa: BLE001 - never let telemetry break a fetch
            self._task = None

    async def _run(self) -> None:
        while True:
            before = time.monotonic()
            try:
                await asyncio.sleep(self._INTERVAL)
            except asyncio.CancelledError:
                return
            woke = time.monotonic()
            # Everything past the interval we asked for is time the loop was
            # not free to run us -- i.e. time an in-flight request also spent
            # unable to make progress, however healthy its socket was.
            lag = max(0.0, woke - before - self._INTERVAL)
            self._samples.append((woke, lag))
            cutoff = woke - self._RETENTION
            while self._samples and self._samples[0][0] < cutoff:
                self._samples.popleft()

    def max_lag_since(self, since: float) -> float:
        """Worst stall affecting the window since ``since`` (``time.monotonic``).

        Two components, and the second is not optional. A stall is only
        RECORDED by the sample that wakes from it, but the timeout we are
        classifying is itself a timer that comes due the moment the loop
        resumes -- so whether the sampler or the timeout callback runs first is
        a race, and losing it would make the stall invisible at exactly the
        moment we need to see it. The in-flight term asks how overdue the next
        sample is right now, which is the part of a stall that has happened but
        has not been written down yet.
        """
        recorded = max((lag for woke, lag in self._samples if woke >= since), default=0.0)
        inflight = 0.0
        if self._samples:
            last_woke = self._samples[-1][0]
            inflight = max(0.0, time.monotonic() - last_woke - self._INTERVAL)
        return max(recorded, inflight)


#: One monitor per event loop. The streams share a loop, so in practice this
#: holds a single entry; keying by loop keeps tests that spin their own loop
#: from reading another loop's samples.
_LAG_MONITORS: "weakref.WeakKeyDictionary[Any, _EventLoopLagMonitor]" = (
    weakref.WeakKeyDictionary()
)


def _loop_lag_monitor() -> Optional[_EventLoopLagMonitor]:
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return None
    monitor = _LAG_MONITORS.get(loop)
    if monitor is None:
        monitor = _EventLoopLagMonitor()
        try:
            _LAG_MONITORS[loop] = monitor
        except TypeError:  # pragma: no cover - loop not weak-referenceable
            return None
    monitor.ensure_started()
    return monitor


@dataclass
class EndpointHealth:
    strikes: int = 0
    successes: int = 0
    cooldown_until: float = 0.0

    def register_failure(self) -> float:
        self.strikes += 1
        backoff = min(900.0, 2.0 * (2 ** min(6, self.strikes - 1)))
        self.cooldown_until = time.time() + backoff
        return backoff

    def register_success(self) -> None:
        self.successes += 1
        if self.strikes > 0:
            self.strikes -= 1
        if self.strikes == 0:
            self.cooldown_until = 0.0



class MarketDataStream:
    """
    Handles live websocket subscriptions (when available) or falls back to a
    lightweight simulation so downstream systems always receive data.
    Each sample is persisted to the shared TradingDatabase for later training.
    """

    # Throttle DNS outage logs per symbol to avoid duplicate warnings when multiple streams are active.
    _dns_log_by_symbol: Dict[str, float] = {}

    def __init__(
        self,
        *,
        url: Optional[str] = None,
        symbol: str = PRIMARY_SYMBOL,
        chain: str = PRIMARY_CHAIN,
        simulation_interval: float = 2.0,
        ws_template: Optional[str] = None,
        subscribe_template: Optional[str] = None,
    ) -> None:
        template = ws_template or os.getenv("MARKET_WS_TEMPLATE") or os.getenv("UNISWAP_WS_TEMPLATE")
        symbol_lower = symbol.lower().replace("/", "-")
        self._template = template
        self.symbol = symbol
        self.chain = chain
        self.url = url or (template.format(symbol=symbol_lower, SYMBOL=symbol.upper(), pair=symbol_lower) if template else None)
        subscribe_env = os.getenv("MARKET_WS_SUBSCRIBE") or os.getenv("UNISWAP_WS_SUBSCRIBE")
        env_subscribe_provided = bool(subscribe_env)
        self._subscribe_provided = subscribe_template is not None or env_subscribe_provided
        self.subscribe_template = subscribe_template if subscribe_template is not None else subscribe_env
        disable_subscribe = (os.getenv("MARKET_WS_DISABLE_SUBSCRIBE") or "").lower() in {"1", "true", "yes", "on"}
        allow_template_subscribe = (
            os.getenv("MARKET_WS_ALLOW_TEMPLATE_SUBSCRIBE")
            or os.getenv("ALLOW_TEMPLATE_SUBSCRIBE")
            or ("1" if env_subscribe_provided else "0")
        ).lower() in {"1", "true", "yes", "on"}
        ws_disabled_env = (
            os.getenv("MARKET_WEBSOCKET_DISABLED")
            or os.getenv("MARKET_WS_DISABLED")
            or ""
        ).lower() in {"1", "true", "yes", "on"}
        self._template_subscribe_disabled = False
        if disable_subscribe:
            self.subscribe_template = None
            self._template_subscribe_disabled = True
        elif self._template and not self.subscribe_template:
            # Only disable auto-subscribe when no explicit subscribe payload is available.
            self._template_subscribe_disabled = True
        self._ws_disabled_reason: Optional[str] = None
        if self._template and not self.subscribe_template:
            self._ws_disabled_reason = "template"
        if ws_disabled_env:
            self._ws_disabled_reason = "config"
        self._ws_disabled = ws_disabled_env or bool(self._template and not self.subscribe_template)
        if self._ws_disabled:
            self.url = None
        self.simulation_interval = simulation_interval
        self._callbacks: List[CallbackType] = []
        self._db = get_db()
        self._session: Optional[aiohttp.ClientSession] = None
        self._http_session: Optional[aiohttp.ClientSession] = None
        self._stop_event = asyncio.Event()
        self._rest_only_mode = False
        self._rest_only_last_check = 0.0
        self._rest_only_reason = "init"
        self._rest_only_retry = max(30.0, float(os.getenv("REST_ONLY_RETRY_SEC", "120")))
        self._rest_only_failures = 0
        self._rest_only_threshold = max(1, int(os.getenv("REST_ONLY_WS_FAILURES", "3")))
        self._last_rest_only_log = 0.0
        self.reference_price: Optional[float] = None
        self.price_tolerance = float(os.getenv("PRICE_FEED_TOLERANCE", "0.05"))
        rest_base, rest_quote = _split_symbol(self.symbol)
        self._rest_base, self._rest_quote, self._rest_inverted = _preferred_market_pair(rest_base, rest_quote)
        self.endpoints = self._build_endpoints()
        # Cross-pairs (ETH/BTC-quoted) have fewer reliable exchange listings;
        # accept single-source consensus to avoid long warmup failure loops.
        if self._rest_quote in _HIGH_VALUE_TOKENS and self._rest_quote not in _STABLE_TOKEN_PRICE:
            self.consensus_sources = 1
        self._endpoint_scores: Dict[str, float] = {ep.name: 0.0 for ep in self.endpoints}
        self._endpoint_order = {ep.name: idx for idx, ep in enumerate(self.endpoints)}
        self._endpoint_health: Dict[str, EndpointHealth] = {ep.name: EndpointHealth() for ep in self.endpoints}
        self._rest_metric_last = 0.0
        self._rest_metric_interval = max(5.0, float(os.getenv("REST_METRIC_LOG_INTERVAL", "30")))
        self._init_rest_intervals()
        self._offline_sample_interval = max(
            self.rest_poll_interval,
            float(os.getenv("OFFLINE_SAMPLE_INTERVAL", "8.0")),
        )
        self._rest_outage_base = max(5.0, float(os.getenv("REST_OUTAGE_BACKOFF_SEC", "15")))
        self._rest_outage_growth = max(1.1, float(os.getenv("REST_OUTAGE_GROWTH_FACTOR", "1.6")))
        self._rest_outage_max = max(self._rest_outage_base, float(os.getenv("REST_OUTAGE_MAX_SEC", "120")))
        self._rest_outage_until = 0.0
        self._rest_outage_failures = 0
        self._last_rest_outage_log = 0.0
        self._network_outage_base = max(10.0, float(os.getenv("NETWORK_OUTAGE_BACKOFF_SEC", "30")))
        self._network_outage_growth = max(1.1, float(os.getenv("NETWORK_OUTAGE_GROWTH_FACTOR", "1.7")))
        self._network_outage_max = max(self._network_outage_base, float(os.getenv("NETWORK_OUTAGE_MAX_SEC", "600")))
        self._network_outage_until = 0.0
        self._network_outage_failures = 0
        self._last_network_outage_log = 0.0
        self._last_ws_backoff_log = 0.0
        self._network_outage_reason = "init"
        self._network_outage_source: Optional[str] = None
        self._network_outage_endpoint: Optional[str] = None
        # Default OFF: a websocket DNS failure must not silence a working REST
        # feed. The original reasoning -- if DNS is broken, REST will fail too
        # -- does not hold when the two use different hosts. This deployment's
        # Base-chain symbols are REST-only on dexscreener while the websocket
        # pool still tries venues like binance and coinbase, so one transient
        # resolution failure on a host we do not even use blocked REST polling
        # with backoff growing to 600s. Observed 2026-08-26: 24 healthy streams
        # each wrote exactly one tick and then went quiet for 15+ minutes,
        # which starved every short-horizon strategy of the samples it needs.
        #
        # `_dns_outage_blocks_rest` still applies when the REST endpoints share
        # the failing websocket's host, which is the case this was meant for.
        self._block_rest_on_dns = os.getenv("NETWORK_OUTAGE_BLOCK_REST_ON_DNS", "0").lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        self._block_rest_on_dns_domain = os.getenv("NETWORK_OUTAGE_BLOCK_REST_SAME_DOMAIN", "0").lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        self._network_outage_block_rest = False
        offline_flag = (
            os.getenv("MARKET_FORCE_OFFLINE")
            or os.getenv("MARKET_OFFLINE_ONLY")
            or os.getenv("NETWORK_FORCE_OFFLINE")
        )
        self._offline_only = str(offline_flag or "").strip().lower() in {"1", "true", "yes", "on"}
        self._last_offline_only_log = 0.0
        self._dns_failure_threshold = max(2, int(os.getenv("DNS_OUTAGE_THRESHOLD", "3")))
        self._dns_offline_base = max(15.0, float(os.getenv("DNS_OFFLINE_BACKOFF_SEC", "90")))
        self._dns_offline_growth = max(1.1, float(os.getenv("DNS_OFFLINE_GROWTH", "1.4")))
        self._dns_offline_max = max(self._dns_offline_base, float(os.getenv("DNS_OFFLINE_MAX_SEC", "360")))
        self._dns_log_interval = max(30.0, float(os.getenv("DNS_OFFLINE_LOG_INTERVAL", "60.0")))
        self._dns_failures = 0
        self._dns_offline_until = 0.0
        self._last_dns_offline_log = 0.0
        self._dns_log_symbol = self.symbol.upper()
        self._dns_probe_interval = max(0.0, float(os.getenv("DNS_PROBE_INTERVAL", "20.0")))
        self._dns_probe_timeout = max(0.05, float(os.getenv("DNS_PROBE_TIMEOUT", "1.0")))
        self._last_dns_probe = 0.0
        self._domain_outage_enabled = os.getenv("DOMAIN_OUTAGE_ENABLED", "1").lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        self._domain_outage_until: Dict[str, float] = {}
        self._domain_outage_failures: Dict[str, int] = {}
        self._domain_outage_reason: Dict[str, str] = {}
        self._last_volume: float = 0.0
        self.consensus_sources = int(os.getenv("PRICE_CONSENSUS_SOURCES", "2"))

        self.consensus_window = float(os.getenv("PRICE_CONSENSUS_WINDOW", "60"))
        self.consensus_timeout = float(os.getenv("PRICE_CONSENSUS_TIMEOUT", "45"))
        self._recent_price_by_source: Dict[str, Tuple[float, float]] = {}
        self._last_consensus_ts = time.time()
        self._consensus_initialized = False
        self._endpoint_failures: Dict[str, int] = {}
        self._historical_reference = self._load_historical_reference()
        self._snapshot_seed_attempted = False
        self._endpoint_backoff_until: Dict[str, float] = {}
        self._endpoint_network_backoff_base = max(
            5.0,
            float(os.getenv("ENDPOINT_NETWORK_BACKOFF_SEC", "15")),
        )
        self._endpoint_network_backoff_growth = max(
            1.1,
            float(os.getenv("ENDPOINT_NETWORK_BACKOFF_GROWTH", "1.6")),
        )
        self._endpoint_network_backoff_max = max(
            self._endpoint_network_backoff_base,
            float(os.getenv("ENDPOINT_NETWORK_BACKOFF_MAX_SEC", "120")),
        )
        self._endpoint_network_failures: Dict[str, int] = {}
        self._endpoint_network_backoff_until: Dict[str, float] = {}
        self.current_endpoint: str = "bootstrap"
        self._sample_count = 0
        self._last_sample_log = 0.0
        self.metrics = MetricsCollector(self._db)
        self._last_emitted_by_source: Dict[str, Tuple[float, float]] = {}
        self._duplicate_drops = 0
        self._consensus_failures = 0
        self._consensus_relax_until = 0.0
        self._consensus_cooldown_threshold = max(4, int(os.getenv("CONSENSUS_FAILURE_COOLDOWN", "48")))
        self._consensus_cooldown_backoff = max(30.0, float(os.getenv("CONSENSUS_COOLDOWN_SEC", "180")))
        self._consensus_cooldown_until = 0.0
        self._last_cooldown_log = 0.0
        self._liquidity_alpha = min(1.0, max(1e-3, float(os.getenv("LIQUIDITY_ALPHA", "0.05"))))
        self._liquidity_score = 0.0
        self._liquidity_floor = max(0.0, float(os.getenv("LIQUIDITY_SCORE_FLOOR", "25.0")))
        self._low_liquidity_pause = max(15.0, float(os.getenv("LOW_LIQUIDITY_COOLDOWN_SEC", "90")))
        self._low_liquidity_pause_until = 0.0
        vol_window = max(1, int(os.getenv("STREAM_VOL_WINDOW", "360")))
        self._window_prices: deque = deque(maxlen=vol_window)
        #: Synthetic ticks refused, and when we last said so out loud.
        self._synthetic_drops = 0
        self._last_synthetic_log = 0.0
        #: In-flight async consumer tasks, held so they are not GC'd mid-run.
        self._callback_tasks: Set["asyncio.Task[Any]"] = set()
        self._ws_warning_logged = False
        if not self.url and not self._ws_disabled:
            self._select_next_endpoint()
        self.bias_alpha = float(os.getenv("PRICE_BIAS_ALPHA", "0.2"))
        self.vol_alpha = float(os.getenv("PRICE_VOL_ALPHA", "0.1"))
        self.vol_multiplier = float(os.getenv("PRICE_VOL_MULTIPLIER", "3.0"))
        self.max_bias = float(os.getenv("PRICE_MAX_BIAS", "0.05"))
        self._source_bias: Dict[str, float] = {}
        self._source_var: Dict[str, float] = {}
        self._global_price_ema: Optional[float] = None
        self._global_price_var: float = 0.0
        self._last_consensus_confidence: float = 0.0
        rejection_buffer = max(4, int(os.getenv("PRICE_REJECTION_BUFFER", "12")))
        default_confirmations = max(4, rejection_buffer // 2 + 1)
        rejection_confirmations = int(
            os.getenv("PRICE_REJECTION_CONFIRMATIONS", str(default_confirmations))
        )
        self._rejection_confirmations = max(3, min(rejection_confirmations, rejection_buffer))
        self._price_rejections: deque[Tuple[float, float]] = deque(maxlen=rejection_buffer)
        self._onchain_listener = None
        if OnChainPairFeed is not None:
            try:
                listener = OnChainPairFeed(chain=self.chain, symbol=self.symbol)
                if listener.available:
                    self._onchain_listener = listener
                    log_message("market-stream", f"on-chain listener enabled for {self.symbol} on {self.chain}.")
            except Exception as exc:
                log_message("market-stream", f"on-chain feed unavailable for {self.symbol}: {exc}", severity="warning")
        self._onchain_queue: Optional[asyncio.Queue] = None
        self._onchain_task: Optional[asyncio.Task] = None
        self._onchain_consumer: Optional[asyncio.Task] = None
        if self._offline_only:
            self._ws_disabled = True
            if not self._ws_disabled_reason:
                self._ws_disabled_reason = "offline"
            self.url = None
        self._offline_enabled = self._offline_only or os.getenv("MARKET_OFFLINE_FALLBACK", "1").lower() in {"1", "true", "yes", "on"}
        self._offline_store: Optional[OfflinePriceStore] = None
        if self._offline_enabled:
            try:
                self._offline_store = OfflinePriceStore()
            except Exception as exc:
                log_message("market-stream", f"offline store unavailable: {exc}", severity="warning")
                self._offline_enabled = False
        self.rate_limiter = APIRateLimiter(default_capacity=5.0, default_refill_rate=1.0)
        self._rest_parallel = max(1, int(os.getenv("REST_CONSENSUS_PARALLEL", "3")))
        self._rest_batch_retry = max(1, int(os.getenv("REST_CONSENSUS_BATCHES", "3")))
        # A batch lost entirely to OUR blocked loop was never really asked, so
        # it is re-asked rather than spent. See the retry in `_poll_rest_data`.
        self._local_stall_retries = max(0, int(os.getenv("FEED_LOCAL_STALL_RETRIES", "2")))
        self._local_stall_retry_count = 0
        self._local_stall_recovered = 0
        self._rest_latency: Dict[str, deque] = {name: deque(maxlen=32) for name in self._endpoint_scores}
        self._last_rest_health: Dict[str, Any] = {}
        self._snapshot_refresh_interval = max(1, int(os.getenv("MARKET_SNAPSHOT_REFRESH_FAILS", "6")))
        self._last_snapshot_refresh = 0.0
        self._last_rest_unavailable_log = 0.0
        self._last_offline_log = 0.0
        self._debug(
            "init",
            extra={
                "url_set": bool(self.url),
                "template": bool(template),
                "subscribe": bool(self.subscribe_template),
                "ws_disabled": self._ws_disabled,
                "subscribe_disabled": self._template_subscribe_disabled,
            },
        )
        log_message(
            "market-stream",
            "stream configured",
            details={
                "symbol": self.symbol,
                "chain": self.chain,
                "url_set": bool(self.url),
                "template": bool(template),
                "subscribe_template": bool(self.subscribe_template),
            },
        )

    def register(self, callback: CallbackType) -> None:
        self._callbacks.append(callback)

    def _should_log_dns_offline(self, now: float) -> bool:
        """Throttle DNS outage warnings across streams for the same symbol."""
        last_local = self._last_dns_offline_log
        last_symbol = self._dns_log_by_symbol.get(self._dns_log_symbol, 0.0)
        interval = self._dns_log_interval
        if now - last_local < interval or now - last_symbol < interval:
            return False
        self._last_dns_offline_log = now
        self._dns_log_by_symbol[self._dns_log_symbol] = now
        return True

    # ── Periodic memory cleanup ────────────────────────────────────
    _GC_INTERVAL = 300.0  # 5 minutes
    _GC_STALE_AGE = 600.0  # 10 minutes

    def _gc_stale_tracking(self) -> None:
        """Purge stale entries from tracking dicts to prevent unbounded growth."""
        now = time.time()
        cutoff = now - self._GC_STALE_AGE
        # Domain outage: remove entries whose outage window has passed
        for d in [k for k, v in self._domain_outage_until.items() if v < now]:
            self._domain_outage_until.pop(d, None)
            self._domain_outage_failures.pop(d, None)
            self._domain_outage_reason.pop(d, None)
        # Endpoint backoff: remove expired backoffs
        for k in [k for k, v in self._endpoint_backoff_until.items() if v < now]:
            self._endpoint_backoff_until.pop(k, None)
        for k in [k for k, v in self._endpoint_network_backoff_until.items() if v < now]:
            self._endpoint_network_backoff_until.pop(k, None)
            self._endpoint_network_failures.pop(k, None)
        # Recent price by source: keep only entries from last 10 minutes
        for k in [k for k, (_, ts) in self._recent_price_by_source.items() if ts < cutoff]:
            self._recent_price_by_source.pop(k, None)
        for k in [k for k, (_, ts) in self._last_emitted_by_source.items() if ts < cutoff]:
            self._last_emitted_by_source.pop(k, None)
        # Source bias/var: cap at 200 entries (keep most recent by key)
        for d in (self._source_bias, self._source_var):
            if len(d) > 200:
                excess = len(d) - 200
                for k in list(d)[:excess]:
                    del d[k]

    async def start(self) -> None:
        self._stop_event.clear()
        self._last_gc = time.time()
        if self._http_session is None:
            # aiohttp's default DNS cache lives 10s, and every stream owns its
            # own session, so ~30 streams x ~6 hosts re-resolved roughly 19
            # names a second -- all of them through loop.getaddrinfo() on the
            # shared default executor (aiodns is not installed here). Any other
            # thread-pool work (candidate training runs there too) therefore
            # shows up as REST timeouts on healthy endpoints. Holding the
            # resolved address for 5 minutes cuts that traffic ~30x; these are
            # stable public API hosts, not a rotating fleet.
            self._http_session = aiohttp.ClientSession(
                connector=aiohttp.TCPConnector(
                    ttl_dns_cache=float(os.getenv("REST_DNS_CACHE_TTL", "300")),
                )
            )
        self._debug("start", extra={"url_set": bool(self.url), "template": bool(self._template), "subscribe": bool(self.subscribe_template)})
        try:
            await self._refresh_reference_price()
            if self._onchain_listener and self._onchain_listener.available and not self._onchain_task:
                self._onchain_queue = asyncio.Queue()
                self._onchain_task = asyncio.create_task(self._onchain_listener.run(self._onchain_queue.put))
                self._onchain_consumer = asyncio.create_task(self._consume_onchain_queue())
            backoff = 5.0
            while not self._stop_event.is_set():
                self._debug(
                    "loop",
                    extra={
                        "url_set": bool(self.url),
                        "template": bool(self._template),
                        "subscribe": bool(self.subscribe_template),
                        "ws_disabled": self._ws_disabled,
                        "backoff": round(backoff, 2),
                        "consensus_timeout": round(self.consensus_timeout, 2),
                    },
                )
                now = time.time()
                if now - self._last_gc >= self._GC_INTERVAL:
                    self._gc_stale_tracking()
                    self._last_gc = now
                if self._offline_only:
                    if now - self._last_offline_only_log >= 60.0:
                        log_message(
                            "market-stream",
                            "offline-only mode active; serving cached snapshots",
                            severity="warning",
                            details={"symbol": self.symbol},
                        )
                        self._last_offline_only_log = now
                    await self._dispatch_offline_snapshot()
                    self._seed_reference_from_cache(allow_network=False)
                    sleep_for = max(self._offline_sample_interval, self._cooldown_sleep_interval(now))
                    await asyncio.sleep(sleep_for)
                    backoff = min(backoff * 1.1, 300.0)
                    continue
                ws_failover_ready = self._ws_failover_ready(now)
                if self._network_outage_active(now) and self._network_outage_source == "websocket":
                    if ws_failover_ready:
                        self._clear_network_outage()
                        self._select_next_endpoint()
                        backoff = 5.0
                    else:
                        if now - self._last_network_outage_log >= 30.0:
                            log_message(
                                "market-stream",
                                "network outage cooling down; delaying live connections",
                                severity="warning",
                                details={
                                    "symbol": self.symbol,
                                    "resume_in": round(max(0.0, self._network_outage_until - now), 2),
                                    "reason": self._network_outage_reason,
                                    "source": self._network_outage_source,
                                    "endpoint": self._network_outage_endpoint,
                                },
                            )
                            self._last_network_outage_log = now
                        polled_ticks = int(await self._poll_rest_data(max(backoff, self.consensus_timeout)) or 0)
                        await self._refresh_reference_price()
                        await asyncio.sleep(self._cooldown_sleep_interval(now))
                        backoff = 5.0 if polled_ticks > 0 else min(backoff * 1.2, 300.0)
                        continue
                if self._rest_only_active(now):
                    if now - self._last_rest_only_log >= 30.0:
                        log_message(
                            "market-stream",
                            "REST-only mode active; skipping websocket",
                            severity="warning",
                            details={
                                "symbol": self.symbol,
                                "resume_in": round(
                                    max(0.0, self._rest_only_last_check + self._rest_only_retry - now),
                                    2,
                                ),
                                "reason": self._rest_only_reason,
                            },
                        )
                        self._last_rest_only_log = now
                    polled_ticks = int(await self._poll_rest_data(max(backoff, self.consensus_timeout)) or 0)
                    await self._refresh_reference_price()
                    await asyncio.sleep(self._cooldown_sleep_interval(now))
                    backoff = 5.0 if polled_ticks > 0 else min(backoff * 1.2, 300.0)
                    continue
                if self._ws_disabled:
                    self.url = None
                    self._warn_websocket_unavailable()
                    polled_ticks = int(await self._poll_rest_data(max(backoff, self.consensus_timeout)) or 0)
                    await self._refresh_reference_price()
                    backoff = 5.0 if polled_ticks > 0 else min(backoff * 1.2, 300.0)
                    continue
                if self._onchain_listener and self._onchain_listener.available and not self.url:
                    await asyncio.sleep(1.0)
                    continue
                if not self.url:
                    self._warn_websocket_unavailable()
                    polled_ticks = int(await self._poll_rest_data(max(backoff, self.consensus_timeout)) or 0)
                    backoff = 5.0 if polled_ticks > 0 else min(backoff * 1.2, 300.0)
                    if self._template:
                        symbol_lower = self.symbol.lower().replace("/", "-")
                        try:
                            self.url = self._template.format(symbol=symbol_lower, SYMBOL=self.symbol.upper(), pair=symbol_lower)
                        except Exception as exc:
                            self._debug("template_format_error", extra={"error": str(exc), "template": self._template})
                        # When a template is explicitly provided, avoid sending subscribe payloads by default.
                        self.subscribe_template = None
                    if not self.url:
                        self._debug("no_url_after_template", extra={"template": self._template})
                        await asyncio.sleep(1.0)
                        continue
                    self._debug("post-select", extra={"url_set": bool(self.url), "template": bool(self._template), "subscribe": bool(self.subscribe_template)})
                    await asyncio.sleep(1.0)
                    continue
                try:
                    await self._consume_ws()
                    backoff = 5.0
                except aiohttp.WSServerHandshakeError as exc:
                    if exc.status in (429, 503):
                        log_message("market-stream", f"rate limited ({exc.status}); sleeping {backoff:.1f}s", severity="warning")
                    elif exc.status == 451:
                        current = time.time()
                        self._endpoint_backoff_until[self.current_endpoint] = current + max(60.0, backoff * 2)
                        log_message(
                            "market-stream",
                            f"endpoint {self.current_endpoint} denied (451); backing off.",
                            severity="warning",
                            details={"resume_at": self._endpoint_backoff_until[self.current_endpoint]},
                        )
                    else:
                        log_message(
                            "market-stream",
                            f"websocket handshake failed ({exc.status}); retrying in {backoff:.1f}s",
                            severity="warning",
                        )
                    await self._poll_rest_data(backoff)
                    backoff = min(backoff * 1.5, 300.0)
                    await self._refresh_reference_price()
                    if not self._template:
                        self._select_next_endpoint()
                except Exception as exc:  # pragma: no cover - network dependent
                    self._debug("ws_error", extra={"error": str(exc), "url": self.url})
                    network_error = isinstance(
                        exc,
                        (
                            asyncio.TimeoutError,
                            TimeoutError,
                            aiohttp.ClientConnectionError,
                            aiohttp.ClientOSError,
                            OSError,
                        ),
                    )
                    if network_error:
                        reason = _classify_network_error(exc)
                        self._register_ws_backoff(
                            reason=reason,
                            endpoint=self.current_endpoint,
                            backoff=backoff,
                        )
                        self._register_network_outage(
                            reason=reason,
                            endpoint=self.current_endpoint,
                            source="websocket",
                            exc=exc,
                        )
                        if reason != "dns":
                            self._register_rest_only(reason=reason)
                    log_message(
                        "market-stream",
                        f"websocket error {exc}; retrying in {backoff:.1f}s",
                        severity="warning",
                        details={"exc_type": type(exc).__name__},
                    )
                    await self._poll_rest_data(backoff)
                    backoff = min(backoff * 1.5, 300.0)
                    await self._refresh_reference_price()
                    # Do not switch endpoints when template is in use; rely on REST/on-chain to recover.
                    if not self._template:
                        self._select_next_endpoint()
        except Exception as exc:
            self._debug("fatal_start_error", extra={"error": str(exc)})
            log_message("market-stream", f"fatal stream error: {exc}", severity="error")

    async def stop(self) -> None:
        self._stop_event.set()
        # Drop consumer work still in flight; a stopped stream's samples are
        # no longer wanted and the tasks would otherwise outlive it.
        for task in list(self._callback_tasks):
            task.cancel()
        self._callback_tasks.clear()
        if self._session:
            await self._session.close()
            self._session = None
        if self._http_session:
            await self._http_session.close()
            self._http_session = None
        if self._onchain_listener:
            await self._onchain_listener.stop()
        if self._onchain_task:
            self._onchain_task.cancel()
            try:
                await self._onchain_task
            except Exception:
                pass
            self._onchain_task = None
        if self._onchain_consumer:
            self._onchain_consumer.cancel()
            try:
                await self._onchain_consumer
            except Exception:
                pass
            self._onchain_consumer = None

    async def _consume_ws(self) -> None:  # pragma: no cover - requires network
        async with aiohttp.ClientSession() as session:
            self._session = session
            async with session.ws_connect(self.url) as ws:
                if self._network_outage_failures:
                    self._clear_network_outage()
                if self._rest_only_failures or self._rest_only_mode:
                    self._clear_rest_only()
                if self.current_endpoint in self._endpoint_backoff_until:
                    self._endpoint_backoff_until.pop(self.current_endpoint, None)
                self._clear_domain_outage(_domain_key(_extract_host(self.url)))
                subscribe_msg = self._build_subscribe_payload(self.symbol)
                if subscribe_msg is not None:
                    try:
                        if isinstance(subscribe_msg, (dict, list)):
                            await ws.send_json(subscribe_msg)
                        else:
                            await ws.send_str(str(subscribe_msg))
                    except Exception as exc:
                        log_message("market-stream", f"failed to send subscribe payload: {exc}", severity="warning")
                while not self._stop_event.is_set():
                    msg = await ws.receive()
                    if msg.type == aiohttp.WSMsgType.TEXT:
                        data = json.loads(msg.data)
                        sample = self._normalize_payload(data)
                        if sample is None:
                            continue
                        await self._dispatch(sample)
                    elif msg.type == aiohttp.WSMsgType.CLOSED:
                        break
                    elif msg.type == aiohttp.WSMsgType.ERROR:
                        if msg.data and isinstance(msg.data, Exception):
                            raise msg.data
                        break
                    elif msg.type == aiohttp.WSMsgType.TEXT and "rate" in (msg.data or "").lower():
                        log_message("market-stream", "rate-limit notice from server; backing off 15s", severity="warning")
                        await asyncio.sleep(15.0)
                    elif msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                        break

    async def _poll_rest_data(self, duration: float) -> int:
        if self._http_session is None:
            return 0
        if self._offline_only:
            await self._dispatch_offline_snapshot()
            sleep_for = max(self._offline_sample_interval, self._cooldown_sleep_interval(time.time()))
            await asyncio.sleep(sleep_for)
            return 0
        base, quote = self._rest_base, self._rest_quote
        end_time = time.time() + max(duration, self.rest_poll_interval)
        ticks_produced = 0
        while not self._stop_event.is_set() and time.time() < end_time:
            dispatched = False
            now = time.time()
            remaining = end_time - now
            if remaining <= 0:
                break
            dns_offline = self._dns_offline_active(now)
            if self._network_outage_reason == "dns" and not dns_offline:
                try:
                    await self._probe_dns_recovery(now=now)
                except Exception:
                    # Probing is best-effort; continue with existing backoff if it fails.
                    pass
            if dns_offline:
                if self._should_log_dns_offline(now):
                    log_message(
                        "market-stream",
                        "DNS outage window active; serving offline snapshots",
                        severity="warning",
                        details={
                            "symbol": self.symbol,
                            "resume_in": round(max(0.0, self._dns_offline_until - now), 2),
                        },
                    )
                await self._dispatch_offline_snapshot()
                await self._handle_consensus_failure(cooldown_only=True)
                remaining = end_time - time.time()
                if remaining <= 0:
                    break
                cooldown = self._cooldown_sleep_interval(time.time())
                sleep_for = min(max(self._offline_sample_interval, cooldown), remaining)
                await asyncio.sleep(sleep_for)
                continue
            if self._network_outage_blocks_rest(now):
                if now - self._last_network_outage_log >= 30.0:
                    log_message(
                        "market-stream",
                        "network outage cooling down; delaying polls",
                        severity="warning",
                        details={
                            "symbol": self.symbol,
                            "resume_in": round(max(0.0, self._network_outage_until - now), 2),
                            "reason": self._network_outage_reason,
                            "source": self._network_outage_source,
                            "endpoint": self._network_outage_endpoint,
                            "block_rest": self._network_outage_block_rest,
                        },
                    )
                    self._last_network_outage_log = now
                await self._dispatch_offline_snapshot()
                await self._handle_consensus_failure(cooldown_only=True)
                remaining = end_time - time.time()
                if remaining <= 0:
                    break
                cooldown = self._cooldown_sleep_interval(time.time())
                sleep_for = min(max(self._offline_sample_interval, cooldown), remaining)
                await asyncio.sleep(sleep_for)
                continue
            if self._rest_outage_active(now):
                if now - self._last_rest_outage_log >= 30.0:
                    log_message(
                        "market-stream",
                        "REST network outage cooling down; delaying polls",
                        severity="warning",
                        details={
                            "symbol": self.symbol,
                            "resume_in": round(max(0.0, self._rest_outage_until - now), 2),
                        },
                    )
                    self._last_rest_outage_log = now
                await self._dispatch_offline_snapshot()
                await self._handle_consensus_failure(cooldown_only=True)
                remaining = end_time - time.time()
                if remaining <= 0:
                    break
                cooldown = self._cooldown_sleep_interval(time.time())
                sleep_for = min(max(self._offline_sample_interval, cooldown), remaining)
                await asyncio.sleep(sleep_for)
                continue
            endpoints = self._eligible_rest_endpoints()
            if not endpoints:
                offline_ready = False
                if self._offline_enabled and self._offline_store:
                    try:
                        offline_ready = self._offline_snapshot() is not None
                    except Exception:
                        offline_ready = False
                live_ready = self._recent_live_sample(max_age=self.consensus_window * 2) is not None
                reference_ready = bool(self.reference_price)
                fallback_ready = offline_ready or live_ready or reference_ready
                if now - self._last_rest_unavailable_log >= 30.0:
                    log_message(
                        "market-stream",
                        "all REST endpoints cooling down.",
                        severity="info" if fallback_ready else "warning",
                        details={
                            "symbol": self.symbol,
                            "offline_ready": offline_ready,
                            "live_ready": live_ready,
                            "reference_ready": reference_ready,
                        },
                    )
                    self._last_rest_unavailable_log = now
                await self._dispatch_offline_snapshot()
                await self._handle_consensus_failure(cooldown_only=True)
                remaining = end_time - time.time()
                if remaining <= 0:
                    break
                await asyncio.sleep(min(self._cooldown_sleep_interval(time.time()), remaining))
                continue
            attempts = 0
            total_attempted = 0
            total_network_errors = 0
            non_network_response = False
            outage_reason: Optional[str] = None
            outage_endpoint: Optional[str] = None
            for idx in range(0, len(endpoints), self._rest_parallel):
                if attempts >= self._rest_batch_retry:
                    break
                batch = endpoints[idx : idx + self._rest_parallel]
                if not batch:
                    break
                attempts += 1
                results = await self._fetch_batch_past_local_stalls(
                    batch, base, quote, end_time=end_time
                )
                for endpoint, result, latency in results:
                    if result.error == "unavailable":
                        continue
                    if result.error == "local_stall":
                        # Our loop was blocked, so this endpoint was never
                        # really asked. Not an attempt and not an error:
                        # counting it either way feeds `outage_detected`
                        # below, which is `total_network_errors ==
                        # total_attempted` and therefore trivially true
                        # exactly when a stall hits every endpoint at once.
                        continue
                    self._record_rest_latency(endpoint.name, latency)
                    total_attempted += 1
                    if result.error in {"dns", "network", "timeout"}:
                        total_network_errors += 1
                        self._record_endpoint_network_failure(endpoint.name, reason=result.error)
                        if outage_reason is None or result.error == "dns":
                            outage_reason = result.error
                            outage_endpoint = endpoint.name
                        continue
                    if result.error == "rate_limited_local":
                        continue
                    self._clear_endpoint_network_backoff(endpoint.name)
                    non_network_response = True
                    if result.error:
                        self._record_endpoint_failure(endpoint.name)
                        continue
                    price = result.price
                    if not price or price <= 0:
                        self._record_endpoint_failure(endpoint.name)
                        continue
                    accepted, pending, consensus, confidence = self._confirm_consensus(endpoint.name, price)
                    if pending:
                        continue
                    if not accepted or consensus is None:
                        self._record_endpoint_failure(endpoint.name)
                        continue
                    live_sources = self._live_source_count()
                    if not self._accept_consensus_price(
                        consensus,
                        confidence=confidence,
                        live_sources=live_sources,
                    ):
                        self._record_endpoint_failure(endpoint.name)
                        continue
                    self._record_endpoint_success(endpoint.name, price=price, consensus=consensus)
                    sample = {
                        "ts": time.time(),
                        "symbol": self.symbol,
                        "chain": self.chain,
                        "price": consensus,
                        "volume": self._last_volume,
                        "rest": endpoint.name,
                        "consensus_confidence": confidence,
                    }
                    await self._dispatch(sample)
                    dispatched = True
                    ticks_produced += 1
                    break
                if dispatched:
                    break
            outage_detected = total_attempted > 0 and total_network_errors == total_attempted
            if outage_detected:
                self._register_rest_outage(reason=outage_reason or "network", endpoint=outage_endpoint)
                self._register_network_outage(
                    reason=outage_reason or "network",
                    endpoint=outage_endpoint,
                    source="rest",
                    emit_log=False,
                )
            elif non_network_response:
                self._clear_network_outage_if_rest()
            if not dispatched:
                cooldown_only = outage_detected and not non_network_response
                fallback_used = await self._handle_consensus_failure(cooldown_only=cooldown_only)
                if not fallback_used and not outage_detected:
                    log_message(
                        "market-stream",
                        "unable to obtain consensus price during REST poll cycle.",
                        severity="warning",
                        details={"symbol": self.symbol, "active_endpoints": len(endpoints)},
                    )
            self._last_rest_health = self.rest_health()
            remaining = end_time - time.time()
            if remaining <= 0:
                break
            await asyncio.sleep(min(self.rest_poll_interval, remaining))
        self._debug(
            "rest_poll_done",
            extra={"duration": round(duration, 2), "ticks_produced": ticks_produced},
        )
        return ticks_produced

    async def _dispatch_offline_snapshot(self) -> None:
        """
        When all endpoints are cooling down, push an offline snapshot so
        downstream consumers (ghost trading) keep moving instead of stalling.
        """
        if not self._offline_store:
            return
        alias = self.symbol
        snapshot = self._offline_store.get_price(self.symbol)
        if snapshot:
            alias, snapshot = self._normalize_offline_snapshot(alias, snapshot)
        else:
            offline_hit = self._offline_snapshot()
            if not offline_hit:
                return
            alias, snapshot = offline_hit
        if not snapshot or snapshot.price <= 0:
            return
        now = time.time()
        sample = {
            "ts": snapshot.ts or now,
            "symbol": snapshot.symbol,
            "chain": self.chain,
            "price": float(snapshot.price),
            "volume": float(snapshot.volume or 0.0),
            "rest": "offline",
            "source": snapshot.source or "offline",
            "alias": alias,
        }
        try:
            await self._dispatch(sample)
            if now - self._last_offline_log >= 60.0:
                log_message(
                    "market-stream",
                    "using offline snapshot while endpoints recover",
                    severity="info",
                    details={
                        "symbol": snapshot.symbol,
                        "price": snapshot.price,
                        "source": sample["source"],
                        "alias": alias,
                    },
                )
                self._last_offline_log = now
        except Exception as exc:  # pragma: no cover - defensive
            log_message("market-stream", f"offline snapshot dispatch failed: {exc}", severity="warning")

    async def _consume_onchain_queue(self) -> None:
        if not self._onchain_queue:
            return
        while not self._stop_event.is_set():
            try:
                sample = await self._onchain_queue.get()
            except asyncio.CancelledError:
                break
            except Exception:
                continue
            if not isinstance(sample, dict):
                continue
            try:
                price_val = float(sample.get("price") or 0.0)
            except Exception:
                price_val = 0.0
            if price_val > 0:
                sample["price"] = self._normalize_live_price(price_val)
            sample.setdefault("rest", "onchain")
            sample.setdefault("source", "onchain")
            try:
                await self._dispatch(sample)
            except Exception as exc:
                log_message("market-stream", f"on-chain dispatch error: {exc}", severity="error")

    #: Sample sources that are not observed market prices.
    #:
    #: "fallback" is a median of stale per-source prices (or the reference
    #: price) invented when consensus fails; "offline" replays a cached
    #: snapshot, sometimes one belonging to a DIFFERENT symbol via alias
    #: matching. Neither is a price anything actually traded at.
    _SYNTHETIC_SOURCES = frozenset({"fallback", "offline", "bootstrap", "reference", "snapshot"})

    async def _dispatch(self, sample: Dict[str, Any]) -> None:
        # Never record an invented price.
        #
        # When the feed could not get a real quote, these paths published a
        # made-up one so downstream consumers "keep moving". The result is
        # worse than stalling: strategies cannot distinguish a fabricated tick
        # from an observed one, so they trade on it with full confidence.
        #
        # Measured 2026-08-26 over two hours: 211 ticks, of which 173 (82%)
        # were "fallback" and 36 (17%) "offline" -- **two** came from a live
        # venue. BASEJUICE-USDC alternated between 0.00111 and 1.00004, a 900x
        # swing, because the offline store served USDC's dollar price under an
        # alias. Five other symbols showed exactly +0.00% movement, which is a
        # cached value repeating, not a stable market.
        #
        # A feed that cannot price a symbol must say so and let the operator
        # fix it. Silence is recoverable; fiction is not.
        source_label = str(sample.get("rest") or sample.get("source") or "").lower()
        if source_label in self._SYNTHETIC_SOURCES:
            if os.getenv("ALLOW_SYNTHETIC_TICKS", "0").strip().lower() not in {"1", "true", "yes", "on"}:
                self._synthetic_drops += 1
                now_drop = time.time()
                if now_drop - self._last_synthetic_log >= 60.0:
                    self._last_synthetic_log = now_drop
                    log_message(
                        "market-stream",
                        f"{self.symbol}: no live price available "
                        f"({source_label}); dropping synthetic tick",
                        severity="warning",
                        details={
                            "symbol": self.symbol,
                            "source": source_label,
                            "dropped_total": self._synthetic_drops,
                        },
                    )
                return

        try:
            self._last_volume = float(sample.get("volume") or self._last_volume or 0.0)
        except Exception:
            pass
        source = str(sample.get("rest") or self.current_endpoint or "stream")
        price_val = float(sample.get("price") or 0.0)
        ts_val = float(sample.get("ts") or time.time())
        consensus_conf = float(sample.get("consensus_confidence") or self._last_consensus_confidence or 0.0)
        if consensus_conf < 0.0:
            consensus_conf = 0.0
        sample["consensus_confidence"] = consensus_conf
        self._last_consensus_confidence = consensus_conf
        if self._should_skip_duplicate(source, price_val, ts_val):
            if self._duplicate_drops % 25 == 0:
                self.metrics.record(
                    MetricStage.DATA_STREAM,
                    {
                        "duplicate_rate": self._duplicate_drops / max(1, self._sample_count),
                    },
                    category="dedupe",
                    meta={"symbol": self.symbol, "source": source},
                )
            return

        self._sample_count += 1
        now = time.time()
        if now - self._last_sample_log >= 30.0:
            self._last_sample_log = now
            log_message(
                "market-stream",
                f"{self.symbol} flow samples",
                details={"count": self._sample_count, "price": price_val, "source": source},
            )
        self._db.insert_market_sample(
            chain=sample.get("chain", self.chain),
            symbol=sample.get("symbol", self.symbol),
            price=price_val,
            volume=float(sample.get("volume") or 0),
            raw=sample,
        )
        self._last_emitted_by_source[source] = (price_val, ts_val)
        self._window_prices.append(price_val)
        self._update_price_stats(price_val)
        if source and source not in {"fallback", "bootstrap"}:
            baseline = self.reference_price or price_val
            self._update_source_stats(source, price_val, baseline)
        volatility = statistics.pstdev(self._window_prices) if len(self._window_prices) > 1 else 0.0
        drift = 0.0 if self.reference_price is None else price_val - self.reference_price
        self._record_stream_metrics(
            sample,
            source,
            volatility=volatility,
            drift=drift,
            fallback=(sample.get("rest") == "fallback"),
        )
        # Consumers must not throttle acquisition.
        #
        # Awaiting async callbacks inline made the price feed run at the speed
        # of the slowest consumer. TradingBot._handle_sample runs the whole
        # TF/strategy pipeline per sample, so in production each stream
        # recorded roughly ONE tick instead of one per second, and no symbol
        # ever accumulated the ~20 samples over 12+ minutes that the
        # short-horizon strategies need to evaluate at all.
        #
        # Measured on AERO-USDC over a 30s poll window:
        #     no callback        29 writes
        #     2s async callback  10 writes
        #     10s async callback  3 writes
        #
        # Async callbacks are therefore scheduled rather than awaited. The bot
        # already has its own queue and a `_processing_sample` guard that
        # coalesces bursts, so it is built for exactly this. Sync callbacks
        # still run inline: they are cheap by construction, and moving them
        # would reorder side effects consumers may rely on.
        for callback in list(self._callbacks):
            try:
                if asyncio.iscoroutinefunction(callback):  # type: ignore[arg-type]
                    task = asyncio.create_task(callback(sample))  # type: ignore[misc]
                    # Hold a reference so the task is not garbage-collected
                    # mid-flight, and surface failures that would otherwise be
                    # swallowed by a dropped task.
                    self._callback_tasks.add(task)
                    task.add_done_callback(self._on_callback_done)
                else:
                    callback(sample)  # type: ignore[misc]
            except Exception as exc:
                log_message("market-stream", f"callback error: {exc}", severity="error")

    def _on_callback_done(self, task: "asyncio.Task[Any]") -> None:
        """Reap a finished consumer task and report anything it raised."""
        self._callback_tasks.discard(task)
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            log_message(
                "market-stream",
                f"callback error: {exc}",
                severity="error",
                details={"symbol": self.symbol, "exc_type": type(exc).__name__},
            )

    def _debug(self, label: str, extra: Optional[Dict[str, Any]] = None) -> None:
        try:
            path = Path("logs/stream_debug.log")
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "ts": time.time(),
                "label": label,
                "symbol": getattr(self, "symbol", None),
                "chain": getattr(self, "chain", None),
                "url": getattr(self, "url", None),
                "template": bool(getattr(self, "_template", None)),
            }
            if extra:
                payload.update(extra)
            with path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(payload) + "\n")
        except Exception:
            pass

    def _should_skip_duplicate(self, source: str, price: float, ts_val: float) -> bool:
        last = self._last_emitted_by_source.get(source)
        if not last:
            return False
        last_price, last_ts = last
        if ts_val <= last_ts:
            return False
        tolerance = max(1e-9, (self.reference_price or price) * 1e-5)
        if abs(price - last_price) <= tolerance and (ts_val - last_ts) <= 1.0:
            self._duplicate_drops += 1
            return True
        return False

    def _record_stream_metrics(
        self,
        sample: Dict[str, Any],
        source: str,
        *,
        volatility: float,
        drift: float,
        fallback: bool = False,
    ) -> None:
        price_val = float(sample.get("price") or 0.0)
        volume_val = float(sample.get("volume") or 0.0)
        tolerance = self._dynamic_tolerance(price_val if price_val > 0 else (self.reference_price or 1.0))
        metrics = {
            "price": price_val,
            "volume": volume_val,
            "rolling_volatility": volatility,
            "price_drift": drift,
            "consensus_age": max(0.0, time.time() - self._last_consensus_ts),
            "sample_count": self._sample_count,
            "duplicate_rate": self._duplicate_drops / max(1, self._sample_count),
            "consensus_failures": self._consensus_failures,
            "tolerance": tolerance,
            "consensus_confidence": float(self._last_consensus_confidence),
        }
        self.metrics.record(
            MetricStage.DATA_STREAM,
            metrics,
            category="stream_flow",
            meta={
                "symbol": self.symbol,
                "source": source,
                "fallback": fallback,
                "endpoint_score": self._endpoint_scores.get(source),
            },
        )

    def _update_price_stats(self, price: float) -> None:
        if price <= 0:
            return
        if self._global_price_ema is None:
            self._global_price_ema = price
            self._global_price_var = 0.0
            return
        delta = price - self._global_price_ema
        self._global_price_ema += self.vol_alpha * delta
        self._global_price_var = max(
            0.0,
            (1 - self.vol_alpha) * self._global_price_var + self.vol_alpha * (delta ** 2),
        )

    def _update_source_stats(self, name: str, price: float, consensus: float) -> None:
        if price <= 0 or consensus <= 0:
            return
        rel = (price - consensus) / max(consensus, 1e-9)
        prev_bias = self._source_bias.get(name, 0.0)
        new_bias = (1 - self.bias_alpha) * prev_bias + self.bias_alpha * rel
        new_bias = float(max(-self.max_bias, min(self.max_bias, new_bias)))
        self._source_bias[name] = new_bias
        prev_var = self._source_var.get(name, 0.0)
        self._source_var[name] = float((1 - self.vol_alpha) * prev_var + self.vol_alpha * (rel - new_bias) ** 2)

    def _dynamic_tolerance(self, base_price: float) -> float:
        tolerance = self.price_tolerance
        if self._global_price_ema is None or self._global_price_var <= 0:
            return tolerance
        rel_vol = math.sqrt(self._global_price_var) / max(self._global_price_ema, 1e-9)
        return max(tolerance, self.vol_multiplier * rel_vol)

    def _recent_live_sample(self, *, max_age: Optional[float] = None) -> Optional[Tuple[str, float, float]]:
        now = time.time()
        max_age = max(15.0, max_age if max_age is not None else self.consensus_window * 2)
        candidates: List[Tuple[float, str, float]] = []
        for source, (price, ts) in self._last_emitted_by_source.items():
            label = (source or "").lower()
            if not label:
                continue
            if label in {"fallback", "offline", "bootstrap", "reference"}:
                continue
            if label.startswith(("offline", "fallback", "snapshot")):
                continue
            if price <= 0:
                continue
            if now - ts > max_age:
                continue
            candidates.append((ts, source, price))
        if not candidates:
            return None
        ts, source, price = max(candidates, key=lambda item: item[0])
        return source, price, ts

    async def _handle_consensus_failure(self, *, cooldown_only: bool = False) -> bool:
        self._consensus_failures += 1
        if self._consensus_failures in {10, 20}:
            self._consensus_relax_until = time.time() + max(self.consensus_timeout, 120.0)
            self.metrics.feedback(
                "market_stream",
                severity=FeedbackSeverity.WARNING,
                label="consensus_relaxed",
                details={
                    "symbol": self.symbol,
                    "failures": self._consensus_failures,
                    "min_sources": 1,
                },
            )
        fallback_price = self._fallback_consensus_price()
        used_fallback = False
        if fallback_price:
            used_fallback = True
            sample = {
                "ts": time.time(),
                "symbol": self.symbol,
                "chain": self.chain,
                "price": fallback_price,
                "volume": self._last_volume,
                "rest": "fallback",
                "consensus_confidence": min(0.4, self._last_consensus_confidence or 0.25),
            }
            self.metrics.feedback(
                "market_stream",
                severity=FeedbackSeverity.WARNING,
                label="consensus_fallback",
                details={
                    "symbol": self.symbol,
                    "price": fallback_price,
                    "failures": self._consensus_failures,
                },
            )
            await self._dispatch(sample)
            self._seed_recent_reference(fallback_price)
        else:
            offline = await self._offline_failover_sample()
            if offline:
                used_fallback = True
                await self._dispatch(offline)
                self._seed_recent_reference(_safe_float(offline.get("price") or 0.0))
                self.metrics.feedback(
                    "market_stream",
                    severity=FeedbackSeverity.WARNING,
                    label="offline_price_injected",
                    details={
                        "symbol": self.symbol,
                        "price": offline.get("price"),
                        "source": offline.get("source", "offline"),
                    },
                )
                return True
            self.metrics.feedback(
                "market_stream",
                severity=FeedbackSeverity.CRITICAL,
                label="consensus_failure",
                details={
                    "symbol": self.symbol,
                    "failures": self._consensus_failures,
                },
            )
        if self._consensus_failures % self._snapshot_refresh_interval == 0:
            await self._refresh_market_snapshots()
        if not cooldown_only and self._consensus_failures % 4 == 0:
            self._grow_rest_interval(reason="consensus_failure")
            # Cooldown: only emit this warning at most once per 5 min
            # per symbol.  The throttle itself is self-healing (REST
            # interval doubles on repeated failures), so logging every
            # 26 s on a stuck symbol like LINK-WETH (no CEX consensus
            # pair available) just clutters the log without surfacing
            # anything new.  The metrics.feedback CRITICAL above still
            # fires so dashboards see the underlying signal.
            now = time.time()
            last_logged = getattr(self, "_consensus_warn_ts", 0.0)
            if (now - last_logged) >= 300.0:
                self._consensus_warn_ts = now
                log_message(
                    "market-stream",
                    "consensus failure throttling REST polls",
                    severity="warning",
                    details={
                        "symbol": self.symbol,
                        "rest_interval": self.rest_poll_interval,
                        "failures": self._consensus_failures,
                    },
                )
        return used_fallback

    def _fallback_consensus_price(self) -> Optional[float]:
        now = time.time()
        valid = [
            price
            for price, ts in self._recent_price_by_source.values()
            if now - ts <= self.consensus_window * 2 and price > 0
        ]
        if valid:
            return float(statistics.median(valid))
        live_sample = self._recent_live_sample()
        if live_sample:
            source, price, ts = live_sample
            current = self._recent_price_by_source.get(source)
            if not current or current[1] < ts:
                self._recent_price_by_source[source] = (price, ts)
            return float(price)
        if self.reference_price:
            return float(self.reference_price)
        offline_hit = self._offline_snapshot()
        if offline_hit:
            alias, snapshot = offline_hit
            self._recent_price_by_source[f"offline:{alias}"] = (snapshot.price, snapshot.ts or now)
            return float(snapshot.price)
        snapshot_price = self._load_snapshot_reference(allow_network=False)
        if snapshot_price:
            self._recent_price_by_source["snapshot:local"] = (snapshot_price, now)
            return float(snapshot_price)
        if self._historical_reference:
            return float(self._historical_reference)
        return None

    async def _offline_failover_sample(self) -> Optional[Dict[str, Any]]:
        offline_hit = self._offline_snapshot()
        if not offline_hit:
            return None
        alias, snapshot = offline_hit
        volume = snapshot.volume if snapshot.volume is not None else self._last_volume
        return {
            "ts": snapshot.ts or time.time(),
            "symbol": self.symbol,
            "chain": self.chain,
            "price": snapshot.price,
            "volume": volume,
            "rest": "offline",
            "source": snapshot.source or alias,
            "alias": alias,
        }

    def _offline_snapshot(self) -> Optional[Tuple[str, OfflineSnapshot]]:
        if not (self._offline_enabled and self._offline_store):
            return None
        pair_snapshot = self._offline_pair_snapshot()
        if pair_snapshot:
            return pair_snapshot
        seen = set()
        for label in self._offline_symbol_candidates():
            if label in seen:
                continue
            seen.add(label)
            snapshot = self._offline_store.get_price(label)
            if snapshot:
                return self._normalize_offline_snapshot(label, snapshot)
        return None

    def _normalize_offline_snapshot(
        self,
        alias: str,
        snapshot: OfflineSnapshot,
    ) -> Tuple[str, OfflineSnapshot]:
        price = _safe_float(getattr(snapshot, "price", 0.0))
        normalized = self._normalize_reference_value(price)
        if normalized <= 0 or abs(normalized - price) < 1e-12:
            return alias, snapshot
        symbol = str(getattr(snapshot, "symbol", alias or self.symbol)).upper()
        name = str(getattr(snapshot, "name", symbol))
        volume = getattr(snapshot, "volume", None)
        source = str(getattr(snapshot, "source", "offline"))
        ts_value = _safe_float(getattr(snapshot, "ts", 0.0)) or time.time()
        change = getattr(snapshot, "change_24h", None)
        return alias, OfflineSnapshot(
            symbol=symbol,
            name=name,
            price=float(normalized),
            volume=volume,
            source=source,
            ts=ts_value,
            change_24h=change,
        )

    def _offline_token_snapshot(self, token: str) -> Optional[OfflineSnapshot]:
        if not (self._offline_enabled and self._offline_store):
            return None
        token_upper = token.upper()
        for symbol in _token_synonyms(token_upper):
            snapshot = self._offline_store.get_price(symbol)
            if snapshot:
                return snapshot
        stable_price = _STABLE_TOKEN_PRICE.get(token_upper)
        if stable_price is not None:
            return OfflineSnapshot(
                symbol=token_upper,
                name=token_upper,
                price=stable_price,
                volume=None,
                source="stable_assumed",
                ts=time.time(),
                change_24h=None,
            )
        if token_upper in _HIGH_VALUE_TOKENS:
            derived = self._derived_high_value_snapshot(token_upper)
            if derived:
                return derived
        return None

    def _offline_pair_snapshot(self) -> Optional[Tuple[str, OfflineSnapshot]]:
        symbol = self.symbol
        if "-" not in symbol and "/" not in symbol:
            return None
        base, quote = _split_symbol(symbol)
        if not base or not quote or base == quote:
            return None
        base_snapshot = self._offline_token_snapshot(base)
        quote_snapshot = self._offline_token_snapshot(quote)
        if not base_snapshot or not quote_snapshot:
            return self._offline_pair_ohlcv_snapshot(base, quote)
        base_price = _safe_float(getattr(base_snapshot, "price", 0.0))
        quote_price = _safe_float(getattr(quote_snapshot, "price", 0.0))
        if base_price <= 0 or quote_price <= 0:
            return self._offline_pair_ohlcv_snapshot(base, quote)
        ratio = base_price / quote_price
        base_symbol = str(getattr(base_snapshot, "symbol", base)).upper()
        quote_symbol = str(getattr(quote_snapshot, "symbol", quote)).upper()
        base_name = str(getattr(base_snapshot, "name", base_symbol))
        quote_name = str(getattr(quote_snapshot, "name", quote_symbol))
        sources = [
            str(getattr(base_snapshot, "source", "")),
            str(getattr(quote_snapshot, "source", "")),
        ]
        sources = [source for source in sources if source]
        source_label = "+".join(sources) if sources else "offline_pair"
        ts_candidates = [
            _safe_float(getattr(base_snapshot, "ts", 0.0)),
            _safe_float(getattr(quote_snapshot, "ts", 0.0)),
        ]
        ts_value = max(ts_candidates) if ts_candidates else 0.0
        if ts_value <= 0:
            ts_value = time.time()
        snapshot = OfflineSnapshot(
            symbol=self.symbol.upper(),
            name=f"{base_name}/{quote_name}",
            price=float(ratio),
            volume=None,
            source=source_label,
            ts=ts_value,
            change_24h=None,
        )
        return f"{base_symbol}-{quote_symbol}", snapshot

    def _ohlcv_median_price(self, rows: Sequence[dict]) -> Optional[float]:
        if not rows:
            return None
        prices: List[float] = []
        sample = rows[-12:]
        for entry in sample:
            if not isinstance(entry, dict):
                continue
            price = _safe_float(
                entry.get("close")
                or entry.get("price")
                or entry.get("priceUsd")
                or entry.get("price_usd")
                or 0.0
            )
            if price > 0:
                prices.append(price)
        if not prices:
            return None
        return float(statistics.median(prices))

    def _offline_pair_ohlcv_snapshot(self, base: str, quote: str) -> Optional[Tuple[str, OfflineSnapshot]]:
        if not self._offline_store or not hasattr(self._offline_store, "get_ohlcv_tail"):
            return None
        candidates = _pair_symbol_variants(self.symbol)
        if not candidates:
            candidates = [f"{base}-{quote}", f"{quote}-{base}"]
        now = time.time()
        tail_bars = max(6, int(os.getenv("OFFLINE_OHLCV_BARS", "12")))
        base_label = base.upper()
        quote_label = quote.upper()
        for label in candidates:
            try:
                rows = self._offline_store.get_ohlcv_tail(label, bars=tail_bars)
            except Exception:
                continue
            if not rows:
                continue
            price = self._ohlcv_median_price(rows)
            if not price or price <= 0:
                continue
            normalized = self._normalize_pair_price(price, base_label, quote_label)
            if normalized <= 0:
                continue
            ts_value = now
            last_row = rows[-1] if rows else None
            if isinstance(last_row, dict):
                ts_value = _safe_float(
                    last_row.get("timestamp") or last_row.get("ts") or last_row.get("time") or 0.0
                ) or now
            snapshot = OfflineSnapshot(
                symbol=f"{base_label}-{quote_label}",
                name=f"{base_label}/{quote_label}",
                price=float(normalized),
                volume=None,
                source=f"ohlcv:{label}",
                ts=ts_value,
                change_24h=None,
            )
            return f"{base_label}-{quote_label}", snapshot
        return None

    def _normalize_reference_value(self, price: float) -> float:
        if price <= 0:
            return price
        if "-" not in self.symbol and "/" not in self.symbol:
            return price
        base, quote = _split_symbol(self.symbol)
        return self._normalize_pair_price(price, base, quote)

    def _normalize_live_price(self, price: float) -> float:
        return self._normalize_reference_value(price)

    def _normalize_pair_price(self, price: float, base: str, quote: str) -> float:
        if price <= 0:
            return price
        expected = self._expected_pair_ratio(base, quote)
        if expected:
            adjusted = float(price)
            inverse = 1.0 / adjusted
            error_direct = abs(math.log(adjusted) - math.log(expected))
            error_inverse = abs(math.log(inverse) - math.log(expected))
            if error_inverse + 0.05 < error_direct:
                return inverse
            return adjusted
        if self._should_invert_pair_price(price, base, quote):
            return 1.0 / price
        return price

    def _expected_pair_ratio(self, base: str, quote: str) -> Optional[float]:
        base_price = self._token_usd_hint(base)
        quote_price = self._token_usd_hint(quote)
        if not base_price or not quote_price:
            return None
        return base_price / quote_price

    def _should_invert_pair_price(self, price: float, base: str, quote: str) -> bool:
        if price <= 0:
            return False
        base_u = base.upper()
        quote_u = quote.upper()
        if base_u in _STABLE_TOKEN_PRICE and quote_u in _HIGH_VALUE_TOKENS:
            return price >= 1.0
        if quote_u in _STABLE_TOKEN_PRICE and base_u in _HIGH_VALUE_TOKENS:
            return price <= 1.0
        return False

    def _token_usd_hint(self, token: str) -> Optional[float]:
        token_upper = token.upper()
        stable_price = _STABLE_TOKEN_PRICE.get(token_upper)
        if stable_price is not None:
            return float(stable_price)
        if getattr(self, "_offline_enabled", False) and getattr(self, "_offline_store", None):
            snapshot = self._offline_token_snapshot(token_upper)
            if snapshot:
                price = _safe_float(getattr(snapshot, "price", 0.0))
                if price > 0:
                    return float(price)
        return None

    def _derived_high_value_snapshot(self, token_upper: str) -> Optional[OfflineSnapshot]:
        if not self._offline_store:
            return None
        try:
            snapshots = self._offline_store.snapshots(limit=48)
        except Exception:
            return None
        stable_tokens = set(_STABLE_TOKEN_PRICE)
        for snapshot in snapshots:
            symbol = str(getattr(snapshot, "symbol", "")).upper().replace("/", "-")
            if "-" not in symbol:
                continue
            base, quote = _split_symbol(symbol)
            if token_upper not in {base, quote}:
                continue
            other = quote if token_upper == base else base
            if other not in stable_tokens:
                continue
            price = _safe_float(getattr(snapshot, "price", 0.0))
            if price <= 0:
                continue
            derived = price if price >= 1.0 else 1.0 / price
            ts_value = _safe_float(getattr(snapshot, "ts", 0.0)) or time.time()
            source = str(getattr(snapshot, "source", "offline"))
            return OfflineSnapshot(
                symbol=token_upper,
                name=token_upper,
                price=float(derived),
                volume=None,
                source=f"{source}+pair_inferred",
                ts=ts_value,
                change_24h=None,
            )
        return None

    def _offline_symbol_candidates(self) -> List[str]:
        symbol_upper = self.symbol.upper()
        symbol_dash = symbol_upper.replace("/", "-")
        candidates: List[str] = _pair_symbol_variants(self.symbol)
        raw_parts: List[str] = []
        if "-" in symbol_dash:
            raw_parts = symbol_dash.split("-")
        base_norm, quote_norm = _split_symbol(self.symbol)
        augmented = raw_parts + [base_norm, quote_norm]
        for token in list(augmented):
            norm = TOKEN_NORMALIZATION.get(token.upper(), token.upper())
            if norm not in augmented:
                augmented.append(norm)
        for token in augmented:
            token_clean = token.upper().strip()
            if not token_clean:
                continue
            candidates.append(token_clean)
            if token_clean not in {"USD", "USDC", "USDT"}:
                candidates.append(f"{token_clean}-USDC")
                candidates.append(f"{token_clean}-USD")
        ordered: List[str] = []
        for label in candidates:
            key = label.upper()
            if key and key not in ordered:
                ordered.append(key)
            if len(ordered) >= 24:
                break
        return ordered

    def _build_subscribe_payload(self, symbol: str) -> Optional[Union[str, Dict[str, Any]]]:
        if not self.subscribe_template:
            return None
        if self.subscribe_template == "COINBASE_DYNAMIC":
            base, quote = _split_symbol(symbol)
            base, quote, _ = _preferred_market_pair(base, quote)
            base_cb = _to_coinbase(base)
            quote_cb = _to_coinbase_quote(quote)
            if not base_cb or not quote_cb:
                return None
            return json.dumps(
                {
                    "type": "subscribe",
                    "product_ids": [f"{base_cb}-{quote_cb}"],
                    "channels": ["ticker"],
                }
            )
        symbol_lower = symbol.lower().replace("/", "-")
        rendered: Union[str, Dict[str, Any]] = self.subscribe_template
        try:
            rendered = self.subscribe_template.format(symbol=symbol_lower, SYMBOL=symbol.upper(), pair=symbol_lower)
        except KeyError:
            rendered = self.subscribe_template
        except Exception:
            rendered = self.subscribe_template
        if isinstance(rendered, str):
            trimmed = rendered.strip()
            if trimmed.startswith("{") or trimmed.startswith("["):
                try:
                    parsed = json.loads(trimmed)
                    return parsed
                except Exception:
                    return rendered
        return rendered

    def _normalize_payload(self, payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        # --- Kraken v2: {"channel":"ticker","type":"update","data":[{...}]} ---
        if payload.get("channel") == "ticker" and payload.get("type") in ("update", "snapshot"):
            items = payload.get("data")
            if isinstance(items, list) and items:
                item = items[0]
                price = _safe_float(item.get("last"))
                volume = _safe_float(item.get("volume"))
                if not price or price <= 0:
                    return None
                price = self._normalize_live_price(price)
                if not price or price <= 0 or not self._validate_price(price):
                    return None
                return {
                    "ts": time.time(),
                    "symbol": self.symbol,
                    "chain": self.chain,
                    "price": price,
                    "volume": volume,
                    "raw": payload,
                }
        # --- Bybit v5: {"topic":"tickers.ETHUSDT","data":{...}} ---
        if isinstance(payload.get("topic"), str) and payload["topic"].startswith("tickers."):
            bdata = payload.get("data")
            if isinstance(bdata, dict):
                price = _safe_float(bdata.get("lastPrice"))
                volume = _safe_float(bdata.get("volume24h") or bdata.get("turnover24h"))
                if not price or price <= 0:
                    return None
                price = self._normalize_live_price(price)
                if not price or price <= 0 or not self._validate_price(price):
                    return None
                return {
                    "ts": time.time(),
                    "symbol": self.symbol,
                    "chain": self.chain,
                    "price": price,
                    "volume": volume,
                    "raw": payload,
                }
        # Uniswap-style streaming payloads often have nested "data" nodes
        data = payload.get("data") if isinstance(payload.get("data"), dict) else payload
        price = _safe_float(payload.get("price") or payload.get("p"))
        volume = _safe_float(payload.get("volume") or payload.get("v"))
        if price == 0 and isinstance(data, dict):
            price = _safe_float(data.get("price") or data.get("priceUsd") or data.get("priceUSD"))
        if price == 0 and isinstance(data, dict):
            price = _safe_float(data.get("best_bid") or data.get("bestBid") or data.get("ask"))
        if volume == 0 and isinstance(data, dict):
            volume = _safe_float(data.get("volume") or data.get("amount") or data.get("amountUSD"))
        symbol = (
            payload.get("symbol")
            or payload.get("s")
            or (data.get("symbol") if isinstance(data, dict) else None)
            or self.symbol
        )
        ts = _safe_float(payload.get("ts") or payload.get("time") or (data.get("timestamp") if isinstance(data, dict) else 0))
        if ts == 0:
            ts = time.time()
        if not price or price <= 0:
            return None
        price = self._normalize_live_price(price)
        if not price or price <= 0:
            return None
        if not self._validate_price(price):
            return None
        return {
            "ts": ts,
            "symbol": symbol,
            "chain": self.chain,
            "price": price,
            "volume": volume,
            "raw": payload,
        }

    def _validate_price(self, price: float) -> bool:
        if price <= 0:
            return False
        if self.reference_price is None:
            self.reference_price = price
            self._update_price_stats(price)
            self._seed_recent_reference(price)
            return True

        tolerance = self._dynamic_tolerance(self.reference_price)
        diff = abs(price - self.reference_price) / max(self.reference_price, 1e-9)
        if diff <= tolerance:
            blend = self.vol_alpha
            self.reference_price = (1 - blend) * self.reference_price + blend * price
            self._update_price_stats(price)
            self._seed_recent_reference(self.reference_price)
            self._price_rejections.clear()
            return True

        if diff <= tolerance * 2:
            blend = self.vol_alpha * 0.25
            self.reference_price = (1 - blend) * self.reference_price + blend * price
            self._update_price_stats(price)
            self._seed_recent_reference(self.reference_price)
            self._price_rejections.clear()
            self.metrics.feedback(
                "market_stream",
                severity=FeedbackSeverity.WARNING,
                label="wide_acceptance",
                details={
                    "symbol": self.symbol,
                    "price": price,
                    "reference": self.reference_price,
                    "tolerance": tolerance,
                    "diff": diff,
                },
            )
            return True

        if self._handle_price_rejection(price, tolerance):
            log_message(
                "market-stream",
                "reference recalibrated after repeated deviations",
                severity="info",
                details={"price": price, "reference": self.reference_price, "symbol": self.symbol},
            )
            return True

        log_message(
            "market-stream",
            "price deviates from reference; waiting for confirmation",
            severity="warning",
            details={"price": price, "reference": self.reference_price, "symbol": self.symbol},
        )
        return False

    def _build_endpoints(self) -> List[Endpoint]:
        base, quote = self._rest_base, self._rest_quote
        endpoints: List[Endpoint] = []
        binance_symbol = _binance_symbol(base, quote)
        if binance_symbol and (base, quote) in BINANCE_MARKETS and _endpoint_allowed("binance"):
            endpoints.append(
                Endpoint(
                    name="binance",
                    ws_template="wss://stream.binance.com:9443/ws/{symbol}@trade",
                    subscribe_template=None,
                    rest_template="https://api.binance.com/api/v3/ticker/24hr?symbol={symbol_upper}",
                )
            )
        coinbase_base = _to_coinbase(base)
        coinbase_quote = _to_coinbase_quote(quote)
        if coinbase_base and coinbase_quote and _endpoint_allowed("coinbase"):
            endpoints.append(
                Endpoint(
                    name="coinbase",
                    ws_template="wss://ws-feed.exchange.coinbase.com",
                    subscribe_template="COINBASE_DYNAMIC",
                    rest_template=f"https://api.exchange.coinbase.com/products/{coinbase_base}-{coinbase_quote}/ticker",
                )
            )
        coingecko_id = COINGECKO_IDS.get(base)
        if coingecko_id and _endpoint_allowed("coingecko"):
            endpoints.append(
                Endpoint(
                    name="coingecko",
                    ws_template=None,
                    subscribe_template=None,
                    rest_template=f"https://api.coingecko.com/api/v3/simple/price?ids={coingecko_id}&vs_currencies={quote.lower()}",
                )
            )
        bitstamp_symbol = f"{base.lower()}{quote.lower()}"
        if quote in {"USD", "USDT", "EUR"} and _endpoint_allowed("bitstamp"):
            endpoints.append(
                Endpoint(
                    name="bitstamp",
                    ws_template=None,
                    subscribe_template=None,
                    rest_template=f"https://www.bitstamp.net/api/v2/ticker/{bitstamp_symbol}/",
                )
            )
        okx_quote = quote.upper()
        if (
            okx_quote in {"USDT", "USDC", "USD", "ETH", "BTC"}
            and _endpoint_allowed("okx")
            and _venue_lists("okx", base, okx_quote)
        ):
            okx_pair = f"{base.upper()}-{okx_quote}"
            endpoints.append(
                Endpoint(
                    name="okx",
                    # OKX v5 public WebSocket — every trade comes through
                    # as it happens (real-time), no polling.  Massive
                    # bump over the previous REST-only 3s cadence.
                    ws_template="wss://ws.okx.com:8443/ws/v5/public",
                    subscribe_template=json.dumps({
                        "op": "subscribe",
                        "args": [{"channel": "tickers", "instId": okx_pair}],
                    }),
                    rest_template=f"https://www.okx.com/api/v5/market/ticker?instId={okx_pair}",
                )
            )
        kucoin_quote = quote.upper()
        if (
            kucoin_quote in {"USDT", "USDC", "BTC", "ETH"}
            and _endpoint_allowed("kucoin")
            and _venue_lists("kucoin", base, kucoin_quote)
        ):
            endpoints.append(
                Endpoint(
                    name="kucoin",
                    # KuCoin requires a bullet-token from /bullet-public
                    # before connecting to the WS endpoint — keep REST-
                    # only here so this never blocks; bullet handshake
                    # can land as a follow-up.
                    ws_template=None,
                    subscribe_template=None,
                    rest_template=f"https://api.kucoin.com/api/v1/market/orderbook/level1?symbol={base.upper()}-{kucoin_quote}",
                )
            )
        # --- MEXC: WS + REST, US-accessible, generous rate limits ---
        mexc_quote = quote.upper()
        if (
            mexc_quote in {"USDT", "USDC", "BTC", "ETH"}
            and _endpoint_allowed("mexc")
            and _venue_lists("mexc", base, mexc_quote)
        ):
            mexc_symbol = f"{base.upper()}{mexc_quote}"
            endpoints.append(
                Endpoint(
                    name="mexc",
                    ws_template="wss://wbs.mexc.com/ws",
                    subscribe_template=json.dumps({
                        "method": "SUBSCRIPTION",
                        "params": [f"spot@public.deals.v3.api@{mexc_symbol}"],
                    }),
                    rest_template=f"https://api.mexc.com/api/v3/ticker/24hr?symbol={mexc_symbol}",
                )
            )
        # --- Gate.io: REST (their WS requires API key for ticker channel) ---
        gateio_quote = quote.upper()
        if gateio_quote in {"USDT", "USDC", "BTC", "ETH"} and _endpoint_allowed("gateio"):
            gateio_pair = f"{base.upper()}_{gateio_quote}"
            endpoints.append(
                Endpoint(
                    name="gateio",
                    ws_template=None,
                    subscribe_template=None,
                    rest_template=f"https://api.gateio.ws/api/v4/spot/tickers?currency_pair={gateio_pair}",
                )
            )
        # --- HTX (Huobi Global): REST, global access for market data ---
        if quote.upper() in {"USDT", "USDC", "BTC", "ETH"} and _endpoint_allowed("htx"):
            htx_symbol = f"{base.lower()}{quote.lower()}"
            endpoints.append(
                Endpoint(
                    name="htx",
                    ws_template=None,
                    subscribe_template=None,
                    rest_template=f"https://api.huobi.pro/market/detail?symbol={htx_symbol}",
                )
            )
        # --- Kraken: WS v2 + REST (no geo-blocking, wide token support) ---
        kraken_base = _KRAKEN_SYMBOL_MAP.get(base)
        kraken_quote = _KRAKEN_QUOTE_MAP.get(quote)
        if kraken_base and kraken_quote and _endpoint_allowed("kraken"):
            kraken_pair = f"{kraken_base}/{kraken_quote}"
            endpoints.append(
                Endpoint(
                    name="kraken",
                    ws_template="wss://ws.kraken.com/v2",
                    subscribe_template=json.dumps({
                        "method": "subscribe",
                        "params": {"channel": "ticker", "symbol": [kraken_pair]},
                    }),
                    rest_template=f"https://api.kraken.com/0/public/Ticker?pair={kraken_base}{kraken_quote}",
                )
            )
        # --- Bybit: WS v5 + REST (globally accessible, no geo-blocking for market data) ---
        if (
            quote.upper() in {"USDT", "USDC", "ETH", "BTC"}
            and _endpoint_allowed("bybit")
            and _venue_lists("bybit", base, quote.upper())
        ):
            bybit_symbol = f"{base.upper()}{quote.upper()}"
            endpoints.append(
                Endpoint(
                    name="bybit",
                    ws_template="wss://stream.bybit.com/v5/public/spot",
                    subscribe_template=json.dumps({
                        "op": "subscribe",
                        "args": [f"tickers.{bybit_symbol}"],
                    }),
                    rest_template=f"https://api.bybit.com/v5/market/tickers?category=spot&symbol={bybit_symbol}",
                )
            )
        # --- GeckoTerminal: DEX on-chain price data via REST (no API key needed) ---
        _gecko_chain_map = {
            "base": "base", "ethereum": "eth", "arbitrum": "arbitrum",
            "optimism": "optimism", "polygon": "polygon_pos",
        }
        gecko_chain_slug = _gecko_chain_map.get(
            (os.getenv("PRIMARY_CHAIN") or "base").lower()
        )
        if gecko_chain_slug and _endpoint_allowed("geckoterminal"):
            gecko_search = f"{base.upper()}%2F{quote.upper()}"
            endpoints.append(
                Endpoint(
                    name="geckoterminal",
                    ws_template=None,
                    subscribe_template=None,
                    rest_template=(
                        f"https://api.geckoterminal.com/api/v2/search/pools"
                        f"?query={gecko_search}&network={gecko_chain_slug}&page=1"
                    ),
                )
            )
        # --- DexScreener: the only source that covers on-chain DEX tokens ---
        #
        # This bot mostly trades Base-chain tokens that no centralised
        # exchange lists. Of 94 streamed symbols, 12 exist on MEXC; the rest
        # were subscribing to a feed that had never heard of them and holding
        # a frozen seed price as a result. The response parser for this
        # endpoint already existed further down the file -- nothing ever
        # constructed the endpoint to feed it.
        if _endpoint_allowed("dexscreener"):
            endpoints.append(
                Endpoint(
                    name="dexscreener",
                    ws_template=None,     # REST only; no public websocket
                    subscribe_template=None,
                    rest_template=(
                        "https://api.dexscreener.com/latest/dex/search"
                        f"?q={base.upper()}%20{quote.upper()}"
                    ),
                    # DexScreener rejects header-less clients with HTTP 403.
                    # aiohttp sends no default User-Agent, so without this the
                    # endpoint is added and then fails on every single call --
                    # which is what an earlier note in .env recorded as
                    # "dexscreener 403s too" and used to justify dropping it.
                    headers={"User-Agent": "Mozilla/5.0 (compatible; R3V3N1R/1.0)"},
                )
            )
        return endpoints

    # Real-time WS exchanges that serve USDC/USDT natively. coinbase lists
    # most pairs as -USD (not -USDC/-USDT) so it can't stream them; okx et al.
    # can. But concentrating ALL streams on one exchange throttles it (okx
    # times out past ~30 connections per IP). So we SPREAD: each symbol
    # rotates which of these it tries first (by symbol hash), distributing
    # N streams across the pool instead of piling them on okx.
    _WS_POOL = ("okx", "bybit", "mexc", "kraken", "kucoin", "coinbase")
    # REST-only / fallback sources always rank after the WS pool.
    _FALLBACK_PREFERENCE = {
        "coingecko": 0, "bitstamp": 1, "gateio": 2, "htx": 3,
        # dexscreener ahead of geckoterminal: both cover on-chain pools, but
        # dexscreener resolves the Base tokens this bot trades far more often.
        "dexscreener": 4, "geckoterminal": 5, "binance": 20,
    }

    def _ranked_endpoints(self) -> List[Endpoint]:
        if not self.endpoints:
            return []
        pool = self._WS_POOL
        rot = abs(hash(self.symbol)) % len(pool)
        rotated = pool[rot:] + pool[:rot]
        ws_pref = {name: i for i, name in enumerate(rotated)}
        base = len(pool)

        def rank(ep: "Endpoint") -> int:
            if ep.name in ws_pref:
                return ws_pref[ep.name]
            return base + self._FALLBACK_PREFERENCE.get(ep.name, 10)

        return sorted(
            self.endpoints,
            key=lambda ep: (
                -self._endpoint_scores.get(ep.name, 0.0),
                rank(ep),
                self._endpoint_order.get(ep.name, 0),
            ),
        )

    def _eligible_rest_endpoints(self) -> List[Endpoint]:
        now = time.time()
        eligible: List[Endpoint] = []
        for endpoint in self._ranked_endpoints():
            resume = self._endpoint_backoff_until.get(endpoint.name, 0.0)
            if resume and resume > now:
                continue
            network_resume = self._endpoint_network_backoff_until.get(endpoint.name, 0.0)
            if network_resume and network_resume > now:
                continue
            if self._domain_outage_active(self._endpoint_rest_domain(endpoint), now):
                continue
            eligible.append(endpoint)
        return eligible

    def _eligible_ws_endpoints(self, *, exclude: Optional[str] = None) -> List[Endpoint]:
        now = time.time()
        eligible: List[Endpoint] = []
        base, quote = self._rest_base, self._rest_quote
        for endpoint in self._ranked_endpoints():
            if exclude and endpoint.name == exclude:
                continue
            if not endpoint.ws_template:
                continue
            resume = self._endpoint_backoff_until.get(endpoint.name, 0.0)
            if resume and resume > now:
                continue
            network_resume = self._endpoint_network_backoff_until.get(endpoint.name, 0.0)
            if network_resume and network_resume > now:
                continue
            if self._domain_outage_active(self._endpoint_ws_domain(endpoint), now):
                continue
            if _render_ws(endpoint, base, quote):
                eligible.append(endpoint)
        return eligible

    def _ws_failover_ready(self, now: Optional[float] = None) -> bool:
        if self._network_outage_source != "websocket" or self._network_outage_reason != "dns":
            return False
        now = now or time.time()
        outage_endpoint = self._endpoint_by_name(self._network_outage_endpoint)
        outage_domain = self._endpoint_ws_domain(outage_endpoint)
        for endpoint in self._eligible_ws_endpoints(exclude=self._network_outage_endpoint):
            domain = self._endpoint_ws_domain(endpoint)
            if outage_domain and domain == outage_domain:
                continue
            return True
        return False

    def _rest_outage_active(self, now: Optional[float] = None) -> bool:
        now = now or time.time()
        return self._rest_outage_until > now

    def _rest_only_active(self, now: Optional[float] = None) -> bool:
        if not self._rest_only_mode:
            return False
        now = now or time.time()
        if now - self._rest_only_last_check < self._rest_only_retry:
            return True
        self._rest_only_mode = False
        self._rest_only_reason = "retry"
        return False

    def _network_outage_active(self, now: Optional[float] = None) -> bool:
        now = now or time.time()
        return self._network_outage_until > now

    def _network_outage_blocks_rest(self, now: Optional[float] = None) -> bool:
        if not self._network_outage_active(now):
            return False
        if self._network_outage_source == "websocket":
            if not self._block_rest_on_dns or self._network_outage_reason != "dns":
                return False
        if self._network_outage_block_rest:
            return True
        return self._network_outage_source != "websocket"

    def _clear_rest_outage(self) -> None:
        self._rest_outage_until = 0.0
        self._rest_outage_failures = 0

    def _clear_rest_only(self) -> None:
        self._rest_only_mode = False
        self._rest_only_failures = 0
        self._rest_only_reason = "recovered"
        self._rest_only_last_check = 0.0

    def _clear_network_outage(self) -> None:
        self._network_outage_until = 0.0
        self._network_outage_failures = 0
        self._network_outage_reason = "recovered"
        self._network_outage_source = None
        self._network_outage_endpoint = None
        self._network_outage_block_rest = False
        self._dns_failures = 0
        self._dns_offline_until = 0.0

    def _clear_network_outage_if_rest(self) -> None:
        if not self._network_outage_failures:
            return
        if self._network_outage_source == "websocket":
            return
        self._clear_network_outage()

    def _candidate_dns_hosts(self) -> List[str]:
        hosts: List[str] = []
        endpoint = self._endpoint_by_name(self._network_outage_endpoint)
        if endpoint:
            ws_host = _extract_host(_render_ws(endpoint, self._rest_base, self._rest_quote))
            rest_host = _extract_host(_render_rest(endpoint, self._rest_base, self._rest_quote))
            for host in (ws_host, rest_host):
                if host:
                    hosts.append(host)
        if not hosts:
            for endpoint in self.endpoints:
                host = _extract_host(_render_rest(endpoint, self._rest_base, self._rest_quote))
                if host:
                    hosts.append(host)
        return hosts

    async def _probe_dns_recovery(self, *, now: Optional[float] = None) -> bool:
        if self._network_outage_reason != "dns":
            return False
        now = now or time.time()
        if now - self._last_dns_probe < self._dns_probe_interval:
            return False
        self._last_dns_probe = now
        hosts = self._candidate_dns_hosts()
        if not hosts:
            return False
        for host in hosts:
            try:
                await asyncio.wait_for(
                    asyncio.to_thread(socket.getaddrinfo, host, None),
                    timeout=self._dns_probe_timeout,
                )
                self._clear_network_outage()
                self._clear_rest_outage()
                self._clear_domain_outage(_domain_key(host))
                self._dns_failures = 0
                self._dns_offline_until = 0.0
                log_message(
                    "market-stream",
                    "DNS recovered; resuming live market polls",
                    severity="info",
                    details={"host": host, "symbol": self.symbol},
                )
                return True
            except Exception:
                continue
        return False

    def _endpoint_by_name(self, name: Optional[str]) -> Optional[Endpoint]:
        if not name:
            return None
        for endpoint in self.endpoints:
            if endpoint.name == name:
                return endpoint
        return None

    def _rest_domains(self) -> Set[str]:
        domains: Set[str] = set()
        for endpoint in self.endpoints:
            if not endpoint.rest_template:
                continue
            url = _render_rest(endpoint, self._rest_base, self._rest_quote)
            domain = _domain_key(_extract_host(url))
            if domain:
                domains.add(domain)
        return domains

    def _rest_hosts(self) -> Set[str]:
        hosts: Set[str] = set()
        for endpoint in self.endpoints:
            if not endpoint.rest_template:
                continue
            url = _render_rest(endpoint, self._rest_base, self._rest_quote)
            host = _extract_host(url)
            if host:
                hosts.add(host.lower())
        return hosts

    def _endpoint_rest_domain(self, endpoint: Optional[Endpoint]) -> Optional[str]:
        if not endpoint or not endpoint.rest_template:
            return None
        url = _render_rest(endpoint, self._rest_base, self._rest_quote)
        return _domain_key(_extract_host(url))

    def _endpoint_ws_domain(self, endpoint: Optional[Endpoint]) -> Optional[str]:
        if not endpoint:
            return None
        url = _render_ws(endpoint, self._rest_base, self._rest_quote)
        return _domain_key(_extract_host(url))

    def _domain_outage_active(self, domain: Optional[str], now: Optional[float] = None) -> bool:
        if not domain or not self._domain_outage_enabled:
            return False
        now = now or time.time()
        until = self._domain_outage_until.get(domain, 0.0)
        if until > now:
            return True
        if domain in self._domain_outage_until:
            self._domain_outage_until.pop(domain, None)
            self._domain_outage_reason.pop(domain, None)
            self._domain_outage_failures.pop(domain, None)
        return False

    def _register_domain_outage(self, *, domain: Optional[str], reason: str, backoff: float) -> None:
        if not domain or not self._domain_outage_enabled:
            return
        now = time.time()
        previous = self._domain_outage_until.get(domain, 0.0)
        self._domain_outage_until[domain] = max(previous, now + backoff)
        self._domain_outage_reason[domain] = reason
        self._domain_outage_failures[domain] = self._domain_outage_failures.get(domain, 0) + 1

    def _clear_domain_outage(self, domain: Optional[str]) -> None:
        if not domain or not self._domain_outage_enabled:
            return
        self._domain_outage_until.pop(domain, None)
        self._domain_outage_reason.pop(domain, None)
        self._domain_outage_failures.pop(domain, None)

    def _dns_outage_blocks_rest(self, endpoint: Optional[str]) -> bool:
        ws_endpoint = self._endpoint_by_name(endpoint)
        ws_url = _render_ws(ws_endpoint, self._rest_base, self._rest_quote) if ws_endpoint else None
        ws_host = _extract_host(ws_url)
        ws_host = ws_host.lower() if ws_host else None
        ws_domain = _domain_key(ws_host)
        rest_hosts = self._rest_hosts()
        if not rest_hosts:
            return False
        if not ws_domain or not ws_host:
            return False
        rest_domains = {domain for host in rest_hosts if (domain := _domain_key(host))}
        if not rest_domains:
            return False
        if any(domain != ws_domain for domain in rest_domains):
            return False
        if not self._block_rest_on_dns_domain and any(host != ws_host for host in rest_hosts):
            return False
        return True

    def _register_rest_outage(self, *, reason: str, endpoint: Optional[str] = None) -> None:
        now = time.time()
        self._rest_outage_failures += 1
        exponent = min(6, max(0, self._rest_outage_failures - 1))
        backoff = min(self._rest_outage_max, self._rest_outage_base * (self._rest_outage_growth ** exponent))
        self._rest_outage_until = max(self._rest_outage_until, now + backoff)
        self.metrics.feedback(
            "market_stream",
            severity=FeedbackSeverity.WARNING,
            label="rest_outage",
            details={
                "symbol": self.symbol,
                "endpoint": endpoint,
                "reason": reason,
                "backoff_sec": round(max(0.0, self._rest_outage_until - now), 2),
            },
        )
        if now - self._last_rest_outage_log >= 30.0:
            log_message(
                "market-stream",
                "REST network outage detected; pausing polls",
                severity="warning",
                details={
                    "symbol": self.symbol,
                    "endpoint": endpoint,
                    "reason": reason,
                    "backoff_sec": round(max(0.0, self._rest_outage_until - now), 2),
                },
            )
            self._last_rest_outage_log = now

    def _register_rest_only(self, *, reason: str) -> None:
        if self._ws_disabled:
            return
        self._rest_only_failures += 1
        if self._rest_only_failures < self._rest_only_threshold:
            return
        now = time.time()
        if self._rest_only_mode and now - self._rest_only_last_check < self._rest_only_retry:
            return
        self._rest_only_mode = True
        self._rest_only_reason = reason
        self._rest_only_last_check = now
        self.metrics.feedback(
            "market_stream",
            severity=FeedbackSeverity.WARNING,
            label="rest_only_mode",
            details={
                "symbol": self.symbol,
                "reason": reason,
                "failures": self._rest_only_failures,
                "retry_sec": round(self._rest_only_retry, 2),
            },
        )
        if now - self._last_rest_only_log >= 30.0:
            log_message(
                "market-stream",
                "websocket unstable; switching to REST-only mode",
                severity="warning",
                details={
                    "symbol": self.symbol,
                    "reason": reason,
                    "failures": self._rest_only_failures,
                    "retry_in": round(self._rest_only_retry, 2),
                },
            )
            self._last_rest_only_log = now

    def _register_network_outage(
        self,
        *,
        reason: str,
        endpoint: Optional[str] = None,
        source: Optional[str] = None,
        exc: Optional[BaseException] = None,
        emit_log: bool = True,
    ) -> None:
        now = time.time()
        outage_active = self._network_outage_active(now)
        existing_source = self._network_outage_source
        if exc is not None:
            reason = _classify_network_error(exc)
        self._network_outage_failures += 1
        exponent = min(6, max(0, self._network_outage_failures - 1))
        backoff = min(
            self._network_outage_max,
            self._network_outage_base * (self._network_outage_growth ** exponent),
        )
        self._network_outage_until = max(self._network_outage_until, now + backoff)
        block_rest = source != "websocket"
        if source == "websocket" and self._block_rest_on_dns and reason == "dns":
            block_rest = self._dns_outage_blocks_rest(endpoint)
        preserve_websocket = outage_active and existing_source == "websocket" and source != "websocket"
        if not preserve_websocket:
            self._network_outage_reason = reason
            self._network_outage_source = source
            self._network_outage_endpoint = endpoint
            self._network_outage_block_rest = block_rest
        if source == "websocket" and reason == "dns":
            domain = self._endpoint_ws_domain(self._endpoint_by_name(endpoint))
            self._register_domain_outage(domain=domain, reason=reason, backoff=backoff)
        self.metrics.feedback(
            "market_stream",
            severity=FeedbackSeverity.WARNING,
            label="network_outage",
            details={
                "symbol": self.symbol,
                "endpoint": endpoint,
                "source": source,
                "reason": reason,
                "block_rest": block_rest,
                "backoff_sec": round(max(0.0, self._network_outage_until - now), 2),
            },
        )
        if reason == "dns":
            self._dns_failures += 1
            exponent = min(6, max(0, self._dns_failures - 1))
            offline_backoff = min(
                self._dns_offline_max,
                self._dns_offline_base * (self._dns_offline_growth ** exponent),
            )
            if self._dns_failures >= self._dns_failure_threshold:
                # Enter offline window and defer DNS probes so we do not clear the
                # cooldown immediately after detecting an outage.
                self._dns_offline_until = max(self._dns_offline_until, now + offline_backoff)
                if self._last_dns_probe < now:
                    self._last_dns_probe = now
                if emit_log and self._should_log_dns_offline(now):
                    log_message(
                        "market-stream",
                        "DNS outage; serving cached snapshots until resolver recovers",
                        severity="warning",
                        details={
                            "symbol": self.symbol,
                            "endpoint": endpoint,
                            "source": source,
                            "resume_in": round(max(0.0, self._dns_offline_until - now), 2),
                        },
                    )
        else:
            self._dns_failures = 0
            self._dns_offline_until = 0.0
        if emit_log and now - self._last_network_outage_log >= 30.0:
            log_message(
                "market-stream",
                "network outage detected; pausing live connections",
                severity="warning",
                details={
                    "symbol": self.symbol,
                    "endpoint": endpoint,
                    "source": source,
                    "reason": reason,
                    "block_rest": block_rest,
                    "backoff_sec": round(max(0.0, self._network_outage_until - now), 2),
                },
            )
            self._last_network_outage_log = now

    def _dns_offline_active(self, now: Optional[float] = None) -> bool:
        now = now or time.time()
        if self._dns_offline_until > now:
            return True
        if self._dns_offline_until:
            self._dns_offline_until = 0.0
            self._dns_failures = 0
        return False

    def _register_ws_backoff(
        self,
        *,
        reason: str,
        endpoint: Optional[str] = None,
        backoff: float = 0.0,
    ) -> None:
        now = time.time()
        cooldown = max(self._network_outage_base, float(backoff))
        if endpoint:
            previous = self._endpoint_backoff_until.get(endpoint, 0.0)
            self._endpoint_backoff_until[endpoint] = max(previous, now + cooldown)
        self.metrics.feedback(
            "market_stream",
            severity=FeedbackSeverity.WARNING,
            label="ws_backoff",
            details={
                "symbol": self.symbol,
                "endpoint": endpoint,
                "reason": reason,
                "backoff_sec": round(cooldown, 2),
            },
        )
        if now - self._last_ws_backoff_log >= 30.0:
            log_message(
                "market-stream",
                "websocket endpoint cooling down; using REST fallback",
                severity="warning",
                details={
                    "symbol": self.symbol,
                    "endpoint": endpoint,
                    "reason": reason,
                    "backoff_sec": round(cooldown, 2),
                },
            )
            self._last_ws_backoff_log = now

    def _cooldown_sleep_interval(self, now: Optional[float] = None) -> float:
        now = now or time.time()
        next_ready_values: List[float] = []
        if self._endpoint_backoff_until:
            next_ready_values.append(min(self._endpoint_backoff_until.values()))
        if self._endpoint_network_backoff_until:
            next_ready_values.append(min(self._endpoint_network_backoff_until.values()))
        if self._rest_outage_until > now:
            next_ready_values.append(self._rest_outage_until)
        if self._network_outage_until > now:
            next_ready_values.append(self._network_outage_until)
        if not next_ready_values:
            return max(1.0, self.rest_poll_interval)
        next_ready = min(next_ready_values)
        delay = max(0.5, next_ready - now)
        base_delay = max(1.0, self.rest_poll_interval)
        return min(self._max_rest_interval, max(base_delay, delay))

    def _record_rest_latency(self, name: str, latency: float) -> None:
        bucket = self._rest_latency.setdefault(name, deque(maxlen=32))
        bucket.append(max(0.0, float(latency)))

    def rest_health(self) -> Dict[str, Any]:
        health: Dict[str, Any] = {}
        now = time.time()
        for endpoint in self.endpoints:
            name = endpoint.name
            scores = {
                "score": round(self._endpoint_scores.get(name, 0.0), 3),
                "strikes": self._endpoint_failures.get(name, 0),
                "network_failures": self._endpoint_network_failures.get(name, 0),
                "latency_ms": None,
                "backoff_until": self._endpoint_backoff_until.get(name, 0.0),
                "network_backoff_until": self._endpoint_network_backoff_until.get(name, 0.0),
            }
            latencies = self._rest_latency.get(name)
            if latencies:
                scores["latency_ms"] = round(statistics.fmean(latencies) * 1000.0, 3)
            resume = scores["backoff_until"]
            if resume and resume <= now:
                scores["backoff_until"] = 0.0
            resume = scores["network_backoff_until"]
            if resume and resume <= now:
                scores["network_backoff_until"] = 0.0
            scores["cooldown_until"] = self._endpoint_health.get(name, EndpointHealth()).cooldown_until
            health[name] = scores
        return health

    def _init_rest_intervals(self) -> None:
        # REST poll cadence: 3.0s -> 1.0s default.  Self-throttling
        # logic (consensus failures grow it, healthy responses relax)
        # still kicks in if a venue rate-limits us, so this is just
        # the floor.  WebSocket-bearing endpoints (Binance/Coinbase/
        # Kraken/Bybit/OKX/MEXC) bypass REST entirely once connected.
        base = max(0.5, float(os.getenv("REST_POLL_INTERVAL", "1.0")))
        max_interval = max(base, float(os.getenv("REST_POLL_INTERVAL_MAX", "120.0")))
        growth_factor = max(1.1, float(os.getenv("REST_POLL_GROWTH_FACTOR", "1.6")))
        relax_factor = min(0.95, max(0.1, float(os.getenv("REST_POLL_RELAX_FACTOR", "0.7"))))
        relax_step = max(0.1, float(os.getenv("REST_POLL_RELAX_STEP", "1.0")))
        self._base_rest_interval = base
        self._max_rest_interval = max_interval
        self._rest_growth_factor = growth_factor
        self._rest_relax_factor = relax_factor
        self._rest_relax_step = relax_step
        self.rest_poll_interval = base
        self._rest_interval_last_change = time.time()
        self._rest_interval_reason = "init"

    def _grow_rest_interval(self, *, reason: str) -> None:
        previous = self.rest_poll_interval
        target = min(self._max_rest_interval, previous * self._rest_growth_factor)
        if target <= previous + 0.01:
            return
        self.rest_poll_interval = target
        self._rest_interval_last_change = time.time()
        self._rest_interval_reason = reason
        log_message(
            "market-stream",
            "REST polling slowed",
            severity="info",
            details={"interval": round(self.rest_poll_interval, 3), "reason": reason},
        )

    def _relax_rest_interval(self, *, reason: str) -> None:
        previous = self.rest_poll_interval
        if previous <= self._base_rest_interval:
            return
        reduced = max(self._base_rest_interval, previous * self._rest_relax_factor)
        if previous - reduced < 0.01:
            reduced = max(self._base_rest_interval, previous - self._rest_relax_step)
        if reduced >= previous:
            return
        self.rest_poll_interval = reduced
        self._rest_interval_last_change = time.time()
        self._rest_interval_reason = reason
        log_message(
            "market-stream",
            "REST polling relaxed",
            severity="debug",
            details={"interval": round(self.rest_poll_interval, 3), "reason": reason},
        )

    async def _timed_rest_fetch(self, endpoint: Endpoint, base: str, quote: str) -> Tuple[Endpoint, RestFetchResult, float]:
        start = time.time()
        result = await self._fetch_rest_price(endpoint, base, quote)
        latency = time.time() - start
        return endpoint, result, latency

    @staticmethod
    def _lost_to_local_stall(
        results: Sequence[Tuple[Endpoint, RestFetchResult, float]]
    ) -> bool:
        """Was this batch lost to OUR blocked loop and to nothing else?

        True only when at least one endpoint timed out on our own stall and no
        endpoint came back having actually been asked. A success, an HTTP
        status, a DNS failure -- any of those is information about the
        upstream, and there is then nothing to re-ask. ``unavailable`` is a
        missing URL template rather than a request, so it counts as neither.
        """
        stalled = False
        for _endpoint, result, _latency in results:
            if result.error == "local_stall":
                stalled = True
            elif result.error != "unavailable":
                return False
        return stalled

    async def _fetch_batch_past_local_stalls(
        self,
        batch: Sequence[Endpoint],
        base: str,
        quote: str,
        *,
        end_time: float,
    ) -> List[Tuple[Endpoint, RestFetchResult, float]]:
        """Fetch one batch, re-asking it while WE are what lost it.

        ``_fetch_rest_price`` already separates the two reasons an aiohttp
        timeout fires: the endpoint was slow, or this process stalled the loop
        that the timeout is timed on. It returns ``local_stall`` for the
        second, and the poll loop then skips the endpoint -- correctly
        declining to blame it, and incorrectly throwing the tick away with it.
        The endpoint was never asked, so the answer is to ask it.

        Measured over the 6h ending 2026-09-07 05:13 of one production log:
        1230 REST timeouts classified ``local_stall`` against 7 upstream HTTP
        429s, and 1251 dropped ticks against 1185 published. Loop lag over the
        same log was p50 16.1s, p90 47.7s, max 246.8s against a 10s fetch
        budget -- so a batch of three endpoints times out together off one
        stall, and three such batches spend the whole poll.

        The retry is refused unless EVERY endpoint in the batch came back
        ``local_stall``. That is what keeps it from adding load to an upstream
        that is genuinely struggling: one real answer, even an error, and this
        returns immediately.
        """
        results = list(
            await asyncio.gather(
                *(self._timed_rest_fetch(endpoint, base, quote) for endpoint in batch),
                return_exceptions=False,
            )
        )
        for _ in range(self._local_stall_retries):
            if not self._lost_to_local_stall(results):
                break
            # A retry that runs past the poll window buys a price nobody will
            # read, at the cost of the next symbol's turn on the same loop.
            if time.time() >= end_time:
                break
            self._local_stall_retry_count += 1
            results = list(
                await asyncio.gather(
                    *(self._timed_rest_fetch(endpoint, base, quote) for endpoint in batch),
                    return_exceptions=False,
                )
            )
            if any(
                result.error not in {"local_stall", "unavailable"}
                for _endpoint, result, _latency in results
            ):
                self._local_stall_recovered += 1
                log_message(
                    "market-stream",
                    "re-asked a REST batch our own loop stall had lost; the "
                    "endpoint answered",
                    details={
                        "symbol": self.symbol,
                        "endpoints": [endpoint.name for endpoint in batch],
                        "retries_total": self._local_stall_retry_count,
                        "recovered_total": self._local_stall_recovered,
                    },
                    severity="info",
                )
                break
        return results

    def _clear_endpoint_network_backoff(self, name: str) -> None:
        self._endpoint_network_failures.pop(name, None)
        self._endpoint_network_backoff_until.pop(name, None)

    def _record_endpoint_network_failure(self, name: str, *, reason: str) -> None:
        failures = self._endpoint_network_failures.get(name, 0) + 1
        self._endpoint_network_failures[name] = failures
        exponent = min(6, max(0, failures - 1))
        backoff = min(
            self._endpoint_network_backoff_max,
            self._endpoint_network_backoff_base * (self._endpoint_network_backoff_growth ** exponent),
        )
        previous = self._endpoint_network_backoff_until.get(name, 0.0)
        self._endpoint_network_backoff_until[name] = max(previous, time.time() + backoff)
        if reason == "dns":
            domain = self._endpoint_rest_domain(self._endpoint_by_name(name))
            self._register_domain_outage(domain=domain, reason=reason, backoff=backoff)
        self.metrics.feedback(
            "market_stream",
            severity=FeedbackSeverity.WARNING,
            label="endpoint_network_failure",
            details={
                "endpoint": name,
                "reason": reason,
                "failures": failures,
                "backoff_sec": round(backoff, 2),
            },
        )
        if failures in (3, 10):
            log_message(
                "market-stream",
                f"endpoint {name} network unstable; cooling down",
                severity="warning",
                details={"reason": reason, "failures": failures, "backoff_sec": round(backoff, 2)},
            )

    def _record_endpoint_success(self, name: str, *, price: Optional[float] = None, consensus: Optional[float] = None) -> None:
        self._endpoint_scores[name] = self._endpoint_scores.get(name, 0.0) + 1.0
        self._endpoint_failures[name] = 0
        health = self._endpoint_health.setdefault(name, EndpointHealth())
        health.register_success()
        if name in self._endpoint_backoff_until and health.cooldown_until == 0.0:
            self._endpoint_backoff_until.pop(name, None)
        if name in self._endpoint_network_backoff_until:
            self._clear_endpoint_network_backoff(name)
        self._clear_domain_outage(self._endpoint_rest_domain(self._endpoint_by_name(name)))
        if self._rest_outage_failures:
            self._clear_rest_outage()
        self._clear_network_outage_if_rest()
        if self.rest_poll_interval > self._base_rest_interval:
            self._relax_rest_interval(reason="endpoint_success")
        if self._consensus_failures > 0:
            self._consensus_failures -= 1
        if price is not None and consensus is not None:
            self._update_source_stats(name, price, consensus)

    def _record_endpoint_failure(self, name: str) -> None:
        self._endpoint_scores[name] = self._endpoint_scores.get(name, 0.0) - 2.0
        self._endpoint_failures[name] = self._endpoint_failures.get(name, 0) + 1
        health = self._endpoint_health.setdefault(name, EndpointHealth())
        backoff = health.register_failure()
        if name in self._endpoint_network_backoff_until:
            self._clear_endpoint_network_backoff(name)
        previous = self._endpoint_backoff_until.get(name, 0.0)
        self._endpoint_backoff_until[name] = max(previous, health.cooldown_until)
        self.metrics.feedback(
            "market_stream",
            severity=FeedbackSeverity.WARNING,
            label="endpoint_failure",
            details={
                "endpoint": name,
                "strikes": health.strikes,
                "backoff_sec": round(max(0.0, health.cooldown_until - time.time()), 2),
            },
        )
        if self._endpoint_failures[name] in (3, 10):
            log_message(
                "market-stream",
                f"endpoint {name} failing consensus check",
                severity="warning",
                details={"strikes": self._endpoint_failures[name], "backoff_sec": round(backoff, 2)},
            )

    def _prune_recent_prices(self, now: Optional[float] = None) -> None:
        if not self._recent_price_by_source:
            return
        now = now or time.time()
        expiry = now - self.consensus_window * 3
        for source, (_, ts) in list(self._recent_price_by_source.items()):
            if ts < expiry:
                self._recent_price_by_source.pop(source, None)
        while len(self._recent_price_by_source) > 64:
            oldest = min(self._recent_price_by_source.items(), key=lambda item: item[1][1])
            self._recent_price_by_source.pop(oldest[0], None)

    def _seed_recent_reference(self, price: Optional[float] = None) -> None:
        value = price or self.reference_price
        if not value or value <= 0:
            return
        self._recent_price_by_source["reference"] = (value, time.time())

    def _handle_price_rejection(self, price: float, tolerance: float) -> bool:
        now = time.time()
        self._price_rejections.append((price, now))
        window = [val for val, ts in self._price_rejections if now - ts <= self.consensus_window]
        if len(window) < self._rejection_confirmations:
            return False
        median_price = statistics.median(window)
        span = max(window) - min(window)
        rel_span = span / max(median_price, 1e-9)
        if rel_span > tolerance:
            return False
        self.reference_price = median_price
        self._update_price_stats(median_price)
        self._seed_recent_reference(median_price)
        self.metrics.feedback(
            "market_stream",
            severity=FeedbackSeverity.INFO,
            label="reference_recenter",
            details={"symbol": self.symbol, "price": median_price, "span": rel_span},
        )
        self._price_rejections.clear()
        return True

    def _augment_consensus_sources(self, *, missing: int, now: float) -> List[Tuple[str, float]]:
        if missing <= 0:
            return []
        augmented: List[Tuple[str, float]] = []
        reference = self.reference_price
        if reference and reference > 0:
            self._recent_price_by_source.setdefault("reference", (reference, now))
            augmented.append(("reference", reference))
        offline_hit = self._offline_snapshot()
        if offline_hit:
            alias, snapshot = offline_hit
            ts = snapshot.ts or now
            key = f"offline:{alias}"
            self._recent_price_by_source[key] = (snapshot.price, ts)
            augmented.append((key, snapshot.price))
        return augmented

    def _consensus_confidence_score(
        self,
        values: Sequence[float],
        median_price: float,
        tolerance: float,
        min_sources: int,
    ) -> float:
        if not values or median_price <= 0:
            return 0.0
        spread = max(values) - min(values)
        rel_spread = spread / max(median_price, 1e-9)
        tightness = max(0.0, 1.0 - min(1.0, rel_spread / max(tolerance, 1e-9)))
        sample_bonus = min(1.0, len(values) / max(1, min_sources))
        score = max(0.05, min(1.0, tightness * sample_bonus))
        return float(round(score, 4))

    def _is_synthetic_source(self, source: str) -> bool:
        return source == "reference" or source.startswith(("offline:", "snapshot:"))

    def _live_source_count(self, now: Optional[float] = None) -> int:
        now = now or time.time()
        count = 0
        for source, (_, ts) in self._recent_price_by_source.items():
            if now - ts > self.consensus_window:
                continue
            if self._is_synthetic_source(source):
                continue
            count += 1
        return count

    def _mark_consensus_accepted(self, confidence: float) -> None:
        self._last_consensus_ts = time.time()
        self._consensus_relax_until = 0.0
        self._consensus_failures = 0
        self._last_consensus_confidence = max(0.0, float(confidence))
        self._consensus_initialized = True

    def _single_source_override_allowed(self, confidence: float) -> bool:
        if confidence <= 0:
            return False
        min_confidence = 0.25
        if not self._consensus_initialized:
            return confidence >= min_confidence
        now = time.time()
        if now < self._consensus_relax_until:
            return confidence >= min_confidence
        if now - self._last_consensus_ts >= self.consensus_timeout:
            return confidence >= min_confidence
        return False

    def _accept_consensus_price(self, consensus: float, *, confidence: float, live_sources: int) -> bool:
        if self._validate_price(consensus):
            self._mark_consensus_accepted(confidence)
            return True
        if live_sources < 2:
            if not self._single_source_override_allowed(confidence):
                return False
            self.reference_price = consensus
            self._update_price_stats(consensus)
            self._seed_recent_reference(consensus)
            self._price_rejections.clear()
            self._mark_consensus_accepted(confidence)
            self.metrics.feedback(
                "market_stream",
                severity=FeedbackSeverity.WARNING,
                label="reference_override_single",
                details={
                    "symbol": self.symbol,
                    "price": consensus,
                    "confidence": confidence,
                    "sources": live_sources,
                },
            )
            log_message(
                "market-stream",
                "reference updated from single-source consensus",
                severity="warning",
                details={"symbol": self.symbol, "price": consensus, "sources": live_sources},
            )
            return True
        self.reference_price = consensus
        self._update_price_stats(consensus)
        self._seed_recent_reference(consensus)
        self._price_rejections.clear()
        self._mark_consensus_accepted(confidence)
        self.metrics.feedback(
            "market_stream",
            severity=FeedbackSeverity.INFO,
            label="reference_override",
            details={
                "symbol": self.symbol,
                "price": consensus,
                "confidence": confidence,
                "sources": live_sources,
            },
        )
        log_message(
            "market-stream",
            "reference updated from multi-source consensus",
            severity="info",
            details={"symbol": self.symbol, "price": consensus, "sources": live_sources},
        )
        return True

    def _confirm_consensus(self, name: str, price: float) -> Tuple[bool, bool, Optional[float], float]:
        now = time.time()
        self._prune_recent_prices(now)
        if price <= 0:
            self._recent_price_by_source.pop(name, None)
            return False, False, None, 0.0
        self._recent_price_by_source[name] = (price, now)

        adjusted_values: List[Tuple[str, float]] = []
        for source, (value, ts) in list(self._recent_price_by_source.items()):
            if now - ts > self.consensus_window or value <= 0:
                continue
            bias_ratio = self._source_bias.get(source, 0.0)
            adjusted = value / (1.0 + bias_ratio)
            adjusted_values.append((source, adjusted))

        if not adjusted_values:
            return False, True, None, 0.0

        live_values = [val for source, val in adjusted_values if not self._is_synthetic_source(source)]
        min_required = min(self.consensus_sources, max(1, len(live_values)))
        missing = max(0, self.consensus_sources - len(live_values))
        if missing > 0:
            augmented = self._augment_consensus_sources(missing=missing, now=now)
            for source, value in augmented:
                bias_ratio = self._source_bias.get(source, 0.0)
                adjusted = value / (1.0 + bias_ratio)
                adjusted_values.append((source, adjusted))
        if time.time() < self._consensus_relax_until:
            min_required = 1
        values_only = [val for _, val in adjusted_values]
        consensus_values = live_values if len(live_values) == 1 else values_only
        median_price = statistics.median(consensus_values)
        tolerance = self._dynamic_tolerance(median_price)

        price_bias = self._source_bias.get(name, 0.0)
        price_adjusted = price / (1.0 + price_bias)
        diff = abs(price_adjusted - median_price) / max(median_price, 1e-9)

        if len(live_values) < min_required:
            return False, True, median_price, 0.0

        if diff <= tolerance:
            confidence = self._consensus_confidence_score(consensus_values, median_price, tolerance, min_required)
            for source, (value, ts) in list(self._recent_price_by_source.items()):
                if now - ts <= self.consensus_window and value > 0:
                    self._update_source_stats(source, value, median_price)
            return True, False, median_price, confidence

        overdue = now - self._last_consensus_ts >= self.consensus_timeout
        if overdue and diff <= tolerance * 2:
            confidence = max(
                0.2,
                0.8
                * self._consensus_confidence_score(
                    consensus_values,
                    median_price,
                    tolerance * 2,
                    max(1, min_required),
                ),
            )
            for source, (value, ts) in list(self._recent_price_by_source.items()):
                if now - ts <= self.consensus_window and value > 0:
                    self._update_source_stats(source, value, median_price)
            self._endpoint_scores[name] -= 0.5
            return True, False, median_price, confidence

        return False, False, median_price, 0.0

    def _seed_reference_from_cache(self, *, allow_network: bool) -> None:
        if self.reference_price:
            self.reference_price = max(self.reference_price, 1e-9)
            return
        snapshot_price = self._load_snapshot_reference(allow_network=allow_network)
        if snapshot_price:
            self.reference_price = snapshot_price
            self._seed_recent_reference(snapshot_price)
            log_message(
                "market-stream",
                "using cached snapshot reference",
                details={"symbol": self.symbol, "price": self.reference_price},
            )
            return
        if self._historical_reference:
            self.reference_price = self._historical_reference
            self._seed_recent_reference(self.reference_price)
            log_message(
                "market-stream",
                "using historical reference",
                details={"symbol": self.symbol, "price": self.reference_price},
            )
            return
        if allow_network:
            log_message("market-stream", "unable to establish reference price; will retry", severity="warning")

    async def _refresh_reference_price(self) -> None:
        if self._http_session is None:
            return
        if self._offline_only:
            self._seed_reference_from_cache(allow_network=False)
            return
        if self._rest_outage_active() or self._network_outage_blocks_rest():
            self._seed_reference_from_cache(allow_network=False)
            return
        base, quote = self._rest_base, self._rest_quote
        total_attempted = 0
        total_network_errors = 0
        non_network_response = False
        outage_reason: Optional[str] = None
        outage_endpoint: Optional[str] = None
        now = time.time()
        for endpoint in self._ranked_endpoints():
            if self._endpoint_backoff_until.get(endpoint.name, 0.0) > now:
                continue
            if self._endpoint_network_backoff_until.get(endpoint.name, 0.0) > now:
                continue
            result = await self._fetch_rest_price(endpoint, base, quote)
            if result.error == "unavailable":
                continue
            if result.error == "local_stall":
                # See the identical guard in the batched poller above: a
                # blocked loop is not a verdict on the endpoint, and letting
                # it reach `outage_detected` blocks REST for 426s.
                continue
            total_attempted += 1
            if result.error in {"dns", "network", "timeout"}:
                total_network_errors += 1
                self._record_endpoint_network_failure(endpoint.name, reason=result.error)
                if outage_reason is None or result.error == "dns":
                    outage_reason = result.error
                    outage_endpoint = endpoint.name
                continue
            if result.error == "rate_limited_local":
                continue
            self._clear_endpoint_network_backoff(endpoint.name)
            non_network_response = True
            if result.error:
                self._record_endpoint_failure(endpoint.name)
                self._clear_network_outage_if_rest()
                continue
            price = result.price
            if not price or price <= 0:
                self._record_endpoint_failure(endpoint.name)
                continue
            accepted, pending, consensus, confidence = self._confirm_consensus(endpoint.name, price)
            if pending:
                continue
            if not accepted or consensus is None:
                self._record_endpoint_failure(endpoint.name)
                continue
            live_sources = self._live_source_count()
            if not self._accept_consensus_price(
                consensus,
                confidence=confidence,
                live_sources=live_sources,
            ):
                self._record_endpoint_failure(endpoint.name)
                continue
            self._record_endpoint_success(endpoint.name, price=price, consensus=consensus)
            self._update_price_stats(consensus)
            self.reference_price = consensus
            self._seed_recent_reference(consensus)
            self._last_consensus_confidence = confidence
            log_message(
                "market-stream",
                f"reference price from {endpoint.name}",
                details={"price": consensus, "symbol": self.symbol},
            )
            return
        outage_detected = total_attempted > 0 and total_network_errors == total_attempted
        if outage_detected:
            self._register_rest_outage(reason=outage_reason or "network", endpoint=outage_endpoint)
            self._register_network_outage(
                reason=outage_reason or "network",
                endpoint=outage_endpoint,
                source="rest",
                emit_log=False,
            )
        elif non_network_response:
            self._clear_network_outage_if_rest()
        if self.reference_price is None:
            self._seed_reference_from_cache(allow_network=True)
        else:
            self.reference_price = max(self.reference_price, 1e-9)

    async def _fetch_rest_price(self, endpoint: Endpoint, base: str, quote: str) -> RestFetchResult:
        if self._http_session is None or not endpoint.rest_template:
            return RestFetchResult(None, "unavailable")
        url = _render_rest(endpoint, base, quote)
        if not url:
            return RestFetchResult(None, "unavailable")
        headers = endpoint.headers or {}
        host = endpoint.name
        try:
            host = url.split("/")[2]
        except Exception:
            host = endpoint.name
        # Started here rather than at stream construction so it lives on the
        # loop that actually runs the fetches, and so a stream built off-loop
        # (tests, offline replay) simply never starts one.
        lag_monitor = _loop_lag_monitor()
        started = time.monotonic()
        try:
            try:
                # APIRateLimiter.acquire() waits with time.sleep(), so calling
                # it inline blocked the event loop that every market stream
                # shares -- and it runs on EVERY rest fetch. With ~30 streams
                # now pointed at the same on-chain host, they serialised on a
                # blocking sleep behind a 1-request-per-second budget. The
                # symptom was writes landing in clusters that shared a
                # timestamp to a tenth of a second, then nothing for minutes.
                #
                # Moving that sleep to asyncio.to_thread() unblocked the loop
                # but moved the jam one layer down: to_thread runs on the
                # loop's DEFAULT executor, and aiohttp (no aiodns installed
                # here) resolves every hostname through loop.getaddrinfo() on
                # that same pool -- 10 threads on this 6-CPU box. Every REST
                # fetch parked a thread for up to 5s before it issued a
                # request, so DNS for the other streams queued behind those
                # sleeps and the 10s request timeout expired before the
                # request was ever sent.
                #
                # It reads as a dead upstream and is not one. Measured
                # 2026-09-01, 6h of production: 1736 dexscreener + 1732
                # geckoterminal "timeouts" while both hosts answered a direct
                # probe in 20-100ms, 12 requests at a time. Reproduced against
                # a LOCAL server answering in microseconds: 32 streams, 10s
                # timeout -> 10 timed out with the threaded wait, 0 with the
                # awaited one (worst request 0.31s).
                #
                # So the wait is awaited: same budget, same timeout, no thread.
                await self.rate_limiter.acquire_async(host, tokens=1.0, timeout=5.0)
            except TimeoutError:
                log_message(
                    "market-stream",
                    f"rate limiter blocked REST call to {host}",
                    severity="warning",
                )
                return RestFetchResult(None, "rate_limited_local")
            async with self._http_session.get(
                url, timeout=REST_FETCH_TIMEOUT, headers=headers
            ) as resp:
                if resp.status != 200:
                    error = "rate_limited" if resp.status in {418, 429, 451} else "http_error"
                    return RestFetchResult(None, error, status=resp.status)
                data = await resp.json()
        except (asyncio.TimeoutError, TimeoutError):
            # Ask whether OUR loop was blocked for a meaningful share of the
            # budget before blaming the endpoint. See _EventLoopLagMonitor: a
            # blocked loop times out healthy hosts, and charging that to them
            # escalates to a 426s block_rest on an upstream answering in 100ms.
            if lag_monitor is not None:
                lag = lag_monitor.max_lag_since(started)
                if lag >= LOOP_STALL_FRACTION * REST_FETCH_TIMEOUT:
                    log_message(
                        "market-stream",
                        f"REST timeout on {host} while our event loop was blocked "
                        f"{lag:.1f}s of a {REST_FETCH_TIMEOUT:.0f}s budget; "
                        f"not charging the endpoint",
                        details={
                            "endpoint": endpoint.name,
                            "symbol": self.symbol,
                            "loop_lag_sec": round(lag, 3),
                        },
                        severity="warning",
                    )
                    return RestFetchResult(None, "local_stall")
            return RestFetchResult(None, "timeout")
        except (aiohttp.ClientConnectorError, aiohttp.ClientConnectionError, aiohttp.ClientOSError, OSError) as exc:
            return RestFetchResult(None, "dns" if _is_dns_error(exc) else "network")
        except Exception:
            return RestFetchResult(None, "exception")
        price = _extract_rest_price(endpoint.name, data, base, quote, self.chain)
        if not price or price <= 0:
            return RestFetchResult(None, "invalid")
        normalized = self._normalize_live_price(price)
        if normalized <= 0:
            return RestFetchResult(None, "invalid")
        return RestFetchResult(normalized)

    def _select_next_endpoint(self) -> None:
        if not self.endpoints:
            return
        base, quote = self._rest_base, self._rest_quote
        now = time.time()
        candidates = self._ranked_endpoints()
        for ep in candidates:
            if self._endpoint_backoff_until.get(ep.name, 0.0) > now:
                continue
            if self._domain_outage_active(self._endpoint_ws_domain(ep), now):
                continue
            ws_url = _render_ws(ep, base, quote)
            if ws_url:
                self.url = ws_url
                self.subscribe_template = ep.subscribe_template
                self.current_endpoint = ep.name
                log_message("market-stream", f"using {ep.name} endpoint", details={"url": self.url})
                self._ws_warning_logged = False
                return
        self.url = None
        self.current_endpoint = "unavailable"
        self._warn_websocket_unavailable()

    def _warn_websocket_unavailable(self) -> None:
        if self._ws_warning_logged:
            return
        if self._ws_disabled_reason == "config":
            message = "websocket disabled by config; using REST consensus fallback"
        elif self._ws_disabled_reason == "template":
            message = "websocket disabled (no subscribe template); using REST consensus fallback"
        else:
            message = "websocket URL unavailable; using REST consensus fallback"
        self._debug(
            "ws_unavailable",
            extra={
                "template": bool(self._template),
                "subscribe": bool(self.subscribe_template),
                "url_set": bool(self.url),
                "wss_env": os.getenv("BASE_WSS_URL") or os.getenv("GLOBAL_WSS_URL"),
                "ws_disabled": self._ws_disabled,
                "ws_disabled_reason": self._ws_disabled_reason,
            },
        )
        log_message(
            "market-stream",
            message,
            severity="warning",
            details={
                "symbol": self.symbol,
                "chain": self.chain,
                "template": bool(self._template),
                "subscribe_template": bool(self.subscribe_template),
                "url_set": bool(self.url),
                "wss_env": os.getenv("BASE_WSS_URL") or os.getenv("GLOBAL_WSS_URL"),
                "ws_disabled": self._ws_disabled,
                "ws_disabled_reason": self._ws_disabled_reason,
            },
        )
        self._ws_warning_logged = True

    def _load_historical_reference(self) -> Optional[float]:
        symbol_upper = self.symbol.upper()
        roots = [
            Path(os.getenv("HISTORICAL_DATA_DIR", "data/historical_ohlcv")),
            Path(os.getenv("HISTORICAL_DATA_ROOT", "data/historical_ohlcv")),
        ]
        for root in roots:
            if not root.exists():
                continue
            try:
                candidates = list(root.glob(f"*_{symbol_upper}.json"))
                if not candidates:
                    candidates = list(root.rglob(f"*_{symbol_upper}.json"))
            except Exception:
                candidates = []
            for json_file in candidates:
                try:
                    with json_file.open("r", encoding="utf-8") as handle:
                        rows = json.load(handle)
                except Exception:
                    continue
                if not isinstance(rows, list) or not rows:
                    continue
                tail = rows[-min(len(rows), 96) :]
                prices: List[float] = []
                for entry in tail[-16:]:
                    try:
                        price = float(entry.get("close") or entry.get("price") or 0.0)
                    except Exception:
                        price = 0.0
                    if price > 0:
                        prices.append(price)
                if prices:
                    return self._normalize_reference_value(float(statistics.fmean(prices)))
        return None

    def _load_snapshot_reference(self, *, allow_network: bool = True) -> Optional[float]:
        snapshot_path = Path(os.getenv("LOCAL_MARKET_CACHE", "data/market_snapshots.json")).expanduser()
        symbol_upper = self.symbol.upper()
        if "-" in symbol_upper or "/" in symbol_upper:
            candidates = {
                label.upper().replace("/", "-")
                for label in _pair_symbol_variants(self.symbol)
                if label
            }
        else:
            candidates = {symbol_upper}
        if not snapshot_path.exists():
            return self._prime_reference_from_local_market()
        try:
            payload = json.loads(snapshot_path.read_text(encoding="utf-8"))
        except Exception:
            return None
        records = payload.get("data") or []
        token_prices: Dict[str, float] = {}

        def _snapshot_token_price(token: str) -> Optional[float]:
            token_u = token.upper()
            stable_price = _STABLE_TOKEN_PRICE.get(token_u)
            if stable_price is not None:
                return float(stable_price)
            for alias in _token_synonyms(token_u):
                value = token_prices.get(alias)
                if value:
                    return value
            return None
        for entry in records:
            try:
                entry_symbol = str(entry.get("symbol") or "").upper().replace("/", "-")
            except Exception:
                continue
            if entry_symbol not in candidates:
                price = entry.get("price_usd") or entry.get("priceUsd") or entry.get("price")
                try:
                    value = float(price)
                except (TypeError, ValueError):
                    continue
                if value <= 0:
                    continue
                if "-" not in entry_symbol:
                    token_prices.setdefault(entry_symbol, value)
                continue
            price = entry.get("price_usd") or entry.get("priceUsd") or entry.get("price")
            try:
                value = float(price)
            except (TypeError, ValueError):
                continue
            if value > 0:
                if "-" not in entry_symbol:
                    token_prices.setdefault(entry_symbol, value)
                return self._normalize_reference_value(value)
        if "-" in symbol_upper or "/" in symbol_upper:
            base, quote = _split_symbol(self.symbol)
            base_price = _snapshot_token_price(base)
            quote_price = _snapshot_token_price(quote)
            if base_price and quote_price:
                return self._normalize_reference_value(base_price / quote_price)
        if self._offline_enabled and self._offline_store:
            if "-" in symbol_upper or "/" in symbol_upper:
                offline_pair = self._offline_pair_snapshot()
                if offline_pair:
                    return self._normalize_reference_value(offline_pair[1].price)
            else:
                offline_token = self._offline_token_snapshot(symbol_upper)
                if offline_token:
                    token_price = _safe_float(getattr(offline_token, "price", 0.0))
                    if token_price > 0:
                        return self._normalize_reference_value(token_price)
        if allow_network:
            return self._prime_reference_from_local_market()
        return None

    def _prime_reference_from_local_market(self) -> Optional[float]:
        if getattr(self, "_snapshot_seed_attempted", False):
            return None
        self._snapshot_seed_attempted = True
        try:
            from services.public_api_clients import aggregate_market_data
        except Exception:
            return None
        try:
            snapshots = aggregate_market_data(symbols=[self.symbol], top_n=5)
        except Exception as exc:
            log_message(
                "market-stream",
                "snapshot seed failed",
                severity="warning",
                details={"symbol": self.symbol, "error": str(exc)},
            )
            return None
        symbol_upper = self.symbol.upper()
        for snap in snapshots:
            if getattr(snap, "symbol", "").upper() != symbol_upper:
                continue
            try:
                value = float(getattr(snap, "price_usd", 0.0))
            except Exception:
                value = 0.0
            if value <= 0:
                continue
            value = self._normalize_reference_value(value)
            log_message(
                "market-stream",
                "seeded reference from cached market data",
                severity="info",
                details={"symbol": self.symbol, "price": value},
            )
            return value
        return None

    async def _refresh_market_snapshots(self) -> None:
        if self._offline_only:
            return
        if time.time() - self._last_snapshot_refresh < 60.0:
            return
        self._last_snapshot_refresh = time.time()
        try:
            from services.public_api_clients import aggregate_market_data
        except Exception:
            return
        symbol = self.symbol
        try:
            snapshots = await asyncio.to_thread(aggregate_market_data, symbols=[symbol], top_n=3)
        except Exception:
            return
        symbol_upper = symbol.upper()
        now = time.time()
        for snap in snapshots:
            if getattr(snap, "symbol", "").upper() != symbol_upper:
                continue
            try:
                value = float(getattr(snap, "price_usd", 0.0))
            except Exception:
                value = 0.0
            if value <= 0:
                continue
            value = self._normalize_reference_value(value)
            self._recent_price_by_source[f"snapshot:{snap.source}"] = (value, now)
            if not self.reference_price:
                self.reference_price = value
        return
def _split_symbol(symbol: str) -> Tuple[str, str]:
    if "-" in symbol:
        base, quote = symbol.split("-", 1)
    elif "/" in symbol:
        base, quote = symbol.split("/", 1)
    else:
        base = symbol[:-3]
        quote = symbol[-3:]
    base = TOKEN_NORMALIZATION.get(base.upper(), base.upper())
    quote = TOKEN_NORMALIZATION.get(quote.upper(), quote.upper())
    return base, quote


#: Per-venue spot symbol universes, fetched once per process. A venue maps to
#: ``None`` until a successful fetch; an empty result is never cached, so a
#: failed probe retries rather than permanently disabling the venue.
_VENUE_SYMBOLS: Dict[str, Optional[Set[str]]] = {}
_VENUE_SYMBOLS_LOCK = threading.Lock()

#: When a venue's symbol-list probe fails, do not retry before this time.
#: Without it a venue that consistently refuses us (bybit 403s from this host)
#: is re-probed on every single call, which turns an in-process check into a
#: network round trip and defeats the point of the check being cheap.
_VENUE_PROBE_RETRY_AT: Dict[str, float] = {}
_VENUE_PROBE_BACKOFF = max(60.0, float(os.getenv("VENUE_PROBE_BACKOFF_SEC", "900")))


def _fetch_venue_symbols(venue: str) -> Optional[Set[str]]:
    """Fetch a venue's spot symbol list, or None if it cannot be determined."""
    import urllib.request

    sources = {
        # (url, how to pull the symbol strings out of the payload)
        "mexc": (
            "https://api.mexc.com/api/v3/exchangeInfo",
            lambda d: [i.get("symbol") for i in (d.get("symbols") or [])],
        ),
        "okx": (
            "https://www.okx.com/api/v5/public/instruments?instType=SPOT",
            lambda d: [
                str(i.get("instId", "")).replace("-", "")
                for i in (d.get("data") or [])
            ],
        ),
        "kucoin": (
            "https://api.kucoin.com/api/v2/symbols",
            lambda d: [
                str(i.get("symbol", "")).replace("-", "")
                for i in (d.get("data") or [])
            ],
        ),
        "bybit": (
            "https://api.bybit.com/v5/market/instruments-info?category=spot",
            lambda d: [
                i.get("symbol") for i in ((d.get("result") or {}).get("list") or [])
            ],
        ),
    }
    if venue not in sources:
        return None
    url, extract = sources[venue]
    req = urllib.request.Request(
        url, headers={"User-Agent": "Mozilla/5.0 (compatible; R3V3N1R/1.0)"}
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    symbols = {str(s).upper() for s in extract(payload) if s}
    symbols.discard("")
    return symbols or None


def _venue_lists(venue: str, base: str, quote: str) -> bool:
    """Does `venue` actually list this pair?

    Without this check every Base-chain token was handed a centralised-exchange
    websocket. The socket connects, the subscription is accepted, and no data
    ever arrives because the venue has never heard of the symbol -- so the
    stream looks perfectly healthy while holding a frozen seed price forever,
    and never rotates to the REST fallbacks where the on-chain sources live.
    82 of 94 streamed symbols were in this state.

    It matters that this is checked per venue rather than for MEXC alone:
    okx, kucoin and bybit were all gated only on the *quote* asset, so each
    would happily render a socket for a token it does not carry.

    Fails OPEN on any network or parse error -- a probe failure must never cost
    us a feed that would otherwise work. It returns False only when the venue
    has told us its symbol list and this pair is genuinely absent from it.
    """
    if os.getenv("VENUE_LISTING_CHECK", "1").strip().lower() in {"0", "false", "no", "off"}:
        return True

    symbols = _VENUE_SYMBOLS.get(venue)
    if symbols is None:
        with _VENUE_SYMBOLS_LOCK:
            symbols = _VENUE_SYMBOLS.get(venue)
            if symbols is None:
                # A venue that is refusing us (bybit answers 403 from this
                # host) would otherwise be re-probed on *every* call, turning
                # a cheap local check into a network round trip. Back off
                # instead: still fail open, but stop asking for a while.
                if time.time() < _VENUE_PROBE_RETRY_AT.get(venue, 0.0):
                    return True
                try:
                    fetched = _fetch_venue_symbols(venue)
                except Exception as exc:
                    _VENUE_PROBE_RETRY_AT[venue] = time.time() + _VENUE_PROBE_BACKOFF
                    log_message(
                        "market-stream",
                        f"could not fetch {venue} symbol list ({exc}); allowing "
                        f"{venue} endpoints unchecked for "
                        f"{_VENUE_PROBE_BACKOFF / 60:.0f} min",
                        severity="warning",
                    )
                    return True
                if not fetched:
                    _VENUE_PROBE_RETRY_AT[venue] = time.time() + _VENUE_PROBE_BACKOFF
                    return True
                _VENUE_SYMBOLS[venue] = fetched
                symbols = fetched
                log_message(
                    "market-stream",
                    f"{venue} lists {len(fetched)} spot symbols; pairs absent "
                    "from it will use REST/on-chain sources instead",
                )
    if not symbols:
        return True
    return f"{base.upper()}{quote.upper()}" in symbols


def _mexc_lists(base: str, quote: str) -> bool:
    """Backwards-compatible shim for the MEXC-specific check."""
    return _venue_lists("mexc", base, quote)


def has_price_endpoints(symbol: str) -> bool:
    """Can this pair be priced at all, without constructing a stream?

    ``trading/selector.py`` asks this for every candidate pair on every
    selection pass. It used to answer by building a full ``MarketDataStream``
    and throwing it away -- which allocates a MetricsCollector, a 360-slot
    price deque, endpoint health tables, runs endpoint selection and writes a
    debug log line, all to read one boolean. At the observed rate of roughly
    25 constructions a minute the production process climbed to 77 threads and
    871MB while starting almost no streams, which is what actually starved the
    real streams of samples once the feed itself was fixed.

    ``_build_endpoints`` only reads ``_rest_base``/``_rest_quote``, so this
    supplies exactly those and reuses the identical logic -- no drift between
    what the check believes and what a real stream would build.
    """
    try:
        rest_base, rest_quote = _split_symbol(symbol)
        base, quote, _inverted = _preferred_market_pair(rest_base, rest_quote)

        shim = _EndpointProbe(base, quote)
        return bool(MarketDataStream._build_endpoints(shim))
    except Exception:
        # Unknown means "do not exclude": the caller falls back to its own
        # historical-data check rather than dropping the pair outright.
        return True


class _EndpointProbe:
    """Minimal stand-in exposing only what ``_build_endpoints`` reads."""

    __slots__ = ("_rest_base", "_rest_quote")

    def __init__(self, base: str, quote: str) -> None:
        self._rest_base = base
        self._rest_quote = quote


def _binance_symbol(base: str, quote: str) -> Optional[str]:
    quote_map = {"USD": "USDT", "USDC": "USDC", "USDT": "USDT", "BUSD": "BUSD"}
    mapped_quote = quote_map.get(quote, quote)
    if mapped_quote not in {"USDT", "USDC", "BUSD", "BTC", "ETH", "BNB"}:
        return None
    token_map = {"ETH": "ETH", "BTC": "BTC", "BNB": "BNB", "MOG": "MOG"}
    mapped_base = token_map.get(base, base)
    symbol = f"{mapped_base}{mapped_quote}".lower()
    return symbol


def _to_coinbase(token: str) -> Optional[str]:
    mapping = {
        "ETH": "ETH", "BTC": "BTC", "USDT": "USDT", "USDC": "USDC",
        "DAI": "DAI", "LINK": "LINK", "SHIB": "SHIB", "UNI": "UNI",
        "AAVE": "AAVE", "COMP": "COMP", "MKR": "MKR", "SNX": "SNX",
        "SUSHI": "SUSHI", "CRV": "CRV", "LDO": "LDO", "DOGE": "DOGE",
        "SOL": "SOL", "AVAX": "AVAX", "ARB": "ARB", "OP": "OP",
        "PEPE": "PEPE", "MATIC": "MATIC", "RPL": "RPL", "CBBTC": "CBBTC",
    }
    return mapping.get(token)


def _to_coinbase_quote(token: str) -> Optional[str]:
    mapping = {
        "USD": "USD", "USDT": "USDT", "USDC": "USDC", "EUR": "EUR",
    }
    return mapping.get(token)


def _render_rest(endpoint: Endpoint, base: str, quote: str) -> Optional[str]:
    if endpoint.name == "binance":
        symbol = _binance_symbol(base, quote)
        if not symbol:
            return None
        return endpoint.rest_template.format(symbol_upper=symbol.upper(), symbol=symbol)
    if endpoint.name == "coinbase":
        base_cb = _to_coinbase(base)
        quote_cb = _to_coinbase_quote(quote)
        if not base_cb or not quote_cb:
            return None
        return endpoint.rest_template
    if endpoint.name == "coingecko":
        return endpoint.rest_template
    if endpoint.name in {"bitstamp", "mexc", "dexscreener"}:
        return endpoint.rest_template
    if endpoint.name == "okx":
        return endpoint.rest_template
    if endpoint.name == "kucoin":
        return endpoint.rest_template
    if endpoint.name in ("kraken", "bybit", "geckoterminal"):
        return endpoint.rest_template
    return endpoint.rest_template


def _render_ws(endpoint: Endpoint, base: str, quote: str) -> Optional[str]:
    if not endpoint.ws_template:
        return None
    if endpoint.name == "binance":
        symbol = _binance_symbol(base, quote)
        return endpoint.ws_template.format(symbol=symbol) if symbol else None
    if endpoint.name == "coinbase":
        return endpoint.ws_template
    if endpoint.name == "coingecko":
        return None
    if endpoint.name in ("kraken", "bybit"):
        return endpoint.ws_template
    return endpoint.ws_template


def _deepest_pool_with_consensus(
    candidates: Sequence[Tuple[float, float]],
    *,
    label: str,
    source: str,
) -> Optional[float]:
    """Pick the deepest pool, then make its peers vote on whether to believe it.

    Both on-chain sources return many pools for one pair, and neither orders
    them by anything trustworthy. Two independent things go wrong if you just
    take one:

    * **Position is not depth.** GeckoTerminal's search for ARB/USDC on base
      returns ``ARBME / USDC`` first -- a pool holding **$0.75** -- ahead of
      pools with $55 and $3,411. Taking ``data[0]`` published that $0.75 pool
      as the price of ARB.
    * **Depth is self-reported.** A pancakeswap pool claimed $117M of
      liquidity on cbXRP/USDC at 0.001177 while three other DEXes quoted 1.41,
      a 1,200x error handed straight to the trade path.

    So: rank by liquidity, then require the winner to land within an order of
    magnitude of its peers' median, and fall back to that median when it does
    not. One pool cannot outvote the market by claiming to be the biggest, and
    it cannot win by being listed first.
    """
    ranked = [(price, liq) for price, liq in candidates if price > 0]
    if not ranked:
        return None
    best_ratio = max(ranked, key=lambda row: row[1])[0]
    if len(ranked) >= 3:
        ordered = sorted(price for price, _liq in ranked)
        median = ordered[len(ordered) // 2]
        if median > 0 and not (0.1 <= best_ratio / median <= 10.0):
            log_message(
                "market-stream",
                f"{source} {label}: deepest pool quoted {best_ratio:.8g} "
                f"against a peer median of {median:.8g}; using the median",
                severity="warning",
            )
            best_ratio = median
    return float(best_ratio) if best_ratio > 0 else None


def _gecko_pool_symbols(name: str) -> Tuple[str, str]:
    """Base and quote ticker out of a GeckoTerminal pool name.

    Pool names look like ``"ARBME / USDC 1%"`` or ``"SpaceX / USDC 50.1%"`` --
    the fee tier trails the quote and has to come off, or nothing ever matches.
    Returns ``("", "")`` when the name is not in that shape, which the caller
    treats as unverifiable and therefore unusable.
    """
    parts = [part.strip() for part in str(name or "").split("/")]
    if len(parts) < 2:
        return "", ""
    base_sym = parts[0].split()[0].upper() if parts[0].split() else ""
    quote_sym = parts[1].split()[0].upper() if parts[1].split() else ""
    return base_sym, quote_sym


def _extract_rest_price(
    name: str,
    payload: Dict[str, Any],
    base: str,
    quote: str,
    chain: str = "",
) -> Optional[float]:
    try:
        if name == "binance":
            price = float(payload.get("lastPrice") or payload.get("weightedAvgPrice") or 0)
            return price if price > 0 else None
        if name == "coinbase":
            price = float(payload.get("price") or payload.get("ask") or 0)
            return price if price > 0 else None
        if name == "coingecko":
            cg_id = COINGECKO_IDS.get(base)
            if not cg_id:
                return None
            vs = quote.lower()
            return float(payload.get(cg_id, {}).get(vs) or 0)
        if name == "bitstamp":
            price = float(payload.get("last") or payload.get("ask") or 0)
            return price if price > 0 else None
        if name == "okx":
            items = payload.get("data") or []
            if items:
                price = float(items[0].get("last", 0) or items[0].get("lastSz", 0))
                return price if price > 0 else None
            return None
        if name == "kucoin":
            data = payload.get("data") or {}
            price = float(data.get("price") or data.get("bestAsk") or 0)
            return price if price > 0 else None
        if name == "kraken":
            result = payload.get("result")
            if isinstance(result, dict):
                for _pair_key, info in result.items():
                    last_trade = info.get("c") or info.get("a")
                    if isinstance(last_trade, list) and last_trade:
                        price = float(last_trade[0])
                        return price if price > 0 else None
            return None
        if name == "bybit":
            result = payload.get("result")
            if isinstance(result, dict):
                items = result.get("list") or []
                if items:
                    price = float(items[0].get("lastPrice") or items[0].get("ask1Price") or 0)
                    return price if price > 0 else None
            return None
        if name == "geckoterminal":
            # This branch used to be ``data[0]`` and nothing else: no check
            # that the pool was even the right token, no liquidity ranking,
            # no peer consensus -- all three of which the dexscreener branch
            # below already did. Measured 2026-09-02 against the live API:
            #
            #   ARB/USDC on base   -> data[0] is "ARBME / USDC 1%",  $0.75
            #                         reserve, quoted 5.33391272621165e-07
            #   SPACEX/USDC        -> data[0] is one of 20 pools spanning
            #                         4.0e-9 to 4.1e-7 (a 100x range)
            #
            # That first number is exactly what market_stream held for
            # ARB-USDC, unchanged, for seven days: a token called ARBME,
            # published as ARB, out of a pool holding seventy-five cents,
            # stamped consensus_confidence 1.0. ARB has no base pool worth
            # trading -- dexscreener returns 30 ARB pairs and zero on base --
            # so the honest answer here is no price at all.
            #
            # Seven of the twenty symbols with enough ticks to score were
            # frozen this way, which is 18.75% of money_button's declines and
            # every symbol the swap guard now refuses as feed_frozen.
            data = payload.get("data") or []
            if not isinstance(data, list) or not data:
                return None
            base_synonyms = _token_synonyms(base)
            quote_synonyms = _token_synonyms(quote)
            candidates: List[Tuple[float, float]] = []
            for pool in data:
                attrs = (pool or {}).get("attributes") or {}
                pool_base, pool_quote = _gecko_pool_symbols(attrs.get("name"))
                # An unverifiable pool is not a cheap price, it is a different
                # asset. ARBME is not ARB.
                if pool_base not in base_synonyms or pool_quote not in quote_synonyms:
                    continue
                price = _safe_float(attrs.get("base_token_price_usd"))
                if price <= 0:
                    price = _safe_float(attrs.get("base_token_price_native_currency"))
                if price > 0:
                    candidates.append((price, _safe_float(attrs.get("reserve_in_usd"))))
            return _deepest_pool_with_consensus(
                candidates, label=f"{base}/{quote}", source="geckoterminal"
            )
        if name == "mexc":
            price = float(payload.get("price") or 0)
            return price if price > 0 else None
        if name == "dexscreener":
            pairs = payload.get("pairs") or []
            candidates: List[Tuple[float, float]] = []   # (price, liquidity_usd)
            base_synonyms = _token_synonyms(base)
            quote_synonyms = _token_synonyms(quote)
            stable_quotes = {"USDT", "USDC", "BUSD", "USD"}
            # The SAME ticker trades on many chains at completely different
            # prices, and the search endpoint returns all of them. Selecting by
            # liquidity alone therefore imports another chain's price:
            #
            #   MAMO/USDC on solana = 0.1723 with $171M liquidity
            #   MAMO/USDC on base   = 0.0103 with $363K liquidity
            #
            # Base is what this bot trades, but Solana always won on depth. The
            # feed then alternated between 0.0103 and 0.1723 (a 16x error) and
            # AERO between 0.5138 and 1.14, which is what made every ATF signal
            # fail corroboration -- 100% of live candidates refused, so no
            # position could open at all.
            wanted_chain = str(chain or "").strip().lower()
            for pair in pairs:
                if wanted_chain:
                    pair_chain = str(pair.get("chainId") or "").strip().lower()
                    if pair_chain and pair_chain != wanted_chain:
                        continue
                base_info = pair.get("baseToken") or {}
                quote_info = pair.get("quoteToken") or {}
                base_symbol = str(base_info.get("symbol") or "").upper()
                quote_symbol = str(quote_info.get("symbol") or "").upper()
                if base_symbol not in base_synonyms or quote_symbol not in quote_synonyms:
                    continue
                ratio = pair.get("priceNative")
                if quote in stable_quotes:
                    usd_price = _safe_float(pair.get("priceUsd"))
                    if usd_price > 0:
                        ratio = usd_price
                if ratio is None:
                    base_usd = _safe_float(pair.get("priceUsd"))
                    quote_liq = _safe_float(pair.get("liquidity", {}).get("quote"))
                    base_liq = _safe_float(pair.get("liquidity", {}).get("base"))
                    if base_usd > 0 and quote_liq > 0 and base_liq > 0:
                        ratio = base_liq / max(quote_liq, 1e-12)
                ratio_val = _safe_float(ratio)
                liquidity_usd = _safe_float(pair.get("liquidity", {}).get("usd"))
                if ratio_val > 0:
                    candidates.append((ratio_val, liquidity_usd))

            # Rank by depth, then let the peers vote. Shared with the
            # geckoterminal branch above: the two sources had drifted into
            # different rules for the same question, and the one without the
            # rules is the one that froze the feed.
            return _deepest_pool_with_consensus(
                candidates, label=f"{base}/{quote}", source="dexscreener"
            )
    except Exception:
        return None
    return None
