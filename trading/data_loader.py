from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import time
from collections import deque, OrderedDict
import random
import math
import socket
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Set

import numpy as np
import pandas as pd
import requests
from requests import exceptions as req_exc
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime
from datetime import datetime, timezone

from trading.constants import PRIMARY_CHAIN, top_pairs
from services.logging_utils import log_message
from services.offline_market import OfflinePriceStore
from trading.advanced_algorithms import ENGINE as ADV_ENGINE, feature_names as advanced_feature_names
from services.system_profile import SystemProfile

HORIZON_WINDOWS_SEC: Tuple[int, ...] = (
    5 * 60,
    15 * 60,
    30 * 60,
    60 * 60,
    3 * 60 * 60,
    6 * 60 * 60,
    12 * 60 * 60,
    24 * 60 * 60,
    3 * 24 * 60 * 60,
    5 * 24 * 60 * 60,
    7 * 24 * 60 * 60,
    30 * 24 * 60 * 60,
    90 * 24 * 60 * 60,
    180 * 24 * 60 * 60,
)

#: The exact values ``trading/bot.py::_prepare_inputs`` feeds to
#: ``gas_fee_input`` and ``tax_rate_input`` on every live tick. They are
#: fractions of notional, and their sum -- 0.0065 -- is the measured round
#: trip that ``services/strategy_edge_gate.py`` tests against.
#:
#: Training MUST feed the model the same two numbers it will be served. When
#: it did not, ``net_margin`` was trained as ``mu - 0.4977`` (median) and
#: served as ``price_mu - 0.0065``; see the comment where they are used.
_LIVE_GAS_FEE_INPUT = 0.0015
_LIVE_TAX_RATE_INPUT = 0.005

#: How far a single quote may sit from the window's own median, in log space,
#: before it is treated as a foreign row rather than as a market move.
#:
#: log(2.5) ~= 0.916, so a bar 2.5x above or below the median of its own 60-bar
#: window is repaired. Real intra-window moves on this feed do not come close:
#: measured 2026-09-10 over the last 60 ticks of the six busiest symbols, the
#: full log-return SPAN of a window was 0.0162 (ETH-USDT) to 0.0632 (DRB-USDC)
#: -- fourteen times inside this bound at the widest.
_WINDOW_FOREIGN_ROW_LOG_TOLERANCE = 0.916


def sanitize_model_price_window(
    prices: "Sequence[float]",
    *,
    tolerance: float = _WINDOW_FOREIGN_ROW_LOG_TOLERANCE,
) -> "Tuple[List[float], int]":
    """Repair rows that are not a price of the same asset as the rest.

    ONE FOREIGN ROW IN SIXTY SATURATES THE MODEL, AND THAT IS THE -1.2.

    ``model_definition.PriceVolScaleNorm`` makes the price channel scale-free
    (``log(p_t / p_0)``), and it works: probed 2026-09-10 against the deployed
    ``models/active_model.keras``, a clean 60-bar window at price level 1e-4
    and at 1.2e4 produced ``price_mu`` -0.000620 both times -- identical to six
    decimals across EIGHT orders of magnitude. On real live windows the same
    model returns ``price_mu`` -0.1655 to -0.2428.

    THAT IS NOT "INSIDE THE BAND THE HEAD WAS TRAINED ON", WHICH THIS DOCSTRING
    CLAIMED UNTIL 2026-09-11. The band is the label built below at ``mu = ret``:
    a ONE-BAR natural-log return, over a corpus whose bar is 3600s on 95 of 120
    sampled files. Over 2,277,175 labels drawn from ``data/historical_ohlcv``
    the median |mu| is 0.003617, p99 is 0.034602 and the maximum is 0.9078, so
    |mu| >= 0.2065 happens on 83 of them -- the 99.9964th percentile -- and the
    p50 of -1.2076 below is beyond the largest label the corpus can produce.
    Re-probed 2026-09-11 with ``scripts/model_window_probe.py --train-samples``,
    which feeds the deployed model 40 windows out of that very corpus: median
    |price_mu| predicted 1.3997 against a median true label of 0.002858, 489.8x.
    The head is uncalibrated on its own clean training bars, so a served -0.2
    needs no contamination to explain it and no longer horizon either.
    tests/test_price_mu_is_a_one_bar_log_return_not_a_long_horizon_forecast.py
    pins the horizon and the band against this file.

    What the transform cannot absorb is a window whose rows are not all the
    same asset. Being scale-free is defined relative to the window's ANCHOR, so
    a single row from a differently-priced feed becomes a log return of ten or
    more and the convolutions see a move no market makes. Measured against the
    same model, same day, same live ETH-USDT window:

        clean ETH window                     price_mu -0.2065   net_margin -0.2130
        ETH window, one row 100x            price_mu -1.5111   net_margin -1.5176
        DRB window, one ETH row at t=30     price_mu -1.8395   net_margin -1.8460
        ETH and DRB rows interleaved        price_mu +1.3012   net_margin +1.2947

    ``organism_snapshots`` over the 1613 live predictions in the six hours to
    2026-09-10 09:00 records ``price_mu`` min -2.0007, p50 -1.2076, max 0.0001.
    The contaminated rows above reproduce that range; the clean ones are an
    order of magnitude away from it. The saturation is a CONTAMINATED SERVED
    WINDOW, not the units, not the loader, and not the market -- which is why
    the entry conjunct ``net_margin >= 0`` at trading/scheduler.py:809 never
    fires.

    The repair is deliberately the conservative one: carry the last good price
    forward rather than drop the row, so the window keeps its length and the
    caller never has to handle a short buffer (a short buffer is what
    ``_InsufficientHistory`` exists for, and it means something else). A window
    with no usable rows at all is returned untouched -- there is nothing to
    anchor a repair on, and inventing a price here would be worse than letting
    the model see the truth.

    Returns ``(prices, repaired_count)``. ``repaired_count`` is meant to be
    logged: a serving path that is quietly repairing rows every tick has an
    upstream feed bug, and the count is how anyone finds out.
    """
    values = [float(p) for p in prices]
    usable = sorted(p for p in values if p > 0.0)
    if len(usable) < 3:
        return values, 0

    median = usable[len(usable) // 2]
    if median <= 0.0:
        return values, 0

    log_median = math.log(median)
    repaired = 0
    last_good: Optional[float] = None
    out: List[float] = []
    for price in values:
        foreign = price <= 0.0 or abs(math.log(price) - log_median) > tolerance
        if foreign and last_good is not None:
            out.append(last_good)
            repaired += 1
            continue
        if foreign:
            # A leading foreign row has nothing behind it to carry forward.
            # The median IS the window's own scale, so anchor on that rather
            # than on a number from another asset.
            out.append(median)
            repaired += 1
            last_good = median
            continue
        out.append(price)
        last_good = price
    return out, repaired

_NEWS_DNS_ERROR_HINTS = (
    "name resolution",
    "temporary failure in name resolution",
    "nodename nor servname",
    "no address associated with hostname",
    "name or service not known",
)

TOKEN_SYNONYMS = {
    "BTC": ["bitcoin", "btc"],
    "BITCOIN": ["btc"],
    "WBTC": ["wrapped bitcoin", "bitcoin", "wbtc"],
    "ETH": ["ethereum", "eth"],
    "ETHER": ["eth"],
    "ETHEREUM": ["eth"],
    "WETH": ["wrapped ether", "wrapped ethereum", "ethereum", "eth", "weth"],
    "USDT": ["tether", "usdt"],
    "USDC": ["usd coin", "usdc", "circle"],
    "DAI": ["dai", "makerdao"],
    "BNB": ["binance", "bnb"],
    "MATIC": ["polygon", "matic"],
    "SOL": ["solana", "sol"],
    "ADA": ["cardano", "ada"],
    "DOGE": ["dogecoin", "doge"],
    "SHIB": ["shiba", "shib"],
}

PAIR_TOKEN_EQUIVALENTS = {
    "USDBC": "USDC",
    "USDCE": "USDC",
    "USDC.E": "USDC",
    "USDC": "USDC",
    "USDT": "USDT",
    "DAI": "DAI",
    "ETH": "WETH",
    "WETH": "WETH",
    "WBETH": "WETH",
    "WBTC": "BTC",
    "BTC": "BTC",
    "WSTETH": "STETH",
    "STETH": "STETH",
}


class HistoricalDataLoader:
    """
    Loads historical OHLCV data files from `data/historical_ohlcv` and converts
    them into tensors suitable for the multimodal model.
    """

    def __init__(
        self,
        *,
        data_dir: Optional[str] = None,
        max_files: Optional[int] = 5,
        max_samples_per_file: Optional[int] = 256,
    ) -> None:
        env_data_dir = os.getenv("HISTORICAL_DATA_DIR", "").strip()
        if env_data_dir:
            root_default = Path(env_data_dir).expanduser()
        else:
            root_default = Path(os.getenv("HISTORICAL_DATA_ROOT", "data/historical_ohlcv")).expanduser()
        self.data_dir = Path(data_dir or root_default).expanduser()
        self.max_files = max_files
        self.max_samples_per_file = max_samples_per_file
        self._initial_max_files = self.max_files
        self._initial_max_samples = self.max_samples_per_file
        self._headline_samples: List[str] = []
        self.news_horizon = int(os.getenv("NEWS_HORIZON_SEC", str(6 * 3600)))
        self._historical_tokens, self._token_hints = self._collect_historical_tokens()
        self._expand_token_synonyms()
        self.keyword_to_tokens = self._build_keyword_map()
        self.news_index: Dict[str, List[int]] = {}
        self.ohlc_start_ts = self._estimate_ohlc_start()
        self._asset_vocab: Dict[str, int] = {}
        self._cryptopanic_token = os.getenv("CRYPTOPANIC_API_KEY", "").strip()
        self._cryptopanic_session = requests.Session()
        self._cryptopanic_request_log: deque[float] = deque(maxlen=256)
        self._cryptopanic_rate_limit = max(1, int(os.getenv("CRYPTOPANIC_MAX_CALLS_PER_MIN", "45")))
        self._cryptopanic_min_interval = max(0.2, float(os.getenv("CRYPTOPANIC_REQUEST_INTERVAL", "1.2")))
        self._cryptopanic_max_pages = max(1, int(os.getenv("CRYPTOPANIC_MAX_PAGES", "8")))
        self._cryptopanic_default_limit = max(5, min(100, int(os.getenv("CRYPTOPANIC_PAGE_SIZE", "50"))))
        self._cryptopanic_http_timeout = max(5.0, float(os.getenv("CRYPTOPANIC_HTTP_TIMEOUT", "12")))
        self._cryptopanic_cooldown = max(60, int(os.getenv("CRYPTOPANIC_SYMBOL_COOLDOWN_SEC", "900")))
        self._cryptopanic_last_fetch: Dict[str, float] = {}
        self._news_seen_keys: Set[str] = set()
        self._cryptopanic_failed_windows: Set[str] = set()
        self._news_backfill_cooldown = max(60, int(os.getenv("NEWS_BACKFILL_COOLDOWN_SEC", "900")))
        self._news_backfill_bucket = max(300, int(os.getenv("NEWS_BACKFILL_BUCKET_SEC", "3600")))
        self._news_backfill_log: Dict[str, float] = {}
        self._news_backfill_min_budget = max(2.0, float(os.getenv("NEWS_ENRICH_MIN_BUDGET_SEC", "10")))
        self._news_network_failures = 0
        self._news_network_backoff_until = 0.0
        self._news_network_backoff_base = max(5.0, float(os.getenv("NEWS_NETWORK_BACKOFF_SEC", "45")))
        self._news_network_backoff_growth = max(1.1, float(os.getenv("NEWS_NETWORK_BACKOFF_GROWTH", "1.8")))
        self._news_network_backoff_max = max(
            self._news_network_backoff_base,
            float(os.getenv("NEWS_NETWORK_BACKOFF_MAX_SEC", "900")),
        )
        self._news_network_last_log = 0.0
        self.news_items = self._load_news()
        self.knowledge_documents = self._load_knowledge_documents()
        if self.knowledge_documents:
            for doc in self.knowledge_documents:
                title = (doc.get("title") or "").strip()
                body = (doc.get("body") or "").strip()
                if title:
                    self._headline_samples.append(title)
                if body:
                    self._headline_samples.append(body[:512])
        self._news_window_schedule = self._load_news_window_schedule()
        self._dataset_cache: Dict[Tuple[Any, ...], Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]] = {}
        self._dataset_profile_cache: Dict[Tuple[Any, ...], Dict[str, Dict[str, float]]] = {}
        self._dataset_meta_cache: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
        self._disk_cache_enabled = os.getenv("DATASET_DISK_CACHE", "1").lower() in {"1", "true", "yes", "on"}
        self._disk_cache_dir = Path(os.getenv("DATASET_CACHE_DIR", "data/cache/datasets")).expanduser()
        #: BUMP THIS WHENEVER A TARGET OR AN INPUT CHANGES SHAPE OR MEANING.
        #:
        #: ``cache_key`` is (window_size, sent_seq_len, tech_count, focus_key,
        #: selected_key, file_signature) -- it describes the SOURCE BARS and
        #: nothing about how they are turned into labels. A persisted .npz
        #: therefore survives any change to the label arithmetic, so a fix to
        #: the targets ships inert until the underlying files happen to change.
        #:
        #: 2 = price_dir is sign(mu) rather than (mu - volume_scaled_cost > 0),
        #:     and gas_fee_input/tax_rate_input are the fractional round trip
        #:     the live path sends rather than numbers built from net_volume.
        self._disk_cache_version = 2
        if self._disk_cache_enabled:
            self._disk_cache_dir.mkdir(parents=True, exist_ok=True)
            self._evict_stale_disk_cache()
        self._tech_pca_components: Optional[np.ndarray] = None
        self._tech_pca_mean: Optional[np.ndarray] = None
        self._headline_digest: Optional[str] = None
        self._fulltext_digest: Optional[str] = None
        self._completion_index: Optional[Set[str]] = None
        self._last_sample_meta: Dict[str, Any] = {}
        self._file_cache: OrderedDict[Tuple[str, int], Dict[str, np.ndarray]] = OrderedDict()
        self._file_cache_limit = max(8, int(os.getenv("DATA_FILE_CACHE_LIMIT", "48")))
        self._file_listing_cache: List[Path] = []
        self._file_listing_ts: float = 0.0
        self._file_listing_mtime: Optional[float] = None
        self._file_refresh_interval = max(5.0, float(os.getenv("DATA_FILE_REFRESH_SEC", "45")))
        horizon_env = os.getenv("TRAINING_HORIZON_WINDOWS_SEC", "").strip()
        self._horizon_windows: Tuple[int, ...] = self._parse_horizon_windows(horizon_env)
        self._min_horizon_sec: int = min(self._horizon_windows) if self._horizon_windows else 0
        self._horizon_profile: Dict[str, Dict[str, float]] = {}
        self._system_profile: Optional[SystemProfile] = None
        self._default_sampling_stride = max(1, int(os.getenv("DATASET_SAMPLING_STRIDE", "1")))
        self._sampling_stride = self._default_sampling_stride
        self._prefer_short_horizon = False
        self._prefer_long_horizon = False
        self._horizon_bias: Dict[str, float] = {"short": 1.0, "mid": 1.0, "long": 1.0}
        self._file_stats_cache: Dict[str, float] = {}
        self._offline_store = OfflinePriceStore()
        self._synthetic_data_dir = Path(os.getenv("SYNTHETIC_DATA_DIR", "data/intermediate/synthetic_ohlcv")).expanduser()
        self._synthetic_data_dir.mkdir(parents=True, exist_ok=True)
        self._synthetic_files: Dict[str, Path] = {}
        self._news_token_cache: OrderedDict[str, set[str]] = OrderedDict()
        self._news_token_cache_limit = max(256, int(os.getenv("NEWS_TOKEN_CACHE_LIMIT", "2048")))

    def _evict_stale_disk_cache(self) -> None:
        """Delete persisted datasets built by an older label schema.

        Bumping ``_disk_cache_version`` already makes them unreadable -- but
        unreadable is not the same as gone. At the time this was written the
        directory held 2,072 files and **6.6 GB** of datasets that no version
        of the code would ever open again, and this machine has already lost a
        20-hour run to a full disk.

        Best-effort in every direction: a file that cannot be read or removed
        is skipped, because a stale cache is a disk-space problem and losing a
        training cycle over it would be worse.
        """
        removed = 0
        reclaimed = 0
        try:
            meta_paths = sorted(self._disk_cache_dir.glob("*.meta.json"))
        except OSError:
            return
        for meta_path in meta_paths:
            version = -1
            try:
                # Fast header inspection: meta files can reach 180MB+ each; full
                # json.loads() on hundreds of them stalls the main thread for 15+ minutes
                # and blows memory into critical pressure.
                with meta_path.open("r", encoding="utf-8") as f:
                    head = f.read(8192)
                match = re.search(r'"version"\s*:\s*(-?\d+)', head)
                if match:
                    version = int(match.group(1))
                else:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    version = int(meta.get("version", 0))
            except Exception:  # noqa: BLE001 - unreadable meta is itself stale
                version = -1
            if version == self._disk_cache_version:
                continue
            payload = meta_path.with_suffix("")          # <digest>.meta
            payload = payload.with_suffix(".npz")        # <digest>.npz
            for path in (payload, meta_path):
                try:
                    size = path.stat().st_size
                except OSError:
                    continue
                try:
                    path.unlink()
                except OSError:
                    continue
                removed += 1
                reclaimed += size
        if removed:
            log_message(
                "data_loader",
                f"evicted {removed} dataset cache files from an older label "
                f"schema, reclaiming {reclaimed / 1e9:.2f} GB",
                severity="info",
            )

    def _disk_cache_path(self, cache_key: Tuple[Any, ...]) -> Path:
        digest = hashlib.sha1(repr(cache_key).encode("utf-8")).hexdigest()
        return self._disk_cache_dir / f"{digest}.npz"

    def _disk_cache_meta_path(self, cache_key: Tuple[Any, ...]) -> Path:
        return self._disk_cache_path(cache_key).with_suffix(".meta.json")

    def _load_disk_dataset(
        self,
        cache_key: Tuple[Any, ...],
    ) -> Optional[
        Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, Dict[str, float]], Dict[str, Any]]
    ]:
        if not self._disk_cache_enabled:
            return None
        path = self._disk_cache_path(cache_key)
        meta_path = self._disk_cache_meta_path(cache_key)
        if not path.exists() or not meta_path.exists():
            try:
                from serverless.hybrid.gcs_dataset_cache import is_cloud_cache_enabled, ensure_hydrated
                if is_cloud_cache_enabled():
                    digest = hashlib.sha1(repr(cache_key).encode("utf-8")).hexdigest()
                    ensure_hydrated(digest, self._disk_cache_dir)
            except Exception as exc:
                log_message("data_loader", f"cloud dataset cache hydration failed: {exc}", severity="warning")
            if not path.exists() or not meta_path.exists():
                return None
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if int(meta.get("version", 0)) != self._disk_cache_version:
                return None
            with np.load(path, allow_pickle=False) as payload:
                inputs = {name.split("::", 1)[1]: payload[name] for name in payload.files if name.startswith("in::")}
                targets = {name.split("::", 1)[1]: payload[name] for name in payload.files if name.startswith("t::")}
            return (
                {key: value.copy() for key, value in inputs.items()},
                {key: value.copy() for key, value in targets.items()},
                meta.get("profile") or {},
                meta.get("sample_meta") or {},
            )
        except Exception as exc:
            log_message("data_loader", f"disk cache read failed (deleting corrupt cache): {exc}", severity="warning")
            path.unlink(missing_ok=True)
            meta_path.unlink(missing_ok=True)
            return None

    def _persist_disk_dataset(
        self,
        cache_key: Tuple[Any, ...],
        inputs: Dict[str, np.ndarray],
        targets: Dict[str, np.ndarray],
        profile_snapshot: Dict[str, Dict[str, float]],
        *,
        sample_meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        if not self._disk_cache_enabled:
            return
        path = self._disk_cache_path(cache_key)
        meta_path = self._disk_cache_meta_path(cache_key)
        payload: Dict[str, np.ndarray] = {}
        for name, value in inputs.items():
            payload[f"in::{name}"] = value
        for name, value in targets.items():
            payload[f"t::{name}"] = value
        try:
            np.savez_compressed(path, **payload)
            meta = {
                "profile": profile_snapshot,
                "version": self._disk_cache_version,
            }
            if sample_meta:
                meta["sample_meta"] = sample_meta
            meta_path.write_text(json.dumps(meta), encoding="utf-8")
        except Exception as exc:
            log_message("data_loader", f"disk cache write failed: {exc}", severity="warning")
            path.unlink(missing_ok=True)
            meta_path.unlink(missing_ok=True)

    def reset_limits(self) -> None:
        self.max_files = self._initial_max_files
        self.max_samples_per_file = self._initial_max_samples
        self._dataset_cache.clear()
        self._dataset_profile_cache.clear()
        self._dataset_meta_cache.clear()
        self._invalidate_file_index()

    def expand_limits(self, factor: float = 1.5, file_cap: int = 96, sample_cap: int = 4096) -> None:
        new_files = min(file_cap, max(int(self.max_files * factor), self.max_files + 1))
        new_samples = min(sample_cap, max(int(self.max_samples_per_file * factor), self.max_samples_per_file + self.window_size if hasattr(self, "window_size") else self.max_samples_per_file + 64))
        if new_files != self.max_files or new_samples != self.max_samples_per_file:
            self.max_files = new_files
            self.max_samples_per_file = new_samples
            self._dataset_cache.clear()
            self._dataset_profile_cache.clear()
            self._invalidate_file_index()

    def rebalance_horizons(
        self,
        deficits: Dict[str, float],
        focus_assets: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        buckets = {key: max(0.0, float(deficits.get(key, 0.0))) for key in ("short", "mid", "long")}
        adjustments: Dict[str, Any] = {}
        prefer_short = buckets["short"] > 0
        prefer_long = buckets["long"] > 0

        new_stride = 1 if prefer_short else self._default_sampling_stride
        state_changed = False
        if new_stride != self._sampling_stride:
            self._sampling_stride = new_stride
            adjustments["sampling_stride"] = new_stride
            state_changed = True

        if self._prefer_short_horizon != prefer_short:
            self._prefer_short_horizon = prefer_short
            adjustments["prefer_short"] = prefer_short
            state_changed = True

        if self._prefer_long_horizon != prefer_long:
            self._prefer_long_horizon = prefer_long
            adjustments["prefer_long"] = prefer_long
            state_changed = True

        if prefer_long:
            self.expand_limits(factor=1.15)
        elif buckets["mid"] > 0:
            self.expand_limits(factor=1.05)

        target_scale = max(8.0, float(self.max_samples_per_file or 64))
        for bucket, deficit in buckets.items():
            if deficit > 0:
                boost = min(2.5, 1.0 + deficit / target_scale)
            else:
                boost = max(1.0, self._horizon_bias[bucket] - 0.1)
            boost = round(boost, 3)
            if abs(boost - self._horizon_bias[bucket]) >= 0.05:
                self._horizon_bias[bucket] = boost
                adjustments[f"bias_{bucket}"] = boost

        if state_changed and not prefer_long:
            self.invalidate_dataset_cache()
        if focus_assets:
            adjustments["focus"] = list(focus_assets)
        return adjustments

    def tune_horizon_bias(
        self,
        updates: Dict[str, float],
        *,
        min_delta: float = 0.02,
    ) -> Dict[str, float]:
        """
        Apply performance-driven horizon bias updates without altering sampling
        preferences. Returns only the buckets that changed.
        """
        changed: Dict[str, float] = {}
        for bucket, raw in updates.items():
            if bucket not in self._horizon_bias:
                continue
            try:
                candidate = float(raw)
            except (TypeError, ValueError):
                continue
            candidate = max(0.5, min(2.5, candidate))
            if abs(candidate - self._horizon_bias[bucket]) < min_delta:
                continue
            self._horizon_bias[bucket] = candidate
            changed[bucket] = candidate
        if changed:
            self.invalidate_dataset_cache()
        return changed

    def backfill_shortfall(
        self,
        deficits: Dict[str, float],
        focus_assets: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        short_deficit = max(0.0, float(deficits.get("short", 0.0)))
        mid_deficit = max(0.0, float(deficits.get("mid", 0.0)))
        long_deficit = max(0.0, float(deficits.get("long", 0.0)))
        if short_deficit <= 0 and mid_deficit <= 0 and long_deficit <= 0:
            return {}
        symbols: List[str] = []
        if focus_assets:
            expanded = self._expand_focus_assets(focus_assets)
            symbols.extend(sorted(expanded))
        if not symbols:
            base_pairs = top_pairs(limit=min(8, (self.max_files or 8)))
            if base_pairs:
                symbols.extend(base_pairs)
        if not symbols:
            symbols = self._fallback_pair_candidates(limit=8)
        bars = 240 if short_deficit > 0 else 120
        created: List[str] = []
        for symbol in symbols[:8]:
            normalized = self._normalize_pair_label(symbol)
            tail = self._offline_store.get_ohlcv_tail(normalized, bars=bars)
            if not tail:
                continue
            path = self._write_synthetic_series(normalized, tail)
            if path:
                created.append(str(path))
        long_created: List[str] = []
        if long_deficit > 0:
            # Coarse-grained synthetic series to unlock 3–6 month horizons without network calls.
            span_days = max(90, int(os.getenv("SYNTH_LONG_SPAN_DAYS", "180")))
            step_sec = max(3600, int(os.getenv("SYNTH_LONG_STEP_SEC", str(4 * 3600))))
            long_targets = max(1, min(len(symbols), int(math.ceil(long_deficit / 6.0))))
            for symbol in symbols[:long_targets]:
                normalized = self._normalize_pair_label(symbol)
                rows = self._generate_long_horizon_series(normalized, days=span_days, step_sec=step_sec)
                path = self._write_synthetic_series(normalized, rows)
                if path:
                    long_created.append(str(path))
        if created or long_created:
            self.invalidate_dataset_cache()
            payload: Dict[str, Any] = {}
            if created:
                payload.update({"synthetic_files": created, "bars": bars})
            if long_created:
                payload.update(
                    {
                        "synthetic_long_files": long_created,
                        "long_span_days": span_days,
                        "long_step_sec": step_sec,
                    }
                )
            return payload
        return {}

    def apply_system_profile(self, profile: SystemProfile) -> None:
        old_limits = (self.max_files, self.max_samples_per_file)
        self._system_profile = profile
        if profile.is_low_power or profile.memory_pressure:
            self.max_files = min(self.max_files, 6)
            self.max_samples_per_file = min(self.max_samples_per_file, 512)
        else:
            target_files = max(self.max_files, min(12, self._initial_max_files * 2))
            target_samples = max(self.max_samples_per_file, min(1024, self._initial_max_samples * 2))
            self.max_files = min(target_files, 96)
            self.max_samples_per_file = min(target_samples, 4096)
        if (self.max_files, self.max_samples_per_file) != old_limits:
            self.invalidate_dataset_cache()

    def invalidate_dataset_cache(self) -> None:
        self._dataset_cache.clear()
        self._dataset_profile_cache.clear()
        self._dataset_meta_cache.clear()
        self._invalidate_file_index()

    def _invalidate_file_index(self) -> None:
        self._file_listing_cache = []
        self._file_listing_ts = 0.0
        self._file_listing_mtime = None
        self._file_stats_cache.clear()

    def _parse_horizon_windows(self, raw: str) -> Tuple[int, ...]:
        if raw:
            parsed: List[int] = []
            unit_map = {
                "s": 1,
                "sec": 1,
                "secs": 1,
                "second": 1,
                "seconds": 1,
                "m": 60,
                "min": 60,
                "mins": 60,
                "minute": 60,
                "minutes": 60,
                "h": 3600,
                "hr": 3600,
                "hrs": 3600,
                "hour": 3600,
                "hours": 3600,
                "d": 86400,
                "day": 86400,
                "days": 86400,
                "w": 7 * 86400,
                "wk": 7 * 86400,
                "wks": 7 * 86400,
                "week": 7 * 86400,
                "weeks": 7 * 86400,
                "mo": 30 * 86400,
                "mon": 30 * 86400,
                "mons": 30 * 86400,
                "month": 30 * 86400,
                "months": 30 * 86400,
                "mth": 30 * 86400,
                "mths": 30 * 86400,
                "y": 365 * 86400,
                "yr": 365 * 86400,
                "yrs": 365 * 86400,
                "year": 365 * 86400,
                "years": 365 * 86400,
            }
            for part in raw.split(","):
                part = part.strip().lower()
                if not part:
                    continue
                try:
                    value = float(part)
                    multiplier = 1
                except ValueError:
                    match = re.fullmatch(r"([0-9]*\.?[0-9]+)\s*([a-zA-Z]+)", part)
                    if not match:
                        continue
                    value = float(match.group(1))
                    unit = match.group(2).lower()
                    multiplier = unit_map.get(unit, 0)
                    if multiplier == 0:
                        continue
                seconds = int(round(value * multiplier))
                if seconds > 0:
                    parsed.append(seconds)
            if parsed:
                unique_sorted = tuple(sorted({int(value) for value in parsed}))
                return unique_sorted
        return HORIZON_WINDOWS_SEC

    def _file_mtime(self, path: Path) -> float:
        key = str(path)
        cached = self._file_stats_cache.get(key)
        if cached is not None:
            return cached
        try:
            value = path.stat().st_mtime
        except OSError:
            value = 0.0
        self._file_stats_cache[key] = value
        return value

    def _estimate_step_seconds(self, timestamps: np.ndarray) -> int:
        if timestamps.size <= 1:
            return 60
        window = min(512, max(2, timestamps.shape[0]))
        diffs = np.diff(timestamps[:window])
        positive = diffs[diffs > 0]
        if positive.size == 0:
            return 60
        try:
            return int(max(1.0, float(np.median(positive))))
        except Exception:
            return 60

    def _apply_horizon_file_preferences(self, files: Sequence[Path]) -> List[Path]:
        if not files:
            return list(files)
        if self._prefer_long_horizon and not self._prefer_short_horizon:
            ordered = sorted(files, key=self._file_mtime)
        elif self._prefer_short_horizon and not self._prefer_long_horizon:
            ordered = sorted(files, key=self._file_mtime, reverse=True)
        else:
            return list(files)
        return ordered

    def _list_data_files(self) -> List[Path]:
        if not self.data_dir.exists():
            self._invalidate_file_index()
            return []
        now = time.time()
        dir_mtime = 0.0
        try:
            dir_mtime = self.data_dir.stat().st_mtime
        except Exception:
            dir_mtime = 0.0
        cache_valid = (
            self._file_listing_cache
            and (now - self._file_listing_ts) < self._file_refresh_interval
            and (self._file_listing_mtime == dir_mtime)
        )
        if cache_valid:
            return list(self._file_listing_cache)
        files = sorted(self.data_dir.rglob("*.json")) if self.data_dir.is_dir() else []
        synthetic = sorted(self._synthetic_files.values()) if self._synthetic_files else []
        if synthetic:
            files.extend(synthetic)
        self._file_listing_cache = files
        self._file_listing_ts = now
        self._file_listing_mtime = dir_mtime
        return files

    def _write_synthetic_series(self, symbol: str, rows: Sequence[dict]) -> Optional[Path]:
        if not rows:
            return None
        trimmed: List[Dict[str, Any]] = []
        for row in rows:
            try:
                trimmed.append(
                    {
                        "timestamp": int(row.get("timestamp") or row.get("ts") or 0),
                        "open": float(row.get("open", row.get("price")) or 0.0),
                        "high": float(row.get("high", row.get("price")) or 0.0),
                        "low": float(row.get("low", row.get("price")) or 0.0),
                        "close": float(row.get("close", row.get("price")) or 0.0),
                        "net_volume": float(row.get("net_volume", row.get("volume", 0.0)) or 0.0),
                    }
                )
            except Exception:
                continue
        if not trimmed:
            return None
        label = symbol.replace("/", "-").replace(":", "-")
        path = self._synthetic_data_dir / f"{label}.json"
        try:
            path.write_text(json.dumps(trimmed), encoding="utf-8")
        except Exception:
            return None
        self._synthetic_files[symbol] = path
        return path

    def _generate_long_horizon_series(
        self,
        symbol: str,
        *,
        days: int = 180,
        step_sec: int = 4 * 3600,
    ) -> List[Dict[str, float]]:
        """
        Build a synthetic, coarse-grained OHLC series long enough to provide
        multi-month horizon targets on hosts without deep historical caches.
        """
        total_steps = int(math.ceil((days * 86400) / step_sec)) + 96
        seed = int(hashlib.sha1(f"{symbol}:{days}:{step_sec}".encode("utf-8")).hexdigest(), 16) % (2**31)
        rng = random.Random(seed)

        base_snapshot = self._offline_store.get_price(symbol.split("-")[0]) if "-" in symbol else None
        start_price = float(base_snapshot.price) if base_snapshot and base_snapshot.price > 0 else 100.0
        price = max(1.0, start_price)
        ts_start = int(time.time()) - days * 86400

        drift = 0.00025
        volatility = 0.01
        rows: List[Dict[str, float]] = []
        for step in range(total_steps):
            noise = rng.uniform(-volatility, volatility)
            seasonal = math.sin(step / 24.0) * volatility * 0.5
            price = max(0.5, price * (1.0 + drift + noise + seasonal))
            ts = ts_start + step * step_sec
            rows.append(
                {
                    "timestamp": ts,
                    "open": price * (1.0 - noise * 0.25),
                    "high": price * (1.0 + abs(noise)),
                    "low": price * (1.0 - abs(noise) * 1.1),
                    "close": price,
                    "net_volume": rng.uniform(500.0, 1500.0),
                }
            )
        return rows

    def _normalize_token_symbol(self, token: str) -> str:
        token_u = re.sub(r"[^A-Z0-9]", "", token.upper())
        return PAIR_TOKEN_EQUIVALENTS.get(token_u, token_u)

    def _normalize_pair_label(self, pair: str) -> str:
        parts = [self._normalize_token_symbol(part) for part in pair.split("-") if part]
        return "-".join(parts)

    def _expand_focus_assets(self, focus_assets: Sequence[str]) -> Set[str]:
        resolved: Set[str] = set()
        for asset in focus_assets:
            pair = str(asset).upper().replace("/", "-")
            if not pair:
                continue
            resolved.add(pair)
            resolved.add(self._normalize_pair_label(pair))
            tokens = [part for part in pair.split("-") if part]
            if len(tokens) == 2:
                reversed_pair = f"{tokens[1]}-{tokens[0]}"
                resolved.add(reversed_pair)
                resolved.add(self._normalize_pair_label(reversed_pair))
        cleaned = {item for item in resolved if item}
        return cleaned

    def _fallback_pair_candidates(self, limit: int = 8) -> List[str]:
        pairs: List[str] = []
        env_blob = os.getenv("TRAINING_FALLBACK_PAIRS")
        if env_blob:
            for chunk in env_blob.split(","):
                chunk = chunk.strip().upper()
                if chunk:
                    pairs.append(chunk.replace("/", "-"))
        if len(pairs) < limit:
            snapshots = self._offline_store.snapshots(limit=limit * 2)
            for snap in snapshots:
                base = self._normalize_token_symbol(snap.symbol)
                if base in {"USDC", "USDT", "DAI"}:
                    continue
                pair = f"{base}-USDC"
                if pair not in pairs:
                    pairs.append(pair)
                if len(pairs) >= limit:
                    break
        if not pairs:
            pairs = ["ETH-USDC", "BTC-USDC", "SOL-USDC"]
        return pairs[:limit]

    def build_dataset(
        self,
        *,
        window_size: int,
        sent_seq_len: int,
        tech_count: int,
        focus_assets: Optional[Sequence[str]] = None,
        selected_files: Optional[Sequence[os.PathLike[str] | str]] = None,
        oversample: bool = True,
    ) -> Tuple[Optional[Dict[str, np.ndarray]], Optional[Dict[str, np.ndarray]]]:
        price_windows: List[np.ndarray] = []
        sentiment_windows: List[np.ndarray] = []
        tech_inputs: List[np.ndarray] = []
        hours: List[int] = []
        dows: List[int] = []
        gases: List[float] = []
        taxes: List[float] = []
        headlines: List[str] = []
        full_articles: List[str] = []
        target_mu: List[float] = []
        asset_ids: List[int] = []
        sample_meta: List[Dict[str, Any]] = []
        oversample_multiplier = 1
        oversample_indices: Optional[np.ndarray] = None
        horizon_returns = {h: [] for h in self._horizon_windows}
        horizon_volumes = {h: [] for h in self._horizon_windows}
        self._horizon_profile = {}

        if selected_files:
            files = []
            root = self.data_dir.resolve()
            for entry in selected_files:
                path = Path(entry)
                if not path.is_absolute():
                    path = (root / path).resolve()
                else:
                    path = path.resolve()
                if not str(path).startswith(str(root)):
                    continue
                if path.is_file() and path.suffix.lower() == ".json":
                    files.append(path)
            # keep caller-provided ordering and drop duplicates while preserving order
            seen: set[str] = set()
            ordered_files: List[Path] = []
            for path in files:
                key = str(path)
                if key in seen:
                    continue
                seen.add(key)
                ordered_files.append(path)
            files = ordered_files
        else:
            files = self._list_data_files()
            completed = self._load_completion_index()
            if completed:
                filtered = [path for path in files if path.stem.upper() in completed]
                if filtered:
                    files = filtered
            preferred_symbols = top_pairs(limit=self.max_files or 16)
            if preferred_symbols:
                buckets: Dict[str, List[Path]] = {}
                for file_path in files:
                    symbol = file_path.stem.split("_", 1)[-1].upper()
                    buckets.setdefault(symbol, []).append(file_path)
                ordered: List[Path] = []
                for symbol in preferred_symbols:
                    entries = buckets.pop(symbol, None)
                    if entries:
                        ordered.extend(entries)
                for remaining in buckets.values():
                    ordered.extend(remaining)
                files = ordered
            if self.max_files:
                files = files[: self.max_files]
            files = self._apply_horizon_file_preferences(files)

        if not files:
            self._last_sample_meta = {}
            return None, None

        focus_set: Optional[Set[str]] = None
        if focus_assets:
            focus_set = self._expand_focus_assets(focus_assets)

        file_signature = tuple((str(path), int(path.stat().st_mtime)) for path in files)
        focus_key = ",".join(sorted(focus_set)) if focus_set else "*"
        selected_key = ",".join(str(path) for path in files) if selected_files else "*"
        cache_key = (window_size, sent_seq_len, tech_count, focus_key, selected_key, file_signature)
        disk_cached = self._load_disk_dataset(cache_key)
        if disk_cached is not None:
            disk_inputs, disk_targets, profile_snapshot, sample_meta = disk_cached
            self._horizon_profile = {key: dict(value) for key, value in profile_snapshot.items()}
            cloned_inputs = {name: value.copy() for name, value in disk_inputs.items()}
            cloned_targets = {name: value.copy() for name, value in disk_targets.items()}
            self._dataset_cache[cache_key] = (cloned_inputs, cloned_targets)
            self._dataset_profile_cache[cache_key] = profile_snapshot
            if sample_meta:
                self._last_sample_meta = self._copy_sample_meta(sample_meta)
                self._dataset_meta_cache[cache_key] = self.last_sample_meta()
            else:
                self._last_sample_meta = {}
                self._dataset_meta_cache.pop(cache_key, None)
            return (
                {name: value.copy() for name, value in disk_inputs.items()},
                {name: value.copy() for name, value in disk_targets.items()},
            )
        cached = self._dataset_cache.get(cache_key)
        if cached is not None:
            inputs_cached, targets_cached = cached
            cached_profile = self._dataset_profile_cache.get(cache_key) or {}
            self._horizon_profile = {key: dict(value) for key, value in cached_profile.items()}
            cached_meta = self._dataset_meta_cache.get(cache_key) or {}
            self._last_sample_meta = self._copy_sample_meta(cached_meta) if cached_meta else {}
            return (
                {name: value.copy() for name, value in inputs_cached.items()},
                {name: value.copy() for name, value in targets_cached.items()},
            )

        min_horizon_sec = self._min_horizon_sec

        for file_path in files:
            arrays = self._load_file_arrays(file_path)
            if arrays is None:
                continue
            closes = arrays["closes"]
            net_volumes = arrays["net_volumes"]
            buy_volumes = arrays["buy_volumes"]
            sell_volumes = arrays["sell_volumes"]
            timestamps = arrays["timestamps"]
            if closes.shape[0] <= window_size + 1:
                continue
            step_seconds = self._estimate_step_seconds(timestamps)
            tail_guard = 1
            if min_horizon_sec > 0:
                tail_guard = max(1, int(math.ceil(min_horizon_sec / max(step_seconds, 1))))

            pair_label = file_path.stem.split("_", 1)[-1]
            pair_label_upper = pair_label.upper()
            normalized_pair = self._normalize_pair_label(pair_label_upper)
            if focus_set and pair_label_upper not in focus_set and normalized_pair not in focus_set:
                continue
            raw_tokens = [part.strip().upper() for part in pair_label.split("-") if part]
            tokens = [t.lower() for t in raw_tokens]
            asset_id = self._get_asset_id(pair_label_upper)

            limit = closes.shape[0] - window_size - tail_guard
            if limit <= 0:
                continue
            if self.max_samples_per_file:
                limit = min(limit, self.max_samples_per_file)
            if limit <= 0:
                continue

            # Pre-compute gap mask: detect where adjacent timestamps differ
            # by more than 3x the median step (indicates missing data).
            gap_threshold = step_seconds * 3 if step_seconds > 0 else 900
            ts_diffs = np.diff(timestamps)

            for idx in range(0, limit, self._sampling_stride):
                start = idx
                end = idx + window_size
                next_idx = end

                # Skip samples that span a data gap (window or lookahead).
                window_diffs = ts_diffs[start:next_idx]
                if window_diffs.size > 0 and int(window_diffs.max()) > gap_threshold:
                    continue

                price_slice = closes[start:end]
                vol_slice = net_volumes[start:end]
                window = np.stack([price_slice, vol_slice], axis=-1)
                sent_slice = net_volumes[max(0, end - sent_seq_len) : end]
                if len(sent_slice) < sent_seq_len:
                    sent_slice = np.pad(
                        sent_slice,
                        (sent_seq_len - len(sent_slice), 0),
                        mode="constant",
                        constant_values=0,
                    )
                sentiment_window = sent_slice.reshape(sent_seq_len, 1)

                tech_features = self._compute_tech_features(
                    price_slice=price_slice,
                    buy_slice=buy_volumes[start:end],
                    sell_slice=sell_volumes[start:end],
                    net_slice=net_volumes[start:end],
                    timestamp_slice=timestamps[start:end],
                )
                if len(tech_features) < tech_count:
                    tech_features = np.pad(
                        tech_features,
                        (0, tech_count - len(tech_features)),
                        mode="constant",
                    )
                else:
                    tech_features = tech_features[:tech_count]

                ts = timestamps[end - 1]
                hour = (ts // 3600) % 24
                dow = (ts // 86400) % 7
                # A COST IS A FRACTION OF NOTIONAL, NOT A COUNT OF TOKENS.
                #
                # These used to be built from the bar's traded volume:
                #     gas = 0.001 + |net_volume| * 1e-5
                #     tax = 0.005 + |net_volume| * 5e-5
                # ``net_volume`` is a raw traded quantity -- median 125,401
                # across the 268,977 bars in data/historical_ohlcv, max 17.7M --
                # so gas+tax came out with a median of 0.4977 and a maximum of
                # 172,480,147, while the thing they are subtracted from,
                # ``mu``, is a LOG RETURN with p99 |mu| = 0.0347.
                #
                # Everything downstream is derived from that subtraction, so
                # the units error collapsed three of the model's four heads
                # (measured over 66,370 sampled windows):
                #
                #   price_dir  = (net_margin > 0)      0.84% positive, against
                #                                      an actual up-move rate
                #                                      of 48.20%. The direction
                #                                      head was trained on a
                #                                      label that is false, and
                #                                      that is why
                #                                      direction_prob sat at a
                #                                      median of 0.1471 with
                #                                      0 of 569 evaluations
                #                                      reaching the 0.58 entry
                #                                      bar.
                #   exit_conf  = sigmoid(|net_margin| * 10)   median 0.9932,
                #                                      47% of samples pinned
                #                                      above 0.999 -- saturated,
                #                                      so it carried no signal.
                #   net_margin target                  median -0.4979, while
                #                                      the SERVED net_margin is
                #                                      price_mu - 0.0065. Train
                #                                      and serve were two
                #                                      different quantities
                #                                      wearing one name.
                #
                # It also leaked the volume channel into the labels, so the
                # model's targets moved with liquidity rather than with price.
                #
                # These are now the same fractional round-trip cost the live
                # path sends: trading/bot.py::_prepare_inputs feeds
                # gas_fee_input=0.0015 and tax_rate_input=0.005 on every tick,
                # and their sum, 0.0065, is the measured round trip that
                # services/strategy_edge_gate.py and services/symbol_edge_gate.py
                # already test against. Train and serve now agree by
                # construction; tests/test_the_direction_head_is_not_trained_on
                # _an_always_false_label.py asserts it against the real
                # _prepare_inputs rather than against these constants.
                gas_val = _LIVE_GAS_FEE_INPUT
                tax_val = _LIVE_TAX_RATE_INPUT

                news_text = self._build_news_text(
                    pair_symbol=pair_label_upper,
                    tokens=raw_tokens,
                    ref_ts=int(timestamps[end - 1]),
                    price_slice=price_slice,
                    net_volume=float(vol_slice[-1]),
                )
                if news_text is None:
                    continue

                current_price = float(price_slice[-1])
                future_price = float(closes[next_idx])
                if current_price <= 0 or future_price <= 0:
                    continue  # skip corrupt/zero-price samples entirely
                if not (np.isfinite(current_price) and np.isfinite(future_price)):
                    continue  # skip NaN/inf prices
                ret = float(np.log(future_price) - np.log(current_price))
                if not np.isfinite(ret):
                    continue
                mu = ret

                sample_horizons = self._maybe_collect_horizon_metrics(
                    timestamp=int(ts),
                    end_index=end,
                    current_price=current_price,
                    net_volumes=net_volumes,
                    closes=closes,
                    timestamps=timestamps,
                    horizon_returns=horizon_returns,
                    horizon_volumes=horizon_volumes,
                )
                horizon_payload = {str(int(key)): float(value) for key, value in sample_horizons.items()}

                try:
                    rel_path = str(file_path.resolve().relative_to(self.data_dir.resolve()))
                except ValueError:
                    rel_path = str(file_path.resolve())
                lookahead_target = timestamps[min(next_idx, timestamps.shape[0] - 1)]
                sample_meta.append(
                    {
                        "timestamp": int(ts),
                        "symbol": pair_label_upper,
                        "current_price": float(current_price),
                        "future_price": float(future_price),
                        "file": rel_path,
                        "lookahead_sec": int(max(0, int(lookahead_target) - int(ts))),
                        "horizons": horizon_payload,
                    }
                )

                price_windows.append(window)
                sentiment_windows.append(sentiment_window)
                tech_inputs.append(tech_features)
                hours.append(hour)
                dows.append(dow)
                gases.append(gas_val)
                taxes.append(tax_val)
                headlines.append(news_text["headline"])
                full_articles.append(news_text["article"])
                self._headline_samples.append(news_text["article"])
                target_mu.append(mu)
                asset_ids.append(asset_id)

        if not price_windows:
            self._last_sample_meta = {}
            return None, None

        price_windows_arr = np.array(price_windows, dtype=np.float32)
        sentiment_arr = np.array(sentiment_windows, dtype=np.float32)
        tech_arr = np.array(tech_inputs, dtype=np.float32)
        tech_arr = self._apply_tech_pca(tech_arr, tech_count)
        hour_arr = np.array(hours, dtype=np.int32).reshape(-1, 1)
        dow_arr = np.array(dows, dtype=np.int32).reshape(-1, 1)
        gas_arr = np.array(gases, dtype=np.float32).reshape(-1, 1)
        tax_arr = np.array(taxes, dtype=np.float32).reshape(-1, 1)
        headline_arr = np.array(headlines, dtype="<U256").reshape(-1, 1)
        full_arr = np.array(full_articles, dtype="<U512").reshape(-1, 1)
        asset_arr = np.array(asset_ids, dtype=np.int32).reshape(-1, 1)

        mu_arr = np.array(target_mu, dtype=np.float32).reshape(-1, 1)
        net_margin = mu_arr - (gas_arr + tax_arr)
        # price_dir ANSWERS THE QUESTION ITS CONSUMER ASKS: "does price go UP".
        #
        # Not "does the move clear the round trip". Every downstream reader
        # treats 0.5 as the neutral point of a direction probability --
        # ``enter_threshold`` 0.58, ``momentum = direction_prob - 0.5`` handed
        # to the risk layer, SCHEDULER_MIN_DIRECTION_PROB 0.6, and
        # MONEY_BUTTON_MIN_DIR_PROB which services/env_loader.py pins to
        # exactly 0.50 "so the neutral case PASSES". A label of "beats cost"
        # has a base rate of 16.75% on this corpus, so a calibrated model
        # would centre near 0.17 and every one of those 0.5-neutral consumers
        # would read a perfectly balanced market as bearish.
        #
        # Measured over 66,370 sampled windows:
        #     (net_margin > 0), as it was          0.84% positive
        #     (mu > round_trip_cost)              16.75% positive
        #     (mu > 0), what the consumer means   48.20% positive
        #
        # The cost still has a home: it is exactly what ``net_margin`` and
        # ``net_pnl`` are trained on, one head down. Direction and
        # profitability are two questions and the model has a head for each.
        #
        # 0.482 also clears TRAIN_POSITIVE_FLOOR (0.15), which the collapsed
        # label had been failing on every cycle -- trading/pipeline.py:1840
        # silently RELAXES the ghost-trade minimum for promotion whenever
        # positive_ratio is under that floor, so the broken label had been
        # lowering a promotion bar as a side effect.
        dir_arr = (mu_arr > 0).astype(np.float32)
        log_var_arr = np.log1p(np.abs(mu_arr))
        exit_conf = 1.0 / (1.0 + np.exp(-np.abs(net_margin) * 10.0))

        inputs = {
            "price_vol_input": price_windows_arr,
            "sentiment_seq": sentiment_arr,
            "headline_text": headline_arr,
            "full_text": full_arr,
            "tech_input": tech_arr,
            "hour_input": hour_arr,
            "dow_input": dow_arr,
            "gas_fee_input": gas_arr,
            "tax_rate_input": tax_arr,
            "asset_id_input": asset_arr,
        }

        dummy_log = np.zeros_like(log_var_arr, dtype=np.float32)

        targets = {
            "exit_conf": exit_conf.astype(np.float32),
            "price_mu": mu_arr.astype(np.float32),
            "price_log_var": dummy_log,
            "price_dir": dir_arr.astype(np.float32),
            "net_margin": net_margin.astype(np.float32),
            "net_pnl": net_margin.astype(np.float32),
            "tech_recon": tech_arr.astype(np.float32),
            "price_gaussian": np.concatenate(
                [
                    mu_arr.astype(np.float32),
                    np.zeros_like(mu_arr, dtype=np.float32),
                ],
                axis=1,
            ),
        }

        positive_floor = float(os.getenv("TRAIN_POSITIVE_FLOOR", "0.15"))
        dir_flat = targets["price_dir"].reshape(-1)
        pos_idx = np.where(dir_flat > 0.5)[0]
        pos_ratio = float(dir_flat.mean()) if dir_flat.size else 0.0
        if oversample and pos_idx.size > 0 and 0.0 < pos_ratio < positive_floor:
            multiplier = int(np.ceil((positive_floor / max(pos_ratio, 1e-6))))
            multiplier = min(multiplier, int(os.getenv("TRAIN_OVERSAMPLE_MAX", "6")))
            if multiplier > 1:
                oversample_multiplier = multiplier
                oversample_indices = pos_idx.copy()
                inputs, targets = self._oversample(inputs, targets, pos_idx, multiplier)

        self._headline_digest = self._digest_array(headline_arr)
        self._fulltext_digest = self._digest_array(full_arr)
        profile_snapshot = self._finalize_horizon_profile(horizon_returns, horizon_volumes)

        if sample_meta:
            meta_records = [dict(record) for record in sample_meta]
            if oversample_multiplier > 1 and oversample_indices is not None:
                dup_template = [meta_records[int(idx)].copy() for idx in oversample_indices.tolist()]
                for _ in range(max(0, oversample_multiplier - 1)):
                    meta_records.extend([rec.copy() for rec in dup_template])
            meta_payload = {
                "records": meta_records,
                "timestamps": [record["timestamp"] for record in meta_records],
                "symbols": [record["symbol"] for record in meta_records],
                "current_prices": [record["current_price"] for record in meta_records],
                "future_prices": [record["future_price"] for record in meta_records],
                "files": [record["file"] for record in meta_records],
            }
            self._last_sample_meta = meta_payload
            self._dataset_meta_cache[cache_key] = self._copy_sample_meta(meta_payload)
        else:
            self._last_sample_meta = {}
            self._dataset_meta_cache.pop(cache_key, None)

        inputs_copy = {name: value.copy() for name, value in inputs.items()}
        targets_copy = {name: value.copy() for name, value in targets.items()}
        self._dataset_cache[cache_key] = (inputs_copy, targets_copy)
        self._dataset_profile_cache[cache_key] = {k: dict(v) for k, v in profile_snapshot.items()}
        cached_meta_entry = self._dataset_meta_cache.get(cache_key) or {}
        sample_meta_snapshot = self._copy_sample_meta(cached_meta_entry) if cached_meta_entry else {}
        if sample_meta_snapshot:
            self._dataset_meta_cache[cache_key] = sample_meta_snapshot
        else:
            self._dataset_meta_cache.pop(cache_key, None)
        self._persist_disk_dataset(
            cache_key,
            inputs_copy,
            targets_copy,
            profile_snapshot,
            sample_meta=sample_meta_snapshot,
        )

        return inputs, targets

    def _finalize_horizon_profile(
        self,
        horizon_returns: Dict[int, List[float]],
        horizon_volumes: Dict[int, List[float]],
    ) -> Dict[str, Dict[str, float]]:
        profile: Dict[str, Dict[str, float]] = {}
        for horizon in self._horizon_windows:
            values = horizon_returns.get(horizon) or []
            if not values:
                continue
            arr = np.asarray(values, dtype=np.float32)
            mean_return = float(np.mean(arr))
            median_return = float(np.median(arr))
            std_return = float(np.std(arr))
            positive_ratio = float(np.mean(arr > 0))
            stats: Dict[str, float] = {
                "samples": float(len(values)),
                "mean_return": mean_return,
                "median_return": median_return,
                "std_return": std_return,
                "positive_ratio": positive_ratio,
            }
            volumes = horizon_volumes.get(horizon) or []
            if volumes:
                vol_arr = np.asarray(volumes, dtype=np.float32)
                stats["mean_volume"] = float(np.mean(vol_arr))
            profile[str(horizon)] = stats
        self._horizon_profile = profile
        return profile

    def horizon_profile(self) -> Dict[str, Dict[str, float]]:
        return {key: dict(value) for key, value in self._horizon_profile.items()}

    def horizon_bias_snapshot(self) -> Dict[str, float]:
        return dict(self._horizon_bias)

    def sampling_stride(self) -> int:
        return int(self._sampling_stride)

    def horizon_category_summary(self) -> Dict[str, float]:
        summary = {"short": 0.0, "mid": 0.0, "long": 0.0}
        for key, stats in self._horizon_profile.items():
            try:
                horizon = int(float(key))
            except Exception:
                continue
            samples = float(stats.get("samples", 0.0))
            if horizon <= 30 * 60:
                summary["short"] += samples
            elif horizon <= 24 * 3600:
                summary["mid"] += samples
            else:
                summary["long"] += samples
        summary["total"] = summary["short"] + summary["mid"] + summary["long"]
        return summary

    def dataset_signature(self) -> str:
        digest_source = ":".join(filter(None, [self._headline_digest, self._fulltext_digest]))
        return digest_source or ""

    def _copy_sample_meta(self, meta: Dict[str, Any]) -> Dict[str, Any]:
        meta_copy: Dict[str, Any] = {}
        for key, value in meta.items():
            if isinstance(value, list):
                if key == "records":
                    meta_copy[key] = [dict(record) for record in value]
                else:
                    meta_copy[key] = list(value)
            else:
                meta_copy[key] = value
        return meta_copy

    def last_sample_meta(self) -> Dict[str, Any]:
        if not self._last_sample_meta:
            return {}
        return self._copy_sample_meta(self._last_sample_meta)

    def _oversample(
        self,
        inputs: Dict[str, np.ndarray],
        targets: Dict[str, np.ndarray],
        positive_indices: np.ndarray,
        multiplier: int,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        if multiplier <= 1:
            return inputs, targets
        def _expand(arr: np.ndarray) -> np.ndarray:
            if arr.shape[0] == 0:
                return arr
            replicas = [arr]
            for _ in range(multiplier - 1):
                replicas.append(arr[positive_indices])
            return np.concatenate(replicas, axis=0)

        expanded_inputs = {name: _expand(values) for name, values in inputs.items()}
        expanded_targets = {name: _expand(values) for name, values in targets.items()}
        return expanded_inputs, expanded_targets

    def _digest_array(self, arr: np.ndarray) -> str:
        if arr.size == 0:
            return ""
        data_bytes = arr.tobytes()
        return hashlib.sha1(data_bytes).hexdigest()

    def _apply_tech_pca(self, tech_arr: np.ndarray, tech_count: int) -> np.ndarray:
        if tech_arr.size == 0:
            return tech_arr
        if self._tech_pca_components is None or self._tech_pca_mean is None:
            self._fit_tech_pca(tech_arr)
        if self._tech_pca_components is not None and self._tech_pca_mean is not None:
            centered = tech_arr - self._tech_pca_mean
            projected = centered @ self._tech_pca_components
            if projected.shape[1] >= tech_count:
                return projected[:, :tech_count].astype(np.float32)
            if projected.shape[1] < tech_count:
                pad = np.zeros((projected.shape[0], tech_count - projected.shape[1]), dtype=np.float32)
                return np.concatenate([projected, pad], axis=1)
        return tech_arr

    def _fit_tech_pca(self, tech_arr: np.ndarray) -> None:
        try:
            mean = tech_arr.mean(axis=0, keepdims=False)
            centered = tech_arr - mean
            cov = np.cov(centered, rowvar=False)
            evals, evecs = np.linalg.eigh(cov)
            order = np.argsort(evals)[::-1]
            evals = evals[order]
            evecs = evecs[:, order]
            explained = np.cumsum(evals) / max(np.sum(evals), 1e-9)
            target_components = np.searchsorted(explained, 0.85) + 1
            target_components = min(target_components, evecs.shape[1])
            self._tech_pca_components = evecs[:, :target_components].astype(np.float32)
            self._tech_pca_mean = mean.astype(np.float32)
        except Exception:
            self._tech_pca_components = None
            self._tech_pca_mean = None

    def sample_texts(self, limit: int = 128) -> List[str]:
        pool = [h for h in self._headline_samples if h]
        if not pool and self.news_items:
            pool = [item["headline"] for item in self.news_items if item.get("headline")]
        if not pool:
            return ["market update"]
        unique = list(dict.fromkeys(pool))
        return unique[:limit]

    def _compute_tech_features(
        self,
        price_slice: np.ndarray,
        buy_slice: np.ndarray,
        sell_slice: np.ndarray,
        net_slice: np.ndarray,
        timestamp_slice: np.ndarray,
    ) -> np.ndarray:
        returns = np.diff(price_slice, prepend=price_slice[0])
        returns = np.clip(returns, -1e3, 1e3)
        mean_price = float(price_slice.mean())
        std_price = float(price_slice.std())
        last_return = float(returns[-1])
        momentum = float(price_slice[-1] - price_slice[0])
        buy_vol = float(buy_slice.sum())
        sell_vol = float(sell_slice.sum())
        net_vol = float((buy_slice - sell_slice).sum())
        max_price = float(price_slice.max())
        min_price = float(price_slice.min())
        range_price = max_price - min_price
        rsq = float(np.corrcoef(
            np.arange(len(price_slice)),
            price_slice
        )[0, 1])
        advanced = ADV_ENGINE.compute(price_slice, net_slice, timestamp_slice)
        feature_vector: List[float] = [
                mean_price,
                std_price,
                last_return,
                momentum,
                buy_vol,
                sell_vol,
                net_vol,
                max_price,
                min_price,
                range_price,
                rsq,
                float(np.mean(np.abs(returns))),
                float(np.mean(np.square(returns))),
                float(np.percentile(price_slice, 25)),
                float(np.percentile(price_slice, 75)),
        ]
        feature_vector.extend(advanced.values.get(name, 0.0) for name in advanced_feature_names())
        features = np.array(feature_vector, dtype=np.float32)
        # Replace NaN/Inf with feature medians (not zero — zero biases features).
        bad_mask = ~np.isfinite(features)
        if bad_mask.any():
            finite_vals = features[~bad_mask]
            fill = float(np.median(finite_vals)) if finite_vals.size > 0 else 0.0
            features[bad_mask] = fill
        return features

    def _estimate_ohlc_start(self) -> int:
        min_ts: Optional[int] = None
        for file_path in sorted(self.data_dir.glob("*.json")):
            try:
                with file_path.open("r", encoding="utf-8") as handle:
                    rows = json.load(handle)
                if not rows:
                    continue
                ts = int(rows[0].get("timestamp", 0))
                if min_ts is None or ts < min_ts:
                    min_ts = ts
            except Exception:
                continue
        if min_ts is None:
            return int(time.time()) - 365 * 24 * 3600
        return min_ts

    def _collect_historical_tokens(self) -> Tuple[set[str], Dict[str, set[str]]]:
        tokens: set[str] = set()
        hints: Dict[str, set[str]] = {}

        def register(token: str, hint: Optional[str] = None) -> None:
            token_u = token.strip().upper()
            if not token_u:
                return
            tokens.add(token_u)
            if hint:
                hints.setdefault(token_u, set()).add(hint)
        try:
            for symbol in top_pairs(limit=256):
                for token in re.split(r"[-/ ]", str(symbol)):
                    if token:
                        register(token, symbol)
        except Exception:
            pass
        if self.data_dir.is_dir():
            for path in self.data_dir.rglob("*.json"):
                symbol = path.stem.split("_", 1)[-1].upper()
                for token in re.split(r"[-_/ ]", symbol):
                    token = token.strip().upper()
                    if token:
                        tokens.add(token)
        try:
            from trading.constants import pair_index_entries

            for info in pair_index_entries().values():
                symbol = str(info.get("symbol", "")).upper()
                for token in re.split(r"[-/ ]", symbol):
                    if token:
                        register(token, symbol)
                label = info.get("label") or info.get("name")
                if label:
                    for token in re.split(r"[-/ ]", str(label)):
                        if token:
                            register(token, label)
        except Exception:
            pass
        filtered = {tok for tok in tokens if tok and len(tok) < 32}
        hints = {tok: hints.get(tok, set()) for tok in filtered}
        return filtered, hints

    def _expand_token_synonyms(self) -> None:
        if not getattr(self, "_historical_tokens", None):
            return

        def register(token: str, *hints: str) -> None:
            token_u = token.strip().upper()
            if not token_u:
                return
            synonyms = set(TOKEN_SYNONYMS.get(token_u, []))
            synonyms.add(token_u.lower())
            if token_u.startswith("W") and len(token_u) > 1:
                naked = token_u[1:]
                synonyms.add(naked.lower())
                synonyms.add(naked)
            for hint in hints:
                if not hint:
                    continue
                cleaned = re.sub(r"[^a-z0-9$ ]", " ", hint.lower())
                for part in cleaned.split():
                    part = part.strip()
                    if len(part) < 2:
                        continue
                    synonyms.add(part)
                    if part.startswith("$"):
                        synonyms.add(part[1:])
            TOKEN_SYNONYMS[token_u] = sorted(synonyms)

        for token in sorted(self._historical_tokens):
            hint_list = sorted(self._token_hints.get(token, set())) if hasattr(self, "_token_hints") else []
            register(token, token, *hint_list)

    def _load_completion_index(self) -> Set[str]:
        index_files = list(Path("data").glob("*_pair_provider_assignment.json"))
        completed: Set[str] = set()
        for path in index_files:
            try:
                with path.open("r", encoding="utf-8") as fh:
                    assignment = json.load(fh)
            except Exception:
                continue
            pairs = assignment.get("pairs", {})
            for meta in pairs.values():
                if not isinstance(meta, dict) or not meta.get("completed"):
                    continue
                symbol = str(meta.get("symbol", "")).upper()
                idx = meta.get("index")
                if not symbol:
                    continue
                key = f"{int(idx):04d}_{symbol}" if idx is not None else symbol
                completed.add(key.upper())
        min_required = int(os.getenv("MIN_COMPLETED_PAIRS_FOR_DATASET", "5"))
        if len(completed) < max(1, min_required):
            return set()
        return completed


    @property
    def asset_vocab_size(self) -> int:
        return max(1, len(self._asset_vocab) + 1)

    @property
    def asset_lexicon(self) -> Dict[int, str]:
        return {idx: symbol for symbol, idx in self._asset_vocab.items()}

    def _get_asset_id(self, symbol: str) -> int:
        key = symbol.upper()
        if key not in self._asset_vocab:
            self._asset_vocab[key] = len(self._asset_vocab) + 1
        return self._asset_vocab[key]

    def _normalize_token(self, token: Any) -> Optional[str]:
        if not token:
            return None
        token_str = str(token).strip().upper()
        if not token_str:
            return None
        token_str = re.sub(r"[^0-9A-Z]", "", token_str)
        if len(token_str) < 2:
            return None
        return token_str

    def _collect_tokens(self, *, text: str, seed_tokens: Optional[List[Any]] = None) -> set[str]:
        if not hasattr(self, "_news_token_cache"):
            self._news_token_cache = OrderedDict()
        if not hasattr(self, "_news_token_cache_limit"):
            self._news_token_cache_limit = max(256, int(os.getenv("NEWS_TOKEN_CACHE_LIMIT", "2048")))
        tokens: set[str] = set()
        normalized_seed: List[str] = []
        if seed_tokens:
            for token in seed_tokens:
                normalized = self._normalize_token(token)
                if normalized:
                    normalized_seed.append(normalized)
                    tokens.add(normalized)
        cache_key: Optional[str] = None
        digest_source = (text or "")[:1024].lower()
        if digest_source:
            seed_part = ",".join(sorted(normalized_seed))
            payload = f"{digest_source}|{seed_part}".encode("utf-8", "ignore")
            cache_key = hashlib.sha1(payload).hexdigest()
            cached = self._news_token_cache.get(cache_key)
            if cached is not None:
                self._news_token_cache.move_to_end(cache_key)
                return set(cached)
        if text:
            words = set(re.findall(r"[a-z0-9$]{2,}", text.lower()))
            for word in words:
                mapped = self.keyword_to_tokens.get(word)
                if mapped:
                    tokens.update(mapped)
        tokens = {t.upper() for t in tokens}
        if cache_key:
            self._news_token_cache[cache_key] = set(tokens)
            while len(self._news_token_cache) > self._news_token_cache_limit:
                self._news_token_cache.popitem(last=False)
        return tokens

    def _load_file_arrays(self, file_path: Path) -> Optional[Dict[str, np.ndarray]]:
        try:
            stat = file_path.stat()
        except OSError:
            return None
        cache_key = (str(file_path.resolve()), int(stat.st_mtime))
        cached = self._file_cache.get(cache_key)
        if cached is not None:
            self._file_cache.move_to_end(cache_key)
            return cached
        try:
            with file_path.open("r", encoding="utf-8") as handle:
                rows = json.load(handle)
        except Exception:
            return None
        if not isinstance(rows, list) or len(rows) <= 2:
            return None
        # Filter out rows missing essential fields before building arrays.
        valid_rows = [
            r for r in rows
            if "close" in r and "timestamp" in r
            and float(r["close"]) > 0 and int(r["timestamp"]) > 0
        ]
        if len(valid_rows) <= 2:
            return None
        closes = np.array([float(r["close"]) for r in valid_rows], dtype=np.float32)
        net_volumes = np.array([float(r.get("net_volume", 0.0)) for r in valid_rows], dtype=np.float32)
        buy_volumes = np.array([float(r.get("buy_volume", 0.0)) for r in valid_rows], dtype=np.float32)
        sell_volumes = np.array([float(r.get("sell_volume", 0.0)) for r in valid_rows], dtype=np.float32)
        timestamps = np.array([int(r["timestamp"]) for r in valid_rows], dtype=np.int64)
        payload = {
            "closes": closes,
            "net_volumes": net_volumes,
            "buy_volumes": buy_volumes,
            "sell_volumes": sell_volumes,
            "timestamps": timestamps,
        }
        self._file_cache[cache_key] = payload
        while len(self._file_cache) > self._file_cache_limit:
            self._file_cache.popitem(last=False)
        return payload

    def _maybe_collect_horizon_metrics(
        self,
        *,
        timestamp: int,
        end_index: int,
        current_price: float,
        net_volumes: np.ndarray,
        closes: np.ndarray,
        timestamps: np.ndarray,
        horizon_returns: Dict[int, List[float]],
        horizon_volumes: Dict[int, List[float]],
    ) -> Dict[int, float]:
        sample_returns: Dict[int, float] = {}
        if not self._horizon_windows or current_price <= 0:
            return sample_returns
        for horizon in self._horizon_windows:
            target_ts = timestamp + horizon
            future_idx = int(np.searchsorted(timestamps, target_ts, side="left"))
            if future_idx < end_index or future_idx >= closes.shape[0]:
                continue
            future_price = float(closes[future_idx])
            if future_price <= 0:
                continue
            ret = float(np.log(future_price) - np.log(current_price))
            horizon_returns[horizon].append(ret)
            sample_returns[horizon] = ret
            if future_idx > end_index:
                vol_slice = np.abs(net_volumes[end_index:future_idx])
                if vol_slice.size:
                    horizon_volumes[horizon].append(float(np.sum(vol_slice)))
        return sample_returns

    def _build_keyword_map(self) -> Dict[str, set[str]]:
        tokens: set[str] = set(getattr(self, "_historical_tokens", set()))
        if not tokens:
            path = self.data_dir.parent / f"pair_index_{PRIMARY_CHAIN}.json"
            if path.exists():
                with path.open("r", encoding="utf-8") as f:
                    pairs = json.load(f)
                for info in pairs.values():
                    symbol = str(info.get("symbol", "")).upper()
                    if not symbol:
                        continue
                    for token in re.split(r"[-/ ]", symbol):
                        token = token.strip().upper()
                        if token:
                            tokens.add(token)
        if not tokens:
            tokens.update(TOKEN_SYNONYMS.keys())

        keyword_map: Dict[str, set[str]] = {}
        for token in tokens:
            synonyms = {token.lower(), token}
            synonyms.add(f"${token.lower()}")
            if token.startswith("W") and len(token) > 1:
                naked = token[1:]
                synonyms.add(naked.lower())
                synonyms.add(naked)
                synonyms.add(f"${naked.lower()}")
            synonyms.update(TOKEN_SYNONYMS.get(token, []))
            for syn in synonyms:
                syn_l = syn.lower()
                if not syn_l:
                    continue
                keyword_map.setdefault(syn_l, set()).add(token)
        return keyword_map

    def _load_news(self) -> List[Dict[str, Any]]:
        cache_dir = Path(os.getenv("NEWS_CACHE_PATH", "data/news"))
        cache_dir.mkdir(parents=True, exist_ok=True)
        since_ts = max(0, self.ohlc_start_ts - self.news_horizon)

        # On cold start, only load cached news to avoid blocking startup
        # with expensive network I/O.  News will be enriched on subsequent cycles.
        cold_start_fast = os.getenv("NEWS_SKIP_ON_COLD_START", "0").lower() in {"1", "true", "yes", "on"}

        frames: List[pd.DataFrame] = []

        # These functions will try to download from network if caches don't exist.
        # On cold start, only load from existing caches (no network I/O).
        if cold_start_fast:
            for parquet_path in [
                cache_dir / "cryptocompare_news.parquet",
                Path("data/news/cryptonews.parquet"),
                Path("data/arweave_mirror_news.parquet"),
                cache_dir / "rss_news.parquet",
                Path(os.getenv("ETHICAL_NEWS_PATH", "data/news/ethical_news.parquet")),
                cache_dir / "cryptopanic_news.parquet",
            ]:
                if parquet_path.exists():
                    try:
                        df = pd.read_parquet(parquet_path)
                        if not df.empty:
                            frames.append(df)
                    except Exception:
                        pass
        else:
            cc_df = self._load_cryptocompare_news(cache_dir / "cryptocompare_news.parquet", since_ts)
            if cc_df is not None:
                frames.append(cc_df)

            hf_df = self._load_cryptonews_dataset(Path("data/news/cryptonews.parquet"), since_ts)
            if hf_df is not None:
                frames.append(hf_df)

            arweave_df = self._load_arweave_news(Path("data/arweave_mirror_news.parquet"), since_ts)
            if arweave_df is not None:
                frames.append(arweave_df)

        # RSS/ethical/CryptoPanic involve network I/O — defer on cold start
        if not cold_start_fast:
            rss_df = self._load_rss_news(cache_dir / "rss_news.parquet", since_ts)
            if rss_df is not None:
                frames.append(rss_df)

            ethical_path = Path(os.getenv("ETHICAL_NEWS_PATH", "data/news/ethical_news.parquet"))
            self._ensure_ethical_news_cache(ethical_path, since_ts)
            ethical_df = self._load_ethical_news(ethical_path, since_ts)
            if ethical_df is not None:
                frames.append(ethical_df)

            cryptopanic_df = self._load_cryptopanic_news(cache_dir / "cryptopanic_news.parquet", since_ts)
            if cryptopanic_df is not None:
                frames.append(cryptopanic_df)
        else:
            # Still load from existing parquet caches if available (no network)
            rss_cache = cache_dir / "rss_news.parquet"
            if rss_cache.exists():
                try:
                    rss_df = pd.read_parquet(rss_cache)
                    if not rss_df.empty:
                        frames.append(rss_df)
                except Exception:
                    pass
            ethical_path = Path(os.getenv("ETHICAL_NEWS_PATH", "data/news/ethical_news.parquet"))
            if ethical_path.exists():
                ethical_df = self._load_ethical_news(ethical_path, since_ts)
                if ethical_df is not None:
                    frames.append(ethical_df)
            cp_cache = cache_dir / "cryptopanic_news.parquet"
            if cp_cache.exists():
                try:
                    cp_df = pd.read_parquet(cp_cache)
                    if not cp_df.empty:
                        frames.append(cp_df)
                except Exception:
                    pass

        archive_path = Path(os.getenv("CRYPTOPANIC_ARCHIVE_PATH", "data/news/cryptopanic_archive.parquet"))
        if archive_path.exists():
            try:
                archive_df = pd.read_parquet(archive_path)
                if not archive_df.empty:
                    archive_df = archive_df[["timestamp", "headline", "article", "sentiment", "tokens"]]
                    frames.append(archive_df)
            except Exception:
                pass
        if not cold_start_fast:
            try:
                from services.news_router import FreeNewsRouter

                router = FreeNewsRouter()
                window_df = router.window(start_ts=since_ts, end_ts=int(time.time()))
                if window_df is not None and not window_df.empty:
                    frames.append(window_df)
            except Exception:
                pass

        if not frames:
            # Attempt to bootstrap minimal news from local CSV/JSON if remote sources are unavailable
            bootstrap_path = cache_dir / "bootstrap_news.json"
            if bootstrap_path.exists():
                try:
                    payload = json.loads(bootstrap_path.read_text(encoding="utf-8"))
                    if isinstance(payload, list):
                        frames.append(pd.DataFrame(payload))
                except Exception:
                    pass

        if not frames:
            return []

        df = pd.concat(frames, ignore_index=True)
        df = df.dropna(subset=["article"])
        df["headline"] = df["headline"].fillna("")
        df["sentiment"] = df["sentiment"].fillna("neutral")
        df["tokens"] = df["tokens"].apply(lambda values: [t for t in values if t])
        df = df[df["tokens"].map(bool)]
        df = df[df["timestamp"] >= since_ts]
        df = df.drop_duplicates(subset=["timestamp", "headline", "article"])
        df = df.sort_values("timestamp").reset_index(drop=True)

        items: List[Dict[str, Any]] = []
        self.news_index = {}
        self._headline_samples.extend([h for h in df["headline"].tolist() if h])

        for _, row in df.iterrows():
            tokens = {self._normalize_token(t) for t in row["tokens"]}
            tokens = {t for t in tokens if t}
            if not tokens:
                continue
            article_text = str(row["article"]).strip()
            if not article_text:
                continue
            headline = str(row["headline"]).strip() or article_text[:256]
            sentiment = str(row["sentiment"]).strip() or "neutral"
            item = {
                "timestamp": int(row["timestamp"]),
                "headline": headline,
                "article": article_text,
                "sentiment": sentiment,
                "tokens": tokens,
            }
            idx = len(items)
            items.append(item)
            for token in tokens:
                self.news_index.setdefault(token, []).append(idx)

        for token, indices in self.news_index.items():
            indices.sort()

        return items

    def _ensure_ethical_news_cache(self, path: Path, since_ts: int) -> None:
        refresh_interval = int(os.getenv("ETHICAL_NEWS_REFRESH_SEC", "1800"))
        # During cold-start, skip expensive news crawling to avoid blocking
        # startup for 5+ minutes.  News will be populated on the next cycle.
        cold_start_skip = os.getenv("NEWS_SKIP_ON_COLD_START", "1").lower() in {"1", "true", "yes", "on"}
        if cold_start_skip and not path.exists():
            log_message("training", "skipping ethical news harvest on cold start (NEWS_SKIP_ON_COLD_START=1)", severity="info")
            return
        now = time.time()
        if path.exists():
            try:
                if (now - path.stat().st_mtime) < refresh_interval:
                    return
            except OSError:
                pass
        try:
            from services.news_ingestor import EthicalNewsIngestor
        except Exception:
            return
        tokens: Set[str] = set()
        for pair in top_pairs(limit=self.max_files or 10):
            for part in pair.split("-"):
                part = part.strip().upper()
                if part:
                    tokens.add(part)
        if not tokens:
            tokens = {"BTC", "ETH", "USDC", "DAI"}
        ingestor = EthicalNewsIngestor(output_path=path)
        try:
            harvested = ingestor.harvest(tokens=tokens, start_ts=since_ts, end_ts=int(now))
        except Exception:
            harvested = []
        schedule_path = Path(os.getenv("ETHICAL_NEWS_WINDOWS_PATH", "config/news_windows.json"))
        try:
            ingestor.harvest_schedule_file(schedule_path, fallback_tokens=tokens)
        except Exception:
            pass
        if harvested:
            return
        self._mirror_local_news_sources(path, since_ts)

    def _mirror_local_news_sources(self, path: Path, since_ts: int) -> bool:
        candidates = [
            Path("data/arweave_mirror_news.parquet"),
            Path("data/news/rss_news.parquet"),
            Path("data/news/cryptocompare_news.parquet"),
            Path("data/news/cryptonews.parquet"),
        ]
        frames: List[pd.DataFrame] = []
        for candidate in candidates:
            if not candidate.exists():
                continue
            try:
                df = pd.read_parquet(candidate)
            except Exception:
                continue
            if "timestamp" not in df.columns:
                continue
            filtered = df[pd.to_numeric(df["timestamp"], errors="coerce") >= since_ts].copy()
            if filtered.empty:
                continue
            frames.append(filtered)
        if not frames:
            return False
        merged = pd.concat(frames, ignore_index=True)
        merged["headline"] = merged.get("headline", "")
        merged["article"] = merged.get("article", merged.get("summary", ""))
        merged["sentiment"] = merged.get("sentiment", "neutral").fillna("neutral")

        def _coerce_tokens(raw: Any) -> List[str]:
            if isinstance(raw, list):
                return [str(token).upper() for token in raw if token]
            if isinstance(raw, str):
                try:
                    parsed = json.loads(raw)
                    if isinstance(parsed, list):
                        return [str(token).upper() for token in parsed if token]
                except Exception:
                    return []
            return []

        merged["tokens"] = merged.get("tokens", pd.Series([[]] * len(merged))).apply(_coerce_tokens)
        merged = merged[merged["tokens"].map(bool)]
        if merged.empty:
            return False
        merged = merged.sort_values("timestamp")
        payload = merged[["timestamp", "headline", "article", "sentiment", "tokens"]]
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            payload.to_parquet(path, index=False)
            log_message(
                "training",
                "ethical news cache mirrored from local archives",
                severity="info",
                details={"rows": int(payload.shape[0])},
            )
            return True
        except Exception:
            return False

    def _load_news_window_schedule(self) -> Dict[str, List[Tuple[int, int]]]:
        schedule_path = Path(os.getenv("ETHICAL_NEWS_WINDOWS_PATH", "config/news_windows.json"))
        if not schedule_path.exists():
            return {}
        try:
            raw = json.loads(schedule_path.read_text(encoding="utf-8"))
        except Exception:
            return {}
        schedule: Dict[str, List[Tuple[int, int]]] = {}
        for entry in raw:
            if not isinstance(entry, dict):
                continue
            tokens = [str(token).upper() for token in entry.get("tokens", []) if token]
            if not tokens:
                continue
            start_ts = self._coerce_timestamp(entry.get("start_ts") or entry.get("start"))
            end_ts = self._coerce_timestamp(entry.get("end_ts") or entry.get("end"))
            if start_ts is None or end_ts is None:
                continue
            window = (min(start_ts, end_ts), max(start_ts, end_ts))
            for token in tokens:
                schedule.setdefault(token, []).append(window)
        return schedule

    @staticmethod
    def _coerce_timestamp(value: Any) -> Optional[int]:
        if value is None:
            return None
        if isinstance(value, (int, float)):
            return int(value)
        if isinstance(value, str):
            try:
                dt = datetime.fromisoformat(value)
            except Exception:
                return None
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return int(dt.timestamp())
        return None

    def _load_cryptocompare_news(self, cache_path: Path, since_ts: int) -> Optional[pd.DataFrame]:
        df: Optional[pd.DataFrame] = None
        if cache_path.exists():
            try:
                df = pd.read_parquet(cache_path)
            except Exception:
                cache_path.unlink(missing_ok=True)
                df = None
        if df is None or df.empty:
            df = self._download_cryptocompare_news(since_ts)
            if df is None or df.empty:
                return None
            try:
                df.to_parquet(cache_path, index=False)
            except Exception:
                pass

        df = df.copy()
        df["timestamp"] = pd.to_numeric(df.get("timestamp"), errors="coerce")
        df["article"] = df.get("article", pd.Series("", index=df.index)).astype(str)
        df = df.dropna(subset=["timestamp"])
        df["timestamp"] = df["timestamp"].astype(np.int64)
        df["headline"] = df.get("headline", pd.Series("", index=df.index)).astype(str)
        df["sentiment"] = df.get("sentiment", pd.Series("neutral", index=df.index)).astype(str)

        def extract_tokens(row: pd.Series) -> List[str]:
            seeds = row.get("tokens")
            if isinstance(seeds, (list, tuple, set)):
                seed_list = list(seeds)
            elif isinstance(seeds, np.ndarray):
                seed_list = seeds.tolist()
            elif seeds is None:
                seed_list = []
            elif isinstance(seeds, str):
                seed_list = [seeds]
            else:
                try:
                    seed_list = [] if pd.isna(seeds) else [seeds]
                except Exception:
                    seed_list = [seeds]
            tokens = self._collect_tokens(text=row.get("article", ""), seed_tokens=seed_list)
            return sorted(tokens)

        df["tokens"] = df.apply(extract_tokens, axis=1, result_type="reduce")
        df = df[df["tokens"].map(bool)]
        for col in ("headline", "article", "sentiment"):
            if col not in df.columns:
                df[col] = ""
        return df[["timestamp", "headline", "article", "sentiment", "tokens"]]

    def _load_knowledge_documents(self) -> List[Dict[str, Any]]:
        if os.getenv("KNOWLEDGE_DOCS_ENABLED", "1").strip().lower() in {"0", "false", "no", "off"}:
            return []
        try:
            import os as _os
            if not _os.getenv("DJANGO_SETTINGS_MODULE"):
                _os.environ["DJANGO_SETTINGS_MODULE"] = "coolcrypto_dashboard.settings"
            import django
            django.setup()
            from core.models import KnowledgeDocument
            limit = max(10, int(os.getenv("KNOWLEDGE_DOCS_LIMIT", "200")))
            rows = KnowledgeDocument.objects.order_by("-created_at")[:limit]
            payload = []
            for row in rows:
                payload.append(
                    {
                        "title": row.title,
                        "body": row.body,
                        "source": row.source,
                        "citation": row.citation_apa,
                    }
                )
            return payload
        except Exception:
            return []

    def _load_rss_news(self, cache_path: Path, since_ts: int) -> Optional[pd.DataFrame]:
        feeds = os.getenv(
            "CRYPTO_RSS_FEEDS",
            ",".join(
                [
                    "https://www.coindesk.com/arc/outboundfeeds/rss/",
                    "https://cointelegraph.com/rss",
                    "https://decrypt.co/feed",
                    "https://news.bitcoin.com/feed/",
                ]
            ),
        )
        feed_urls = [url.strip() for url in feeds.split(",") if url.strip()]
        if not feed_urls:
            return None
        df: Optional[pd.DataFrame] = None
        if cache_path.exists():
            try:
                df = pd.read_parquet(cache_path)
            except Exception:
                cache_path.unlink(missing_ok=True)
                df = None
        refresh_needed = df is None or df.empty or (df["timestamp"].min() > since_ts if df is not None else True)
        if refresh_needed:
            rss_timeout = max(3, int(os.getenv("RSS_FEED_TIMEOUT", "8")))
            collected: List[Dict[str, Any]] = []
            for url in feed_urls:
                try:
                    resp = requests.get(url, timeout=rss_timeout)
                    resp.raise_for_status()
                    root = ET.fromstring(resp.content)
                except Exception:
                    continue
                channel = root.find("channel")
                items = channel.findall("item") if channel is not None else root.findall("item")
                for item in items:
                    title = (item.findtext("title") or "").strip()
                    description = (item.findtext("description") or "").strip()
                    content = (item.findtext("{http://purl.org/rss/1.0/modules/content/}encoded") or "").strip()
                    article_body = "\n".join(part for part in (description, content) if part)
                    article_text = (article_body or title).strip()
                    if not article_text:
                        continue
                    pub_date = item.findtext("pubDate") or item.findtext("published")
                    try:
                        dt = parsedate_to_datetime(pub_date) if pub_date else None
                        if dt is None:
                            continue
                        if dt.tzinfo is None:
                            dt = dt.replace(tzinfo=timezone.utc)
                        ts_int = int(dt.timestamp())
                    except Exception:
                        continue
                    if ts_int < since_ts:
                        continue
                    categories = item.findall("category")
                    seeds = [cat.text for cat in categories if cat is not None and cat.text]
                    link = item.findtext("link") or ""
                    tokens = self._collect_tokens(text=f"{title}\n{article_text}\n{link}", seed_tokens=seeds)
                    if not tokens:
                        continue
                    collected.append(
                        {
                            "timestamp": ts_int,
                            "headline": title[:256],
                            "article": article_text[:2048],
                            "sentiment": "neutral",
                            "tokens": sorted(tokens),
                        }
                    )
            if not collected:
                return None
            df = pd.DataFrame(collected)
            try:
                df.to_parquet(cache_path, index=False)
            except Exception:
                pass
        if df is None or df.empty:
            return None
        df = df.copy()
        df["timestamp"] = pd.to_numeric(df.get("timestamp"), errors="coerce")
        df = df.dropna(subset=["timestamp"])
        df["timestamp"] = df["timestamp"].astype(np.int64)
        df = df[df["timestamp"] >= since_ts]
        if df.empty:
            return None
        df["headline"] = df.get("headline", pd.Series("", index=df.index)).astype(str)
        df["article"] = df.get("article", pd.Series("", index=df.index)).astype(str)
        df["sentiment"] = df.get("sentiment", pd.Series("neutral", index=df.index)).astype(str)
        df["tokens"] = df.get("tokens", pd.Series([[]] * len(df), index=df.index)).apply(
            lambda values: [self._normalize_token(tok) for tok in values if self._normalize_token(tok)]
        )
        df = df[df["tokens"].map(bool)]
        if df.empty:
            return None
        return df[["timestamp", "headline", "article", "sentiment", "tokens"]]

    def _load_ethical_news(self, path: Path, since_ts: int) -> Optional[pd.DataFrame]:
        if not path.exists():
            return None
        try:
            df = pd.read_parquet(path)
        except Exception:
            return None
        if df.empty:
            return None
        df = df.copy()
        df["timestamp"] = pd.to_numeric(df.get("timestamp"), errors="coerce")
        df = df.dropna(subset=["timestamp"])
        if df.empty:
            return None
        df["timestamp"] = df["timestamp"].astype(np.int64)
        df = df[df["timestamp"] >= since_ts]
        if df.empty:
            return None
        df["headline"] = df.get("headline", pd.Series("", index=df.index)).astype(str)
        df["article"] = df.get("article", pd.Series("", index=df.index)).astype(str)
        sentiments = df.get("sentiment")
        if sentiments is None:
            df["sentiment"] = "neutral"
        else:
            df["sentiment"] = sentiments.astype(str).where(sentiments.astype(bool), "neutral")

        def _coerce_tokens(raw: Any) -> List[str]:
            if isinstance(raw, (list, tuple, set)):
                seq = list(raw)
            elif isinstance(raw, np.ndarray):
                seq = raw.tolist()
            elif isinstance(raw, str):
                seq = re.findall(r"[A-Za-z0-9$]{2,}", raw)
            elif raw is None:
                seq = []
            else:
                try:
                    seq = list(raw)
                except Exception:
                    seq = []
            normalized = [self._normalize_token(tok) for tok in seq if self._normalize_token(tok)]
            return sorted({tok for tok in normalized if tok})

        df["tokens"] = df.get("tokens", pd.Series([[]] * len(df), index=df.index)).apply(_coerce_tokens)
        df = df[df["tokens"].map(bool)]
        if df.empty:
            return None
        return df[["timestamp", "headline", "article", "sentiment", "tokens"]]

    def _load_cryptonews_dataset(self, path: Path, since_ts: int) -> Optional[pd.DataFrame]:
        if not path.exists():
            return None
        try:
            df = pd.read_parquet(path)
        except Exception:
            return None
        if df.empty:
            return None

        df = df.copy()
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce")
        elif "datetime" in df.columns:
            df["timestamp"] = pd.to_datetime(df["datetime"], errors="coerce", utc=True).astype("int64") // 10**9
        else:
            return None
        df = df.dropna(subset=["timestamp"])
        df["timestamp"] = df["timestamp"].astype(np.int64)
        df = df[df["timestamp"] >= since_ts]
        df["article"] = df.get("article", pd.Series("", index=df.index)).astype(str)

        def make_headline(text: str) -> str:
            words = text.strip().split()
            if not words:
                return ""
            snippet = " ".join(words[:16])
            return snippet[:256].strip().capitalize()

        sentiment_map = {0: "bearish", 1: "bullish"}
        df["headline"] = df.get("headline", pd.Series("", index=df.index))
        df["headline"] = df["headline"].where(df["headline"].astype(bool), df["article"].apply(make_headline))
        df["sentiment"] = df.get("label", pd.Series(index=df.index)).map(sentiment_map).fillna("neutral")
        df["tokens"] = df["article"].apply(lambda text: sorted(self._collect_tokens(text=text, seed_tokens=None)))
        df = df[df["tokens"].map(bool)]
        required_cols = ["timestamp", "headline", "article", "sentiment", "tokens"]
        for col in required_cols:
            if col not in df.columns:
                df[col] = [] if col == "tokens" else (0 if col == "timestamp" else "")
        df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce").fillna(0).astype(np.int64)
        return df[required_cols]

    def _load_arweave_news(self, path: Path, since_ts: int) -> Optional[pd.DataFrame]:
        if not path.exists():
            return None
        try:
            df = pd.read_parquet(path)
        except Exception:
            return None
        if df.empty:
            return None

        df = df.copy()
        if "timestamp" not in df.columns:
            if "datetime" in df.columns:
                df["timestamp"] = pd.to_datetime(df["datetime"], errors="coerce", utc=True).astype("int64") // 10**9
            else:
                return None
        df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce")
        df = df.dropna(subset=["timestamp"])
        df["timestamp"] = df["timestamp"].astype(np.int64)
        df = df[df["timestamp"] >= since_ts]

        def build_seeds(raw: Any) -> List[Any]:
            if isinstance(raw, (list, tuple, set)):
                return list(raw)
            if isinstance(raw, str):
                try:
                    parsed = ast.literal_eval(raw)
                    if isinstance(parsed, (list, tuple, set)):
                        return list(parsed)
                except Exception:
                    pass
                return [raw]
            return []

        def build_article(row: pd.Series) -> str:
            title = str(row.get("title") or "").strip()
            description = str(row.get("description") or "").strip()
            pieces = [piece for piece in (title, description) if piece]
            return "\n".join(pieces).strip()

        df["headline"] = df.get("title", pd.Series(index=df.index, dtype=str)).fillna("")
        df["sentiment"] = "neutral"
        df["article"] = df.apply(build_article, axis=1)
        df = df[df["article"].astype(str).str.strip().astype(bool)]
        if df.empty:
            return None
        df["headline"] = df["headline"].replace("", np.nan)
        df["headline"] = df["headline"].fillna(df["article"].apply(lambda text: text.split("\n", 1)[0][:256]))
        df["tokens"] = df.apply(
            lambda row: sorted(
                self._collect_tokens(text=row["article"], seed_tokens=build_seeds(row.get("matched_terms")))
            ),
            axis=1,
            result_type="reduce",
        )
        df = df[df["tokens"].map(bool)]
        if df.empty:
            return None
        return df[["timestamp", "headline", "article", "sentiment", "tokens"]]

    def _load_cryptopanic_news(self, cache_path: Path, since_ts: int) -> Optional[pd.DataFrame]:
        api_token = self._cryptopanic_token
        if not api_token:
            return None
        df: Optional[pd.DataFrame] = None
        if cache_path.exists():
            try:
                df = pd.read_parquet(cache_path)
            except Exception:
                cache_path.unlink(missing_ok=True)
                df = None
        refresh_needed = df is None or df.empty or ("timestamp" in df.columns and df["timestamp"].min() > since_ts)
        if refresh_needed:
            df = self._download_cryptopanic_news(api_token=api_token, since_ts=since_ts)
            if df is None or df.empty:
                return None
            try:
                df.to_parquet(cache_path, index=False)
            except Exception:
                pass
        if df is None or df.empty:
            return None
        df = df.copy()
        df["timestamp"] = pd.to_numeric(df.get("timestamp"), errors="coerce")
        df = df.dropna(subset=["timestamp"])
        if df.empty:
            return None
        df["timestamp"] = df["timestamp"].astype(np.int64)
        df = df[df["timestamp"] >= since_ts]
        if df.empty:
            return None
        df["headline"] = df.get("headline", pd.Series("", index=df.index)).astype(str)
        df["article"] = df.get("article", pd.Series("", index=df.index)).astype(str)
        df["sentiment"] = df.get("sentiment", pd.Series("neutral", index=df.index)).astype(str)

        def _normalize_news_tokens(raw: Any) -> List[str]:
            if isinstance(raw, (list, tuple, set)):
                source = list(raw)
            elif isinstance(raw, str):
                source = [raw]
            else:
                source = []
            normalized: List[str] = []
            for candidate in source:
                norm = self._normalize_token(candidate)
                if norm:
                    normalized.append(norm)
            return normalized

        df["tokens"] = df.get("tokens", pd.Series([[]] * len(df), index=df.index)).apply(_normalize_news_tokens)
        df = df[df["tokens"].map(bool)]
        if df.empty:
            return None
        return df[["timestamp", "headline", "article", "sentiment", "tokens"]]

    def _download_cryptopanic_news(self, api_token: str, since_ts: int) -> Optional[pd.DataFrame]:
        posts = self._fetch_cryptopanic_posts(
            api_token=api_token,
            since_ts=since_ts,
            currencies=None,
            until_ts=None,
            max_pages=self._cryptopanic_max_pages,
            limit=self._cryptopanic_default_limit,
        )
        if not posts:
            return None
        df = pd.DataFrame(
            [
                {
                    "timestamp": post["timestamp"],
                    "headline": post["headline"],
                    "article": post["article"],
                    "sentiment": post["sentiment"],
                    "tokens": post["tokens"],
                }
                for post in posts
            ]
        )
        return df if not df.empty else None

    def _fetch_cryptopanic_posts(
        self,
        *,
        api_token: str,
        since_ts: int,
        currencies: Optional[Iterable[str]],
        until_ts: Optional[int],
        max_pages: int,
        limit: int,
        deadline: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        if not api_token:
            return []
        endpoint = "https://cryptopanic.com/api/v1/posts/"
        tokens_filter = {str(t).upper() for t in (currencies or []) if t}
        params: Dict[str, Any] = {
            "auth_token": api_token,
            "kind": os.getenv("CRYPTOPANIC_KIND", "news"),
            "filter": os.getenv("CRYPTOPANIC_FILTER", "all"),
            "public": "true",
            "limit": max(5, min(100, limit)),
        }
        if tokens_filter:
            params["currencies"] = ",".join(sorted({tok.lower() for tok in tokens_filter}))
        if os.getenv("CRYPTOPANIC_INCLUDE_METADATA", "false").lower() in {"1", "true", "yes"}:
            params["metadata"] = "true"
        posts: List[Dict[str, Any]] = []
        next_url: Optional[str] = endpoint
        pages = 0
        had_error = False
        while next_url and pages < max_pages:
            if deadline and (deadline - time.time()) <= 0:
                break
            resp = None
            try:
                self._throttle_cryptopanic(deadline=deadline)
                timeout = self._cryptopanic_http_timeout
                if deadline:
                    timeout = max(1.0, min(timeout, deadline - time.time()))
                if next_url == endpoint:
                    resp = self._cryptopanic_session.get(next_url, params=params, timeout=timeout)
                else:
                    resp = self._cryptopanic_session.get(next_url, timeout=timeout)
                resp.raise_for_status()
                payload = resp.json()
            except Exception as exc:
                had_error = True
                self._register_news_network_failure(self._classify_news_error(exc))
                if resp is not None and 500 <= resp.status_code < 600:
                    time.sleep(self._cryptopanic_min_interval * 2)
                break
            results = payload.get("results") or []
            for item in results:
                published = item.get("published_at") or item.get("created_at")
                ts = pd.to_datetime(published, errors="coerce", utc=True)
                if ts is None or pd.isna(ts):
                    continue
                ts_int = int(ts.timestamp())
                if ts_int < since_ts:
                    continue
                if until_ts and ts_int > until_ts:
                    continue
                seed_tokens: List[str] = []
                for currency in item.get("currencies") or []:
                    code = currency.get("code")
                    slug = currency.get("slug")
                    if code:
                        seed_tokens.append(code)
                    if slug:
                        seed_tokens.append(slug)
                description = item.get("description") or item.get("body") or ""
                title = str(item.get("title") or "").strip()
                text = f"{title}\n{description}"
                tokens = self._collect_tokens(text=text, seed_tokens=seed_tokens)
                if tokens_filter and not tokens:
                    tokens.update(tokens_filter)
                if not tokens:
                    continue
                sentiment = item.get("sentiment")
                if not sentiment:
                    votes = item.get("votes") or {}
                    sentiment = votes.get("sentiment") or "neutral"
                slug = item.get("slug") or ""
                fallback_url = f"https://cryptopanic.com/news/{slug}/" if slug else ""
                source_url = item.get("url") or fallback_url
                domain = item.get("domain") or ""
                metadata = item.get("metadata") or {}
                info_lines: List[str] = []
                if metadata:
                    impact = metadata.get("impact")
                    if impact:
                        info_lines.append(f"Impact: {impact}")
                    confidence = metadata.get("confidence")
                    if confidence:
                        info_lines.append(f"Confidence: {confidence}")
                    labels = metadata.get("labels")
                    if isinstance(labels, list) and labels:
                        info_lines.append("Labels: " + ", ".join(labels[:5]))
                if item.get("kind"):
                    info_lines.append(f"Kind: {item['kind']}")
                if domain:
                    info_lines.append(f"Source: {domain}")
                if source_url:
                    info_lines.append(f"Link: {source_url}")
                info_lines.append("Focus tokens: " + ", ".join(sorted(tokens)))
                article_parts = [description.strip(), "\n".join(info_lines)]
                article = "\n\n".join(part for part in article_parts if part).strip()[:2048]
                posts.append(
                    {
                        "timestamp": ts_int,
                        "headline": title[:256] if title else "Crypto market update",
                        "article": article if article else (title or description),
                        "sentiment": str(sentiment or "neutral"),
                        "tokens": sorted(tokens),
                    }
                )
            next_url = payload.get("next")
            pages += 1
            if not results:
                break
        if not had_error:
            self._clear_news_network_outage()
        return posts

    def _throttle_cryptopanic(self, deadline: Optional[float] = None) -> None:
        now = time.time()
        while self._cryptopanic_request_log and now - self._cryptopanic_request_log[0] > 60.0:
            self._cryptopanic_request_log.popleft()
        if self._cryptopanic_request_log:
            elapsed = now - self._cryptopanic_request_log[-1]
            if elapsed < self._cryptopanic_min_interval:
                sleep_dur = self._cryptopanic_min_interval - elapsed
                if deadline:
                    sleep_dur = max(0.0, min(sleep_dur, deadline - time.time()))
                if sleep_dur > 0:
                    time.sleep(sleep_dur)
        if len(self._cryptopanic_request_log) >= self._cryptopanic_rate_limit:
            wait = 60.0 - (now - self._cryptopanic_request_log[0])
            if wait > 0:
                sleep_dur = wait
                if deadline:
                    sleep_dur = max(0.0, min(wait, deadline - time.time()))
                if sleep_dur > 0:
                    time.sleep(sleep_dur)
        self._cryptopanic_request_log.append(time.time())

    def _news_network_outage_active(self, now: Optional[float] = None) -> bool:
        now = now or time.time()
        if self._news_network_backoff_until > now:
            return True
        if self._news_network_backoff_until:
            self._news_network_backoff_until = 0.0
            self._news_network_failures = 0
        return False

    def _clear_news_network_outage(self) -> None:
        self._news_network_failures = 0
        self._news_network_backoff_until = 0.0

    def _classify_news_error(self, exc: BaseException) -> str:
        if isinstance(exc, (req_exc.Timeout, req_exc.ConnectTimeout, req_exc.ReadTimeout, TimeoutError)):
            return "timeout"
        if isinstance(exc, socket.gaierror):
            return "dns"
        message = str(exc).lower()
        if any(hint in message for hint in _NEWS_DNS_ERROR_HINTS):
            return "dns"
        if isinstance(exc, req_exc.ConnectionError):
            return "network"
        return "other"

    def _register_news_network_failure(self, reason: str) -> None:
        now = time.time()
        self._news_network_failures += 1
        exponent = min(6, max(0, self._news_network_failures - 1))
        backoff = min(
            self._news_network_backoff_max,
            self._news_network_backoff_base * (self._news_network_backoff_growth ** exponent),
        )
        self._news_network_backoff_until = max(self._news_network_backoff_until, now + backoff)
        if now - self._news_network_last_log >= 30.0:
            log_message(
                "training",
                "news network outage detected; pausing enrichment",
                severity="warning",
                details={
                    "reason": reason,
                    "backoff_sec": round(max(0.0, self._news_network_backoff_until - now), 2),
                },
            )
            self._news_network_last_log = now

    def _augment_news_from_cryptopanic(
        self,
        tokens_upper: Set[str],
        start_ts: int,
        end_ts: int,
        *,
        max_pages: Optional[int] = None,
        deadline: Optional[float] = None,
    ) -> None:
        if not self._cryptopanic_token or not tokens_upper:
            return
        if deadline and (deadline - time.time()) <= 0:
            return
        key = "|".join(sorted(tokens_upper))
        window_bucket = f"{key}:{int(start_ts // 3600)}:{int(end_ts // 3600)}"
        if window_bucket in self._cryptopanic_failed_windows:
            return
        last_fetch = self._cryptopanic_last_fetch.get(key, 0.0)
        if time.time() - last_fetch < self._cryptopanic_cooldown:
            return
        page_limit = max_pages or self._cryptopanic_max_pages
        page_limit = max(1, min(page_limit, self._cryptopanic_max_pages))
        posts = self._fetch_cryptopanic_posts(
            api_token=self._cryptopanic_token,
            since_ts=max(0, start_ts),
            currencies=tokens_upper,
            until_ts=end_ts,
            max_pages=max(1, min(3, page_limit)),
            limit=max(5, min(40, self._cryptopanic_default_limit)),
            deadline=deadline,
        )
        if not posts:
            self._cryptopanic_failed_windows.add(window_bucket)
            self._cryptopanic_last_fetch[key] = time.time()
            return
        for post in posts:
            digest = f"{post['timestamp']}:{post['headline']}"
            if digest in self._news_seen_keys:
                continue
            entry = {
                "timestamp": post["timestamp"],
                "headline": post["headline"],
                "article": post["article"],
                "sentiment": post["sentiment"],
                "tokens": set(post["tokens"]),
            }
            self.news_items.append(entry)
            idx = len(self.news_items) - 1
            self._news_seen_keys.add(digest)
            for token in entry["tokens"]:
                token_upper = token.upper()
                bucket = self.news_index.setdefault(token_upper, [])
                bucket.append(idx)
        for token, indices in self.news_index.items():
            self.news_index[token] = sorted(set(indices))
        self._cryptopanic_last_fetch[key] = time.time()

    def _augment_news_from_ethics(
        self,
        tokens_upper: Set[str],
        start_ts: int,
        end_ts: int,
        *,
        deadline: Optional[float] = None,
    ) -> bool:
        if not tokens_upper:
            return False
        if deadline and (deadline - time.time()) < self._news_backfill_min_budget:
            return False
        try:
            from services.news_ingestor import EthicalNewsIngestor
        except Exception as exc:
            log_message(
                "training",
                f"ethical news ingestion unavailable: {exc}",
                severity="warning",
            )
            return False
        try:
            ingestor = EthicalNewsIngestor()
            windows: List[Tuple[int, int]] = [(int(start_ts), int(end_ts))]
            history_days = int(os.getenv("ETHICAL_NEWS_HISTORY_DAYS", "7"))
            if history_days > 0:
                offset = history_days * 24 * 3600
                windows.append((max(0, start_ts - offset), max(0, end_ts - offset)))
            for token in tokens_upper:
                for win in self._news_window_schedule.get(token, []):
                    windows.append(win)
            rows = ingestor.harvest_windows(tokens=tokens_upper, ranges=windows, deadline=deadline)
        except Exception as exc:
            log_message("training", f"ethical news ingest failed: {exc}", severity="warning")
            return False
        if not rows:
            return False
        added = 0
        for row in rows:
            tokens = {token.upper() for token in row.get("tokens") or []}
            if not tokens:
                continue
            ts = int(row.get("timestamp", start_ts))
            entry = {
                "timestamp": ts,
                "headline": row.get("headline"),
                "article": row.get("article"),
                "sentiment": row.get("sentiment", "neutral"),
                "tokens": tokens,
                "source": row.get("source"),
                "url": row.get("url"),
            }
            digest = f"{ts}:{entry['headline']}"
            if digest in self._news_seen_keys:
                continue
            self.news_items.append(entry)
            idx = len(self.news_items) - 1
            self._news_seen_keys.add(digest)
            for token in tokens:
                bucket = self.news_index.setdefault(token, [])
                bucket.append(idx)
            added += 1
        if added:
            for token in tokens_upper:
                bucket = self.news_index.get(token)
                if bucket:
                    self.news_index[token] = sorted(set(bucket))
            return True
        return False

    def request_news_backfill(
        self,
        *,
        symbols: Sequence[str],
        lookback_sec: int = 2 * 24 * 3600,
        center_ts: Optional[int] = None,
        deadline: Optional[float] = None,
        max_pages: Optional[int] = None,
    ) -> bool:
        """Fetch additional news for the supplied symbols.

        Returns True if at least one new article is added to ``self.news_items``.
        """

        if not symbols:
            return False
        if deadline and (deadline - time.time()) <= 0:
            return False
        now = time.time()
        if self._news_network_outage_active(now):
            if now - self._news_network_last_log >= 30.0:
                log_message(
                    "training",
                    "news enrichment cooling down after network failures",
                    severity="warning",
                    details={"resume_in": round(max(0.0, self._news_network_backoff_until - now), 2)},
                )
                self._news_network_last_log = now
            return False
        ts_center = center_ts or int(time.time())
        start_ts = ts_center - abs(int(lookback_sec))
        end_ts = ts_center + max(3600, abs(int(lookback_sec)) // 2)
        page_cap = max_pages or self._cryptopanic_max_pages
        page_cap = max(1, min(page_cap, self._cryptopanic_max_pages))
        added = False
        for symbol in symbols:
            if deadline and (deadline - time.time()) <= 0:
                break
            tokens = [part.strip().upper() for part in re.split(r"[-/ ]", str(symbol)) if part.strip()]
            token_set = {tok for tok in tokens if tok}
            if not token_set:
                continue
            window_key = self._news_backfill_window_key(token_set, start_ts, lookback_sec)
            if self._is_news_backfill_recent(window_key):
                continue
            before = len(self.news_items)
            # Estimate pages based on remaining budget so we return before the guardian timeout.
            effective_pages = page_cap
            if deadline:
                remaining = max(0.0, deadline - time.time())
                # Roughly cap to how many requests fit inside the remaining window.
                per_request_budget = max(1.0, self._cryptopanic_http_timeout)
                est_pages = int(max(1.0, remaining // per_request_budget))
                effective_pages = max(1, min(page_cap, est_pages))
            self._augment_news_from_cryptopanic(
                token_set,
                start_ts,
                end_ts,
                max_pages=effective_pages,
                deadline=deadline,
            )
            if self._news_network_outage_active(time.time()):
                self._mark_news_backfill(window_key)
                break
            if len(self.news_items) > before:
                added = True
            else:
                if deadline and (deadline - time.time()) < self._news_backfill_min_budget:
                    self._mark_news_backfill(window_key)
                    continue
                if self._augment_news_from_ethics(token_set, start_ts, end_ts, deadline=deadline):
                    added = True
            self._mark_news_backfill(window_key)
        if added:
            self._clear_news_network_outage()
        return added

    def _news_backfill_window_key(self, tokens: Set[str], start_ts: int, lookback_sec: int) -> str:
        token_key = "|".join(sorted(tokens))
        bucket_span = max(60, min(self._news_backfill_bucket, abs(int(lookback_sec)) or 60))
        bucket_slot = int(start_ts // bucket_span)
        return f"{token_key}:{bucket_span}:{bucket_slot}"

    def _is_news_backfill_recent(self, window_key: str) -> bool:
        last = self._news_backfill_log.get(window_key, 0.0)
        if not last:
            return False
        return (time.time() - last) < self._news_backfill_cooldown

    def _mark_news_backfill(self, window_key: str) -> None:
        self._news_backfill_log[window_key] = time.time()
        if len(self._news_backfill_log) > 2048:
            cutoff = time.time() - (self._news_backfill_cooldown * 2)
            stale = [key for key, ts in self._news_backfill_log.items() if ts < cutoff]
            for key in stale:
                self._news_backfill_log.pop(key, None)

    def _download_cryptocompare_news(self, since_ts: int) -> Optional[pd.DataFrame]:
        url = "https://min-api.cryptocompare.com/data/v2/news/"
        params = {
            "lang": "EN",
            "extraParams": "CoolCryptoUtilities",
        }
        collected: List[Dict[str, Any]] = []
        lts: Optional[int] = None
        max_requests = int(os.getenv("NEWS_MAX_REQUESTS", "200"))
        interval = max(0.1, float(os.getenv("NEWS_REQUEST_INTERVAL_SEC", "0.25")))
        requests_done = 0
        while requests_done < max_requests:
            if lts is not None:
                params["lTs"] = lts
            else:
                params.pop("lTs", None)
            try:
                resp = requests.get(url, params=params, timeout=20)
                resp.raise_for_status()
                payload = resp.json()
                data = payload.get("Data", [])
            except Exception:
                time.sleep(interval)
                break
            requests_done += 1
            if not data:
                break
            stop = False
            batch_min_ts = None
            for item in data:
                ts = int(item.get("published_on") or 0)
                if ts <= since_ts:
                    stop = True
                    continue
                body = item.get("body") or ""
                title = item.get("title") or ""
                article = f"{title}. {body}".strip()
                tags = item.get("tags") or ""
                tokens = set()
                for tag in tags.split("|"):
                    tag = tag.strip()
                    if tag.startswith("$"):
                        tokens.add(tag[1:])
                categories = item.get("categories") or ""
                for cat in categories.split("|"):
                    cat = cat.strip()
                    if cat:
                        tokens.add(cat)
                collected.append(
                    {
                        "timestamp": ts,
                        "headline": title.strip(),
                        "article": article,
                        "tokens": [self._normalize_token(t) for t in tokens if self._normalize_token(t)],
                        "sentiment": "neutral",
                        "url": item.get("url"),
                        "source": item.get("source"),
                    }
                )
                if batch_min_ts is None or ts < batch_min_ts:
                    batch_min_ts = ts
            if stop:
                break
            if batch_min_ts is None:
                break
            lts = batch_min_ts - 1
            time.sleep(interval)
        if not collected:
            return None
        df = pd.DataFrame(collected)
        return df

    def _build_news_text(
        self,
        *,
        pair_symbol: str,
        tokens: List[str],
        ref_ts: int,
        price_slice: np.ndarray,
        net_volume: float,
    ) -> Optional[Dict[str, str]]:
        def _synthetic_summary() -> Dict[str, str]:
            start_price = float(price_slice[0]) if price_slice.size else 0.0
            end_price = float(price_slice[-1]) if price_slice.size else start_price
            delta = end_price - start_price
            pct = 0.0
            if start_price:
                pct = (delta / abs(start_price)) * 100.0
            direction = "gained" if delta > 0 else "fell" if delta < 0 else "held"
            headline = f"{pair_symbol} {direction} {pct:.2f}% in latest window"
            article = (
                f"{pair_symbol} price moved from {start_price:.6f} to {end_price:.6f} over the observed window. "
                f"Net directional volume was {net_volume:.4f}."
            )
            sentiment = "bullish" if delta > 0 else "bearish" if delta < 0 else "neutral"
            return {"headline": headline, "article": article, "sentiment": sentiment}

        tokens_upper = {self._normalize_token(t) for t in tokens if t}
        tokens_upper = {t for t in tokens_upper if t}
        if not tokens_upper:
            return _synthetic_summary()

        if not self.news_items and self._cryptopanic_token:
            self._augment_news_from_cryptopanic(tokens_upper, ref_ts - self.news_horizon, ref_ts + 1800)
        if not self.news_items:
            return _synthetic_summary()

        candidate_indices: set[int] = set()
        for token in tokens_upper:
            candidate_indices.update(self.news_index.get(token, []))
        if not candidate_indices:
            return _synthetic_summary()
        start_ts = ref_ts - self.news_horizon
        matched: List[Dict[str, Any]] = []
        for idx in sorted(candidate_indices):
            item = self.news_items[idx]
            ts = item["timestamp"]
            if ts < start_ts or ts > ref_ts:
                continue
            if not item["tokens"].intersection(tokens_upper):
                continue
            matched.append(item)
        if not matched:
            return _synthetic_summary()
        matched.sort(key=lambda item: abs(item["timestamp"] - ref_ts))
        headlines: List[str] = []
        articles: List[str] = []
        for item in matched:
            summary = f"{item['headline']} (sentiment: {item['sentiment']})\n{item['article']}"
            headlines.append(item["headline"])
            articles.append(summary)
        headline = " | ".join(dict.fromkeys(headlines))[:256]
        article = "\n".join(dict.fromkeys(articles))[:1024]
        headline = headline.strip() or article[:256].strip()
        article = article.strip() or headline
        if not article:
            return None
        return {"headline": headline, "article": article}
