from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import pandas as pd

from db import TradingDatabase, get_db
from services.news_archive import CryptoNewsArchiver
from services.polite_news_crawler import collect_news as crawl_news
from services.news_router import FreeNewsRouter
from trading.data_loader import TOKEN_SYNONYMS

try:  # Optional dependency – falls back to lexical scoring when unavailable.
    from textblob import TextBlob
except Exception:  # pragma: no cover - TextBlob is optional in minimal deployments.
    TextBlob = None  # type: ignore[assignment]


REPO_ROOT = Path(__file__).resolve().parents[1]
HIST_ROOT = REPO_ROOT / "data" / "historical_ohlcv"

LINK_RE = re.compile(r"Link:\s*(https?://\S+)", re.I)
SOURCE_RE = re.compile(r"Source:\s*([A-Za-z0-9\.\-]+)", re.I)

TOKEN_OVERRIDES: Dict[str, Sequence[str]] = {
    "WETH": ["ETH"],
    "WBTC": ["BTC"],
    "CBBTC": ["BTC", "CBBTC"],
    "CBETH": ["ETH", "CBETH"],
    "WBNB": ["BNB"],
    "WAVAX": ["AVAX"],
    "WMATIC": ["MATIC"],
    "WFTM": ["FTM"],
}

BASE_CONTEXT_TOKENS: Dict[str, Sequence[str]] = {
    # --- Major Layer 1s ---
    "BTC": ["bitcoin", "btc price", "bitcoin network", "hashrate", "bitcoin halving", "bitcoin etf", "bitcoin mining", "bitcoin whale"],
    "ETH": ["ethereum", "eth price", "ethereum mainnet", "gas fees", "ethereum merge", "ethereum etf", "eth staking", "vitalik buterin"],
    "BNB": ["bnb chain", "binance smart chain", "bnb price", "binance exchange", "cz binance"],
    "SOL": ["solana", "sol price", "solana transactions", "solana defi", "solana nft", "solana outage"],
    "MATIC": ["polygon", "matic price", "polygon pos", "polygon zkevm", "polygon bridge"],
    "AVAX": ["avalanche", "avax price", "avax c-chain", "avalanche subnet"],
    "ADA": ["cardano", "ada price", "cardano updates", "cardano smart contracts", "charles hoskinson"],
    "DOT": ["polkadot", "dot price", "polkadot parachain", "polkadot governance"],
    "ATOM": ["cosmos", "atom price", "cosmos ibc", "cosmos hub", "tendermint"],
    "NEAR": ["near protocol", "near price", "near chain abstraction"],
    "FTM": ["fantom", "ftm price", "fantom opera", "sonic fantom"],
    "TRX": ["tron", "trx price", "tron network", "justin sun"],
    "TON": ["toncoin", "ton price", "ton blockchain", "telegram ton"],
    "SUI": ["sui network", "sui price", "sui blockchain", "move language"],
    "APT": ["aptos", "apt price", "aptos blockchain", "move language"],
    "SEI": ["sei network", "sei price", "sei blockchain"],
    "INJ": ["injective", "inj price", "injective protocol"],
    "TIA": ["celestia", "tia price", "celestia modular", "data availability"],
    # --- Layer 2s ---
    "ARB": ["arbitrum", "arb token", "arbitrum network", "arbitrum orbit"],
    "OP": ["optimism", "op token", "optimism superchain", "optimism bedrock"],
    "BASE": ["base chain", "base coinbase", "base network", "coinbase l2"],
    "STRK": ["starknet", "strk price", "starknet zk"],
    "ZK": ["zksync", "zksync era", "matter labs"],
    "MANTA": ["manta network", "manta price", "manta pacific"],
    "BLAST": ["blast l2", "blast chain", "blast network"],
    # --- DeFi tokens ---
    "LINK": ["chainlink", "link price", "chainlink oracle", "ccip"],
    "UNI": ["uniswap", "uni price", "uniswap governance", "uniswap v4"],
    "AAVE": ["aave", "aave protocol", "aave lending", "aave governance"],
    "MKR": ["maker", "mkr price", "makerdao", "dai stablecoin"],
    "CRV": ["curve", "crv price", "curve finance", "curve wars"],
    "LDO": ["lido", "lido finance", "ldo price", "liquid staking"],
    "PENDLE": ["pendle", "pendle finance", "pendle yield"],
    "EIGEN": ["eigenlayer", "eigen token", "restaking"],
    "SNX": ["synthetix", "snx price", "synthetix perps"],
    "COMP": ["compound", "comp price", "compound finance"],
    "DYDX": ["dydx", "dydx exchange", "dydx chain"],
    "GMX": ["gmx", "gmx exchange", "gmx arbitrum"],
    "JUP": ["jupiter", "jupiter solana", "jup price"],
    "RAY": ["raydium", "raydium solana", "ray price"],
    "ONDO": ["ondo finance", "ondo price", "ondo rwa", "tokenized treasuries"],
    # --- Stablecoins ---
    "USDC": ["usd coin", "circle", "stablecoin regulation", "circle ipo"],
    "USDT": ["tether", "usdt issuance", "stablecoin flows", "tether reserves"],
    "DAI": ["makerdao", "dai stability", "stablecoin governance", "maker dao"],
    "FRAX": ["frax", "frax finance", "frax stablecoin"],
    # --- Meme / social tokens ---
    "DOGE": ["dogecoin", "doge price", "elon musk doge", "dogecoin rally"],
    "SHIB": ["shiba inu", "shib price", "shib burn", "shibarium"],
    "PEPE": ["pepe coin", "pepe price", "pepe meme coin"],
    "WIF": ["dogwifhat", "wif price", "wif solana"],
    "BONK": ["bonk token", "bonk price", "bonk solana"],
    "FLOKI": ["floki", "floki price", "floki inu"],
    "MOG": ["mog coin", "mog price", "mog ethereum"],
    # --- AI tokens ---
    "FET": ["fetch.ai", "fetch ai", "fet price", "artificial superintelligence"],
    "RNDR": ["render", "render network", "rndr price", "gpu rendering"],
    "TAO": ["bittensor", "tao price", "bittensor subnet"],
    "AGIX": ["singularitynet", "agix price"],
    "WLD": ["worldcoin", "wld price", "worldcoin iris", "sam altman worldcoin"],
    "AKT": ["akash", "akash network", "akt price", "decentralized compute"],
    # --- Exchange tokens ---
    "CRO": ["crypto.com", "cronos", "cro price"],
    "OKB": ["okx", "okb price", "okx exchange"],
    "LEO": ["bitfinex", "leo price", "ifinex"],
    # --- Storage / infra ---
    "FIL": ["filecoin", "fil price", "filecoin storage"],
    "AR": ["arweave", "ar price", "arweave storage", "permaweb"],
    "GRT": ["the graph", "grt price", "graph protocol", "subgraphs"],
    # --- Gaming / Metaverse ---
    "AXS": ["axie infinity", "axs price", "axie"],
    "SAND": ["sandbox", "sand price", "sandbox metaverse"],
    "MANA": ["decentraland", "mana price"],
    "IMX": ["immutable x", "imx price", "immutable gaming"],
    "GALA": ["gala games", "gala price"],
    # --- Privacy ---
    "XMR": ["monero", "xmr price", "monero privacy"],
    "ZEC": ["zcash", "zec price", "zcash privacy"],
    # --- Major missing tokens ---
    "XRP": ["xrp", "ripple", "xrp price", "ripple lawsuit", "ripple sec", "xrp etf"],
    "LTC": ["litecoin", "ltc price", "litecoin halving"],
    "ALGO": ["algorand", "algo price", "algorand blockchain"],
    "HBAR": ["hedera", "hbar price", "hedera hashgraph"],
    "VET": ["vechain", "vet price", "vechain supply chain"],
    "XLM": ["stellar", "xlm price", "stellar lumens"],
    "ICP": ["internet computer", "icp price", "dfinity"],
    "RUNE": ["thorchain", "rune price", "thorchain swap"],
    "AERO": ["aerodrome", "aero price", "aerodrome base", "aerodrome finance", "aero dex"],
    "CBBTC": ["cbbtc", "coinbase wrapped btc", "coinbase btc", "cbbtc base", "cbbtc bitcoin"],
    "CBETH": ["cbeth", "coinbase wrapped eth", "coinbase staked eth", "cbeth base"],
    "ENA": ["ethena", "ena price", "ethena usde"],
    "W": ["wormhole", "wormhole bridge", "wormhole price"],
    "JTO": ["jito", "jito solana", "jto price", "mev solana"],
    "PYTH": ["pyth network", "pyth oracle", "pyth price"],
    "STX": ["stacks", "stx price", "stacks bitcoin", "bitcoin smart contracts"],
    "KAS": ["kaspa", "kas price", "kaspa mining"],
    # --- Macro / cross-cutting ---
    "WETH": ["ethereum", "eth price", "weth wrapped", "ethereum defi"],
    "WBTC": ["wrapped bitcoin", "wbtc", "bitcoin defi", "bitcoin bridge"],
}

NEWS_LOG_PREFIX = "news:log"

_POSITIVE_LEXICON = {
    "surge",
    "rally",
    "spike",
    "partnership",
    "upgrade",
    "bullish",
    "gain",
    "record",
    "milestone",
    "adopt",
    "expansion",
    "growth",
    "support",
    "boom",
    "inflow",
    "inflows",
    "breakout",
    "burn",
    "burned",
    "accumulate",
    "accumulation",
    "oversubscribed",
    "halving",
    "whitelist",
    "mainnet",
    "airdrop",
    "staking",
    "deflationary",
    "institutional",
    "treasury",
    "approval",
    "approved",
    "outperform",
    "momentum",
    "liquidity",
}

_NEGATIVE_LEXICON = {
    "hack",
    "exploit",
    "breach",
    "lawsuit",
    "regulation",
    "selloff",
    "drop",
    "collapse",
    "bearish",
    "loss",
    "halt",
    "delay",
    "ban",
    "fraud",
    "scam",
    "rugpull",
    "depeg",
    "liquidation",
    "insolvency",
    "insolvent",
    "subpoena",
    "charges",
    "delisting",
    "delist",
    "drain",
    "drained",
    "slashing",
    "dump",
    "dumping",
    "unbacked",
    "outage",
    "freeze",
    "frozen",
    "vulnerability",
    "attack",
    "exploited",
}

_CRYPTO_BULLISH_PHRASES = (
    "etf approval",
    "etf net inflow",
    "etf inflows",
    "all time high",
    "all-time high",
    "short squeeze",
    "layer 2 mainnet",
    "base tvl surge",
    "tvl all-time high",
    "institutional inflow",
    "strategic partnership",
    "burn mechanism",
    "token buyback",
    "staking rewards",
    "treasury allocation",
    "reserve audit clean",
    "network upgrade live",
    "airdrop claim open",
    "vitalik proposal",
    "protocol revenue record",
)

_CRYPTO_BEARISH_PHRASES = (
    "sec charges",
    "sec lawsuit",
    "wells notice",
    "rug pull",
    "flash loan attack",
    "reentrancy attack",
    "liquidation cascade",
    "bank run",
    "bridge exploit",
    "whale dump",
    "subpoena issued",
    "unauthorized drain",
    "trading halted",
    "withdrawal freeze",
    "infinite mint",
    "private key leaked",
    "smart contract drained",
    "ofac sanction",
    "fbi investigation",
    "insolvency rumors",
)

_NEGATION_WORDS = {"not", "no", "never", "denies", "denied", "avoid", "avoids", "without", "disputes"}


@dataclass
class FileWindow:
    path: Path
    symbol: str
    start_ts: int
    end_ts: int

    @property
    def start_dt(self) -> datetime:
        return datetime.fromtimestamp(self.start_ts, tz=timezone.utc)

    @property
    def end_dt(self) -> datetime:
        return datetime.fromtimestamp(self.end_ts, tz=timezone.utc)


def _resolve_path(candidate: str) -> Path:
    path = Path(candidate)
    if path.is_absolute():
        return path
    return (HIST_ROOT / path).resolve()


def _load_window(file_path: Path) -> FileWindow:
    if not file_path.exists():
        raise FileNotFoundError(f"Historical OHLCV file not found: {file_path}")
    try:
        with file_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except Exception as exc:
        raise RuntimeError(f"Unable to parse OHLCV file {file_path}: {exc}") from exc
    if not isinstance(payload, list) or not payload:
        raise ValueError(f"Historical file {file_path} is empty or malformed.")
    timestamps = [int(entry.get("timestamp", 0)) for entry in payload if isinstance(entry, dict) and entry.get("timestamp")]
    if not timestamps:
        raise ValueError(f"No timestamps found in {file_path}")
    stem = file_path.stem
    symbol = stem.split("_", 1)[-1].upper()
    return FileWindow(
        path=file_path,
        symbol=symbol,
        start_ts=min(timestamps),
        end_ts=max(timestamps),
    )


def _expand_tokens(symbols: Iterable[str]) -> List[str]:
    tokens: List[str] = []
    for symbol in symbols:
        parts = re.split(r"[-_/]", symbol.upper())
        for part in parts:
            if not part:
                continue
            tokens.append(part)
            if part in TOKEN_OVERRIDES:
                tokens.extend(TOKEN_OVERRIDES[part])
            if part in TOKEN_SYNONYMS:
                tokens.extend([tok.upper() for tok in TOKEN_SYNONYMS[part]])
    unique = sorted({tok.upper() for tok in tokens if tok})
    return unique


def _sanitize_symbol_key(value: str) -> str:
    cleaned = re.sub(r"[^A-Z0-9]+", "_", value.upper())
    cleaned = cleaned.strip("_")
    return cleaned or "UNKNOWN"


def _iter_days(start_dt: datetime, end_dt: datetime) -> Iterable[datetime]:
    cursor = start_dt.date()
    last = end_dt.date()
    while cursor <= last:
        yield datetime.combine(cursor, datetime.min.time(), tzinfo=timezone.utc)
        cursor += timedelta(days=1)


def _build_query_terms(symbols: Sequence[str], tokens: Sequence[str]) -> Tuple[List[str], List[str]]:
    base_tokens = sorted({tok.upper() for tok in tokens if tok})
    query_terms: Set[str] = set()
    for symbol in symbols:
        if not symbol:
            continue
        query_terms.add(symbol)
        query_terms.add(symbol.replace("-", " "))
        query_terms.add(symbol.replace("_", " "))
    if len(symbols) > 1:
        query_terms.add(" ".join(symbols))
    for token in base_tokens:
        query_terms.add(token)
        for ctx in BASE_CONTEXT_TOKENS.get(token, []):
            query_terms.add(ctx)
    query_terms = {term.strip() for term in query_terms if term and term.strip()}
    return base_tokens, sorted(query_terms)


def _derive_log_keys(symbols: Sequence[str], tokens: Sequence[str]) -> List[str]:
    keys = {_sanitize_symbol_key(symbol) for symbol in symbols if symbol}
    keys.update(_sanitize_symbol_key(token) for token in tokens if token)
    return sorted(keys)


def _load_seen_entries(
    db: TradingDatabase,
    symbol_keys: Sequence[str],
    start_dt: datetime,
    end_dt: datetime,
) -> Tuple[Set[str], Set[str]]:
    seen_urls: Set[str] = set()
    seen_titles: Set[str] = set()
    wanted = [
        f"{NEWS_LOG_PREFIX}:{key}:{day_dt.date().isoformat()}"
        for day_dt in _iter_days(start_dt, end_dt)
        for key in symbol_keys
    ]
    for entry in db.get_json_many(wanted).values():
        seen_urls.update(entry.get("urls") or [])
        seen_titles.update(entry.get("titles") or [])
    return seen_urls, seen_titles


def _group_items_by_day(items: Sequence[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for item in items:
        timestamp = item.get("timestamp")
        if not timestamp:
            continue
        try:
            ts = int(timestamp)
        except Exception:
            continue
        day = datetime.fromtimestamp(ts, tz=timezone.utc).date().isoformat()
        grouped[day].append(item)
    return grouped


def _record_news_attempt(
    db: TradingDatabase,
    symbol_keys: Sequence[str],
    start_dt: datetime,
    end_dt: datetime,
    items: Sequence[Dict[str, Any]],
) -> None:
    grouped = _group_items_by_day(items)
    now_iso = datetime.now(timezone.utc).isoformat()
    days = [day_dt.date().isoformat() for day_dt in _iter_days(start_dt, end_dt)]
    # One read and one write for the whole window: the per-cell round trips this
    # replaces held the global database lock long enough to stall the feed.
    existing_all = db.get_json_many(
        [f"{NEWS_LOG_PREFIX}:{key}:{day}" for day in days for key in symbol_keys]
    )
    updates: Dict[str, Any] = {}
    for day_str in days:
        day_items = grouped.get(day_str, [])
        for key in symbol_keys:
            kv_key = f"{NEWS_LOG_PREFIX}:{key}:{day_str}"
            existing = existing_all.get(kv_key) or {}
            urls = set(existing.get("urls") or [])
            titles = set(existing.get("titles") or [])
            sources = existing.get("sources") or {}
            attempts = int(existing.get("attempts", 0)) + 1
            for item in day_items:
                url = item.get("url")
                title = item.get("title")
                source = (item.get("source") or item.get("origin") or "unknown").lower()
                if url:
                    urls.add(url)
                    source_urls = set(sources.get(source, []))
                    source_urls.add(url)
                    sources[source] = sorted(source_urls)
                if title:
                    titles.add(title)
            updates[kv_key] = {
                "symbol": key,
                "date": day_str,
                "urls": sorted(urls),
                "titles": sorted(titles),
                "sources": sources,
                "attempts": attempts,
                "updated": now_iso,
            }
    db.set_json_many(updates)


def _summarize_sources(items: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    counts: Dict[str, int] = {}
    for item in items:
        source = (item.get("source") or item.get("origin") or "unknown").lower()
        counts[source] = counts.get(source, 0) + 1
    return sorted(
        ({"source": key, "count": value} for key, value in counts.items()),
        key=lambda row: (-row["count"], row["source"]),
    )


def _parse_article_link(article_text: str) -> Optional[str]:
    if not article_text:
        return None
    match = LINK_RE.search(article_text)
    if match:
        return match.group(1).strip()
    return None


def _parse_article_source(article_text: str) -> Optional[str]:
    if not article_text:
        return None
    match = SOURCE_RE.search(article_text)
    if match:
        return match.group(1).strip()
    return None


def _format_crypto_news(row: Dict[str, Any]) -> Dict[str, Any]:
    url = _parse_article_link(row.get("article", ""))
    source = _parse_article_source(row.get("article", "")) or "cryptopanic"
    timestamp = int(row.get("timestamp", 0))
    headline = row.get("headline", "")
    article = row.get("article", "")
    return {
        "timestamp": timestamp,
        "datetime": datetime.fromtimestamp(timestamp, tz=timezone.utc).isoformat(),
        "title": headline,
        "summary": article,
        "headline": headline,
        "article": article,
        "sentiment": row.get("sentiment", "neutral"),
        "tokens": row.get("tokens", []),
        "url": url,
        "origin": "cryptopanic",
        "source": source,
    }


def score_crypto_sentiment(text: str) -> Tuple[str, float]:
    """Scores crypto news with valence intensity, crypto-specific lexicon, multi-word phrases,

    and negation window reversal. Returns (label, continuous_score).
    """
    content = (text or "").strip()
    if not content:
        return "neutral", 0.0

    lower_text = content.lower()
    score = 0.0

    # 1. Multi-word phrases (critical crypto signals)
    # Regulatory enforcement and exploits carry asymmetric downside impact (-3.5)
    for phrase in _CRYPTO_BEARISH_PHRASES:
        if phrase in lower_text:
            score -= 3.5
    for phrase in _CRYPTO_BULLISH_PHRASES:
        if phrase in lower_text:
            score += 2.0

    # 2. TextBlob polarity prior if available
    if TextBlob is not None:
        try:
            tb_pol = float(TextBlob(content).sentiment.polarity)
            score += tb_pol * 1.5
        except Exception:
            pass

    # 3. Token-level valence with negation window
    tokens = re.findall(r"[A-Za-z0-9]+", lower_text)
    negated = False
    negation_window = 0

    for tok in tokens:
        if tok in _NEGATION_WORDS:
            negated = True
            negation_window = 3
            continue

        weight = 0.0
        if tok in _POSITIVE_LEXICON:
            weight = 1.0
        elif tok in _NEGATIVE_LEXICON:
            weight = -1.0

        if weight != 0.0:
            if negated:
                weight = -weight * 0.75  # Negation inverts with slight damping
            score += weight

        if negation_window > 0:
            negation_window -= 1
            if negation_window == 0:
                negated = False

    # Bound continuous score to [-1.0, 1.0]
    valence = math.tanh(score / 3.0)

    if valence >= 0.15:
        label = "positive"
    elif valence <= -0.15:
        label = "negative"
    else:
        label = "neutral"

    return label, valence


def _score_sentiment(text: str) -> str:
    """Lightweight sentiment classifier with crypto-specific valence."""
    label, _ = score_crypto_sentiment(text)
    return label

def score_news_with_recency_decay(
    text: str,
    publish_ts: float,
    reference_ts: Optional[float] = None,
    half_life_sec: float = 3600.0,
) -> Tuple[str, float, float]:
    """Scores news sentiment with exponential recency decay.

    Returns (label, raw_valence, time_decayed_valence).
    """
    label, raw_val = score_crypto_sentiment(text)
    ref = reference_ts or time.time()
    dt_sec = max(0.0, ref - float(publish_ts or ref))
    decay = math.exp(-dt_sec / max(60.0, half_life_sec))
    decayed_val = raw_val * decay
    return label, raw_val, decayed_val

def _format_crawler_news(records: List[Dict[str, Any]], seed_tokens: Sequence[str]) -> List[Dict[str, Any]]:
    token_map = _build_token_map(seed_tokens)
    formatted: List[Dict[str, Any]] = []
    for entry in records:
        detected = entry.get("detected_date")
        ts = None
        if detected:
            try:
                ts = datetime.fromisoformat(detected.replace("Z", "+00:00"))
            except Exception:
                ts = None
        if ts is None:
            ts = datetime.now(timezone.utc)
        title = entry.get("title") or entry.get("url") or "Untitled"
        summary = entry.get("description") or ""
        source = entry.get("source") or "crawler"
        origin = entry.get("query_match") or "crawler"
        sentiment = _score_sentiment(f"{title} {summary}")
        tokens = _tokens_from_text(f"{title} {summary} {origin} {source}", token_map, seed_tokens)
        formatted.append(
            {
                "timestamp": int(ts.timestamp()),
                "datetime": ts.isoformat(),
                "title": title,
                "summary": summary,
                "headline": title,
                "article": summary or title,
                "sentiment": sentiment,
                "tokens": tokens,
                "url": entry.get("url"),
                "origin": origin,
                "source": source,
            }
        )
    return formatted


def _normalize_token(candidate: str) -> str:
    cleaned = re.sub(r"[^A-Z0-9]", "", candidate.upper())
    return cleaned if len(cleaned) >= 2 else ""


def _build_token_map(seed_tokens: Sequence[str]) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    for token in seed_tokens:
        normalized = _normalize_token(token)
        if not normalized:
            continue
        mapping[normalized.lower()] = normalized
        mapping[f"${normalized.lower()}"] = normalized
        if normalized.startswith("W") and len(normalized) > 2:
            naked = normalized[1:]
            mapping[naked.lower()] = normalized
            mapping[f"${naked.lower()}"] = normalized
        for synonym in TOKEN_SYNONYMS.get(normalized, []):
            syn = _normalize_token(synonym)
            if syn:
                mapping[syn.lower()] = normalized
    return mapping


def _tokens_from_text(text: str, token_map: Dict[str, str], seed_tokens: Sequence[str]) -> List[str]:
    tokens: Set[str] = set()
    haystack = (text or "").lower()
    for keyword, token in token_map.items():
        if keyword and keyword in haystack:
            tokens.add(token)
    # Match crypto cashtags ($BTC) or plain tickers (BTC); the optional
    # leading $ is literal — earlier code had `\\$?` which under Python
    # 3.13's stricter parser became "literal backslash, optional EOS"
    # and raised PatternError("nothing to repeat at position 3").
    for raw in re.findall(r"\$?[A-Za-z0-9]{2,12}", text or ""):
        normalized = _normalize_token(raw)
        if not normalized:
            continue
        mapped = token_map.get(normalized.lower())
        tokens.add(mapped or normalized)
    if not tokens and seed_tokens:
        tokens.update([_normalize_token(tok) for tok in seed_tokens[:3] if _normalize_token(tok)])
    return sorted(tokens)


def _persist_free_news(items: Sequence[Dict[str, Any]]) -> None:
    if not items:
        return
    path = Path(os.getenv("FREE_NEWS_PATH", "data/news/free_news.parquet"))
    rows: List[Dict[str, Any]] = []
    for item in items:
        ts = item.get("timestamp")
        try:
            ts_int = int(ts)
        except Exception:
            continue
        headline = (item.get("headline") or item.get("title") or "").strip()
        article = (item.get("article") or item.get("summary") or "").strip()
        tokens = item.get("tokens") or []
        if isinstance(tokens, set):
            tokens = sorted(tokens)
        if not headline or not article or not tokens:
            continue
        rows.append(
            {
                "timestamp": ts_int,
                "headline": headline[:256],
                "article": article[:2048],
                "sentiment": item.get("sentiment") or "neutral",
                "tokens": list(tokens),
            }
        )
    if not rows:
        return
    df = pd.DataFrame(rows)
    if path.exists():
        try:
            existing = pd.read_parquet(path)
            if not existing.empty:
                df = pd.concat([existing, df], ignore_index=True)
        except Exception:
            fallback = path.with_suffix(".json")
            if fallback.exists():
                try:
                    payload = json.loads(fallback.read_text(encoding="utf-8"))
                    if isinstance(payload, list) and payload:
                        df = pd.concat([pd.DataFrame(payload), df], ignore_index=True)
                except Exception:
                    pass
    df.drop_duplicates(subset=["timestamp", "headline"], inplace=True)
    df.sort_values("timestamp", inplace=True)
    df.reset_index(drop=True, inplace=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        df.to_parquet(path, index=False)
    except Exception:
        fallback = path.with_suffix(".json")
        try:
            fallback.write_text(json.dumps(df.to_dict(orient="records"), indent=2), encoding="utf-8")
        except Exception:
            return


def _free_router_items(
    *,
    start_ts: int,
    end_ts: int,
    tokens: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    try:
        router = FreeNewsRouter()
        df = router.window(start_ts=start_ts, end_ts=end_ts, tokens=tokens)
        if df is None or df.empty:
            return []
        rows = df.to_dict(orient="records")
    except Exception:
        return []
    items: List[Dict[str, Any]] = []
    for row in rows:
        try:
            ts_int = int(row.get("timestamp", 0))
        except Exception:
            continue
        headline = str(row.get("headline") or "").strip()
        article = str(row.get("article") or "").strip()
        # pandas round-trips list-typed columns as numpy arrays whose
        # truthiness raises; coerce explicitly.
        _tokens_raw = row.get("tokens")
        if _tokens_raw is None:
            tokens_row = []
        else:
            try:
                tokens_row = list(_tokens_raw)
            except Exception:
                tokens_row = []
        if isinstance(tokens_row, set):
            tokens_row = sorted(tokens_row)
        if not headline or not article or len(tokens_row) == 0:
            continue
        items.append(
            {
                "timestamp": ts_int,
                "datetime": datetime.fromtimestamp(ts_int, tz=timezone.utc).isoformat(),
                "title": headline,
                "summary": article[:512],
                "headline": headline,
                "article": article,
                "sentiment": row.get("sentiment") or "neutral",
                "tokens": tokens_row,
                "url": row.get("url"),
                "origin": "free_router",
                "source": "free_router",
            }
        )
    return items


def _cache_key(symbols: Sequence[str], start: datetime, end: datetime) -> str:
    digest_source = "|".join(sorted(symbols)) + f"|{start.isoformat()}|{end.isoformat()}"
    digest = hashlib.sha1(digest_source.encode("utf-8")).hexdigest()
    return f"lab_news:{digest}"


def collect_news_for_files(
    file_paths: Sequence[str],
    *,
    db: Optional[TradingDatabase] = None,
    hours_before: int = 12,
    hours_after: int = 12,
    cache_ttl_sec: int = 6 * 3600,
    progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    if not file_paths:
        return {"items": [], "symbols": [], "start": None, "end": None}

    database = db or get_db()
    trace: List[Dict[str, Any]] = []

    windows: List[FileWindow] = []
    for candidate in file_paths:
        resolved = _resolve_path(candidate)
        windows.append(_load_window(resolved))

    symbols = sorted({window.symbol for window in windows})
    start_ts = min(window.start_ts for window in windows)
    end_ts = max(window.end_ts for window in windows)
    start_dt = datetime.fromtimestamp(start_ts, tz=timezone.utc) - timedelta(hours=hours_before)
    end_dt = datetime.fromtimestamp(end_ts, tz=timezone.utc) + timedelta(hours=hours_after)

    def _trace(stage: str, level: str = "info", **details: Any) -> None:
        entry = {"stage": stage, "level": level, **details}
        trace.append(entry)
        if progress_cb:
            try:
                progress_cb(dict(entry))
            except Exception:
                pass

    _trace(
        "resolved_windows",
        files=len(windows),
        symbols=symbols,
        window_start=start_dt.isoformat(),
        window_end=end_dt.isoformat(),
    )

    cache_key = _cache_key(symbols, start_dt, end_dt)
    cached = database.get_json(cache_key)
    if cached and cached.get("expires", 0) > time.time():
        payload = cached["payload"]
        _trace(
            "cache_hit",
            articles=len(payload.get("items", [])),
            sources=len(payload.get("sources", [])),
        )
        return payload

    tokens = _expand_tokens(symbols)
    api_tokens, query_terms = _build_query_terms(symbols, tokens or symbols)
    api_tokens = api_tokens or (symbols if symbols else ["BTC"])
    symbol_keys = _derive_log_keys(symbols, api_tokens)
    seen_urls, seen_titles = _load_seen_entries(database, symbol_keys, start_dt, end_dt)
    for window in windows:
        _trace(
            "window_loaded",
            file=str(window.path),
            symbol=window.symbol,
            start=window.start_dt.isoformat(),
            end=window.end_dt.isoformat(),
            span_hours=round((window.end_ts - window.start_ts) / 3600.0, 2),
        )
    _trace(
        "token_plan",
        tokens=api_tokens,
        query_preview=query_terms[:12],
        query_count=len(query_terms),
    )

    crypto_items: List[Dict[str, Any]] = []
    try:
        archiver = CryptoNewsArchiver()
        _trace("cryptopanic_start", tokens=api_tokens)
        news_df = archiver.collect_window(symbols=api_tokens, start=start_dt, end=end_dt, persist=False)
        if not news_df.empty:
            crypto_items = [_format_crypto_news(row) for row in news_df.to_dict("records")]
        _trace("cryptopanic_complete", articles=len(crypto_items))
        if crypto_items:
            for idx, item in enumerate(crypto_items[:2]):
                _trace(
                    "cryptopanic_sample",
                    title=item.get("title"),
                    source=item.get("source"),
                    timestamp=item.get("timestamp"),
                )
    except RuntimeError as exc:
        crypto_items = []
        _trace("cryptopanic_error", level="error", error=str(exc))
    except Exception as exc:
        crypto_items = []
        _trace("cryptopanic_error", level="error", error=str(exc))

    crawler_items: List[Dict[str, Any]] = []
    try:
        _trace("crawler_start", terms=query_terms)
        crawler_records = crawl_news(queries=query_terms, start=start_dt, end=end_dt, max_pages=160)
        crawler_items = _format_crawler_news(crawler_records, seed_tokens=api_tokens)
        _trace("crawler_complete", articles=len(crawler_items))
        if crawler_items:
            for idx, item in enumerate(crawler_items[:2]):
                _trace(
                    "crawler_sample",
                    title=item.get("title"),
                    origin=item.get("origin"),
                    timestamp=item.get("timestamp"),
                )
    except Exception as exc:
        crawler_items = []
        _trace("crawler_error", level="error", error=str(exc))

    # Tier 1-6 ingestor block: pull from the expanded NewsSource list
    # (RSS + Reddit + HackerNews Algolia + Nitter + RSSHub) so the news
    # corpus reflects the full 142-source surface, not just CryptoPanic
    # + the polite crawler.  Keyless — no API tokens required.
    ingestor_items: List[Dict[str, Any]] = []
    try:
        from services.news_ingestor import EthicalNewsIngestor
        _trace("ingestor_start", source_count="default")
        ing = EthicalNewsIngestor()
        rows = ing.harvest(
            tokens=api_tokens,
            start_ts=int(start_dt.timestamp()),
            end_ts=int(end_dt.timestamp()),
        )
        for r in rows:
            ingestor_items.append({
                "title":     r.get("headline") or "",
                "summary":   r.get("article") or "",
                "url":       r.get("url"),
                "origin":    r.get("source") or "ingestor",
                "source":    r.get("source") or "ingestor",
                "timestamp": int(r.get("timestamp") or 0),
                "sentiment": r.get("sentiment") or "neutral",
                "sentiment_score": float(r.get("sentiment_score") or 0.0),
                "tokens":    r.get("tokens") or [],
            })
        _trace("ingestor_complete", articles=len(ingestor_items))
    except Exception as exc:
        ingestor_items = []
        _trace("ingestor_error", level="warning", error=str(exc))

    total_attempted = len(crypto_items) + len(crawler_items) + len(ingestor_items)
    if crawler_items:
        _persist_free_news(crawler_items)
    if ingestor_items:
        _persist_free_news(ingestor_items)
    dedup_skipped = 0
    combined: Dict[str, Dict[str, Any]] = {}
    for item in crypto_items + crawler_items + ingestor_items:
        url = item.get("url")
        title = item.get("title")
        if url and url in seen_urls:
            dedup_skipped += 1
            continue
        if title and title in seen_titles:
            dedup_skipped += 1
            continue
        key = url or title or f"{item['origin']}:{item['timestamp']}"
        existing = combined.get(key)
        if existing and item["timestamp"] <= existing["timestamp"]:
            continue
        combined[key] = item
        if url:
            seen_urls.add(url)
        if title:
            seen_titles.add(title)

    items = sorted(combined.values(), key=lambda row: row["timestamp"], reverse=True)
    if not items:
        fallback_items = _free_router_items(
            start_ts=int(start_dt.timestamp()),
            end_ts=int(end_dt.timestamp()),
            tokens=api_tokens,
        )
        if fallback_items:
            items = sorted(fallback_items, key=lambda row: row["timestamp"], reverse=True)
    _trace(
        "dedupe_complete",
        attempted=total_attempted,
        deduplicated=dedup_skipped,
        retained=len(items),
    )
    for idx, entry in enumerate(items[:3]):
        _trace(
            "news_sample",
            slot=idx + 1,
            title=(entry.get("title") or "")[:180],
            source=entry.get("source"),
            timestamp=entry.get("timestamp"),
            sentiment=entry.get("sentiment"),
        )
    _record_news_attempt(database, symbol_keys, start_dt, end_dt, items)

    # --- GAP-FILL: retry days with sparse coverage ---
    min_articles_per_day = int(os.getenv("NEWS_MIN_ARTICLES_PER_DAY", "2"))
    max_gap_retries = int(os.getenv("NEWS_GAP_MAX_RETRIES", "2"))
    items_by_day: Dict[str, int] = defaultdict(int)
    for item in items:
        try:
            day = datetime.fromtimestamp(int(item["timestamp"]), tz=timezone.utc).date().isoformat()
            items_by_day[day] += 1
        except Exception:
            pass
    sparse_days: List[datetime] = []
    candidate_days = [
        day_dt for day_dt in _iter_days(start_dt, end_dt)
        if items_by_day.get(day_dt.date().isoformat(), 0) < min_articles_per_day
    ]
    attempts_all = database.get_json_many(
        [
            f"{NEWS_LOG_PREFIX}:{key}:{day_dt.date().isoformat()}"
            for day_dt in candidate_days
            for key in symbol_keys
        ]
    )
    for day_dt in candidate_days:
        day_str = day_dt.date().isoformat()
        for key in symbol_keys:
            entry = attempts_all.get(f"{NEWS_LOG_PREFIX}:{key}:{day_str}") or {}
            if int(entry.get("attempts", 0)) < max_gap_retries:
                sparse_days.append(day_dt)
                break
    if sparse_days:
        _trace("gap_fill_start", sparse_days=len(sparse_days))
        gap_items: List[Dict[str, Any]] = []
        for day_dt in sparse_days:
            day_start = day_dt
            day_end = day_dt + timedelta(days=1)
            try:
                gap_crawler = crawl_news(
                    queries=query_terms or api_tokens,
                    start=day_start,
                    end=day_end,
                    max_pages=50,
                )
                gap_formatted = _format_crawler_news(gap_crawler, seed_tokens=api_tokens)
                for gf in gap_formatted:
                    url = gf.get("url")
                    title = gf.get("title")
                    if url and url in seen_urls:
                        continue
                    if title and title in seen_titles:
                        continue
                    gap_items.append(gf)
                    if url:
                        seen_urls.add(url)
                    if title:
                        seen_titles.add(title)
            except Exception:
                pass
        if gap_items:
            _persist_free_news(gap_items)
            items.extend(gap_items)
            items.sort(key=lambda row: row["timestamp"], reverse=True)
            _record_news_attempt(database, symbol_keys, start_dt, end_dt, gap_items)
        _trace("gap_fill_complete", recovered=len(gap_items), sparse_days=len(sparse_days))

    payload = {
        "symbols": symbols,
        "tokens": api_tokens,
        "query_terms": query_terms,
        "start": start_dt.isoformat(),
        "end": end_dt.isoformat(),
        "items": items,
        "sources": _summarize_sources(items),
        "meta": {
            "attempted": total_attempted,
            "deduplicated": dedup_skipped,
            "returned": len(items),
        },
        "trace": trace,
    }

    database.set_json(cache_key, {"expires": time.time() + cache_ttl_sec, "payload": payload})
    return payload


def collect_news_for_terms(
    *,
    tokens: Sequence[str],
    start: datetime,
    end: datetime,
    query: Optional[str] = None,
    max_pages: Optional[int] = None,
    cache_key: Optional[str] = None,
    cache_ttl_sec: int = 3 * 3600,
    progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    if start.tzinfo is None:
        start = start.replace(tzinfo=timezone.utc)
    else:
        start = start.astimezone(timezone.utc)
    if end.tzinfo is None:
        end = end.replace(tzinfo=timezone.utc)
    else:
        end = end.astimezone(timezone.utc)

    trace: List[Dict[str, Any]] = []

    def _trace(stage: str, level: str = "info", **details: Any) -> None:
        entry = {"stage": stage, "level": level, **details}
        trace.append(entry)
        if progress_cb:
            try:
                progress_cb(dict(entry))
            except Exception:
                pass

    input_symbols = [str(tok).upper() for tok in tokens if tok]
    symbol_seed = input_symbols or [str(tok).upper() for tok in tokens if tok] or ["BTC"]
    expanded_tokens = _expand_tokens(symbol_seed)
    api_tokens, query_terms = _build_query_terms(symbol_seed, expanded_tokens or symbol_seed)
    api_tokens = api_tokens or symbol_seed
    symbol_keys = _derive_log_keys(symbol_seed, api_tokens)
    _trace(
        "resolved_terms",
        tokens=api_tokens,
        start=start.isoformat(),
        end=end.isoformat(),
    )

    database = get_db()
    if cache_key:
        cached = database.get_json(cache_key)
        if cached and cached.get("expires", 0) > time.time():
            results = cached["payload"]
            if query:
                filtered_items = [
                    item
                    for item in results.get("items", [])
                    if query.lower() in (item.get("title", "") + " " + item.get("summary", "")).lower()
                ]
                results = {**results, "items": filtered_items}
            return results

    seen_urls, seen_titles = _load_seen_entries(database, symbol_keys, start, end)

    try:
        archiver = CryptoNewsArchiver()
        _trace("cryptopanic_start", tokens=api_tokens)
        crypto_df = archiver.collect_window(symbols=api_tokens, start=start, end=end, persist=False)
        crypto_items = [_format_crypto_news(row) for row in crypto_df.to_dict("records")] if not crypto_df.empty else []
        _trace("cryptopanic_complete", articles=len(crypto_items))
    except Exception as exc:
        crypto_items = []
        _trace("cryptopanic_error", level="error", error=str(exc))

    crawler_records = crawl_news(
        queries=query_terms or api_tokens,
        start=start,
        end=end,
        max_pages=max_pages or 200,
    )
    crawler_items = _format_crawler_news(crawler_records, seed_tokens=api_tokens)
    _trace("crawler_complete", articles=len(crawler_items))
    if crawler_items:
        _persist_free_news(crawler_items)

    # Tier 1-6 ingestor block — pull from the expanded 142-source
    # NewsSource list (RSS + Reddit + HackerNews + Nitter + RSSHub).
    # No API tokens.  See _build_default_sources in news_ingestor.
    ingestor_items: List[Dict[str, Any]] = []
    try:
        from services.news_ingestor import EthicalNewsIngestor
        _trace("ingestor_start", source_count="default")
        ing = EthicalNewsIngestor()
        rows = ing.harvest(
            tokens=api_tokens,
            start_ts=int(start.timestamp()),
            end_ts=int(end.timestamp()),
        )
        for r in rows:
            ingestor_items.append({
                "title":     r.get("headline") or "",
                "summary":   r.get("article") or "",
                "url":       r.get("url"),
                "origin":    r.get("source") or "ingestor",
                "source":    r.get("source") or "ingestor",
                "timestamp": int(r.get("timestamp") or 0),
                "sentiment": r.get("sentiment") or "neutral",
                "sentiment_score": float(r.get("sentiment_score") or 0.0),
                "tokens":    list(r.get("tokens") or []),
            })
        _trace("ingestor_complete", articles=len(ingestor_items))
    except Exception as exc:
        ingestor_items = []
        _trace("ingestor_error", level="warning", error=str(exc))
    if ingestor_items:
        _persist_free_news(ingestor_items)

    total_attempted = len(crypto_items) + len(crawler_items) + len(ingestor_items)
    dedup_skipped = 0
    combined: Dict[str, Dict[str, Any]] = {}
    for item in crypto_items + crawler_items + ingestor_items:
        url = item.get("url")
        title = item.get("title")
        if url and url in seen_urls:
            dedup_skipped += 1
            continue
        if title and title in seen_titles:
            dedup_skipped += 1
            continue
        key = url or f"{item['origin']}:{item['timestamp']}"
        existing = combined.get(key)
        if existing and item["timestamp"] <= existing["timestamp"]:
            continue
        combined[key] = item
        if url:
            seen_urls.add(url)
        if title:
            seen_titles.add(title)

    items = sorted(combined.values(), key=lambda row: row["timestamp"], reverse=True)
    if not items:
        fallback_items = _free_router_items(
            start_ts=int(start.timestamp()),
            end_ts=int(end.timestamp()),
            tokens=api_tokens,
        )
        if fallback_items:
            items = sorted(fallback_items, key=lambda row: row["timestamp"], reverse=True)
    if query:
        query_lower = query.lower()
        items = [item for item in items if query_lower in (item["title"] + " " + item.get("summary", "")).lower()]

    _trace(
        "dedupe_complete",
        attempted=total_attempted,
        deduplicated=dedup_skipped,
        retained=len(items),
    )

    _record_news_attempt(database, symbol_keys, start, end, items)

    # --- GAP-FILL: retry days with sparse coverage ---
    min_articles_per_day = int(os.getenv("NEWS_MIN_ARTICLES_PER_DAY", "2"))
    max_gap_retries = int(os.getenv("NEWS_GAP_MAX_RETRIES", "2"))
    items_by_day: Dict[str, int] = defaultdict(int)
    for item in items:
        try:
            day = datetime.fromtimestamp(int(item["timestamp"]), tz=timezone.utc).date().isoformat()
            items_by_day[day] += 1
        except Exception:
            pass
    sparse_days: List[datetime] = []
    candidate_days = [
        day_dt for day_dt in _iter_days(start, end)
        if items_by_day.get(day_dt.date().isoformat(), 0) < min_articles_per_day
    ]
    attempts_all = database.get_json_many(
        [
            f"{NEWS_LOG_PREFIX}:{key}:{day_dt.date().isoformat()}"
            for day_dt in candidate_days
            for key in symbol_keys
        ]
    )
    for day_dt in candidate_days:
        day_str = day_dt.date().isoformat()
        # Check attempt count — don't keep retrying forever
        for key in symbol_keys:
            entry = attempts_all.get(f"{NEWS_LOG_PREFIX}:{key}:{day_str}") or {}
            if int(entry.get("attempts", 0)) < max_gap_retries:
                sparse_days.append(day_dt)
                break
    if sparse_days:
        _trace("gap_fill_start", sparse_days=len(sparse_days))
        gap_items: List[Dict[str, Any]] = []
        for day_dt in sparse_days:
            day_start = day_dt
            day_end = day_dt + timedelta(days=1)
            try:
                gap_crawler = crawl_news(
                    queries=query_terms or api_tokens,
                    start=day_start,
                    end=day_end,
                    max_pages=max_pages or 50,
                )
                gap_formatted = _format_crawler_news(gap_crawler, seed_tokens=api_tokens)
                for gf in gap_formatted:
                    url = gf.get("url")
                    title = gf.get("title")
                    if url and url in seen_urls:
                        continue
                    if title and title in seen_titles:
                        continue
                    gap_items.append(gf)
                    if url:
                        seen_urls.add(url)
                    if title:
                        seen_titles.add(title)
            except Exception:
                pass
        if gap_items:
            _persist_free_news(gap_items)
            items.extend(gap_items)
            items.sort(key=lambda row: row["timestamp"], reverse=True)
            _record_news_attempt(database, symbol_keys, start, end, gap_items)
        _trace("gap_fill_complete", recovered=len(gap_items), sparse_days=len(sparse_days))

    result = {
        "symbols": input_symbols or api_tokens,
        "tokens": api_tokens,
        "query_terms": query_terms,
        "start": start.isoformat(),
        "end": end.isoformat(),
        "items": items,
        "sources": _summarize_sources(items),
        "meta": {
            "attempted": total_attempted,
            "deduplicated": dedup_skipped,
            "returned": len(items),
        },
        "trace": trace,
    }
    if cache_key:
        database.set_json(cache_key, {"expires": time.time() + cache_ttl_sec, "payload": result})
    return result
