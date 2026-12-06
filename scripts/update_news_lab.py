from pathlib import Path

path = Path("services/news_lab.py")
content = path.read_text(encoding="utf-8")

# 1. Update TOKEN_OVERRIDES
old_overrides = """TOKEN_OVERRIDES: Dict[str, Sequence[str]] = {
    "WETH": ["ETH"],
    "WBTC": ["BTC"],
    "WBNB": ["BNB"],
    "WAVAX": ["AVAX"],
    "WMATIC": ["MATIC"],
    "WFTM": ["FTM"],
}"""

new_overrides = """TOKEN_OVERRIDES: Dict[str, Sequence[str]] = {
    "WETH": ["ETH"],
    "WBTC": ["BTC"],
    "CBBTC": ["BTC", "CBBTC"],
    "CBETH": ["ETH", "CBETH"],
    "WBNB": ["BNB"],
    "WAVAX": ["AVAX"],
    "WMATIC": ["MATIC"],
    "WFTM": ["FTM"],
}"""

assert old_overrides in content, "old_overrides not found"
content = content.replace(old_overrides, new_overrides, 1)

# 2. Update BASE_CONTEXT_TOKENS
old_tokens = """    "AERO": ["aerodrome", "aero price", "aerodrome base"],
    "ENA": ["ethena", "ena price", "ethena usde"],"""

new_tokens = """    "AERO": ["aerodrome", "aero price", "aerodrome base", "aerodrome finance", "aero dex"],
    "CBBTC": ["cbbtc", "coinbase wrapped btc", "coinbase btc", "cbbtc base", "cbbtc bitcoin"],
    "CBETH": ["cbeth", "coinbase wrapped eth", "coinbase staked eth", "cbeth base"],
    "ENA": ["ethena", "ena price", "ethena usde"],"""

assert old_tokens in content, "old_tokens not found"
content = content.replace(old_tokens, new_tokens, 1)

# 3. Update Phrases
old_phrases = """_CRYPTO_BULLISH_PHRASES = (
    "etf approval",
    "all time high",
    "all-time high",
    "short squeeze",
    "layer 2 mainnet",
    "institutional inflow",
    "strategic partnership",
    "burn mechanism",
    "staking rewards",
    "treasury allocation",
    "reserve audit clean",
    "network upgrade live",
)

_CRYPTO_BEARISH_PHRASES = (
    "sec charges",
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
)"""

new_phrases = """_CRYPTO_BULLISH_PHRASES = (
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
)"""

assert old_phrases in content, "old_phrases not found"
content = content.replace(old_phrases, new_phrases, 1)

# 4. Add recency-decay scoring function
recency_func = """

def score_news_with_recency_decay(
    text: str,
    publish_ts: float,
    reference_ts: Optional[float] = None,
    half_life_sec: float = 3600.0,
) -> Tuple[str, float, float]:
    \"\"\"Scores news sentiment with exponential recency decay.

    Returns (label, raw_valence, time_decayed_valence).
    \"\"\"
    label, raw_val = score_crypto_sentiment(text)
    ref = reference_ts or time.time()
    dt_sec = max(0.0, ref - float(publish_ts or ref))
    decay = math.exp(-dt_sec / max(60.0, half_life_sec))
    decayed_val = raw_val * decay
    return label, raw_val, decayed_val
"""

target_end = 'def _score_sentiment(text: str) -> str:\n    """Lightweight sentiment classifier with crypto-specific valence."""\n    label, _ = score_crypto_sentiment(text)\n    return label'

assert target_end in content, "target_end not found"
content = content.replace(target_end, target_end + recency_func, 1)

path.write_text(content, encoding="utf-8")
print("SUCCESS: updated services/news_lab.py with enhanced entity mappings, high-impact phrases, and recency decay!")
