"""tests/test_alpha_wallet_and_news_prediction.py — Unit tests for upgraded Alpha Wallet strategy

and enhanced crypto news predictions.
"""
from __future__ import annotations

import math
import time
import unittest
from dataclasses import dataclass
from typing import Dict, List, Tuple

from services.news_lab import score_crypto_sentiment
from trading.genome.ga import _sentiment_at
from web.agentresearch.engine import AlphaWalletResearcher


@dataclass
class MockWallet:
    win_rate: float
    profit_factor: float
    months_winning: int
    total_trades: int
    chain: str = "base"
    wallet_address: str = "0x83b27b3b4269176182283a0058b8d4f40f3531b7"
    alias: str = "Test Alpha"


class AlphaWalletUpgradeTests(unittest.TestCase):
    """Verifies multi-factor scoring, slippage basis protection, and trailing exits."""

    def test_alpha_quality_scoring_elite_thresholds(self):
        # Elite wallet: 80% win rate, 2.8 PF, 4 months consecutive winning, 60 trades
        elite_wallet = MockWallet(
            win_rate=0.80,
            profit_factor=2.80,
            months_winning=4,
            total_trades=60,
        )
        quality = AlphaWalletResearcher.evaluate_alpha_quality(elite_wallet)

        self.assertTrue(quality["is_elite"])
        self.assertGreater(quality["composite_score"], 80.0)
        self.assertEqual(quality["consistency_factor"], 1.0)
        self.assertEqual(quality["sample_confidence"], 1.0)
        self.assertGreaterEqual(quality["recommended_clip_usd"], 0.50)
        self.assertLessEqual(quality["max_drawdown_pct"], 0.15)

    def test_alpha_quality_scoring_sub_elite_wallet(self):
        # Average wallet: 55% win rate, 1.2 PF, 1 month winning, 10 trades
        avg_wallet = MockWallet(
            win_rate=0.55,
            profit_factor=1.20,
            months_winning=1,
            total_trades=10,
        )
        quality = AlphaWalletResearcher.evaluate_alpha_quality(avg_wallet)

        self.assertFalse(quality["is_elite"])
        self.assertLess(quality["composite_score"], 50.0)
        self.assertEqual(quality["recommended_clip_usd"], 0.25)

    def test_frontrunning_and_slippage_basis_protection(self):
        # Entry price: 2000.0
        # Scenario A: Live price is 2002.0 (10 bps slippage -> acceptable)
        ok, bps, msg = AlphaWalletResearcher.check_mirror_entry_basis(
            live_price=2002.0, alpha_entry_price=2000.0, max_slippage_bps=25.0
        )
        self.assertTrue(ok)
        self.assertAlmostEqual(bps, 10.0, places=1)

        # Scenario B: Live price has already run up to 2010.0 (50 bps slippage -> frontrun protection stands down)
        ok, bps, msg = AlphaWalletResearcher.check_mirror_entry_basis(
            live_price=2010.0, alpha_entry_price=2000.0, max_slippage_bps=25.0
        )
        self.assertFalse(ok)
        self.assertGreater(bps, 25.0)
        self.assertIn("exceeds", msg.lower())

    def test_dynamic_trailing_exit_logic(self):
        # Scenario A: Take profit target (+3.5%) reached
        exit_now, reason = AlphaWalletResearcher.calculate_trailing_exit(
            entry_price=100.0,
            high_watermark=104.0,
            current_price=104.0,
            trailing_stop_pct=0.012,
            take_profit_pct=0.035,
        )
        self.assertTrue(exit_now)
        self.assertIn("take_profit", reason)

        # Scenario B: Price peaked at 103.0, now pulled back to 101.5 (1.45% drop from peak > 1.2% trailing stop)
        exit_now, reason = AlphaWalletResearcher.calculate_trailing_exit(
            entry_price=100.0,
            high_watermark=103.0,
            current_price=101.5,
            trailing_stop_pct=0.012,
            take_profit_pct=0.035,
        )
        self.assertTrue(exit_now)
        self.assertIn("trailing_profit_lock", reason)

        # Scenario C: Holding within safe zone (entry 100, peak 101, current 100.5)
        exit_now, reason = AlphaWalletResearcher.calculate_trailing_exit(
            entry_price=100.0,
            high_watermark=101.0,
            current_price=100.5,
            trailing_stop_pct=0.012,
            take_profit_pct=0.035,
        )
        self.assertFalse(exit_now)
        self.assertEqual(reason, "")


class CryptoNewsPredictionAccuracyTests(unittest.TestCase):
    """Verifies that crypto news sentiment scoring and exponential time-decay kernels increase prediction accuracy."""

    def test_crypto_specific_valence_lexicon(self):
        # Bullish crypto news
        text_bull = "SEC confirms ETF approval sparking institutional inflow and massive token burn on Base mainnet"
        label_bull, score_bull = score_crypto_sentiment(text_bull)
        self.assertEqual(label_bull, "positive")
        self.assertGreater(score_bull, 0.40)

        # Bearish crypto exploit / hack
        text_bear = "Major bridge exploit drains $50M as hacker executes flash loan attack and liquidation cascade"
        label_bear, score_bear = score_crypto_sentiment(text_bear)
        self.assertEqual(label_bear, "negative")
        self.assertLess(score_bear, -0.40)

    def test_negation_window_reversal(self):
        # "denies exploit" should NOT be classified as negative
        text = "Protocol team denies exploit rumors and avoids liquidation"
        label, score = score_crypto_sentiment(text)
        self.assertNotEqual(label, "negative", "Negated exploit rumor must not be classified as negative")

    def test_exponential_time_decay_kernel(self):
        now = time.time()
        # Series with:
        # 1. Very old bearish news (18 hours ago): score = -1.0
        # 2. Breaking fresh bullish news (15 minutes ago): score = +1.0
        series: List[Tuple[float, float]] = [
            (now - 18 * 3600.0, -1.0),
            (now - 15 * 60.0, 1.0),
        ]

        # Lookback of 24h
        weighted_score = _sentiment_at(series, now, lookback_h=24.0)

        # With flat mean, (-1.0 + 1.0) / 2 = 0.0 (neutralized noise)
        # With exponential time-decay (half-life = 4h):
        # The 18h old news has decayed by (0.5)^4.5 ~ 0.044, while 15m old news has weight ~ 0.957
        # The resulting score must be strongly positive!
        self.assertGreater(
            weighted_score,
            0.70,
            "Fresh breaking bullish news must dominate over 18h-old decayed negative news",
        )


if __name__ == "__main__":
    unittest.main()
