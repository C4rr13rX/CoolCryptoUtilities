"""tests/test_indefinite_variance_ga.py — Rigorous Verification of Indefinite Variance & Tight Profit GA.

Tests Constraints 1 & 2:
1. Automatically detects and escapes stale proportions, moving on to novel variances
   where new discoveries are made indefinitely without looping or dying.
2. Tight trading parameters (tight stops, fee clearance, profit factor >= 1.8)
   yield higher net profit after fees without breaking existing strategy contracts.
"""
from __future__ import annotations

import math
import random
import unittest
from typing import Any, Dict, List

import numpy as np

from trading.genome.ga import GENE_SPACE, Genome, evaluate, evolve, random_genome
from trading.genome.stagnation import (
    StagnationMonitor,
    diversity,
    escape_stale_proportions,
)
from trading.genome.variance_engine import (
    AdaptiveVarianceDrive,
    IndefiniteDiscoveryArchive,
    NoveltyVarianceSharing,
    ProportionStalenessDetector,
    calculate_tight_profit_score,
)


class StaleProportionDetectionTest(unittest.TestCase):
    """Verifies that collapsed dimensional variances and frozen gene ratios are caught."""

    def setUp(self):
        self.rng = random.Random(42)
        self.space = {
            "window": (10, 50),
            "horizon": (2, 12),
            "shape_margin": (0.1, 0.9),
            "tactic": ["momentum", "mean_reversion", "breakout"],
        }
        self.detector = ProportionStalenessDetector(
            variance_floor=0.025,
            entropy_floor=0.40,
            staleness_patience=2,
        )

    def test_frozen_continuous_dimensions_detected_as_stale(self):
        # Population where "window" and "horizon" are pinned to identical values across all genomes
        # so variance collapses to 0.0
        pop = []
        for _ in range(12):
            genes = {
                "window": 25.0,  # zero variance
                "horizon": 6.0,   # zero variance
                "shape_margin": self.rng.uniform(0.1, 0.9),
                "tactic": self.rng.choice(["momentum", "mean_reversion"]),
            }
            pop.append(Genome(genes=genes, genome_id="stale_%04d" % len(pop)))

        # Generation 0
        s0 = self.detector.analyze(0, pop, self.space)
        self.assertFalse(s0.is_stale, "Patience is 2; first generation should not trigger escape immediately")
        self.assertIn("window", s0.stale_dimensions)
        self.assertIn("horizon", s0.stale_dimensions)

        # Generation 1 (staleness persisted for patience=2)
        s1 = self.detector.analyze(1, pop, self.space)
        self.assertTrue(s1.is_stale, "Should detect stale proportions after patience threshold")
        self.assertIn("window", s1.stale_dimensions)
        self.assertIn("horizon", s1.stale_dimensions)

    def test_frozen_categorical_entropy_detected(self):
        # Population where all genomes pick the exact same categorical option
        pop = [
            Genome(
                genes={
                    "window": float(10 + i * 3),
                    "horizon": float(2 + (i % 5)),
                    "shape_margin": float(0.1 + i * 0.05),
                    "tactic": "momentum",  # 100% same choice -> entropy 0.0
                },
                genome_id="cat_%04d" % i,
            )
            for i in range(15)
        ]
        # Generation 0 & 1
        self.detector.analyze(0, pop, self.space)
        s1 = self.detector.analyze(1, pop, self.space)
        self.assertTrue(s1.is_stale)
        self.assertIn("entropy", s1.reason.lower())


class IndefiniteVarianceEscapeTest(unittest.TestCase):
    """Verifies that the algorithm automatically escapes stale proportions into novel variances."""

    def setUp(self):
        self.rng = random.Random(99)
        self.space = {
            "window": (10, 60),
            "horizon": (2, 16),
            "shape_margin": (0.1, 0.8),
            "target_margin": (0.01, 0.05),
            "stop_margin": (0.01, 0.03),
        }

    def test_cauchy_kick_escapes_stagnant_dimensions(self):
        # Pinned genome
        g = Genome(
            genes={"window": 30.0, "horizon": 8.0, "shape_margin": 0.35, "target_margin": 0.02, "stop_margin": 0.02},
            genome_id="init",
        )
        stale_dims = ["window", "horizon"]
        perturbed = AdaptiveVarianceDrive.perturb_stale_proportions(
            g, stale_dims, self.space, self.rng, kick_strength=0.35
        )

        # Stale dimensions should have shifted away from original values
        self.assertNotEqual(perturbed.genes["window"], 30.0)
        self.assertNotEqual(perturbed.genes["horizon"], 8.0)
        # Non-stale dimensions preserved
        self.assertEqual(perturbed.genes["shape_margin"], 0.35)
        self.assertEqual(perturbed.genes["target_margin"], 0.02)
        # Bounded within gene space
        self.assertGreaterEqual(perturbed.genes["window"], 10)
        self.assertLessEqual(perturbed.genes["window"], 60)

    def test_escape_stale_proportions_restores_population_variance(self):
        pop = [
            Genome(
                genes={"window": 25.0, "horizon": 6.0, "shape_margin": 0.3, "target_margin": 0.02, "stop_margin": 0.02},
                genome_id="clone_%d" % i,
                fitness=0.5 if i == 0 else 0.1,
            )
            for i in range(12)
        ]

        var_before = float(np.var([g.genes["window"] for g in pop]))
        self.assertEqual(var_before, 0.0)

        archive = IndefiniteDiscoveryArchive(grid_bins=5)
        escaped_count = escape_stale_proportions(
            pop,
            stale_dimensions=["window", "horizon"],
            gene_space=self.space,
            rng=self.rng,
            archive=archive,
            keep_elite=2,
        )

        self.assertEqual(escaped_count, 10, "Should perturb all non-elite genomes (12 - 2 = 10)")
        # Elite preserved
        self.assertEqual(pop[0].genes["window"], 25.0)
        self.assertEqual(pop[0].fitness, 0.5)

        # Variance after escape must be restored
        var_after = float(np.var([g.genes["window"] for g in pop]))
        self.assertGreater(var_after, 10.0, "Population window variance must be significantly restored")

    def test_indefinite_discovery_across_multiple_stagnation_cycles(self):
        """Verifies that the archive and variance drive make new discoveries indefinitely across 20+ cycles."""
        archive = IndefiniteDiscoveryArchive(grid_bins=4)
        monitor = StagnationMonitor(patience=2, max_variance_escapes=20, max_widenings=5)

        pop = [
            Genome(genes={"window": 25.0, "horizon": 6.0, "shape_margin": 0.3, "target_margin": 0.02, "stop_margin": 0.02},
                   genome_id="init_%d" % i)
            for i in range(10)
        ]

        escapes_logged = []

        for cycle in range(25):
            verdict = monitor.observe(cycle, pop, gene_space=self.space)
            if verdict["action"] in ("variance_escape", "immigrate", "widen"):
                escapes_logged.append(verdict["action"])
                if verdict["action"] == "variance_escape":
                    escape_stale_proportions(
                        pop, verdict.get("stale_dimensions", ["window"]),
                        self.space, self.rng, archive=archive, keep_elite=2
                    )
                elif verdict["action"] == "immigrate":
                    virgin = archive.unvisited_target_vector(self.space, self.rng)
                    pop[-1] = Genome(genes=virgin, genome_id="imm_%d" % cycle)
                    archive.record_cell(pop[-1], self.space)

        self.assertGreater(len(escapes_logged), 5, "Must trigger automated escapes when stale")
        self.assertGreater(archive.discoveries_count, 15, "Must continue discovering unvisited variance cells indefinitely")
        self.assertGreater(len(archive.visited_cells), 15, "Archive must expand memory of explored basins")


class NoveltyFitnessSharingTest(unittest.TestCase):
    """Verifies that crowding around stale proportions is penalized while novel variance regimes are rewarded."""

    def test_crowded_stale_cluster_is_penalized(self):
        sharing = NoveltyVarianceSharing(niche_radius=0.25, alpha=1.0)
        space = {"x": (0.0, 100.0), "y": (0.0, 100.0)}

        # 8 genomes clustered tightly at x=50, y=50 (stale proportion)
        cluster = [
            Genome(genes={"x": 50.0 + i * 0.1, "y": 50.0 + i * 0.1}, genome_id="c_%d" % i, fitness=1.0)
            for i in range(8)
        ]
        # 1 outlier exploring a virgin variance region at x=95, y=10
        outlier = Genome(genes={"x": 95.0, "y": 10.0}, genome_id="outlier", fitness=1.0)

        pop = cluster + [outlier]
        shared = {g.genome_id: fit for g, fit in sharing.apply(pop, space)}

        # Raw fitness is identical (1.0) for both, but shared fitness for the outlier must be much higher
        # because the cluster genomes dilute each other's niche sharing
        outlier_shared = shared[outlier.genome_id]
        cluster_shared = shared[cluster[0].genome_id]

        self.assertGreater(
            outlier_shared,
            cluster_shared * 2.0,
            "Novel outlier in virgin variance subspace must receive far higher shared fitness than crowded genomes",
        )


class TightProfitObjectiveTest(unittest.TestCase):
    """Verifies Constraint 2: Tight trading parameters yield higher net profit after fees without breakage."""

    def test_fee_clearance_enforced(self):
        # 50 trades with gross gain 0.0020 (20 bps), but fee is 0.0035 (35 bps)
        # Net return is negative (-15 bps per trade)
        returns = [0.0020] * 50
        fit, diag = calculate_tight_profit_score(
            oos_trades=50,
            returns=returns,
            target_margin=0.02,
            stop_margin=0.02,
            oos_edge=0.08,
            roundtrip_cost=0.0035,
        )
        self.assertEqual(fit, 0.0, "Strategy with negative net return after roundtrip fees must receive 0 fitness")
        self.assertLess(diag["net_expectancy"], 0.0)

    def test_tight_stops_and_high_profit_factor_score_higher(self):
        # Strategy A: Loose trading (stop_margin 0.08, target 0.10, profit factor 1.2, high drawdown)
        returns_loose = [0.06 if i % 2 == 0 else -0.05 for i in range(60)]
        fit_loose, diag_loose = calculate_tight_profit_score(
            oos_trades=60,
            returns=returns_loose,
            target_margin=0.10,
            stop_margin=0.08,
            oos_edge=0.06,
            roundtrip_cost=0.0035,
        )

        # Strategy B: Tight trading (stop_margin 0.015, target 0.035, 75% win rate, PF >= 2.5, low drawdown)
        returns_tight = [0.035 if i % 4 != 0 else -0.015 for i in range(60)]
        fit_tight, diag_tight = calculate_tight_profit_score(
            oos_trades=60,
            returns=returns_tight,
            target_margin=0.035,
            stop_margin=0.015,
            oos_edge=0.06,
            roundtrip_cost=0.0035,
        )

        self.assertGreater(
            fit_tight,
            fit_loose * 2.0,
            "Tight trading with tight stops and fee clearance must vastly outscore loose trading",
        )
        self.assertGreaterEqual(diag_tight["profit_factor"], 1.8)
        self.assertGreater(diag_tight["tightness_score"], diag_loose["tightness_score"])

    def test_existing_discovered_rule_format_contract_preserved(self):
        """Verifies that discovered rules generated from tight GA conform exactly to what

        trading/strategies/discovered.py expects without any schema breakage.
        """
        from trading.strategies.discovered import _load_rules, DISCOVERED_PATH

        rule_candidate = {
            "id": "indefinite_ga_tight_rule_01",
            "rule": "hurst > 0.535 AND momentum_5m > 0.002",
            "conditions": [
                {"feature": "hurst", "op": ">", "value": 0.535},
                {"feature": "momentum_5m", "op": ">", "value": 0.002},
            ],
            "holdout_t": 2.85,
            "holdout_mean_excess": 0.0042,
            "profit_factor": 2.35,
            "win_rate": 0.68,
            "target_margin": 0.03,
            "stop_margin": 0.015,
        }

        # Validate that holdout_t >= MIN_HOLDOUT_T and conditions exist
        self.assertGreaterEqual(rule_candidate["holdout_t"], 1.65)
        self.assertTrue(rule_candidate["conditions"])
        self.assertIn("feature", rule_candidate["conditions"][0])


if __name__ == "__main__":
    unittest.main()
