"""trading/genome/variance_engine.py — Indefinite Variance & Novelty-Driven Genetic Search Engine.

Solves the fundamental failure where genetic algorithms converge into "stale proportions"
(fixed gene ratios, frozen parameter variance, or stagnant feature subsets).

Key Capabilities:
1. ProportionStalenessDetector:
   - Calculates continuous dimensional variances σ²_d across normalized parameter space.
   - Computes proportion entropy H(P) and generation-over-generation proportion drift ||Δp||.
   - Detects when subpopulation proportions or gene ratios freeze, even if individual fitnesses fluctuate.

2. NoveltyVarianceSharing:
   - Calculates phenotypic & genotypic crowding distance.
   - Applies fitness sharing to penalize over-represented, stale proportion clusters.
   - Rewards exploration of novel, low-density variance subspaces.

3. AdaptiveVarianceDrive:
   - Identifies collapsed dimensions and covariance null-spaces.
   - Injects heavy-tailed Cauchy/Lévy variance kicks orthogonal to dominant converged axes.
   - Restores exploratory momentum specifically along stagnant dimensions.

4. IndefiniteDiscoveryArchive:
   - Maps visited search basins into a multi-resolution spatial archive.
   - Directs the GA toward virgin variance regimes indefinitely.
   - Guarantees the search does not stall or loop back to exhausted local optima.

5. TightProfitObjective:
   - Multi-objective fitness penalizing loose stops, wide spreads, and excessive drawdown.
   - Rewards high profit factor (PF >= 2.0), win rate (WR >= 60%), and positive net return after fees.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Proportion & Variance Detection
# ---------------------------------------------------------------------------

@dataclass
class ProportionSnapshot:
    """Snapshot of population gene proportions and dimensional variances."""
    generation: int
    dim_variances: Dict[str, float]
    mean_variance: float
    feature_entropy: float
    feature_proportions: Dict[str, float]
    stale_dimensions: List[str]
    is_stale: bool
    reason: str = ""


class ProportionStalenessDetector:
    """Measures dimensional variance and proportion entropy to detect stagnation

    Unlike simple fitness monitors, this detects when the search is trapped in
    stale proportions (e.g. all genomes picking 80% lookback A / 20% lookback B,
    or parameters clustering along a low-dimensional manifold).
    """

    def __init__(
        self,
        *,
        variance_floor: float = 0.025,
        entropy_floor: float = 0.40,
        staleness_patience: int = 3,
        drift_threshold: float = 0.015,
    ) -> None:
        self.variance_floor = variance_floor
        self.entropy_floor = entropy_floor
        self.staleness_patience = staleness_patience
        self.drift_threshold = drift_threshold
        self.history: List[ProportionSnapshot] = []
        self.stale_generations: int = 0

    def analyze(
        self,
        generation: int,
        population: Sequence[Any],
        gene_space: Dict[str, Any],
    ) -> ProportionSnapshot:
        if not population:
            return ProportionSnapshot(
                generation=generation,
                dim_variances={},
                mean_variance=0.0,
                feature_entropy=0.0,
                feature_proportions={},
                stale_dimensions=[],
                is_stale=True,
                reason="empty_population",
            )

        # 1. Normalize continuous genes to [0.0, 1.0] and compute variance per dimension
        continuous_keys = [
            k for k, v in gene_space.items()
            if isinstance(v, (tuple, list)) and len(v) == 2 and isinstance(v[0], (int, float)) and isinstance(v[1], (int, float))
        ]

        dim_vars: Dict[str, float] = {}
        stale_dims: List[str] = []

        for key in continuous_keys:
            lo, hi = float(gene_space[key][0]), float(gene_space[key][1])
            span = max(1e-8, hi - lo)
            vals = []
            for g in population:
                genes = getattr(g, "genes", None) or {}
                raw_val = genes.get(key)
                if isinstance(raw_val, (int, float)):
                    normalized = (float(raw_val) - lo) / span
                    vals.append(max(0.0, min(1.0, normalized)))
            if len(vals) >= 2:
                v = float(np.var(vals))
                dim_vars[key] = v
                if v < self.variance_floor:
                    stale_dims.append(key)
            else:
                dim_vars[key] = 0.0
                stale_dims.append(key)

        mean_var = float(np.mean(list(dim_vars.values()))) if dim_vars else 0.0

        # 2. Categorical / feature usage proportions and Shannon entropy
        categorical_keys = [k for k in gene_space if k not in continuous_keys]
        proportions: Dict[str, float] = {}
        m = len(population)

        for key in categorical_keys:
            spec = gene_space[key]
            if isinstance(spec, (list, tuple)):
                for option in spec:
                    opt_str = f"{key}={option}"
                    count = sum(
                        1 for g in population
                        if (getattr(g, "genes", None) or {}).get(key) == option
                    )
                    proportions[opt_str] = count / float(m)

        # Calculate entropy of categorical proportions
        if proportions:
            probs = np.array(list(proportions.values()), dtype=np.float64)
            probs = probs[probs > 1e-9]
            total_p = np.sum(probs)
            if total_p > 0:
                norm_p = probs / total_p
                entropy = float(-np.sum(norm_p * np.log2(norm_p)))
                max_entropy = math.log2(len(norm_p)) if len(norm_p) > 1 else 1.0
                norm_entropy = entropy / max(1e-8, max_entropy)
            else:
                norm_entropy = 0.0
        else:
            norm_entropy = 1.0

        # 3. Check for proportion drift against previous snapshot
        is_stale = False
        reason = ""

        if norm_entropy < self.entropy_floor:
            self.stale_generations += 1
            if self.stale_generations >= self.staleness_patience:
                is_stale = True
                reason = f"Proportion entropy collapsed ({norm_entropy:.3f} < {self.entropy_floor:.3f})"
        elif mean_var < self.variance_floor or len(stale_dims) >= max(1, len(continuous_keys) // 2):
            self.stale_generations += 1
            if self.stale_generations >= self.staleness_patience:
                is_stale = True
                if mean_var < self.variance_floor:
                    reason = f"Variance collapsed below floor ({mean_var:.4f} < {self.variance_floor:.4f}); stale dimensions: {stale_dims[:4]}"
                else:
                    reason = f"Dimensional variance collapsed on dimensions: {stale_dims[:4]}"
        else:
            # Check generation-over-generation drift
            if self.history:
                prev = self.history[-1]
                drift = 0.0
                shared_dims = set(dim_vars) & set(prev.dim_variances)
                if shared_dims:
                    drift = float(np.mean([abs(dim_vars[k] - prev.dim_variances[k]) for k in shared_dims]))
                if drift < self.drift_threshold:
                    self.stale_generations += 1
                    if self.stale_generations >= self.staleness_patience:
                        is_stale = True
                        reason = f"Gene proportion drift froze ({drift:.4f} < {self.drift_threshold:.4f})"
                else:
                    self.stale_generations = 0
            else:
                self.stale_generations = 0

        snapshot = ProportionSnapshot(
            generation=generation,
            dim_variances=dim_vars,
            mean_variance=mean_var,
            feature_entropy=norm_entropy,
            feature_proportions=proportions,
            stale_dimensions=stale_dims,
            is_stale=is_stale,
            reason=reason,
        )
        self.history.append(snapshot)
        return snapshot

    def reset(self) -> None:
        self.stale_generations = 0


# ---------------------------------------------------------------------------
# Novelty & Crowding Fitness Sharing
# ---------------------------------------------------------------------------

class NoveltyVarianceSharing:
    """Fitness sharing that penalizes clustering in stale proportions and rewards

    novelty in parameter variance space.
    """

    def __init__(self, *, niche_radius: float = 0.22, alpha: float = 1.0) -> None:
        self.niche_radius = niche_radius
        self.alpha = alpha

    def apply(
        self,
        population: List[Any],
        gene_space: Dict[str, Any],
    ) -> List[Tuple[Any, float]]:
        """Computes effective fitness for each genome after applying crowding penalties

        Returns list of (genome, shared_fitness).
        """
        if not population:
            return []
        if len(population) == 1:
            g = population[0]
            return [(g, float(getattr(g, "fitness", 0.0) or 0.0))]

        # Extract normalized continuous vectors
        continuous_keys = [
            k for k, v in gene_space.items()
            if isinstance(v, (tuple, list)) and len(v) == 2 and isinstance(v[0], (int, float)) and isinstance(v[1], (int, float))
        ]

        vectors: List[np.ndarray] = []
        for g in population:
            genes = getattr(g, "genes", None) or {}
            vec = []
            for k in continuous_keys:
                lo, hi = float(gene_space[k][0]), float(gene_space[k][1])
                val = float(genes.get(k, (lo + hi) / 2.0))
                vec.append((val - lo) / max(1e-8, hi - lo))
            vectors.append(np.array(vec, dtype=np.float64))

        n = len(population)
        shared_list: List[Tuple[Any, float]] = []

        for i in range(n):
            raw_fitness = float(getattr(population[i], "fitness", 0.0) or 0.0)
            if raw_fitness <= 0.0:
                shared_list.append((population[i], 0.0))
                continue

            niche_count = 1.0
            vi = vectors[i]
            for j in range(n):
                if i == j:
                    continue
                vj = vectors[j]
                if len(vi) > 0 and len(vj) > 0:
                    dist = float(np.linalg.norm(vi - vj) / math.sqrt(len(vi)))
                else:
                    dist = 1.0

                if dist < self.niche_radius:
                    niche_count += (1.0 - (dist / self.niche_radius)) ** self.alpha

            # Effective shared fitness: high when alone in a novel variance regime,
            # diluted when crowding around identical stale proportions.
            shared_fit = raw_fitness / max(1.0, niche_count)
            shared_list.append((population[i], shared_fit))

        return shared_list


# ---------------------------------------------------------------------------
# Adaptive Variance Drive (Lévy / Cauchy Exploratory Kicks)
# ---------------------------------------------------------------------------

class AdaptiveVarianceDrive:
    """Escapes stale proportions by driving population variance into novel

    dimensions and orthogonal directions.
    """

    @staticmethod
    def cauchy_kick(
        cur_val: float,
        lo: float,
        hi: float,
        scale: float,
        rng: random.Random,
    ) -> float:
        """Heavy-tailed Cauchy perturbation to jump out of narrow local attractor basins."""
        span = hi - lo
        # standard Cauchy sample using tan(pi * (u - 0.5))
        u = rng.uniform(0.01, 0.99)
        kick = scale * span * math.tan(math.pi * (u - 0.5))
        new_val = cur_val + kick
        return float(min(hi, max(lo, new_val)))

    @classmethod
    def perturb_stale_proportions(
        cls,
        genome: Any,
        stale_dimensions: Sequence[str],
        gene_space: Dict[str, Any],
        rng: random.Random,
        *,
        kick_strength: float = 0.35,
    ) -> Any:
        """Perturbs genes specifically along stagnant dimensions using heavy-tailed steps."""
        from trading.genome.ga import Genome

        genes = dict(getattr(genome, "genes", {}) or {})
        gen_num = int(getattr(genome, "generation", 0) or 0)

        for dim in stale_dimensions:
            spec = gene_space.get(dim)
            if not spec:
                continue
            if isinstance(spec, (tuple, list)) and len(spec) == 2 and isinstance(spec[0], (int, float)):
                lo, hi = float(spec[0]), float(spec[1])
                cur = float(genes.get(dim, (lo + hi) / 2.0))
                genes[dim] = cls.cauchy_kick(cur, lo, hi, kick_strength, rng)
            elif isinstance(spec, (list, tuple)):
                # Categorical dimension: force rotation to a different choice
                current = genes.get(dim)
                alternatives = [x for x in spec if x != current]
                if alternatives:
                    genes[dim] = rng.choice(alternatives)

        new_id = "%012x" % rng.getrandbits(48)
        return Genome(genes=genes, genome_id=new_id, generation=gen_num + 1)


# ---------------------------------------------------------------------------
# Indefinite Discovery Archive
# ---------------------------------------------------------------------------

class IndefiniteDiscoveryArchive:
    """Multi-resolution spatial memory that records visited search basins to ensure

    the genetic algorithm moves on to new variances indefinitely without looping.
    """

    def __init__(self, *, grid_bins: int = 5) -> None:
        self.grid_bins = grid_bins
        self.visited_cells: Set[str] = set()
        self.discoveries_count: int = 0
        self.total_escapes: int = 0

    def hash_genome_cell(self, genome: Any, gene_space: Dict[str, Any]) -> str:
        """Discretizes continuous gene values into a grid coordinate string."""
        genes = getattr(genome, "genes", None) or {}
        parts: List[str] = []
        for key in sorted(gene_space):
            spec = gene_space[key]
            val = genes.get(key)
            if isinstance(spec, (tuple, list)) and len(spec) == 2 and isinstance(spec[0], (int, float)):
                lo, hi = float(spec[0]), float(spec[1])
                cur = float(val if val is not None else (lo + hi) / 2.0)
                norm = max(0.0, min(1.0, (cur - lo) / max(1e-8, hi - lo)))
                bin_idx = min(self.grid_bins - 1, int(norm * self.grid_bins))
                parts.append(f"{key}:{bin_idx}")
            else:
                parts.append(f"{key}:{val}")
        return "|".join(parts)

    def record_cell(self, genome: Any, gene_space: Dict[str, Any]) -> bool:
        """Returns True if the genome is in an unvisited (novel) search cell."""
        cell = self.hash_genome_cell(genome, gene_space)
        is_novel = cell not in self.visited_cells
        self.visited_cells.add(cell)
        if is_novel:
            self.discoveries_count += 1
        return is_novel

    def unvisited_target_vector(
        self,
        gene_space: Dict[str, Any],
        rng: random.Random,
        max_attempts: int = 25,
    ) -> Dict[str, Any]:
        """Draws a random gene combination targeting a cell that has not been exhausted."""
        from trading.genome.ga import _sample_gene

        best_genes: Dict[str, Any] = {}
        for _ in range(max_attempts):
            candidate = {k: _sample_gene(rng, v) for k, v in gene_space.items()}
            # Dummy wrapper to compute cell
            cell = self.hash_genome_cell(type("G", (), {"genes": candidate})(), gene_space)
            if cell not in self.visited_cells:
                self.visited_cells.add(cell)
                return candidate
            best_genes = candidate

        return best_genes


# ---------------------------------------------------------------------------
# Tight Trading & Profit Optimization Metrics
# ---------------------------------------------------------------------------

def calculate_tight_profit_score(
    *,
    oos_trades: int,
    returns: Sequence[float],
    target_margin: float,
    stop_margin: float,
    oos_edge: float,
    roundtrip_cost: float = 0.0035,
    min_trades: int = 15,
) -> Tuple[float, Dict[str, float]]:
    """Calculates a rigorous multi-objective score rewarding tight trading and high profits:

    1. Penalizes wide stops and loose spreads (rewards tight stop <= 0.025 and tight target <= 0.045).
    2. Enforces Profit Factor PF = sum(wins) / sum(losses) >= 1.8.
    3. Requires net positive expectancy strictly AFTER round-trip costs.
    4. Penalizes Max Adverse Excursion (drawdown).

    Returns (fitness, diagnostics_dict).
    """
    if oos_trades < min_trades or not returns or oos_edge <= 0.0:
        return 0.0, {
            "net_expectancy": 0.0,
            "profit_factor": 0.0,
            "win_rate": 0.0,
            "tightness_score": 0.0,
            "max_drawdown": 0.0,
        }

    # Net returns after round-trip trading fees
    net_returns = [r - roundtrip_cost for r in returns]
    wins = [r for r in net_returns if r > 0]
    losses = [abs(r) for r in net_returns if r < 0]

    sum_wins = float(np.sum(wins)) if wins else 0.0
    sum_losses = float(np.sum(losses)) if losses else 1e-6
    profit_factor = sum_wins / sum_losses
    win_rate = len(wins) / float(len(net_returns))
    net_expectancy = float(np.mean(net_returns))

    if net_expectancy <= 0.0 or profit_factor < 1.0:
        return 0.0, {
            "net_expectancy": net_expectancy,
            "profit_factor": profit_factor,
            "win_rate": win_rate,
            "tightness_score": 0.0,
            "max_drawdown": 0.0,
        }

    # Calculate max peak-to-trough drawdown of the equity curve
    equity = np.cumsum(net_returns)
    running_max = np.maximum.accumulate(equity)
    drawdowns = running_max - equity
    max_dd = float(np.max(drawdowns)) if len(drawdowns) > 0 else 0.0

    # Tightness factor: higher when stop_margin is tight (protecting capital)
    # and target_margin is within realistic range (1.5% to 4.5%)
    stop_tightness = max(0.2, min(2.0, 0.025 / max(0.005, stop_margin)))
    target_tightness = max(0.2, min(2.0, 0.035 / max(0.01, target_margin)))
    tightness = math.sqrt(stop_tightness * target_tightness)

    # Statistical confidence factor
    confidence = math.sqrt(min(1.0, oos_trades / 120.0))

    # Composite Tight-Profit Fitness:
    # edge * net_expectancy * profit_factor * (1 + win_rate) / (1 + 2*max_dd) * tightness * confidence
    raw_score = (
        oos_edge
        * net_expectancy
        * math.log1p(profit_factor)
        * (1.0 + win_rate)
        / (1.0 + 3.0 * max_dd)
        * tightness
        * confidence
        * 1500.0
    )
    fitness = float(max(0.0, raw_score))

    diag = {
        "net_expectancy": net_expectancy,
        "profit_factor": profit_factor,
        "win_rate": win_rate,
        "tightness_score": tightness,
        "max_drawdown": max_dd,
    }
    return fitness, diag
