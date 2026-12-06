"""tests/test_strategy_updater.py — Unit tests for the automated strategy updater."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from services.strategy_updater import run_indefinite_ga_update


class StrategyUpdaterTest(unittest.TestCase):

    def test_updater_merges_without_breaking_existing_rules(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir) / "discovered_rules.json"
            # Pre-populate with an existing rule
            initial_rules = [
                {
                    "id": "existing_rule_alpha",
                    "rule": "hurst > 0.55",
                    "conditions": [{"feature": "hurst", "op": ">", "value": 0.55}],
                    "holdout_t": 2.5,
                    "holdout_mean_excess": 0.003,
                }
            ]
            tmp_path.write_text(json.dumps(initial_rules), encoding="utf-8")

            # Run updater targeting the temp file
            res = run_indefinite_ga_update(
                generations=4,
                population=8,
                seed=42,
                min_holdout_t=1.65,
                min_profit_factor=1.8,
                discovered_path=tmp_path,
            )

            self.assertTrue(res["ok"], f"Update failed: {res.get('reason')}")
            # Ensure file exists and contains valid JSON
            loaded = json.loads(tmp_path.read_text(encoding="utf-8"))
            self.assertIsInstance(loaded, list)
            # Existing rule MUST still be present (zero-breakage guarantee)
            ids = [r["id"] for r in loaded]
            self.assertIn("existing_rule_alpha", ids, "Existing rule must never be lost or broken")

            # Verify schema for all rules
            for r in loaded:
                self.assertIn("rule", r)
                self.assertIn("conditions", r)
                self.assertIn("holdout_t", r)
                self.assertGreaterEqual(float(r["holdout_t"]), 1.65)


if __name__ == "__main__":
    unittest.main()
