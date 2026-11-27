"""Tests for atomic_json crash/NUL guards and offline book reconciliation [8db5efb1].

Verifies:
1. ``services.atomic_json.write_json`` flushes and ``os.fsync``s the temporary
   file BEFORE ``Path.replace`` renames it onto the destination, closing the
   NTFS unclean-shutdown window that left ``data/strategy_registry.json`` as
   359,715,159 NUL bytes on 2026-11-20.
2. ``services.atomic_json.read_json`` rejects NUL-filled files on a 4 KB prefix
   probe without reading hundreds of megabytes into UTF-8 string memory.
3. ``scripts.reconcile_books_from_outcomes.reconcile_books`` is strictly
   read-only in dry-run mode, never grants ``live_approved``, preserves
   historical demotion baselines, keeps ``evidenced <= commissioned``, and
   reconciles isolated copies of ``strategy_registry.json`` and
   ``strategy_ledger.json`` so ``tests/test_the_two_books_agree_on_live_pl.py``
   passes 6/6 against all 21 settled ``trade_outcomes`` rows.
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from services import atomic_json
from services import strategy_registry as reg
from trading.strategies.ledger import StrategyLedger

ROOT = Path(__file__).resolve().parents[1]


class AtomicJsonDurabilityGuardTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def test_write_json_fsyncs_temp_file_before_replace(self) -> None:
        target = self.dir / "registry.json"
        events: list[str] = []
        real_fsync = os.fsync
        real_replace = Path.replace

        def spy_fsync(fd: int) -> None:
            events.append("fsync")
            return real_fsync(fd)

        def spy_replace(self_path: Path, dst: Path) -> Path:
            if self_path.parent == self.dir:
                events.append("replace")
            return real_replace(self_path, dst)

        with (
            mock.patch("services.atomic_json.os.fsync", side_effect=spy_fsync),
            mock.patch.object(Path, "replace", autospec=True, side_effect=spy_replace),
        ):
            ok = atomic_json.write_json(
                target, {"strategies": {"s1": {"trades": 1}}}, fsync=True
            )

        self.assertTrue(ok)
        self.assertEqual(events, ["fsync", "replace"])
        self.assertEqual(
            json.loads(target.read_text(encoding="utf-8")),
            {"strategies": {"s1": {"trades": 1}}},
        )

        events.clear()
        with (
            mock.patch("services.atomic_json.os.fsync", side_effect=spy_fsync),
            mock.patch.object(Path, "replace", autospec=True, side_effect=spy_replace),
        ):
            ok_fast = atomic_json.write_json(target, {"strategies": {"s1": {"trades": 2}}})
        self.assertTrue(ok_fast)
        self.assertEqual(events, ["replace"])

    def test_read_json_rejects_nul_corrupted_file_without_full_read_text(self) -> None:
        corrupt = self.dir / "nul_corrupt.json"
        corrupt.write_bytes(b"\x00" * (2 * 1024 * 1024))

        with mock.patch.object(
            Path,
            "read_text",
            side_effect=AssertionError("read_text called on NUL-corrupted file"),
        ):
            data, ok = atomic_json.read_json(corrupt, default={"fallback": True})

        self.assertFalse(ok)
        self.assertEqual(data, {"fallback": True})

        valid = self.dir / "valid.json"
        valid.write_text('{"strategies": {"atf_static": {"commissioned": true}}}', encoding="utf-8")
        parsed, ok_valid = atomic_json.read_json(valid, default=None)
        self.assertTrue(ok_valid)
        self.assertEqual(parsed, {"strategies": {"atf_static": {"commissioned": True}}})

    def test_read_json_opens_valid_file_only_once(self) -> None:
        valid = self.dir / "single_open.json"
        valid.write_text('{"strategies": {"s1": {"trades": 3}}}', encoding="utf-8")
        open_calls: list[str] = []
        real_open = Path.open

        def spy_open(self_path: Path, *args, **kwargs):
            if self_path == valid:
                open_calls.append(str(args[0]) if args else "r")
            return real_open(self_path, *args, **kwargs)

        with mock.patch.object(Path, "open", autospec=True, side_effect=spy_open):
            parsed, ok = atomic_json.read_json(valid, default=None)

        self.assertTrue(ok)
        self.assertEqual(parsed, {"strategies": {"s1": {"trades": 3}}})
        self.assertEqual(open_calls, ["rb"])

    def test_registry_caps_experiments_and_corrections_growth(self) -> None:
        reg_file = self.dir / "capped_registry.json"
        with (
            mock.patch.object(reg, "REGISTRY_PATH", reg_file),
            mock.patch.object(reg, "_cached_data", None),
            mock.patch.object(reg, "_cache_key", None),
        ):
            entry = reg.register_strategy(
                name="CapCheck",
                kind="genome",
                strategy_id="cap_check",
                metrics={"oos_edge": 0.02},
                commissioned=True,
            )
            self.assertEqual(entry["strategy_id"], "cap_check")
            for idx in range(65):
                reg.add_experiment(
                    "cap_check",
                    run_id=f"run_{idx}",
                    model_id="m1",
                    model_name="Model 1",
                    objective="balanced",
                    metrics={"oos_edge": 0.01 * idx},
                )
                reg.rebuild_lifetime(
                    "cap_check",
                    mode="ghost",
                    outcomes=[{"profit": 0.01, "symbol": "WETH-USDC", "ts": 1000.0 + idx}],
                    reason=f"replay_{idx}",
                )

            stored = reg.get_strategy("cap_check") or {}
            self.assertLessEqual(len(stored.get("experiments") or []), 50)
            self.assertEqual(stored["experiments"][-1]["run_id"], "run_64")
            self.assertLessEqual(len(stored.get("corrections") or []), 50)
            self.assertEqual(stored["corrections"][-1]["reason"], "replay_64")



class ReconcileBooksIsolatedTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def test_reconcile_books_never_grants_live_approval_or_counts_annulled_rows(self) -> None:
        from scripts.reconcile_books_from_outcomes import reconcile_books

        db_path = self.dir / "fixture.db"
        conn = sqlite3.connect(str(db_path))
        conn.execute(
            "CREATE TABLE trade_outcomes ("
            "outcome_id TEXT PRIMARY KEY, trade_id TEXT, ts REAL, wallet TEXT, "
            "chain TEXT, symbol TEXT, net_profit REAL, status TEXT, details TEXT)"
        )
        rows = [
            ("o1", "t1", 100.0, "live", "base", "WETH-USDC", 0.015, "closed",
             json.dumps({"mode": "live", "strategy_id": "s_live"})),
            ("o2", "t2", 200.0, "live", "base", "WETH-USDC", -0.035, "closed",
             json.dumps({"mode": "live", "strategy_id": "s_live"})),
            ("o3", "t3", 250.0, "ghost", "base", "BSTONK-USDC", -0.500, "annulled",
             json.dumps({"mode": "live", "strategy_id": "s_live", "annulled": True})),
            ("o4", "t4", 300.0, "ghost", "base", "WETH-USDC", 0.050, "closed",
             json.dumps({"mode": "ghost", "strategy_id": "s_ghost"})),
        ]
        conn.executemany("INSERT INTO trade_outcomes VALUES (?,?,?,?,?,?,?,?,?)", rows)
        conn.commit()
        conn.close()

        reg_path = self.dir / "strategy_registry.json"
        reg_path.write_bytes(b"\x00" * 8192)
        ledger_path = self.dir / "strategy_ledger.json"
        ledger_path.write_text(
            json.dumps({
                "s_ghost": {
                    "ghost": {"trades": 25, "wins": 20, "losses": 5, "total_profit": 1.25},
                    "live": {"trades": 0, "wins": 0, "losses": 0, "total_profit": 0.0},
                    "live_approved": False,
                },
                "s_live": {
                    "ghost": {"trades": 0, "wins": 0, "losses": 0, "total_profit": 0.0},
                    "live": {"trades": 0, "wins": 0, "losses": 0, "total_profit": 0.0},
                    "live_approved": False,
                },
            }),
            encoding="utf-8",
        )
        ledger_before = ledger_path.read_bytes()

        dry = reconcile_books(
            db_path=db_path,
            registry_path=reg_path,
            ledger_path=ledger_path,
            registry_seed_path=None,
            ledger_demotion_seed_path=None,
            apply=False,
        )
        self.assertEqual(dry["settled_live_trades"], 2)
        self.assertEqual(dry["annulled_live_trades"], 1)
        self.assertAlmostEqual(dry["settled_live_profit"], -0.020, places=9)
        self.assertEqual(reg_path.read_bytes(), b"\x00" * 8192)
        self.assertEqual(ledger_path.read_bytes(), ledger_before)

        applied = reconcile_books(
            db_path=db_path,
            registry_path=reg_path,
            ledger_path=ledger_path,
            registry_seed_path=None,
            ledger_demotion_seed_path=None,
            apply=True,
        )
        self.assertTrue(applied["applied"])
        reg_after = json.loads(reg_path.read_text(encoding="utf-8"))
        ledger_after = json.loads(ledger_path.read_text(encoding="utf-8"))

        self.assertFalse(ledger_after["s_ghost"]["live_approved"])
        self.assertFalse(ledger_after["s_live"]["live_approved"])
        self.assertEqual(reg_after["strategies"]["s_live"]["lifetime"]["live"]["trades"], 2)
        self.assertAlmostEqual(
            reg_after["strategies"]["s_live"]["lifetime"]["live"]["total_profit"],
            -0.020,
            places=9,
        )
        self.assertEqual(ledger_after["s_live"]["live"]["trades"], 2)
        self.assertAlmostEqual(ledger_after["s_live"]["live"]["total_profit"], -0.020, places=9)
        self.assertIn("s_ghost", reg_after["strategies"])

    def test_reconcile_books_satisfies_shipped_books_agree_6_of_6_on_isolated_real_copies(self) -> None:
        from scripts.reconcile_books_from_outcomes import reconcile_books
        from services.strategy_population import populations
        import tests.test_the_two_books_agree_on_live_pl as two_books_mod

        real_db = ROOT / "storage" / "trading_cache.db"
        real_ledger = ROOT / "data" / "strategy_ledger.json"
        if not real_db.exists() or not real_ledger.exists():
            self.skipTest("real trading_cache.db or strategy_ledger.json unavailable")

        reg_copy = self.dir / "strategy_registry.json"
        reg_copy.write_bytes(b"\x00" * 16384)
        ledger_copy = self.dir / "strategy_ledger.json"
        shutil.copy2(real_ledger, ledger_copy)

        reg_seed = ROOT / "data" / "strategy_registry.json.bak-gasreprice-20260904-003306"
        ledger_seed = ROOT / "data" / "strategy_ledger.json.bak-overshoot-20261117-212759"

        summary = reconcile_books(
            db_path=real_db,
            registry_path=reg_copy,
            ledger_path=ledger_copy,
            registry_seed_path=reg_seed if reg_seed.exists() else None,
            ledger_demotion_seed_path=ledger_seed if ledger_seed.exists() else None,
            apply=True,
        )
        self.assertEqual(summary["settled_live_trades"], 21)
        self.assertEqual(summary["annulled_live_trades"], 4)
        self.assertAlmostEqual(summary["settled_live_profit"], -0.178215177, places=8)

        ledger_after = json.loads(ledger_copy.read_text(encoding="utf-8"))
        approved_after = [k for k, v in ledger_after.items() if isinstance(v, dict) and v.get("live_approved")]
        self.assertEqual(approved_after, [])

        with (
            mock.patch.object(reg, "_DEFAULT_REGISTRY_PATH", reg_copy),
            mock.patch.object(reg, "REGISTRY_PATH", reg_copy),
            mock.patch.object(reg, "_cached_data", None),
            mock.patch.object(reg, "_cache_key", None),
            mock.patch.object(StrategyLedger, "DEFAULT_PATH", ledger_copy),
        ):
            suite = unittest.defaultTestLoader.loadTestsFromModule(two_books_mod)
            result = unittest.TextTestRunner(verbosity=0).run(suite)
            self.assertEqual(result.testsRun, 6)
            self.assertEqual(len(result.failures) + len(result.errors), 0, f"{result.failures} {result.errors}")

            pop = populations()
            self.assertEqual(pop["evidenced_not_commissioned"], [])
            self.assertTrue(pop["evidence_is_a_subset_of_commissioned"])


if __name__ == "__main__":
    unittest.main()
