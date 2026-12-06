"""Management command to run the Indefinite Variance GA strategy updater.

Deploys genetic algorithms to automatically update strategies:
1. Escapes stale proportions into virgin variance regimes indefinitely.
2. Enforces tight trading risk controls and fee clearance for higher net profits.
3. Merges results safely into data/discovered_rules.json without breaking existing pipelines.
"""
from __future__ import annotations

import json
from django.core.management.base import BaseCommand
from services.strategy_updater import run_indefinite_ga_update


class Command(BaseCommand):
    help = "Run the Indefinite Variance GA to discover and update tight, high-profit trading strategies."

    def add_arguments(self, parser):
        parser.add_argument("--generations", type=int, default=8, help="Number of GA generations.")
        parser.add_argument("--population", type=int, default=16, help="Population size.")
        parser.add_argument("--min-t", type=float, default=1.65, help="Minimum holdout t-statistic.")
        parser.add_argument("--min-pf", type=float, default=1.8, help="Minimum profit factor.")
        parser.add_argument("--seed", type=int, default=0, help="Random seed.")

    def handle(self, *args, **options):
        self.stdout.write(self.style.NOTICE("Starting Indefinite Variance GA strategy update..."))
        result = run_indefinite_ga_update(
            generations=options["generations"],
            population=options["population"],
            min_holdout_t=options["min_t"],
            min_profit_factor=options["min_pf"],
            seed=options["seed"],
        )
        if result.get("ok"):
            self.stdout.write(
                self.style.SUCCESS(
                    f"GA Update complete! Found {result.get('new_rules_found')} candidate rules. "
                    f"Total rules in registry: {result.get('total_rules')}. "
                    f"Stagnation escapes logged: {result.get('stagnation_escapes')}."
                )
            )
            champ = result.get("sample_champion")
            if champ:
                self.stdout.write(f"Sample Champion: {champ.get('rule')}")
                self.stdout.write(f"  Holdout t: {champ.get('holdout_t')}, Profit Factor: {champ.get('profit_factor')}")
        else:
            self.stdout.write(self.style.ERROR(f"GA Update failed: {result.get('reason')}"))
