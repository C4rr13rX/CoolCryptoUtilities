from __future__ import annotations

import importlib.util
from pathlib import Path


def test_legacy_recovery_script_is_inert_on_import_and_refuses_to_run(capsys):
    script = Path(__file__).resolve().parents[1] / "scratch" / "sync_missing_snapshots.py"
    spec = importlib.util.spec_from_file_location("legacy_missing_snapshot_sync", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.main() == 2
    assert "Disabled" in capsys.readouterr().out
