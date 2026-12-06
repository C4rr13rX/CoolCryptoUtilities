from pathlib import Path

path = Path("trading/strategies/ledger.py")
content = path.read_text(encoding="utf-8")

target1 = """_LIVE_APPROVAL_BASE_IDS: Dict[str, str] = {
    "money_button_dip": "money_button",
    "edgeforge_promoted_ensemble": "edgeforge_promoted_ensemble",
    "edgeforge": "edgeforge_promoted_ensemble",
}"""

replacement1 = """_LIVE_APPROVAL_BASE_IDS: Dict[str, str] = {
    "money_button_dip": "money_button",
    "edgeforge_promoted_ensemble": "edgeforge_promoted_ensemble",
    "edgeforge": "edgeforge_promoted_ensemble",
    "alpha_mirror_base": "alpha_mirror_base",
    "alpha_mirror": "alpha_mirror_base",
}"""

assert target1 in content, "target1 not found in ledger.py"
content = content.replace(target1, replacement1, 1)

target2 = """        if sid.startswith("discovered_edgeforge_") or sid == "edgeforge_promoted_ensemble" or sid.startswith("edgeforge_"):
            return "edgeforge_promoted_ensemble\""""

replacement2 = """        if sid.startswith("discovered_edgeforge_") or sid == "edgeforge_promoted_ensemble" or sid.startswith("edgeforge_"):
            return "edgeforge_promoted_ensemble"
        if sid.startswith("alpha_mirror_") or sid == "alpha_mirror_base" or sid == "alpha_mirror":
            return "alpha_mirror_base\""""

assert target2 in content, "target2 not found in ledger.py"
content = content.replace(target2, replacement2, 1)

path.write_text(content, encoding="utf-8")
print("SUCCESS: mapped alpha_mirror in trading/strategies/ledger.py!")
