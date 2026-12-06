from pathlib import Path

path = Path("web/edgeforge/engine.py")
content = path.read_text(encoding="utf-8")

old_code = """        # Deterministic rotation index based on worker slot and split count
        rot_idx = (slot - 1 + new_split_count * 2) % len(SPLIT_ROTATION_COLLECTIONS)
        col_name, tactic, var_tuple = SPLIT_ROTATION_COLLECTIONS[rot_idx]

        # Also mix in any high-performing variables recommended by the Research Agent
        boosted = (cfg.custom_agent_directives or {}).get("boosted_variables") or []
        merged_vars = list(var_tuple)
        for bv in boosted[:2]:
            if bv in VAR_INDEX and bv not in merged_vars:
                merged_vars.append(bv)"""

new_code = """        # Escape stale proportions: Beyond fixed presets, dynamically synthesize novel variance collections indefinitely
        if new_split_count > len(SPLIT_ROTATION_COLLECTIONS):
            import hashlib
            seed_bytes = f"slot_{slot}_split_{new_split_count}".encode("utf-8")
            h_int = int(hashlib.sha256(seed_bytes).hexdigest(), 16)
            
            var_pool = list(ALL_MATH_VARIABLES)
            dyn_vars = []
            for i in range(8):
                idx = (h_int // (31 ** i)) % len(var_pool)
                v = var_pool[idx]
                if v not in dyn_vars:
                    dyn_vars.append(v)
            while len(dyn_vars) < 6:
                dyn_vars.append(var_pool[(len(dyn_vars) * 7) % len(var_pool)])
            
            tactics = ("polynomial_interaction", "rational_gate", "rapid_money_button", "differential_chaos", "harmonic_resonance")
            tactic = tactics[(h_int >> 4) % len(tactics)]
            col_name = f"dyn_var_{tactic[:6]}_{new_split_count}"
            var_tuple = tuple(dyn_vars)
        else:
            rot_idx = (slot - 1 + new_split_count * 2) % len(SPLIT_ROTATION_COLLECTIONS)
            col_name, tactic, var_tuple = SPLIT_ROTATION_COLLECTIONS[rot_idx]

        # Also mix in any high-performing variables recommended by the Research Agent
        boosted = (cfg.custom_agent_directives or {}).get("boosted_variables") or []
        merged_vars = list(var_tuple)
        for bv in boosted[:2]:
            if bv in VAR_INDEX and bv not in merged_vars:
                merged_vars.append(bv)"""

assert old_code in content, "old_code block not found in web/edgeforge/engine.py"
content = content.replace(old_code, new_code, 1)
path.write_text(content, encoding="utf-8")
print("SUCCESS: web/edgeforge/engine.py updated with indefinite discovery variance engine!")
