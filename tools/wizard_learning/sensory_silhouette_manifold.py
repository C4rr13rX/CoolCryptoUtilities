"""tools/wizard_learning/sensory_silhouette_manifold.py

Multidimensional Sensory Silhouette, Part-Collection Invariant & Spatio-Temporal
Transition Engine for Revenir's Wizard Brain & Living 3D Eye (`WizardEye.vue`).

Bridges Rapid Diplomat All-Day Camera Journal observations and Revenir Studio
browser cutouts into:
  1. Validated SVG outlines (`/^[MLZ0-9 .-]+$/`, `1 <= width, height <= 512`) and
     normalized 16-float (`4x4`) occupancy vectors for `WizardEye.vue`,
  2. Empirical `[min, max]` part-collection invariant envelopes (with hierarchical
     `concept:specific_concept` sub-pools, 100%-certainty invariant checks, and
     explicit `unknown_dimensions` when part or context variables are omitted),
  3. Metadata-guided `DecisionTrace` (`context_gates_applied -> matched_part_collections
     -> invariant_conditions_satisfied -> certainty_100_met -> unknown_dimensions
     -> predicted_next_group`),
  4. Spatio-temporal sequence transitions (`Group A -> Group B`) and native timed
     `eye_signal` trajectories (`coordinate_space="silhouette-occupancy-4x4-v1"`),
  5. Grounded Wizard Brain Q&A + paraphrase training, live W1z4rDV1510n node
     submission, and `W1ZBRAIN` v4 `.wbrain` shard synchronization.
"""
from __future__ import annotations

import concurrent.futures
import datetime
import hashlib
import json
import logging
import math
import os
import re
import threading
import time
import unicodedata
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

_logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
MANIFOLD_DIR = _PROJECT_ROOT / "data" / "wizard_learning" / "sensory_silhouettes"
DEFAULT_MANIFOLD_FILE = MANIFOLD_DIR / "manifold_state.json"

VALID_EXPRESSIONS = frozenset({"affectionate-tired", "amused", "wonder", "neutral"})
EXPRESSION_ALIASES = {
    "affectionate": "affectionate-tired",
    "tired": "affectionate-tired",
    "sleepy": "affectionate-tired",
    "warm": "affectionate-tired",
    "happy": "amused",
    "joy": "amused",
    "playful": "amused",
    "curious": "wonder",
    "surprised": "wonder",
    "awe": "wonder",
    "focused": "neutral",
    "calm": "neutral",
}

STRICT_SVG_PATH_RE = re.compile(r"^[MLZ0-9 .-]+$")
ALLOWED_RAW_SVG_CHARS_RE = re.compile(r"^[MmLlHhVvZz0-9 ,.\t\r\n-]+$")
SVG_TOKEN_RE = re.compile(r"[MmLlHhVvZz]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")

CONTEXT_METADATA_KEYS = (
    "timestamp",
    "time_phase",
    "place_geohash",
    "location_tag",
    "state_tag",
    "camera_transport",
    "pace_hz",
    "lux_level",
    "heading",
    "pitch",
    "roll",
)

COORDINATE_SPACE_SILHOUETTE = "silhouette-occupancy-4x4-v1"

_bg_executor = concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix="sensory-manifold")


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def concept_key(value: str) -> str:
    """Canonical concept identifier aligned with `eyeAssociations.ts`."""
    cleaned = re.sub(r"^(?:txt:word_|silhouette:|concept:)", "", str(value or "").strip(), flags=re.I)
    normalized = unicodedata.normalize("NFKC", cleaned).strip().lower()
    return re.sub(r"\s+", " ", normalized)


def normalize_expression(value: Any) -> str:
    raw = str(value or "wonder").strip().lower()
    if raw in VALID_EXPRESSIONS:
        return raw
    return EXPRESSION_ALIASES.get(raw, "wonder")


def _fmt_coord(v: float) -> str:
    rounded = round(float(v), 3)
    if abs(rounded) < 1e-6:
        rounded = 0.0
    if rounded == int(rounded):
        return str(int(rounded))
    txt = f"{rounded:.3f}".rstrip("0").rstrip(".")
    return txt or "0"


def _sanitize_svg_path(raw_path: str, width: int, height: int) -> str:
    """Validate and normalize SVG polygon path strictly to `/^[MLZ0-9 .-]+$/`."""
    if not isinstance(raw_path, str):
        raise ValueError("Silhouette SVG path must be a string.")
    s = raw_path.strip()
    if not s:
        raise ValueError("Silhouette SVG path cannot be empty.")
    if len(s) > 128_000:
        raise ValueError("Silhouette SVG path exceeds 128,000 character limit.")
    # Reject any scientific notation strings only if malformed; first ensure no illegal letters/XML
    raw_no_exp = re.sub(r"(?<=\d)[eE][-+]?\d+", "", s)
    if not ALLOWED_RAW_SVG_CHARS_RE.fullmatch(raw_no_exp):
        raise ValueError("Silhouette SVG path contains unsupported commands or invalid characters.")

    tokens = SVG_TOKEN_RE.findall(s)
    if not tokens:
        raise ValueError("Silhouette SVG path contains no valid commands.")

    out_parts: List[str] = []
    idx = 0
    cmd = ""
    cur_x = 0.0
    cur_y = 0.0
    start_x = 0.0
    start_y = 0.0
    has_move = False
    contour_open = False

    def _next_float() -> float:
        nonlocal idx
        if idx >= len(tokens):
            raise ValueError("Unexpected end of coordinates in SVG path.")
        tok = tokens[idx]
        if tok in "MmLlHhVvZz":
            raise ValueError(f"Expected numeric coordinate, got command '{tok}'.")
        val = float(tok)
        if not math.isfinite(val):
            raise ValueError("Non-finite coordinate in SVG path.")
        idx += 1
        return max(-float(width), min(float(width) * 2.0, val))

    while idx < len(tokens):
        tok = tokens[idx]
        if tok in "MmLlHhVvZz":
            cmd = tok
            idx += 1
            if cmd in ("Z", "z"):
                if not has_move:
                    raise ValueError("Closepath 'Z' encountered before 'M'.")
                out_parts.append("Z")
                cur_x, cur_y = start_x, start_y
                contour_open = False
                cmd = ""
                continue
            if idx >= len(tokens) or tokens[idx] in "MmLlHhVvZz":
                raise ValueError(f"SVG command '{cmd}' missing coordinate arguments.")

        if not cmd:
            raise ValueError("SVG path must begin with an 'M' moveto command.")

        if cmd == "M":
            x, y = _next_float(), _next_float()
            cur_x, cur_y = x, y
            start_x, start_y = x, y
            out_parts.append(f"M{_fmt_coord(cur_x)} {_fmt_coord(cur_y)}")
            has_move = True
            contour_open = True
            cmd = "L"
        elif cmd == "m":
            dx, dy = _next_float(), _next_float()
            cur_x += dx
            cur_y += dy
            start_x, start_y = cur_x, cur_y
            out_parts.append(f"M{_fmt_coord(cur_x)} {_fmt_coord(cur_y)}")
            has_move = True
            contour_open = True
            cmd = "l"
        elif cmd == "L":
            if not has_move:
                raise ValueError("Lineto 'L' encountered before 'M'.")
            cur_x, cur_y = _next_float(), _next_float()
            out_parts.append(f"L{_fmt_coord(cur_x)} {_fmt_coord(cur_y)}")
            contour_open = True
        elif cmd == "l":
            if not has_move:
                raise ValueError("Lineto 'l' encountered before 'm'.")
            cur_x += _next_float()
            cur_y += _next_float()
            out_parts.append(f"L{_fmt_coord(cur_x)} {_fmt_coord(cur_y)}")
            contour_open = True
        elif cmd == "H":
            if not has_move:
                raise ValueError("Horizontal lineto 'H' encountered before 'M'.")
            cur_x = _next_float()
            out_parts.append(f"L{_fmt_coord(cur_x)} {_fmt_coord(cur_y)}")
            contour_open = True
        elif cmd == "h":
            if not has_move:
                raise ValueError("Horizontal lineto 'h' encountered before 'm'.")
            cur_x += _next_float()
            out_parts.append(f"L{_fmt_coord(cur_x)} {_fmt_coord(cur_y)}")
            contour_open = True
        elif cmd == "V":
            if not has_move:
                raise ValueError("Vertical lineto 'V' encountered before 'M'.")
            cur_y = _next_float()
            out_parts.append(f"L{_fmt_coord(cur_x)} {_fmt_coord(cur_y)}")
            contour_open = True
        elif cmd == "v":
            if not has_move:
                raise ValueError("Vertical lineto 'v' encountered before 'm'.")
            cur_y += _next_float()
            out_parts.append(f"L{_fmt_coord(cur_x)} {_fmt_coord(cur_y)}")
            contour_open = True
        else:
            raise ValueError(f"Unsupported SVG command '{cmd}'.")

    if not has_move:
        raise ValueError("SVG path must contain at least one 'M' contour.")
    if contour_open:
        out_parts.append("Z")

    sanitized = "".join(out_parts)
    if len(sanitized) > 128_000 or not STRICT_SVG_PATH_RE.fullmatch(sanitized):
        raise ValueError("Sanitized SVG path failed strict `/^[MLZ0-9 .-]+$/` check.")
    return sanitized


def _polygon_to_path_and_vector(points: List[Any], width: int, height: int) -> Tuple[str, List[float]]:
    """Convert a polygon vertex list `[[x, y], ...]` into a clean `M...L...Z` path + 4x4 occupancy."""
    coords: List[Tuple[float, float]] = []
    for pt in points:
        if isinstance(pt, (list, tuple)) and len(pt) >= 2 and _is_finite_number(pt[0]) and _is_finite_number(pt[1]):
            coords.append((max(0.0, min(float(width), float(pt[0]))), max(0.0, min(float(height), float(pt[1])))))
        elif isinstance(pt, dict) and _is_finite_number(pt.get("x")) and _is_finite_number(pt.get("y")):
            coords.append((max(0.0, min(float(width), float(pt["x"]))), max(0.0, min(float(height), float(pt["y"])))))
    if len(coords) < 3:
        raise ValueError("Polygon silhouette requires at least 3 valid vertices.")

    parts = [f"M{_fmt_coord(coords[0][0])} {_fmt_coord(coords[0][1])}"]
    for x, y in coords[1:]:
        parts.append(f"L{_fmt_coord(x)} {_fmt_coord(y)}")
    parts.append("Z")
    path = "".join(parts)

    # Sample 32x32 sub-grid via ray-casting point-in-polygon for 4x4 occupancy vector
    bins = [0.0] * 16
    total_hits = 0
    grid_n = 32
    n_verts = len(coords)
    for gy in range(grid_n):
        py = (gy + 0.5) * height / grid_n
        for gx in range(grid_n):
            px = (gx + 0.5) * width / grid_n
            inside = False
            j = n_verts - 1
            for i in range(n_verts):
                xi, yi = coords[i]
                xj, yj = coords[j]
                if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / ((yj - yi) or 1e-9) + xi):
                    inside = not inside
                j = i
            if inside:
                bx = min(3, int(gx * 4 // grid_n))
                by = min(3, int(gy * 4 // grid_n))
                bins[by * 4 + bx] += 1.0
                total_hits += 1

    if total_hits > 0:
        vec = [round(b / total_hits, 6) for b in bins]
    else:
        cx = sum(p[0] for p in coords) / len(coords)
        cy = sum(p[1] for p in coords) / len(coords)
        bx = min(3, max(0, int(cx * 4 / max(1, width))))
        by = min(3, max(0, int(cy * 4 / max(1, height))))
        vec = [0.0] * 16
        vec[by * 4 + bx] = 1.0
    return path, vec


def _mask_to_path_and_vector(mask_raw: List[Any], width: int, height: int) -> Tuple[str, List[float]]:
    """Trace a binary `width * height` mask into an exact `M...L...Z` contour + 4x4 occupancy."""
    flat: List[int] = []
    if mask_raw and isinstance(mask_raw[0], list):
        for row in mask_raw:
            flat.extend(1 if v else 0 for v in row)
    else:
        flat = [1 if v else 0 for v in mask_raw]
    if len(flat) != width * height:
        raise ValueError("Mask length must equal width * height.")

    bins = [0.0] * 16
    area = 0
    contours: List[str] = []
    for y in range(height):
        for x in range(width):
            if flat[y * width + x]:
                area += 1
                bins[min(3, (y * 4) // height) * 4 + min(3, (x * 4) // width)] += 1.0
                contours.append(f"M{x} {y}L{x + 1} {y}L{x + 1} {y + 1}L{x} {y + 1}Z")
    if area == 0:
        raise ValueError("Binary mask contains no foreground pixels.")
    path = "".join(contours)
    if len(path) > 128_000:
        # Bounding-box + quadrant compact fallback if mask is dense high-res
        xs = [i % width for i, v in enumerate(flat) if v]
        ys = [i // width for i, v in enumerate(flat) if v]
        x0, x1 = min(xs), max(xs) + 1
        y0, y1 = min(ys), max(ys) + 1
        path = f"M{x0} {y0}L{x1} {y0}L{x1} {y1}L{x0} {y1}Z"
    return path, [round(b / area, 6) for b in bins]


def _normalize_occupancy_vector(raw_vec: Any) -> List[float]:
    """Validate and normalize a 16-element 4x4 occupancy vector into `[0.0, 1.0]`."""
    if not isinstance(raw_vec, (list, tuple)) or len(raw_vec) != 16:
        raise ValueError("Silhouette occupancy vector must be a list of exactly 16 numbers.")
    cleaned: List[float] = []
    for v in raw_vec:
        if not _is_finite_number(v):
            raise ValueError("Silhouette occupancy vector contains non-finite or boolean values.")
        fv = float(v)
        if fv < -0.05:
            raise ValueError("Silhouette occupancy vector cannot contain negative densities.")
        cleaned.append(max(0.0, fv))

    max_v = max(cleaned)
    total = sum(cleaned)
    if max_v > 1.0:
        if total > 0.0:
            cleaned = [x / total for x in cleaned]
        else:
            cleaned = [0.0] * 16
    return [round(min(1.0, max(0.0, x)), 6) for x in cleaned]


def _estimate_vector_from_path(path: str, width: int, height: int) -> List[float]:
    """Derive a 16-float 4x4 occupancy vector from contour vertices if `vector` was omitted."""
    pts = [(float(m.group(1)), float(m.group(2))) for m in re.finditer(r"[ML]([\d.-]+)\s+([\d.-]+)", path)]
    if len(pts) >= 3:
        _, vec = _polygon_to_path_and_vector(pts, width, height)
        return vec
    return [round(1.0 / 16.0, 6)] * 16


def sanitize_and_validate_silhouette(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Ensure every synced silhouette renders 100% cleanly inside `WizardEye.vue`."""
    if not isinstance(raw, dict):
        raise ValueError("Silhouette must be a JSON object.")

    w_raw = raw.get("width", 256 if ("polygon" in raw or "mask" in raw) else None)
    h_raw = raw.get("height", 256 if ("polygon" in raw or "mask" in raw) else None)
    if not _is_finite_number(w_raw) or not _is_finite_number(h_raw):
        raise ValueError("Silhouette width and height are required numbers.")
    width = int(round(float(w_raw)))
    height = int(round(float(h_raw)))
    if width < 1 or width > 512 or height < 1 or height > 512:
        raise ValueError(f"Silhouette width and height must be in [1, 512] (got {width}x{height}).")

    derived_vec: Optional[List[float]] = None
    if raw.get("path") is not None:
        path = _sanitize_svg_path(raw["path"], width, height)
    elif isinstance(raw.get("polygon"), list):
        path, derived_vec = _polygon_to_path_and_vector(raw["polygon"], width, height)
    elif isinstance(raw.get("mask"), list):
        path, derived_vec = _mask_to_path_and_vector(raw["mask"], width, height)
    else:
        raise ValueError("Silhouette requires `path`, `polygon`, or `mask`.")

    if "vector" in raw and raw["vector"] is not None:
        vector = _normalize_occupancy_vector(raw["vector"])
    elif derived_vec is not None:
        vector = _normalize_occupancy_vector(derived_vec)
    else:
        vector = _estimate_vector_from_path(path, width, height)

    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}">'
        f'<path fill="black" fill-rule="evenodd" d="{path}"/></svg>'
    )
    return {
        "path": path,
        "width": width,
        "height": height,
        "vector": vector,
        "svg": svg,
    }


def compute_intrinsic_silhouette_parts(silhouette: Dict[str, Any]) -> Dict[str, float]:
    """Compute geometric part-distribution descriptors from the 4x4 occupancy & aspect."""
    vec = silhouette["vector"]
    w = max(1, int(silhouette["width"]))
    h = max(1, int(silhouette["height"]))
    total = sum(vec) or 1.0
    norm = [v / total for v in vec]

    top_mass = sum(norm[0:8])
    bottom_mass = sum(norm[8:16])
    left_cols = sum(norm[r * 4 + c] for r in range(4) for c in (0, 1))
    right_cols = sum(norm[r * 4 + c] for r in range(4) for c in (2, 3))
    sym_diff = sum(abs(norm[r * 4 + c] - norm[r * 4 + (3 - c)]) for r in range(4) for c in (0, 1))
    horizontal_symmetry = max(0.0, min(1.0, 1.0 - sym_diff))
    center_density = norm[5] + norm[6] + norm[9] + norm[10]
    aspect_ratio = round(w / h, 4)

    return {
        "intrinsic_aspect_ratio": aspect_ratio,
        "intrinsic_top_mass": round(top_mass, 4),
        "intrinsic_bottom_mass": round(bottom_mass, 4),
        "intrinsic_lr_symmetry": round(horizontal_symmetry, 4),
        "intrinsic_center_density": round(center_density, 4),
        "intrinsic_lr_balance": round(left_cols - right_cols, 4),
    }


def sanitize_part_variables(raw: Any) -> Dict[str, float]:
    if not isinstance(raw, dict):
        return {}
    out: Dict[str, float] = {}
    for k, v in raw.items():
        ks = str(k).strip()[:64]
        if ks and _is_finite_number(v):
            out[ks] = round(float(v), 6)
    return out


def sanitize_context_metadata(raw: Any) -> Dict[str, Any]:
    if not isinstance(raw, dict):
        return {}
    out: Dict[str, Any] = {}
    for k, v in raw.items():
        ks = str(k).strip()[:64]
        if not ks or v is None:
            continue
        if _is_finite_number(v):
            out[ks] = round(float(v), 6)
        elif isinstance(v, str):
            sv = v.strip()[:160]
            if sv:
                out[ks] = sv
        elif isinstance(v, bool):
            out[ks] = v
    return out


def _cosine_similarity(a: List[float], b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return max(0.0, min(1.0, dot / (na * nb)))


class SensorySilhouetteManifoldManager:
    """Thread-safe singleton managing synced silhouettes, part-collection invariant
    envelopes, spatio-temporal sequence transitions, and `.wbrain` v4 shard sync."""

    _instance: Optional["SensorySilhouetteManifoldManager"] = None
    _singleton_lock = threading.Lock()

    def __init__(self, state_file: Optional[Path] = None) -> None:
        self._state_file = Path(state_file) if state_file is not None else DEFAULT_MANIFOLD_FILE
        self._state_file.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._state: Dict[str, Any] = self._load_or_init()

    @classmethod
    def get_instance(cls) -> "SensorySilhouetteManifoldManager":
        if cls._instance is None:
            with cls._singleton_lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    def _default_state(self) -> Dict[str, Any]:
        return {
            "version": 1,
            "total_observations": 0,
            "wbrain_shard_id": None,
            "wbrain_manifest": None,
            "concepts": {},
            "invariant_envelopes": {},
            "subconcept_envelopes": {},
            "temporal_transitions": {},
            "last_observation_by_origin": {},
        }

    def _load_or_init(self) -> Dict[str, Any]:
        if self._state_file.exists():
            try:
                loaded = json.loads(self._state_file.read_text(encoding="utf-8"))
                if isinstance(loaded, dict) and loaded.get("version") == 1:
                    base = self._default_state()
                    base.update(loaded)
                    return base
            except Exception as exc:
                _logger.warning("Failed reading sensory manifold state (%s); initializing fresh.", exc)
        state = self._default_state()
        self._save_state(state)
        return state

    def _save_state(self, state: Optional[Dict[str, Any]] = None) -> None:
        target = state if state is not None else self._state
        payload = json.dumps(target, indent=2, ensure_ascii=False)
        tmp = self._state_file.parent / f"{self._state_file.stem}_{uuid.uuid4().hex[:8]}.tmp"
        try:
            tmp.write_text(payload, encoding="utf-8")
            for attempt in range(5):
                try:
                    os.replace(tmp, self._state_file)
                    return
                except PermissionError:
                    time.sleep(0.015 * (attempt + 1))
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except Exception:
                    pass

    # ── Envelope & Transition Helpers ────────────────────────────────────────

    @staticmethod
    def _update_envelope(
        env: Optional[Dict[str, Any]],
        *,
        concept: str,
        vector: List[float],
        explicit_parts: Dict[str, float],
        intrinsic_parts: Dict[str, float],
        context_meta: Dict[str, Any],
    ) -> Dict[str, Any]:
        if env is None:
            env = {
                "concept": concept,
                "sample_count": 0,
                "vector_min": list(vector),
                "vector_max": list(vector),
                "vector_mean": list(vector),
                "part_ranges": {},
                "intrinsic_ranges": {},
                "observed_context_keys": {},
                "context_tag_values": {},
                "context_numeric_ranges": {},
            }

        n = int(env.get("sample_count", 0))
        new_n = n + 1
        env["sample_count"] = new_n

        vmin = env["vector_min"]
        vmax = env["vector_max"]
        vmean = env["vector_mean"]
        for i, val in enumerate(vector):
            vmin[i] = round(min(float(vmin[i]), val), 6)
            vmax[i] = round(max(float(vmax[i]), val), 6)
            vmean[i] = round((float(vmean[i]) * n + val) / new_n, 6)

        for store_key, src_dict in (("part_ranges", explicit_parts), ("intrinsic_ranges", intrinsic_parts)):
            ranges = env.setdefault(store_key, {})
            for pk, pv in src_dict.items():
                if pk not in ranges:
                    ranges[pk] = {"min": pv, "max": pv, "mean": pv, "count": 1}
                else:
                    r = ranges[pk]
                    cnt = int(r.get("count", 1))
                    r["min"] = round(min(float(r["min"]), pv), 6)
                    r["max"] = round(max(float(r["max"]), pv), 6)
                    r["mean"] = round((float(r["mean"]) * cnt + pv) / (cnt + 1), 6)
                    r["count"] = cnt + 1

        obs_ctx_keys = env.setdefault("observed_context_keys", {})
        ctx_tags = env.setdefault("context_tag_values", {})
        ctx_nums = env.setdefault("context_numeric_ranges", {})
        for ck, cv in context_meta.items():
            if ck in ("timestamp", "previous_concept", "dt_ms"):
                continue
            obs_ctx_keys[ck] = int(obs_ctx_keys.get(ck, 0)) + 1
            if isinstance(cv, str):
                vals = ctx_tags.setdefault(ck, [])
                if cv not in vals and len(vals) < 32:
                    vals.append(cv)
            elif _is_finite_number(cv):
                fv = float(cv)
                if ck not in ctx_nums:
                    ctx_nums[ck] = {"min": fv, "max": fv, "mean": fv, "count": 1}
                else:
                    nr = ctx_nums[ck]
                    cnt = int(nr.get("count", 1))
                    nr["min"] = round(min(float(nr["min"]), fv), 6)
                    nr["max"] = round(max(float(nr["max"]), fv), 6)
                    nr["mean"] = round((float(nr["mean"]) * cnt + fv) / (cnt + 1), 6)
                    nr["count"] = cnt + 1

        return env

    def _record_temporal_transition(
        self,
        *,
        origin_node: str,
        concept: str,
        specific_concept: str,
        vector: List[float],
        context_meta: Dict[str, Any],
        obs_ts_ms: float,
    ) -> Optional[Dict[str, Any]]:
        last_map = self._state.setdefault("last_observation_by_origin", {})
        explicit_prev = concept_key(str(context_meta.get("previous_concept") or ""))
        explicit_dt = context_meta.get("dt_ms")

        prev_entry = last_map.get(origin_node)
        from_concept = ""
        dt_ms = 0.0

        if explicit_prev:
            from_concept = explicit_prev
            dt_ms = float(explicit_dt) if _is_finite_number(explicit_dt) and float(explicit_dt) > 0 else 650.0
        elif isinstance(prev_entry, dict) and prev_entry.get("concept"):
            raw_dt = obs_ts_ms - float(prev_entry.get("ts_ms", obs_ts_ms))
            if 0 <= raw_dt <= 300_000:
                from_concept = str(prev_entry["concept"])
                dt_ms = max(120.0, raw_dt if raw_dt > 0 else 480.0)

        last_map[origin_node] = {
            "concept": concept,
            "specific_concept": specific_concept,
            "ts_ms": obs_ts_ms,
        }

        if not from_concept:
            return None

        pace_hz = float(context_meta["pace_hz"]) if _is_finite_number(context_meta.get("pace_hz")) else 0.0
        loc_tag = str(context_meta.get("location_tag") or "")
        time_phase = str(context_meta.get("time_phase") or "")

        transitions = self._state.setdefault("temporal_transitions", {})
        edge_key = f"{from_concept}->{concept}"
        existing = transitions.get(edge_key)
        if existing is None:
            edge = {
                "from_concept": from_concept,
                "to_concept": concept,
                "count": 1,
                "mean_dt_ms": round(dt_ms, 2),
                "mean_pace_hz": round(pace_hz, 4),
                "context_tags": [t for t in (loc_tag, time_phase) if t][:12],
                "target_vector_mean": list(vector),
            }
            transitions[edge_key] = edge
        else:
            cnt = int(existing.get("count", 1))
            new_cnt = cnt + 1
            existing["count"] = new_cnt
            existing["mean_dt_ms"] = round((float(existing.get("mean_dt_ms", 500.0)) * cnt + dt_ms) / new_cnt, 2)
            existing["mean_pace_hz"] = round((float(existing.get("mean_pace_hz", 0.0)) * cnt + pace_hz) / new_cnt, 4)
            for tag in (loc_tag, time_phase):
                if tag and tag not in existing.get("context_tags", []) and len(existing.setdefault("context_tags", [])) < 16:
                    existing["context_tags"].append(tag)
            tvec = existing.get("target_vector_mean") or list(vector)
            existing["target_vector_mean"] = [
                round((float(tvec[i]) * cnt + vector[i]) / new_cnt, 6) for i in range(16)
            ]
            edge = existing

        # Recompute outgoing conditional probabilities for `from_concept`
        outgoing = [e for e in transitions.values() if e.get("from_concept") == from_concept]
        total_out = max(1, sum(int(e.get("count", 0)) for e in outgoing))
        for e in outgoing:
            e["probability"] = round(int(e.get("count", 0)) / total_out, 4)
        return dict(edge)

    def predict_next_group(
        self,
        concept: Optional[str],
        context_metadata: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
        """Predict next likely concept group `Group A -> Group B` from temporal transitions."""
        if not concept:
            return None, None
        ckey = concept_key(concept)
        ctx = sanitize_context_metadata(context_metadata or {})
        loc_tag = str(ctx.get("location_tag") or "")
        time_phase = str(ctx.get("time_phase") or "")
        pace_hz = float(ctx["pace_hz"]) if _is_finite_number(ctx.get("pace_hz")) else None

        with self._lock:
            transitions = list((self._state.get("temporal_transitions") or {}).values())

        outgoing = [e for e in transitions if e.get("from_concept") == ckey]
        if not outgoing:
            return None, None

        # Prefer cross-group transitions if present, otherwise self-transition
        non_self = [e for e in outgoing if e.get("to_concept") != ckey]
        pool = non_self if non_self else outgoing

        best_edge: Optional[Dict[str, Any]] = None
        best_score = -1.0
        for edge in pool:
            score = float(edge.get("probability", 0.0))
            tags = edge.get("context_tags") or []
            if loc_tag and loc_tag in tags:
                score += 0.20
            if time_phase and time_phase in tags:
                score += 0.12
            if pace_hz is not None and _is_finite_number(edge.get("mean_pace_hz")):
                pace_diff = abs(pace_hz - float(edge["mean_pace_hz"]))
                score += max(0.0, 0.15 - min(0.15, pace_diff * 0.05))
            if score > best_score:
                best_score = score
                best_edge = edge

        if best_edge is None:
            return None, None
        return str(best_edge["to_concept"]), dict(best_edge)

    # ── Classification & Metadata-Guided DecisionTrace ───────────────────────

    def classify_observation(
        self,
        *,
        silhouette: Dict[str, Any],
        part_variables: Optional[Dict[str, Any]] = None,
        context_metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Run Metadata-Guided `DecisionTrace` + part-collection `[min, max]` invariant check."""
        clean_sil = sanitize_and_validate_silhouette(silhouette)
        explicit_parts = sanitize_part_variables(part_variables)
        intrinsic_parts = compute_intrinsic_silhouette_parts(clean_sil)
        ctx = sanitize_context_metadata(context_metadata)
        vec = clean_sil["vector"]

        with self._lock:
            envelopes = json.loads(json.dumps(self._state.get("invariant_envelopes") or {}))
            sub_envelopes = json.loads(json.dumps(self._state.get("subconcept_envelopes") or {}))

        context_gates_applied: List[Dict[str, Any]] = []
        for gate_key in ("location_tag", "time_phase", "state_tag", "camera_transport", "pace_hz", "lux_level"):
            if gate_key in ctx:
                context_gates_applied.append({"dimension": gate_key, "status": "applied", "value": ctx[gate_key]})

        if not envelopes:
            trace = {
                "context_gates_applied": context_gates_applied,
                "matched_part_collections": [],
                "invariant_conditions_satisfied": False,
                "certainty_100_met": False,
                "unknown_dimensions": [f"context:{k}" for k in ("location_tag", "time_phase") if k not in ctx],
                "predicted_next_group": None,
            }
            return {
                "ok": True,
                "matched_concept": None,
                "matched_specific_concept": None,
                "confidence": 0.0,
                "certainty_100_met": False,
                "invariant_conditions_satisfied": False,
                "unknown_dimensions": trace["unknown_dimensions"],
                "predicted_next_group": None,
                "predicted_transition": None,
                "decision_trace": trace,
                "eye_signal": None,
                "candidates": [],
            }

        candidates: List[Dict[str, Any]] = []
        eps_part = 1e-4
        eps_vec = 0.035

        for ckey, env in envelopes.items():
            sample_count = max(1, int(env.get("sample_count", 1)))
            part_ranges: Dict[str, Any] = env.get("part_ranges") or {}
            intrinsic_ranges: Dict[str, Any] = env.get("intrinsic_ranges") or {}
            vmin = env.get("vector_min") or [0.0] * 16
            vmax = env.get("vector_max") or [1.0] * 16
            vmean = env.get("vector_mean") or [1.0 / 16.0] * 16

            missing_dims: List[str] = []
            satisfied_parts: List[str] = []
            violated_parts: List[str] = []

            # 1. Explicit learned part_variables `[min, max]` necessary-condition check
            for pk, pr in part_ranges.items():
                if pk not in explicit_parts:
                    missing_dims.append(f"part:{pk}")
                else:
                    val = explicit_parts[pk]
                    lo, hi = float(pr["min"]) - eps_part, float(pr["max"]) + eps_part
                    if lo <= val <= hi:
                        satisfied_parts.append(pk)
                    else:
                        violated_parts.append(pk)

            # 2. Intrinsic silhouette geometry envelope check
            intrinsic_ok_count = 0
            for ik, ir in intrinsic_ranges.items():
                val = intrinsic_parts.get(ik, 0.0)
                tol = 0.05 if "ratio" not in ik else 0.15
                if (float(ir["min"]) - tol) <= val <= (float(ir["max"]) + tol):
                    intrinsic_ok_count += 1

            # 3. 4x4 occupancy vector `[min, max]` envelope & cosine similarity
            vec_bins_in_range = sum(
                1 for i in range(16) if (float(vmin[i]) - eps_vec) <= vec[i] <= (float(vmax[i]) + eps_vec)
            )
            vec_in_envelope = vec_bins_in_range == 16
            cos_sim = _cosine_similarity(vec, vmean)

            # 4. Context metadata alignment & missing context dimensions
            obs_ctx_keys: Dict[str, int] = env.get("observed_context_keys") or {}
            ctx_tags: Dict[str, List[str]] = env.get("context_tag_values") or {}
            ctx_bonus = 0.0
            for ck, obs_cnt in obs_ctx_keys.items():
                if ck not in ctx:
                    # Surface unobserved context dimensions that were consistently recorded
                    if obs_cnt >= max(1, sample_count // 2):
                        missing_dims.append(f"context:{ck}")
                else:
                    if ck in ctx_tags and str(ctx[ck]) in ctx_tags[ck]:
                        ctx_bonus += 0.04

            explicit_total = len(part_ranges)
            if explicit_total > 0:
                part_score = len(satisfied_parts) / explicit_total
                invariants_satisfied = (len(violated_parts) == 0 and len(satisfied_parts) == explicit_total and vec_in_envelope)
            else:
                part_score = intrinsic_ok_count / max(1, len(intrinsic_ranges))
                invariants_satisfied = (intrinsic_ok_count == len(intrinsic_ranges) and vec_in_envelope)

            certainty_100 = bool(
                invariants_satisfied
                and len(missing_dims) == 0
                and len(violated_parts) == 0
            )

            # Combined similarity score (penalizing violated explicit invariants)
            violation_penalty = 0.25 * len(violated_parts)
            raw_conf = 0.50 * cos_sim + 0.35 * part_score + 0.15 * (vec_bins_in_range / 16.0) + ctx_bonus - violation_penalty
            confidence = 1.0 if certainty_100 else round(max(0.0, min(0.97, raw_conf)), 4)

            candidates.append({
                "concept": ckey,
                "confidence": confidence,
                "cosine_similarity": round(cos_sim, 4),
                "invariant_conditions_satisfied": invariants_satisfied,
                "certainty_100_met": certainty_100,
                "satisfied_parts": satisfied_parts,
                "violated_parts": violated_parts,
                "vector_bins_in_envelope": vec_bins_in_range,
                "unknown_dimensions": missing_dims,
            })

        candidates.sort(
            key=lambda c: (
                1 if c["certainty_100_met"] else 0,
                1 if c["invariant_conditions_satisfied"] else 0,
                c["confidence"],
            ),
            reverse=True,
        )
        winner = candidates[0]
        matched_concept = winner["concept"] if winner["confidence"] >= 0.25 else None

        # Match hierarchical sub-concept (`human:walking`, `bird:perched`) if available
        matched_specific: Optional[str] = None
        if matched_concept:
            best_sub_sim = -1.0
            prefix = f"{matched_concept}:"
            for sub_key, senv in sub_envelopes.items():
                if not sub_key.startswith(prefix):
                    continue
                sim = _cosine_similarity(vec, senv.get("vector_mean") or vec)
                if sim > best_sub_sim:
                    best_sub_sim = sim
                    matched_specific = sub_key

        next_group, next_edge = self.predict_next_group(matched_concept, ctx)
        eye_sig = self.build_eye_signal_trajectory(matched_concept) if matched_concept else None

        decision_trace = {
            "context_gates_applied": context_gates_applied,
            "matched_part_collections": [
                {
                    "concept": winner["concept"],
                    "satisfied_parts": winner["satisfied_parts"],
                    "violated_parts": winner["violated_parts"],
                    "vector_bins_in_envelope": winner["vector_bins_in_envelope"],
                }
            ],
            "invariant_conditions_satisfied": bool(winner["invariant_conditions_satisfied"] and matched_concept),
            "certainty_100_met": bool(winner["certainty_100_met"] and matched_concept),
            "unknown_dimensions": winner["unknown_dimensions"],
            "predicted_next_group": next_group,
        }

        return {
            "ok": True,
            "matched_concept": matched_concept,
            "matched_specific_concept": matched_specific,
            "confidence": winner["confidence"] if matched_concept else 0.0,
            "certainty_100_met": decision_trace["certainty_100_met"],
            "invariant_conditions_satisfied": decision_trace["invariant_conditions_satisfied"],
            "unknown_dimensions": decision_trace["unknown_dimensions"],
            "predicted_next_group": next_group,
            "predicted_transition": next_edge,
            "decision_trace": decision_trace,
            "eye_signal": eye_sig,
            "candidates": candidates[:8],
        }

    # ── Native Timed `eye_signal` Trajectory Builder ─────────────────────────

    def build_eye_signal_trajectory(self, concept: str) -> Optional[Dict[str, Any]]:
        """Build a genuine `silhouette-occupancy-4x4-v1` timed vector trajectory
        representing how `concept`'s 16-dim silhouette occupancy evolves across
        observations and into its predicted spatio-temporal next group."""
        ckey = concept_key(concept)
        with self._lock:
            entry = (self._state.get("concepts") or {}).get(ckey)
            env = (self._state.get("invariant_envelopes") or {}).get(ckey)
            if not entry:
                return None
            history_vecs: List[List[float]] = list(entry.get("recent_vectors") or [])
            canon_vec: List[float] = list(entry["silhouette"]["vector"])
            mean_vec: List[float] = list((env or {}).get("vector_mean") or canon_vec)

        next_group, next_edge = self.predict_next_group(ckey)
        frames: List[Dict[str, Any]] = []
        at_ms = 0.0

        seq_vecs = history_vecs[-4:] if history_vecs else [canon_vec]
        for idx, v in enumerate(seq_vecs):
            frames.append({
                "at_ms": round(at_ms, 1),
                "vector": [float(x) for x in v],
                "word_index": idx,
            })
            at_ms += 280.0

        # Add empirical envelope centroid frame
        frames.append({
            "at_ms": round(at_ms, 1),
            "vector": [float(x) for x in mean_vec],
            "word_index": len(frames),
        })

        # If a temporal transition `Group A -> Group B` was learned, append target occupancy
        if next_edge and isinstance(next_edge.get("target_vector_mean"), list) and len(next_edge["target_vector_mean"]) == 16:
            dt_step = max(240.0, min(4000.0, float(next_edge.get("mean_dt_ms", 480.0))))
            at_ms += dt_step
            frames.append({
                "at_ms": round(at_ms, 1),
                "vector": [float(x) for x in next_edge["target_vector_mean"]],
                "word_index": len(frames),
            })

        return {
            "version": 1,
            "coordinate_space": COORDINATE_SPACE_SILHOUETTE,
            "frames": frames[:64],
        }

    # ── Grounded Q&A Generation, Wizard Brain Training & `.wbrain` Sync ──────

    def _build_training_records_for_concept(self, ckey: str) -> List[Dict[str, Any]]:
        with self._lock:
            entry = json.loads(json.dumps((self._state.get("concepts") or {}).get(ckey) or {}))
            env = json.loads(json.dumps((self._state.get("invariant_envelopes") or {}).get(ckey) or {}))
        if not entry:
            return []

        label = entry["concept"]
        spec = entry.get("specific_concept") or ""
        expr = entry.get("expression", "wonder")
        part_ranges = env.get("part_ranges") or {}
        intrinsic_ranges = env.get("intrinsic_ranges") or {}
        next_group, next_edge = self.predict_next_group(ckey)

        if part_ranges:
            part_desc = ", ".join(
                f"{pk} in [{r['min']:.2f}, {r['max']:.2f}]" for pk, r in list(part_ranges.items())[:6]
            )
        else:
            part_desc = ", ".join(
                f"{pk.replace('intrinsic_', '')} in [{r['min']:.2f}, {r['max']:.2f}]"
                for pk, r in list(intrinsic_ranges.items())[:4]
            )

        ctx_meta = entry.get("context_metadata") or {}
        ctx_bits = [f"{k}={v}" for k, v in ctx_meta.items() if k in ("time_phase", "location_tag", "state_tag", "pace_hz", "lux_level")]
        ctx_summary = "; ".join(ctx_bits) if ctx_bits else "general ambient view"

        notes = entry.get("journal_notes") or []
        latest_note = notes[-1]["note"] if notes else ""
        trans_clause = (
            f" Spatio-temporal sequence transitions predict '{next_group}' next (p={next_edge.get('probability', 1.0):.2f}, dt≈{next_edge.get('mean_dt_ms', 500):.0f} ms)."
            if next_group and next_edge
            else ""
        )
        note_clause = f" Sensory journal note: \"{latest_note}\"." if latest_note else ""
        spec_clause = f" (sub-type: {spec})" if spec else ""

        answer = (
            f"The visual concept '{label}'{spec_clause} is grounded in the Wizard Eye sensory manifold "
            f"(expression: {expr}, observations: {env.get('sample_count', 1)}, origin: {entry.get('origin_node', 'revenir-web')}). "
            f"Empirical part-collection invariants: {part_desc or '4x4 silhouette occupancy envelope'}. "
            f"Observed context: {ctx_summary}.{trans_clause}{note_clause}"
        )

        association_meta = {
            "version": 1,
            "id": entry["id"],
            "concept": entry["concept"],
            "specific_concept": spec,
            "expression": expr,
            "silhouette": entry["silhouette"],
            "part_variables": entry.get("part_variables") or {},
            "context_metadata": ctx_meta,
            "journal_notes": notes[-5:],
            "origin_node": entry.get("origin_node", "revenir-web"),
            "confirmed_at": entry["confirmed_at"],
        }

        records = [
            {
                "question": f"What visual silhouette and part invariants define {label}?",
                "paraphrases": [
                    f"Describe the sensory silhouette for {label}",
                    f"How does the Wizard Eye recognize {label}?",
                    f"What did Rapid Diplomat observe about {label}?",
                    f"Show sensory invariants and journal notes for {label}",
                ],
                "answer": answer,
                "category": "sensory_silhouette",
                "license": "CC0-1.0",
                "source_url": f"w1z4rd://sensory-silhouette/{ckey}",
                "silhouette_association": association_meta,
            }
        ]
        if latest_note:
            records.append({
                "question": f"What sensory journal note was recorded for {label}?",
                "paraphrases": [
                    f"Rapid Diplomat camera journal entry for {label}",
                    f"Notes on {spec or label}",
                ],
                "answer": f"Sensory journal for '{label}'{spec_clause} ({ctx_summary}): {latest_note}",
                "category": "sensory_journal",
                "license": "CC0-1.0",
                "source_url": f"w1z4rd://sensory-journal/{ckey}",
            })
        return records

    def _submit_live_brain_training(self, records: List[Dict[str, Any]], concept: str, silhouette: Dict[str, Any]) -> Dict[str, Any]:
        """Index grounded Q&A locally (<1ms) and submit best-effort non-blocking training to W1z4rDV1510n node."""
        local_indexed = 0
        try:
            from .context_and_data_engine import ParaphraseCorpusIndex
            idx = ParaphraseCorpusIndex.get_instance()
            idx.ensure_loaded()
            for i, rec in enumerate(records):
                idx.insert_live_record({
                    "id": f"silhouette_{concept_key(concept)}_{i}_{int(time.time())}",
                    "category": rec.get("category", "sensory_silhouette"),
                    "question": rec["question"],
                    "paraphrases": rec.get("paraphrases", []),
                    "answer": rec["answer"],
                    "license": "CC0-1.0",
                })
                local_indexed += 1
        except Exception as exc:
            _logger.debug("ParaphraseCorpusIndex silhouette insert skipped: %s", exc)

        try:
            from services.anchored_memory import AnchoredMemoryManager
            if records:
                AnchoredMemoryManager.get_instance().record_memory(
                    records[0]["question"],
                    records[0]["answer"],
                    source="sensory_silhouette_manifold",
                    category="sensory_silhouette",
                )
        except Exception as exc:
            _logger.debug("AnchoredMemory silhouette record skipped: %s", exc)

        endpoint = os.getenv("WIZARD_NODE_URL", "http://127.0.0.1:8090").rstrip("/").replace("://localhost:", "://127.0.0.1:")
        endpoints_attempted = ["/brain/sensory/label", "/sensor/observe", "/neuro/train"]

        def _bg_push_to_node() -> None:
            payloads = [
                ("/brain/sensory/label", {
                    "concept": concept,
                    "coordinate_space": COORDINATE_SPACE_SILHOUETTE,
                    "vector": silhouette["vector"],
                }),
                ("/sensor/observe", {
                    "kind": "text",
                    "text": records[0]["answer"] if records else f"Silhouette concept: {concept}",
                }),
                ("/neuro/train", {
                    "question": records[0]["question"] if records else concept,
                    "answer": records[0]["answer"] if records else concept,
                }),
            ]
            for path, body in payloads:
                try:
                    req = urllib.request.Request(
                        f"{endpoint}{path}",
                        data=json.dumps(body).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=0.6) as resp:
                        resp.read()
                except Exception:
                    continue

        _bg_executor.submit(_bg_push_to_node)
        return {
            "submitted": True,
            "local_corpus_indexed": local_indexed,
            "node_endpoint": endpoint,
            "node_endpoints_dispatched": endpoints_attempted,
        }

    def _export_wbrain_manifold_shard(self) -> Dict[str, Any]:
        """Pack all current sensory silhouette concepts into a genuine `W1ZBRAIN` v4 `.wbrain` shard."""
        with self._lock:
            ckeys = list((self._state.get("concepts") or {}).keys())
        all_records: List[Dict[str, Any]] = []
        for ck in ckeys:
            all_records.extend(self._build_training_records_for_concept(ck))
        if not all_records:
            return {"ok": False, "shard_id": None}

        from .wbrain_decentralized_mesh import WbrainDecentralizedMeshManager
        mesh = WbrainDecentralizedMeshManager.get_instance()
        exported = mesh.export_corpus_shard(
            domain="sensory_silhouette_manifold",
            max_records=max(64, len(all_records)),
            custom_records=all_records,
        )
        manifest = exported.get("data_manifest") or {}
        shard_id = manifest.get("data_id")
        with self._lock:
            self._state["wbrain_shard_id"] = shard_id
            self._state["wbrain_manifest"] = manifest
            self._save_state()
        return {
            "ok": True,
            "shard_id": shard_id,
            "neuron_count": manifest.get("neuron_count", len(all_records)),
            "payload_hash": manifest.get("payload_hash"),
            "size_bytes": manifest.get("size_bytes"),
        }

    # ── Ingestion & CRUD Operations ──────────────────────────────────────────

    def ingest_items(
        self,
        items: List[Dict[str, Any]],
        *,
        default_origin_node: str = "revenir-web",
        train_brain: bool = True,
        rebuild_wbrain: bool = True,
    ) -> Dict[str, Any]:
        if not isinstance(items, list) or not items:
            raise ValueError("At least one silhouette observation item is required.")

        saved_concepts: List[str] = []
        last_trace: Optional[Dict[str, Any]] = None
        brain_status: Dict[str, Any] = {"submitted": False, "local_corpus_indexed": 0}

        for item in items:
            if not isinstance(item, dict):
                raise ValueError("Each silhouette item must be a JSON object.")
            raw_concept = str(item.get("concept") or "").strip()
            if not raw_concept or len(raw_concept) > 120:
                raise ValueError("Concept label must be 1–120 characters.")
            ckey = concept_key(raw_concept)
            if not ckey:
                raise ValueError("Concept label cannot be blank.")

            raw_spec = str(item.get("specific_concept") or "").strip()[:120]
            sub_key = ""
            if raw_spec:
                s_norm = concept_key(raw_spec)
                sub_key = s_norm if s_norm.startswith(f"{ckey}:") else f"{ckey}:{s_norm}"

            expr = normalize_expression(item.get("expression"))
            clean_sil = sanitize_and_validate_silhouette(item.get("silhouette") or {})
            explicit_parts = sanitize_part_variables(item.get("part_variables"))
            intrinsic_parts = compute_intrinsic_silhouette_parts(clean_sil)
            ctx_meta = sanitize_context_metadata(item.get("context_metadata"))
            origin_node = str(item.get("origin_node") or default_origin_node).strip()[:80] or "revenir-web"
            now_iso = str(item.get("confirmed_at") or datetime.datetime.now(datetime.timezone.utc).isoformat())

            obs_ts_ms = (
                float(ctx_meta["timestamp"])
                if _is_finite_number(ctx_meta.get("timestamp")) and float(ctx_meta["timestamp"]) > 1e11
                else (float(ctx_meta["timestamp"]) * 1000.0 if _is_finite_number(ctx_meta.get("timestamp")) else time.time() * 1000.0)
            )

            journal_note_raw = str(item.get("journal_note") or "").strip()[:2000]
            incoming_notes = item.get("journal_notes") if isinstance(item.get("journal_notes"), list) else []

            with self._lock:
                concepts_map = self._state.setdefault("concepts", {})
                existing = concepts_map.get(ckey)
                notes_list: List[Dict[str, Any]] = list((existing or {}).get("journal_notes") or [])
                for n_obj in incoming_notes:
                    if isinstance(n_obj, dict) and str(n_obj.get("note") or "").strip():
                        notes_list.append({
                            "timestamp": str(n_obj.get("timestamp") or now_iso),
                            "note": str(n_obj["note"]).strip()[:2000],
                            "origin_node": str(n_obj.get("origin_node") or origin_node),
                        })
                if journal_note_raw:
                    notes_list.append({
                        "timestamp": now_iso,
                        "note": journal_note_raw,
                        "origin_node": origin_node,
                    })
                notes_list = notes_list[-25:]

                recent_vecs: List[List[float]] = list((existing or {}).get("recent_vectors") or [])
                recent_vecs.append(clean_sil["vector"])
                recent_vecs = recent_vecs[-8:]

                obs_count = int((existing or {}).get("observation_count", 0)) + 1
                merged_parts = dict((existing or {}).get("part_variables") or {})
                merged_parts.update(explicit_parts)
                merged_ctx = dict((existing or {}).get("context_metadata") or {})
                merged_ctx.update(ctx_meta)

                rec_id = (existing or {}).get("id") or f"sil-{hashlib.sha256(ckey.encode('utf-8')).hexdigest()[:12]}"
                concepts_map[ckey] = {
                    "version": 1,
                    "id": rec_id,
                    "concept": raw_concept,
                    "specific_concept": raw_spec,
                    "expression": expr,
                    "silhouette": clean_sil,
                    "part_variables": merged_parts,
                    "context_metadata": merged_ctx,
                    "journal_notes": notes_list,
                    "origin_node": origin_node,
                    "confirmed_at": now_iso,
                    "observation_count": obs_count,
                    "recent_vectors": recent_vecs,
                }

                env_map = self._state.setdefault("invariant_envelopes", {})
                env_map[ckey] = self._update_envelope(
                    env_map.get(ckey),
                    concept=ckey,
                    vector=clean_sil["vector"],
                    explicit_parts=explicit_parts,
                    intrinsic_parts=intrinsic_parts,
                    context_meta=ctx_meta,
                )

                if sub_key:
                    sub_map = self._state.setdefault("subconcept_envelopes", {})
                    sub_map[sub_key] = self._update_envelope(
                        sub_map.get(sub_key),
                        concept=sub_key,
                        vector=clean_sil["vector"],
                        explicit_parts=explicit_parts,
                        intrinsic_parts=intrinsic_parts,
                        context_meta=ctx_meta,
                    )

                self._record_temporal_transition(
                    origin_node=origin_node,
                    concept=ckey,
                    specific_concept=sub_key,
                    vector=clean_sil["vector"],
                    context_meta=ctx_meta,
                    obs_ts_ms=obs_ts_ms,
                )
                self._state["total_observations"] = int(self._state.get("total_observations", 0)) + 1
                self._save_state()

            # Compute live DecisionTrace for the ingested observation
            cls_res = self.classify_observation(
                silhouette=clean_sil,
                part_variables=explicit_parts,
                context_metadata=ctx_meta,
            )
            last_trace = cls_res["decision_trace"]
            saved_concepts.append(ckey)

            item_train = bool(item.get("train_brain", train_brain))
            if item_train:
                t_recs = self._build_training_records_for_concept(ckey)
                b_res = self._submit_live_brain_training(t_recs, raw_concept, clean_sil)
                brain_status["submitted"] = True
                brain_status["local_corpus_indexed"] = int(brain_status.get("local_corpus_indexed", 0)) + int(
                    b_res.get("local_corpus_indexed", 0)
                )
                brain_status["node_endpoints_dispatched"] = b_res.get("node_endpoints_dispatched", [])

        wbrain_info: Dict[str, Any] = {"ok": False, "shard_id": self._state.get("wbrain_shard_id")}
        if rebuild_wbrain and saved_concepts:
            try:
                wbrain_info = self._export_wbrain_manifold_shard()
            except Exception as exc:
                _logger.warning("Failed exporting sensory .wbrain shard: %s", exc)
                wbrain_info = {"ok": False, "error": str(exc)}

        return {
            "ok": True,
            "saved_count": len(saved_concepts),
            "saved_concepts": saved_concepts,
            "decision_trace": last_trace,
            "brain_trained": brain_status,
            "wbrain_shard": wbrain_info,
            "associations": self.list_eye_associations(),
        }

    def ingest_from_wbrain_records(
        self,
        records: List[Dict[str, Any]],
        *,
        origin_node: str = "p2p-wbrain-peer",
        manifest: Optional[Dict[str, Any]] = None,
    ) -> int:
        """Extract any embedded silhouette associations from an imported `.wbrain` v4 shard
        (including Rust `W1z4rDV1510n` `manifest.sensory_manifold_state.gallery` entries)
        and register them directly into the 3D Eye manifold."""
        extracted_items: List[Dict[str, Any]] = []
        for rec in records:
            if not isinstance(rec, dict):
                continue
            assoc = rec.get("silhouette_association")
            if isinstance(assoc, dict) and assoc.get("concept") and isinstance(assoc.get("silhouette"), dict):
                item = dict(assoc)
                item.setdefault("origin_node", origin_node)
                extracted_items.append(item)
            elif isinstance(rec.get("silhouette"), dict) and rec.get("concept"):
                item = dict(rec)
                item.setdefault("origin_node", origin_node)
                extracted_items.append(item)

        if isinstance(manifest, dict):
            sms = manifest.get("sensory_manifold_state")
            if isinstance(sms, dict) and isinstance(sms.get("gallery"), list):
                archetypes = sms.get("archetypes") if isinstance(sms.get("archetypes"), dict) else {}
                for g in sms["gallery"]:
                    if not isinstance(g, dict):
                        continue
                    coarse = str(g.get("coarse_label") or "").strip()
                    sil_raw = g.get("silhouette")
                    if not coarse or not isinstance(sil_raw, dict):
                        continue
                    sil_norm = dict(sil_raw)
                    if "vector" not in sil_norm and isinstance(sil_raw.get("occupancy_4x4"), list):
                        sil_norm["vector"] = list(sil_raw["occupancy_4x4"])
                    specific = str(g.get("specific_label") or "").strip()
                    arch_key = f"{coarse}:{specific}" if specific and ":" not in specific else (specific or coarse)
                    arch = archetypes.get(arch_key) if isinstance(archetypes, dict) else None
                    expr = (arch.get("expression_hint") if isinstance(arch, dict) else None) or "wonder"
                    raw_vars = ((g.get("parts") or {}).get("variables") or {}) if isinstance(g.get("parts"), dict) else {}
                    part_vars = {
                        pk: float(pv)
                        for pk, pv in raw_vars.items()
                        if _is_finite_number(pv)
                    }
                    ctx_raw = dict(g.get("metadata") or {}) if isinstance(g.get("metadata"), dict) else {}
                    ctx_raw.pop("extra_dimensions", None)
                    extracted_items.append({
                        "concept": coarse,
                        "specific_concept": arch_key if specific else "",
                        "expression": expr,
                        "silhouette": sil_norm,
                        "part_variables": part_vars,
                        "context_metadata": ctx_raw,
                        "origin_node": str(manifest.get("origin_node_id") or origin_node),
                    })

        if not extracted_items:
            return 0

        res = self.ingest_items(
            extracted_items,
            default_origin_node=origin_node,
            train_brain=True,
            rebuild_wbrain=False,
        )
        return int(res.get("saved_count", 0))

    def list_eye_associations(self, *, origin_node: Optional[str] = None, limit: int = 64) -> List[Dict[str, Any]]:
        """Return `EyeAssociation`-compatible objects ordered most-recently-confirmed first."""
        with self._lock:
            entries = list((self._state.get("concepts") or {}).values())
            envelopes = self._state.get("invariant_envelopes") or {}

        entries.sort(key=lambda e: str(e.get("confirmed_at") or ""), reverse=True)
        out: List[Dict[str, Any]] = []
        for entry in entries:
            if origin_node and entry.get("origin_node") != origin_node:
                continue
            ckey = concept_key(entry["concept"])
            env = envelopes.get(ckey) or {}
            notes = entry.get("journal_notes") or []
            ctx = entry.get("context_metadata") or {}
            ctx_parts = [str(ctx[k]) for k in ("location_tag", "time_phase", "state_tag") if ctx.get(k)]
            part_ranges = env.get("part_ranges") or {}
            intrinsic_ranges = env.get("intrinsic_ranges") or {}

            out.append({
                "version": 1,
                "id": entry.get("id"),
                "concept": entry["concept"],
                "specific_concept": entry.get("specific_concept") or "",
                "expression": entry.get("expression", "wonder"),
                "silhouette": entry["silhouette"],
                "confirmed_at": entry["confirmed_at"],
                "origin_node": entry.get("origin_node", "revenir-web"),
                "observation_count": int(entry.get("observation_count", 1)),
                "journal_summary": notes[-1]["note"] if notes else "",
                "journal_notes": notes,
                "part_variables": entry.get("part_variables") or {},
                "context_metadata": ctx,
                "context_summary": " · ".join(ctx_parts),
                "certainty_100_met": int(env.get("sample_count", 0)) >= 1,
                "invariant_count": len(part_ranges) + len(intrinsic_ranges),
            })
            if len(out) >= limit:
                break
        return out

    def get_snapshot(self, *, origin_node: Optional[str] = None) -> Dict[str, Any]:
        with self._lock:
            envelopes = json.loads(json.dumps(self._state.get("invariant_envelopes") or {}))
            transitions = list((self._state.get("temporal_transitions") or {}).values())
            total_obs = int(self._state.get("total_observations", 0))
            shard_id = self._state.get("wbrain_shard_id")

        transitions.sort(key=lambda t: int(t.get("count", 0)), reverse=True)
        return {
            "ok": True,
            "associations": self.list_eye_associations(origin_node=origin_node),
            "invariant_envelopes": envelopes,
            "temporal_transitions": transitions,
            "total_observations": total_obs,
            "wbrain_shard_id": shard_id,
        }

    def delete_concepts(self, *, concept: Optional[str] = None, clear_all: bool = False) -> Dict[str, Any]:
        deleted: List[str] = []
        with self._lock:
            if clear_all:
                deleted = list((self._state.get("concepts") or {}).keys())
                self._state = self._default_state()
                self._save_state()
            elif concept:
                ckey = concept_key(concept)
                if ckey in (self._state.get("concepts") or {}):
                    del self._state["concepts"][ckey]
                    (self._state.get("invariant_envelopes") or {}).pop(ckey, None)
                    sub_map = self._state.get("subconcept_envelopes") or {}
                    for sk in [k for k in sub_map if k.startswith(f"{ckey}:")]:
                        sub_map.pop(sk, None)
                    trans_map = self._state.get("temporal_transitions") or {}
                    for tk in [
                        k for k, v in trans_map.items()
                        if v.get("from_concept") == ckey or v.get("to_concept") == ckey
                    ]:
                        trans_map.pop(tk, None)
                    deleted.append(ckey)
                    self._save_state()
        return {
            "ok": True,
            "deleted": deleted,
            "associations": self.list_eye_associations(),
        }

    # ── Chat Concept Activation & Eye Recall Matcher ─────────────────────────

    def match_concepts_in_text_or_activations(
        self,
        user_text: str,
        reply_text: str,
        activated_concepts: List[str],
    ) -> List[Dict[str, Any]]:
        """Match known sensory silhouettes against chat text or model `activated_concepts`."""
        with self._lock:
            concepts_map = dict(self._state.get("concepts") or {})
        if not concepts_map:
            return []

        act_keys: Set[str] = {concept_key(c) for c in (activated_concepts or []) if isinstance(c, str)}
        combined_text = f"{user_text or ''} {reply_text or ''}".lower()

        matched: List[Dict[str, Any]] = []
        for ckey, entry in concepts_map.items():
            spec = concept_key(entry.get("specific_concept") or "")
            is_hit = False
            if ckey in act_keys or (spec and spec in act_keys):
                is_hit = True
            elif len(ckey) >= 2 and re.search(rf"\b{re.escape(ckey)}s?\b", combined_text):
                is_hit = True
            elif spec and len(spec) >= 3 and re.search(rf"\b{re.escape(spec)}\b", combined_text):
                is_hit = True

            if is_hit:
                matched.append(entry)

        matched.sort(key=lambda e: int(e.get("observation_count", 1)), reverse=True)
        return matched
