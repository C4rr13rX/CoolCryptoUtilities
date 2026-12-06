"""tests/test_sensory_silhouette_manifold.py

Comprehensive tests for the Sensory Silhouette Manifold, Part-Collection
Invariant Envelopes (`100% certainty` vs `unknown_dimensions`), Spatio-Temporal
Sequence Prediction, `silhouette-occupancy-4x4-v1` `eye_signal` Trajectory,
CORS Django REST Views, and `.wbrain` v4 P2P Export/Import Round-Trip.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from django.test import Client

from tools.wizard_learning import sensory_silhouette_manifold as ssm
from tools.wizard_learning import wbrain_decentralized_mesh as wmesh
from tools.wizard_learning.sensory_silhouette_manifold import (
    COORDINATE_SPACE_SILHOUETTE,
    SensorySilhouetteManifoldManager,
    sanitize_and_validate_silhouette,
)
from web.wizard_chat.eye_signal import normalize_eye_signal


def _sample_bird_silhouette(shift: float = 0.0) -> dict:
    base = [
        0.02, 0.12 + shift, 0.12, 0.02,
        0.06, 0.18, 0.18 - shift, 0.06,
        0.02, 0.08, 0.08, 0.02,
        0.00, 0.02, 0.02, 0.00,
    ]
    return {
        "path": "M32 16L96 20L112 64L64 108L16 64Z",
        "width": 128,
        "height": 128,
        "vector": base,
    }


def _sample_human_silhouette() -> dict:
    vec = [
        0.00, 0.08, 0.08, 0.00,
        0.02, 0.16, 0.16, 0.02,
        0.01, 0.14, 0.14, 0.01,
        0.00, 0.09, 0.09, 0.00,
    ]
    return {
        "path": "M48 8L80 8L92 64L84 124L44 124L36 64Z",
        "width": 128,
        "height": 128,
        "vector": vec,
    }


@pytest.fixture()
def isolated_manifold(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SensorySilhouetteManifoldManager:
    """Provide an isolated SensorySilhouetteManifoldManager + isolated .wbrain & anchored memory."""
    import services.anchored_memory as amem

    shards_dir = tmp_path / "wbrain_shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    ledger_file = tmp_path / "testnet_ledger.json"

    monkeypatch.setattr(wmesh, "SHARDS_DIR", shards_dir)
    monkeypatch.setattr(wmesh, "TESTNET_LEDGER_FILE", ledger_file)
    wmesh.WbrainDecentralizedMeshManager._instance = None

    monkeypatch.setattr(amem, "MEMORY_FILE", tmp_path / "anchored_memory.json")
    amem.AnchoredMemoryManager._instance = None

    # Avoid real HTTP calls to :8090 during unit tests
    monkeypatch.setenv("WIZARD_NODE_URL", "http://127.0.0.1:59999")

    mgr = SensorySilhouetteManifoldManager(state_file=tmp_path / "manifold_state.json")
    monkeypatch.setattr(SensorySilhouetteManifoldManager, "_instance", mgr)
    yield mgr
    SensorySilhouetteManifoldManager._instance = None
    wmesh.WbrainDecentralizedMeshManager._instance = None
    amem.AnchoredMemoryManager._instance = None


# ── 1. SVG Path & 16-Dim Occupancy Validation ────────────────────────────────

def test_silhouette_validation_and_normalization():
    # Commas, lowercase relative commands, H/V commands, and unnormalized raw pixel counts
    raw = {
        "path": "M 10,10 l 40,0 V 50 H 10 z",
        "width": 64,
        "height": 64,
        "vector": [0, 10, 20, 0, 5, 30, 30, 5, 0, 15, 15, 0, 0, 0, 0, 0],
    }
    clean = sanitize_and_validate_silhouette(raw)
    assert re.fullmatch(r"^[MLZ0-9 .-]+$", clean["path"])
    assert clean["path"] == "M10 10L50 10L50 50L10 50Z"
    assert clean["width"] == 64 and clean["height"] == 64
    assert len(clean["vector"]) == 16
    assert all(0.0 <= v <= 1.0 for v in clean["vector"])
    assert abs(sum(clean["vector"]) - 1.0) < 1e-4
    assert 'fill-rule="evenodd"' in clean["svg"]

    # Polygon input auto-generates clean M...L...Z path and 16-bin occupancy vector
    poly_sil = sanitize_and_validate_silhouette({
        "width": 100,
        "height": 100,
        "polygon": [[20, 20], [80, 20], [80, 80], [20, 80]],
    })
    assert re.fullmatch(r"^[MLZ0-9 .-]+$", poly_sil["path"])
    assert len(poly_sil["vector"]) == 16
    assert abs(sum(poly_sil["vector"]) - 1.0) < 1e-4


@pytest.mark.parametrize("bad_input", [
    {"path": "<script>alert(1)</script>", "width": 64, "height": 64, "vector": [1 / 16] * 16},
    {"path": "", "width": 64, "height": 64, "vector": [1 / 16] * 16},
    {"path": "M0 0L10 10Z", "width": 0, "height": 64, "vector": [1 / 16] * 16},
    {"path": "M0 0L10 10Z", "width": 1024, "height": 64, "vector": [1 / 16] * 16},
    {"path": "M0 0L10 10Z", "width": 64, "height": 64, "vector": [0.5, 0.5]},
    {"path": "M0 0L10 10Z", "width": 64, "height": 64, "vector": [float("nan")] + [0.0] * 15},
    {"path": "M0 0L10 10Z", "width": 64, "height": 64, "vector": [True] + [0.0] * 15},
    {"path": "M0 0L10 10Z", "width": 64, "height": 64, "vector": [-0.5] + [0.5] * 15},
])
def test_invalid_silhouettes_rejected(bad_input):
    with pytest.raises(ValueError):
        sanitize_and_validate_silhouette(bad_input)


# ── 2. Part-Collection Invariants, 100% Certainty & Unknown Dimensions ───────

def test_part_invariants_certainty_100_vs_unknown_dimensions(isolated_manifold: SensorySilhouetteManifoldManager):
    mgr = isolated_manifold
    mgr.ingest_items([
        {
            "concept": "bird",
            "specific_concept": "perching cardinal",
            "expression": "wonder",
            "silhouette": _sample_bird_silhouette(0.0),
            "part_variables": {"wing_symmetry": 0.86, "beak_prominence": 0.70, "tail_taper": 0.62},
            "context_metadata": {"location_tag": "garden_patio", "time_phase": "morning", "timestamp": 1_700_000_000_000},
            "journal_note": "Cardinal perched on cedar fence rail at dawn.",
            "origin_node": "rapid-diplomat-pixel",
        },
        {
            "concept": "bird",
            "specific_concept": "perching cardinal",
            "expression": "wonder",
            "silhouette": _sample_bird_silhouette(0.01),
            "part_variables": {"wing_symmetry": 0.92, "beak_prominence": 0.78, "tail_taper": 0.68},
            "context_metadata": {"location_tag": "garden_patio", "time_phase": "morning", "timestamp": 1_700_000_002_000},
            "origin_node": "rapid-diplomat-pixel",
        },
    ])

    snap = mgr.get_snapshot()
    assert snap["total_observations"] == 2
    bird_env = snap["invariant_envelopes"]["bird"]
    assert bird_env["part_ranges"]["wing_symmetry"]["min"] == pytest.approx(0.86)
    assert bird_env["part_ranges"]["wing_symmetry"]["max"] == pytest.approx(0.92)

    # Case A: Full input inside [min, max] envelope + observed context -> 100% certainty met!
    full_cls = mgr.classify_observation(
        silhouette=_sample_bird_silhouette(0.005),
        part_variables={"wing_symmetry": 0.89, "beak_prominence": 0.74, "tail_taper": 0.65},
        context_metadata={"location_tag": "garden_patio", "time_phase": "morning"},
    )
    assert full_cls["matched_concept"] == "bird"
    assert full_cls["matched_specific_concept"] == "bird:perching cardinal"
    assert full_cls["invariant_conditions_satisfied"] is True
    assert full_cls["certainty_100_met"] is True
    assert full_cls["unknown_dimensions"] == []
    assert len(full_cls["decision_trace"]["context_gates_applied"]) == 2

    # Case B: Partial input missing `tail_taper` and `time_phase` -> explicit unknown_dimensions & certainty_100_met=False
    partial_cls = mgr.classify_observation(
        silhouette=_sample_bird_silhouette(0.005),
        part_variables={"wing_symmetry": 0.89, "beak_prominence": 0.74},
        context_metadata={"location_tag": "garden_patio"},
    )
    assert partial_cls["matched_concept"] == "bird"
    assert partial_cls["certainty_100_met"] is False
    assert "part:tail_taper" in partial_cls["unknown_dimensions"]
    assert "context:time_phase" in partial_cls["unknown_dimensions"]

    # Case C: Violated part invariant (`wing_symmetry` far outside [0.86, 0.92])
    violated_cls = mgr.classify_observation(
        silhouette=_sample_bird_silhouette(0.005),
        part_variables={"wing_symmetry": 0.25, "beak_prominence": 0.74, "tail_taper": 0.65},
        context_metadata={"location_tag": "garden_patio", "time_phase": "morning"},
    )
    assert violated_cls["invariant_conditions_satisfied"] is False
    assert violated_cls["certainty_100_met"] is False


# ── 3. Spatio-Temporal Sequence Transitions & `eye_signal` Validation ────────

def test_spatio_temporal_transitions_and_eye_signal_trajectory(isolated_manifold: SensorySilhouetteManifoldManager):
    mgr = isolated_manifold
    # Sequence: bird -> human observed 900ms later on the same camera node
    mgr.ingest_items([
        {
            "concept": "bird",
            "expression": "wonder",
            "silhouette": _sample_bird_silhouette(),
            "context_metadata": {"location_tag": "park_path", "pace_hz": 1.2, "timestamp": 1_700_000_010_000},
            "origin_node": "rapid-diplomat-cam",
        },
        {
            "concept": "human",
            "specific_concept": "walking pedestrian",
            "expression": "neutral",
            "silhouette": _sample_human_silhouette(),
            "context_metadata": {"location_tag": "park_path", "pace_hz": 1.8, "timestamp": 1_700_000_010_900},
            "origin_node": "rapid-diplomat-cam",
        },
    ])

    next_grp, edge = mgr.predict_next_group("bird", {"location_tag": "park_path", "pace_hz": 1.5})
    assert next_grp == "human"
    assert edge is not None and edge["to_concept"] == "human"
    assert edge["mean_dt_ms"] == pytest.approx(900.0)

    raw_traj = mgr.build_eye_signal_trajectory("bird")
    assert raw_traj is not None
    normalized = normalize_eye_signal({"eye_signal": raw_traj})
    assert normalized["source"] == "model-vector"
    assert normalized["coordinate_space"] == COORDINATE_SPACE_SILHOUETTE
    assert normalized["timing"] == "model"
    assert len(normalized["frames"]) >= 3
    # Final frame reflects predicted next group ("human") silhouette occupancy!
    assert normalized["frames"][-1]["vector"] == pytest.approx(_sample_human_silhouette()["vector"], abs=1e-5)


# ── 4. Django REST Views, CORS, Chat Eye Recall & `.wbrain` v4 Round-Trip ────

def test_django_silhouette_endpoints_and_wbrain_roundtrip(isolated_manifold: SensorySilhouetteManifoldManager):
    client = Client()

    # Preflight OPTIONS check for Rapid Diplomat mobile CORS
    opt_resp = client.options("/api/wizard-chat/silhouettes/")
    assert opt_resp.status_code == 204
    assert opt_resp["Access-Control-Allow-Origin"] == "*"

    # POST single silhouette with journal note & part variables
    post_payload = {
        "concept": "mug",
        "specific_concept": "ceramic coffee mug",
        "expression": "affectionate-tired",
        "silhouette": {
            "path": "M24 20L96 20L96 112L24 112Z",
            "width": 128,
            "height": 128,
            "vector": [0.0, 0.06, 0.06, 0.0, 0.04, 0.18, 0.18, 0.08, 0.04, 0.16, 0.16, 0.04, 0.0, 0.0, 0.0, 0.0],
        },
        "part_variables": {"handle_loop": 0.91, "cylindrical_body": 0.88},
        "context_metadata": {"location_tag": "desk", "time_phase": "morning"},
        "journal_note": "Warm espresso mug beside keyboard during morning coding.",
        "origin_node": "rapid-diplomat-android",
        "train_brain": True,
    }
    post_resp = client.post(
        "/api/wizard-chat/silhouettes/",
        data=json.dumps(post_payload),
        content_type="application/json",
    )
    assert post_resp.status_code == 200
    assert post_resp["Access-Control-Allow-Origin"] == "*"
    post_data = post_resp.json()
    assert post_data["ok"] is True
    assert post_data["saved_count"] == 1
    assert post_data["brain_trained"]["submitted"] is True
    shard_id = post_data["wbrain_shard"]["shard_id"]
    assert shard_id and shard_id.startswith("wbrain-sensory_silhouette_manifold-")

    # Read exported .wbrain v4 shard bytes before testing clean re-import
    shard_path = wmesh.SHARDS_DIR / f"{shard_id}.wbrain"
    assert shard_path.exists()
    import base64
    wbrain_b64 = base64.b64encode(shard_path.read_bytes()).decode("ascii")

    # Classify endpoint check
    cls_resp = client.post(
        "/api/wizard-chat/silhouettes/classify/",
        data=json.dumps({
            "silhouette": post_payload["silhouette"],
            "part_variables": {"handle_loop": 0.91, "cylindrical_body": 0.88},
            "context_metadata": {"location_tag": "desk", "time_phase": "morning"},
        }),
        content_type="application/json",
    )
    assert cls_resp.status_code == 200
    cls_data = cls_resp.json()
    assert cls_data["ok"] is True
    assert cls_data["matched_concept"] == "mug"
    assert cls_data["certainty_100_met"] is True

    # Clear all silhouettes via DELETE, verify empty, then import `.wbrain` v4 shard!
    del_resp = client.delete("/api/wizard-chat/silhouettes/?all=true")
    assert del_resp.status_code == 200
    assert client.get("/api/wizard-chat/silhouettes/").json()["associations"] == []

    imp_resp = client.post(
        "/api/wizard-chat/wbrain/import/",
        data=json.dumps({
            "peer_node_id": "rapid-diplomat-peer",
            "chain": "BASE_SEPOLIA",
            "wbrain_b64": wbrain_b64,
        }),
        content_type="application/json",
    )
    assert imp_resp.status_code == 200
    imp_data = imp_resp.json()
    assert imp_data["ok"] is True
    assert imp_data["silhouettes_imported"] >= 1

    # Verify silhouette is restored in `/api/wizard-chat/silhouettes/` and matches chat turns!
    get_resp = client.get("/api/wizard-chat/silhouettes/")
    assert get_resp.status_code == 200
    get_data = get_resp.json()
    assert len(get_data["associations"]) == 1
    restored = get_data["associations"][0]
    assert restored["concept"] == "mug"
    assert restored["expression"] == "affectionate-tired"
    assert "espresso mug" in restored["journal_summary"]

    matched_in_chat = isolated_manifold.match_concepts_in_text_or_activations(
        "Tell me about the mug on my desk",
        "",
        [],
    )
    assert len(matched_in_chat) == 1
    assert matched_in_chat[0]["concept"] == "mug"


def test_wizard_chat_message_activates_recalled_silhouette_and_trajectory(
    isolated_manifold: SensorySilhouetteManifoldManager,
    monkeypatch: pytest.MonkeyPatch,
):
    from tools.wizard_learning.cognitive_state import get_cognitive_state_manager

    isolated_manifold.ingest_items([
        {
            "concept": "owl",
            "specific_concept": "perched barn owl",
            "expression": "wonder",
            "silhouette": _sample_bird_silhouette(),
            "journal_note": "Barn owl silhouette spotted on dusk branch.",
            "origin_node": "rapid-diplomat-mobile",
        }
    ])

    cog_mgr = get_cognitive_state_manager()
    monkeypatch.setattr(
        cog_mgr,
        "probe_live_chat_readiness",
        lambda **_kw: {"mode": "IDLE_READY", "mode_label": "Awake"},
    )

    client = Client()
    msg_resp = client.post(
        "/api/wizard-chat/message/",
        data=json.dumps({
            "text": "What visual silhouette and part invariants define owl?",
            "allow_web_lookup": False,
        }),
        content_type="application/json",
    )
    assert msg_resp.status_code == 200
    msg_data = msg_resp.json()
    assert "owl" in msg_data["concepts"]
    assert "owl" in msg_data["answer"].lower()
    assert msg_data["eye_signal"]["source"] == "model-vector"
    assert msg_data["eye_signal"]["coordinate_space"] == COORDINATE_SPACE_SILHOUETTE
    assert len(msg_data["eye_signal"]["frames"]) >= 2

