"""web/wizard_chat/silhouette_views.py — CORS-friendly REST API for Sensory Silhouettes,
Part-Collection Invariant Classification, and Rapid Diplomat <-> Revenir 3D Eye Sync."""
from __future__ import annotations

import json
from typing import Any, Dict, List

from django.http import HttpResponse, JsonResponse
from django.utils.decorators import method_decorator
from django.views import View
from django.views.decorators.csrf import csrf_exempt

from tools.wizard_learning.sensory_silhouette_manifold import SensorySilhouetteManifoldManager


def _with_cors(resp: HttpResponse) -> HttpResponse:
    resp["Access-Control-Allow-Origin"] = "*"
    resp["Access-Control-Allow-Methods"] = "GET, POST, DELETE, OPTIONS"
    resp["Access-Control-Allow-Headers"] = "Content-Type, Authorization, X-Requested-With, X-Origin-Node"
    resp["Access-Control-Max-Age"] = "86400"
    return resp


def _cors_json(payload: Dict[str, Any], status: int = 200) -> JsonResponse:
    resp = JsonResponse(payload, status=status)
    return _with_cors(resp)  # type: ignore[return-value]


@method_decorator(csrf_exempt, name="dispatch")
class WizardSilhouettesView(View):
    """GET / POST / DELETE / OPTIONS on `/api/wizard-chat/silhouettes/`."""

    def options(self, request, *args, **kwargs):
        return _with_cors(HttpResponse(status=204))

    def get(self, request):
        origin_node = (request.GET.get("origin_node") or "").strip() or None
        mgr = SensorySilhouetteManifoldManager.get_instance()
        snap = mgr.get_snapshot(origin_node=origin_node)
        return _cors_json(snap)

    def post(self, request):
        try:
            body = json.loads(request.body or b"{}")
        except Exception:
            return _cors_json({"ok": False, "error": "Invalid JSON body."}, status=400)

        if not isinstance(body, dict):
            return _cors_json({"ok": False, "error": "Expected a JSON object."}, status=400)

        default_origin = (
            str(body.get("origin_node") or request.headers.get("X-Origin-Node") or "revenir-web").strip()
            or "revenir-web"
        )
        train_brain = bool(body.get("train_brain", True))

        items: List[Dict[str, Any]]
        if isinstance(body.get("items"), list):
            items = body["items"]
        else:
            items = [body]

        mgr = SensorySilhouetteManifoldManager.get_instance()
        try:
            res = mgr.ingest_items(
                items,
                default_origin_node=default_origin,
                train_brain=train_brain,
                rebuild_wbrain=True,
            )
            return _cors_json(res, status=200)
        except ValueError as ve:
            return _cors_json({"ok": False, "error": str(ve)}, status=400)
        except Exception as exc:
            return _cors_json({"ok": False, "error": f"Failed saving silhouette: {exc}"}, status=500)

    def delete(self, request):
        body: Dict[str, Any] = {}
        if request.body:
            try:
                parsed = json.loads(request.body)
                if isinstance(parsed, dict):
                    body = parsed
            except Exception:
                pass

        concept = (request.GET.get("concept") or str(body.get("concept") or "")).strip() or None
        all_param = str(request.GET.get("all") or body.get("all") or "").strip().lower()
        clear_all = all_param in {"1", "true", "yes", "all"}

        if not concept and not clear_all:
            return _cors_json(
                {"ok": False, "error": "Specify `?concept=...` or `?all=true` to delete silhouettes."},
                status=400,
            )

        mgr = SensorySilhouetteManifoldManager.get_instance()
        res = mgr.delete_concepts(concept=concept, clear_all=clear_all)
        return _cors_json(res, status=200)


@method_decorator(csrf_exempt, name="dispatch")
class WizardSilhouetteClassifyView(View):
    """POST / OPTIONS on `/api/wizard-chat/silhouettes/classify/`."""

    def options(self, request, *args, **kwargs):
        return _with_cors(HttpResponse(status=204))

    def post(self, request):
        try:
            body = json.loads(request.body or b"{}")
        except Exception:
            return _cors_json({"ok": False, "error": "Invalid JSON body."}, status=400)

        if not isinstance(body, dict) or not isinstance(body.get("silhouette"), dict):
            return _cors_json({"ok": False, "error": "`silhouette` object is required."}, status=400)

        mgr = SensorySilhouetteManifoldManager.get_instance()
        try:
            res = mgr.classify_observation(
                silhouette=body["silhouette"],
                part_variables=body.get("part_variables"),
                context_metadata=body.get("context_metadata"),
            )
            return _cors_json(res, status=200)
        except ValueError as ve:
            return _cors_json({"ok": False, "error": str(ve)}, status=400)
        except Exception as exc:
            return _cors_json({"ok": False, "error": f"Classification failed: {exc}"}, status=500)
