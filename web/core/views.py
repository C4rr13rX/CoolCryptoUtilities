from __future__ import annotations

import base64
import json
import os
import re
import sys
import time
import math
import platform
from decimal import Decimal
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from django.conf import settings
from django.contrib.auth import login
from django.contrib.auth.forms import AuthenticationForm, UserCreationForm
from django.contrib.auth.mixins import LoginRequiredMixin
from django.db import transaction
from django.db.models import Q, Count
from django.http import HttpRequest, HttpResponse, JsonResponse
from django.shortcuts import redirect
from django.utils.translation import get_language
from django.utils import timezone
from django.views import View
from django.views.generic import TemplateView

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from db import get_db  # noqa: E402
from opsconsole.manager import manager as console_manager
from services.guardian_supervisor import guardian_supervisor  # noqa: E402
from services.code_graph import (  # noqa: E402
    activate_repository,
    create_repository,
    delete_repository,
    get_code_graph,
    list_repositories,
    list_tracked_files,
    read_repository_source,
)
from services.graph_store import search_graph_equations, graph_enabled  # noqa: E402
from services.trading_accounting import trading_accounting_snapshot  # noqa: E402
from tools.c0d3r_session import C0d3rSession, c0d3r_default_settings  # noqa: E402
from .models import C0d3rWebSession, C0d3rWebMessage, C0d3rWebRun, SystemLog

GUARDIAN_TRANSCRIPT = Path("runtime/guardian/transcripts/guardian-session.log")
LEGACY_TRANSCRIPT   = Path("runtime/guardian/transcripts/guardian-legacy.log")
SNAPSHOT_ROOT       = Path("runtime/code_graph/snapshots")
C0D3R_TRANSCRIPTS   = Path("runtime/c0d3r/web")
# Legacy Bedrock session cache (kept for non-C0d3rV2 callers during transition)
_C0D3R_SESSIONS: Dict[str, C0d3rSession] = {}

def _load_report(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


def _empty_payload() -> Dict[str, Any]:
    return {
        "latest_metrics": [],
        "latest_feedback": [],
        "ghost_trades": [],
        "live_trades": [],
        "stable_bank": 0.0,
        "total_profit": 0.0,
        "accounting": {
            "version": 2,
            "source": "trade_outcomes",
            "ghost": {"closed": 0, "profitable": 0, "unprofitable": 0, "open": 0, "total": 0, "net_profit": 0.0},
            "live": {"closed": 0, "profitable": 0, "unprofitable": 0, "open": 0, "total": 0, "net_profit": 0.0},
        },
        "advisories": [],
    }


class DashboardContextMixin:
    """
    Provide a lightweight fallback snapshot so the template can display meaningful
    information even before the Vue runtime hydrates.
    """

    def _scrub_json(self, value: Any) -> Any:
        """
        Replace NaN/Inf and non-serialisable values with None so json_script
        emits valid JSON (avoids frontend parse errors) while preserving bool/int types.
        """
        if value is None or isinstance(value, bool):
            return value
        if isinstance(value, dict):
            return {str(k): self._scrub_json(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [self._scrub_json(item) for item in value]
        if isinstance(value, int):
            return int(value)
        if isinstance(value, str):
            lower = value.strip().lower()
            if lower in {"nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"}:
                return None
            return value
        if isinstance(value, (float, Decimal)):
            try:
                num = float(value)
            except Exception:
                return None
            if math.isnan(num) or math.isinf(num):
                return None
            return num
        # Catch numpy scalars or any numeric-like objects
        try:
            num = float(value)  # type: ignore[arg-type]
            if math.isnan(num) or math.isinf(num):
                return None
            return num
        except Exception:
            return str(value)

    def _dashboard_snapshot(self) -> Dict[str, Any]:
        request = getattr(self, "request", None)
        if not request or not request.user.is_authenticated:
            return _empty_payload()

        db = get_db()
        state = db.load_state() or {}
        accounting = trading_accounting_snapshot(db)
        readiness = _load_report(ROOT / "data/reports/live_readiness.json")
        if isinstance(readiness, dict) and isinstance(readiness.get("wallet_state"), dict):
            try:
                from services.wallet_reconciliation import reconciled_wallet_snapshot
                from telemetry.views import reconcile_readiness_wallet_state

                readiness["wallet_state"] = reconcile_readiness_wallet_state(
                    readiness.get("wallet_state"),
                    reconciled_wallet_snapshot("guardian"),
                )
            except Exception:
                pass
        confusion = _load_report(ROOT / "data/reports/confusion_eval.json")
        horizon = _load_report(ROOT / "data/reports/horizon_profile.json")
        timeline = _load_report(ROOT / "runtime/organism_timeline.json")
        timeline_frames = []
        raw_frames = timeline.get("snapshots") if isinstance(timeline, dict) else []
        if isinstance(raw_frames, list):
            sliced_frames = [f for f in raw_frames[-8:] if isinstance(f, dict)]
            try:
                from services.wallet_reconciliation import reconciled_wallet_snapshot
                from telemetry.views import reconcile_organism_snapshot, strategy_readiness

                w_snap_ssr = reconciled_wallet_snapshot("guardian")
                live_ids_ssr = list((strategy_readiness().get("live_ready_ids")) or [])
                timeline_frames = [
                    reconcile_organism_snapshot(
                        frame,
                        accounting=accounting,
                        wallet_snapshot=w_snap_ssr,
                        live_ready_ids=live_ids_ssr,
                        is_latest=(idx == len(sliced_frames) - 1),
                    )
                    for idx, frame in enumerate(sliced_frames)
                ]
            except Exception:
                timeline_frames = sliced_frames
        snapshot = {
            "latest_metrics": db.fetch_metrics(limit=6),
            "latest_feedback": db.fetch_feedback_events(limit=8),
            "ghost_trades": db.fetch_trades(wallets=["ghost"], limit=10),
            "live_trades": db.fetch_trades(wallets=["live"], limit=10),
            "stable_bank": float(accounting["ghost"].get("checkpoint", 0.0)),
            "total_profit": float(accounting["ghost"].get("net_profit", 0.0)),
            "accounting": accounting,
            "advisories": db.fetch_advisories(limit=8, include_resolved=False),
            "live_readiness": readiness,
            "confusion_eval": confusion,
            "horizon_profile": horizon.get("summary") if isinstance(horizon, dict) else {},
            "organism_timeline": timeline_frames,
        }
        snapshot = self._scrub_json(snapshot)
        try:
            snapshot = json.loads(json.dumps(snapshot, allow_nan=False))
        except Exception:
            snapshot = _empty_payload()
        return snapshot

    def _base_context(self, initial_route: str) -> Dict[str, Any]:
        use_vite = settings.DEBUG and os.getenv("DJANGO_USE_VITE_DEV", "0").lower() in {"1", "true", "yes", "on"}
        asset_version = self._asset_version()
        current_language = get_language() or settings.LANGUAGE_CODE
        language_options = getattr(settings, "LANGUAGE_SELECT_OPTIONS", [])
        current_flag = ""
        current_flag_emoji = ""
        for opt in language_options:
            if opt.get("code") == current_language:
                current_flag = opt.get("flag", "")
                current_flag_emoji = opt.get("flag_emoji", "")
                break
        return {
            "debug": settings.DEBUG,
            "vite_dev_server": os.getenv("VITE_DEV_SERVER", "http://localhost:5173"),
            "serve_vite": use_vite,
            "initial_route": initial_route,
            "asset_version": asset_version,
            "fallback_snapshot": self._dashboard_snapshot(),
            "current_language": current_language,
            "current_language_flag": current_flag,
            "current_language_flag_emoji": current_flag_emoji,
            "language_options": language_options,
        }

    def _asset_version(self) -> str:
        """
        Return a cache-busting version for frontend assets based on the newest build.
        This prevents stale JS/CSS from sticking around after deployments.
        """
        candidates = [
            ROOT / "web" / "collected_static" / "assets" / "main.js",
            ROOT / "web" / "frontend" / "dist" / "assets" / "main.js",
            ROOT / "web" / "static" / "assets" / "main.js",
        ]
        for candidate in candidates:
            try:
                if candidate.exists():
                    return str(int(candidate.stat().st_mtime))
            except Exception:
                continue
        return str(int(time.time()))


class LandingView(DashboardContextMixin, TemplateView):
    """
    Renders the login page and redirects authenticated users directly to the main
    dashboard shell.
    """

    template_name = "core/index.html"

    def dispatch(self, request: HttpRequest, *args, **kwargs) -> HttpResponse:
        if request.user.is_authenticated:
            context = self._base_context(initial_route="dashboard")
            return self.render_to_response(context)
        return super().dispatch(request, *args, **kwargs)

    def get_context_data(self, **kwargs: Any) -> Dict[str, Any]:
        context = super().get_context_data(**kwargs)
        context.update(self._base_context(initial_route="dashboard"))
        context["auth_form"] = AuthenticationForm(self.request)
        context["signup_form"] = UserCreationForm()
        context["auth_mode"] = "login"
        return context

    def post(self, request: HttpRequest, *args, **kwargs) -> HttpResponse:
        if request.user.is_authenticated:
            return redirect("core:dashboard")
        form = AuthenticationForm(request, data=request.POST)
        if form.is_valid():
            login(request, form.get_user())
            context = self._base_context(initial_route="dashboard")
            return self.render_to_response(context)
        context = self.get_context_data()
        context["auth_form"] = form
        return self.render_to_response(context)


class SignupView(DashboardContextMixin, TemplateView):
    template_name = "core/index.html"

    def get_context_data(self, **kwargs: Any) -> Dict[str, Any]:
        context = super().get_context_data(**kwargs)
        context.update(self._base_context(initial_route="dashboard"))
        context["auth_form"] = AuthenticationForm(self.request)
        context["signup_form"] = UserCreationForm()
        context["auth_mode"] = "signup"
        return context

    def post(self, request: HttpRequest, *args, **kwargs) -> HttpResponse:
        if request.user.is_authenticated:
            return redirect("core:dashboard")
        form = UserCreationForm(request.POST)
        if form.is_valid():
            user = form.save()
            login(request, user)
            context = self._base_context(initial_route="dashboard")
            return self.render_to_response(context)
        context = self.get_context_data()
        context["signup_form"] = form
        context["auth_mode"] = "signup"
        return self.render_to_response(context)


class BaseSecureView(LoginRequiredMixin, DashboardContextMixin, TemplateView):
    """
    Shared base for each top-level page. Each concrete view only needs to set the
    `initial_route` attribute so the front-end Vue router can hydrate to the
    correct section.
    """

    login_url = "core:index"
    template_name = "core/index.html"
    initial_route = "dashboard"

    def get_context_data(self, **kwargs: Any) -> Dict[str, Any]:
        context = super().get_context_data(**kwargs)
        context.update(self._base_context(initial_route=self.initial_route))
        return context


class DashboardView(BaseSecureView):
    initial_route = "dashboard"


class StreamsView(BaseSecureView):
    initial_route = "streams"


class TelemetryView(BaseSecureView):
    initial_route = "telemetry"


class WalletPageView(BaseSecureView):
    initial_route = "wallet"


class OrganismView(BaseSecureView):
    initial_route = "organism"


class PipelinePageView(BaseSecureView):
    initial_route = "pipeline"


class BusSchedulePageView(BaseSecureView):
    initial_route = "bus"


class DataLabPageView(BaseSecureView):
    initial_route = "datalab"


class ModelLabPageView(BaseSecureView):
    initial_route = "lab"


class GuardianPageView(BaseSecureView):
    initial_route = "guardian"


class SecureSettingsPageView(BaseSecureView):
    initial_route = "settings"


class AdvisoriesPageView(BaseSecureView):
    initial_route = "advisories"


class AddressBookPageView(BaseSecureView):
    initial_route = "addressbook"


class C0d3rPageView(BaseSecureView):
    initial_route = "c0d3r"


class ModelControlPageView(BaseSecureView):
    initial_route = "model-control"


def guardian_health(request: HttpRequest) -> JsonResponse:
    """Dependency-light health probe for the external Guardian process."""
    return JsonResponse({"status": "ok", "service": "django", "timestamp": time.time()})


def guardian_failure_response(request, *args, **kwargs):
    # Automatically start Guardian supervisor on any system error without prompt
    try:
        from services.guardian_supervisor import guardian_supervisor
        status = guardian_supervisor.status()
        if not status.get("running"):
            guardian_supervisor.start()
    except Exception as exc:
        logger.warning(f"Failed to auto-start Guardian supervisor: {exc}")
    view = GuardianFallbackView.as_view()
    response = view(request, *args, **kwargs)
    response.status_code = 503
    return response


class IntegrationsPageView(BaseSecureView):
    initial_route = "integrations"


class CodeGraphPageView(BaseSecureView):
    initial_route = "codegraph"


class BrandDozerPageView(BaseSecureView):
    initial_route = "branddozer"


class BrandDozerSoloView(BaseSecureView):
    initial_route = "branddozer_solo"


class AudioLabPageView(BaseSecureView):
    initial_route = "audiolab"


class CronPageView(BaseSecureView):
    initial_route = "cron"


class U53RxRobotPageView(BaseSecureView):
    initial_route = "u53rxr080t"


class InvestigationsPageView(BaseSecureView):
    initial_route = "investigations"


class LogsPageView(BaseSecureView):
    initial_route = "logs"


class WizardChatPageView(BaseSecureView):
    initial_route = "wizard-chat"


class EdgeSearchPageView(BaseSecureView):
    initial_route = "edge-search"


class ApiDiagView(View):
    def get(self, request: HttpRequest, *args, **kwargs) -> JsonResponse:
        try:
            from django.urls import resolve
            try:
                resolve("/api/investigations/projects/")
                investigations_resolve = True
            except Exception:
                investigations_resolve = False
        except Exception:
            investigations_resolve = False
        try:
            import coolcrypto_dashboard.urls as urlmod
            url_file = getattr(urlmod, "__file__", "")
        except Exception:
            url_file = ""
        return JsonResponse(
            {
                "root_urlconf": getattr(settings, "ROOT_URLCONF", ""),
                "urlconf_file": url_file,
                "has_investigations_app": "investigations.apps.InvestigationsConfig" in settings.INSTALLED_APPS,
                "investigations_resolve": investigations_resolve,
            }
        )


class SpaRouteView(BaseSecureView):
    """
    Catch-all so refreshing /<route> stays inside the SPA shell.

    The allowlist is derived from the frontend router at first use rather than
    hardcoded here. Hardcoding it meant every new page had to be added in two
    places, and forgetting the second one produced a confusing symptom: the
    page worked when navigated to, then silently bounced to the dashboard on
    refresh or deep link. That trap caught /video-studio, and would have caught
    the next one too.

    Authentication still applies, and an unknown route still redirects rather
    than rendering the shell for anything -- the allowlist is now simply
    computed from the routes that actually exist.
    """

    #: Routes the SPA owns but which are not declared in router/index.ts,
    #: or whose server-side name differs from the URL segment.
    _EXTRA_ROUTES = frozenset({"dashboard", "branddozer_solo"})

    _cached_routes: frozenset[str] | None = None

    @classmethod
    def known_routes(cls) -> frozenset[str]:
        """
        Parse the Vue router for its top-level single-segment routes.

        Cached after the first read: the file cannot change without a restart
        in production, and re-reading it per request would put file IO on
        every page load.
        """
        if cls._cached_routes is not None:
            return cls._cached_routes

        routes = set(cls._EXTRA_ROUTES)
        router = (
            Path(settings.BASE_DIR) / "frontend" / "src" / "router" / "index.ts"
        )
        try:
            source = router.read_text(encoding="utf-8")
            # Single-segment paths only: multi-segment routes such as
            # /paper/<id>/present need their own view and have one.
            for match in re.findall(r"path:\s*'/([A-Za-z0-9_-]+)'", source):
                routes.add(match.lower())
        except OSError:
            # The frontend source is absent in some deployments (the built
            # bundle ships without it). Fall back to the previously hardcoded
            # set so a missing file cannot lock the user out of every page.
            routes.update({
                "organism", "streams", "telemetry", "wallet", "pipeline",
                "bus", "datalab", "lab", "guardian", "settings", "advisories",
                "integrations", "codegraph", "branddozer", "addressbook",
                "c0d3r", "u53rxr080t", "audiolab", "cron", "investigations",
                "logs", "model-control", "wizard-chat", "video-studio",
            })

        cls._cached_routes = frozenset(routes)
        return cls._cached_routes

    def dispatch(self, request, *args, **kwargs):
        raw_slug = kwargs.get("route") or "dashboard"
        slug = str(raw_slug).lower()
        if slug not in self.known_routes():
            return redirect("core:dashboard")
        self.initial_route = slug
        if slug != raw_slug:
            return redirect(f"/{slug}")
        return super().dispatch(request, *args, **kwargs)


class PaperPresentView(BaseSecureView):
    """SPA shell for the full-screen presentation player.

    Separate from SpaRouteView because that view matches a single slug
    against a fixed allowlist, while this route carries a paper id
    (/paper/<uuid>/present). Authentication still applies.
    """

    initial_route = "paper_present"


class SystemLogListView(View):
    def get(self, request: HttpRequest, *args, **kwargs) -> JsonResponse:
        component = str(request.GET.get("component") or "").strip()
        try:
            limit = int(request.GET.get("limit") or 100)
        except Exception:
            limit = 100
        limit = max(1, min(limit, 100))

        if component:
            rows = (
                SystemLog.objects.filter(component=component)
                .order_by("-created_at")[:limit]
            )
            items = [
                {
                    "id": row.id,
                    "component": row.component,
                    "severity": row.severity,
                    "message": row.message,
                    "details": row.details or {},
                    "created_at": row.created_at.isoformat(),
                }
                for row in rows
            ]
            return JsonResponse({"component": component, "items": items, "count": len(items)}, status=200)

        components = list(
            SystemLog.objects.values_list("component", flat=True).distinct()
        )
        payload: Dict[str, List[Dict[str, Any]]] = {}
        for comp in components:
            rows = (
                SystemLog.objects.filter(component=comp)
                .order_by("-created_at")[:limit]
            )
            payload[comp] = [
                {
                    "id": row.id,
                    "component": row.component,
                    "severity": row.severity,
                    "message": row.message,
                    "details": row.details or {},
                    "created_at": row.created_at.isoformat(),
                }
                for row in rows
            ]
        return JsonResponse({"components": components, "logs": payload}, status=200)


class GuardianFallbackView(TemplateView):
    """
    Minimal HTML fallback that surfaces guardian console output even when the
    main SPA is unavailable (e.g., during server restarts). Accessible without
    authentication so operators can confirm guardian activity.
    """

    template_name = "core/guardian_fallback.html"

    def get_context_data(self, **kwargs: Any) -> Dict[str, Any]:
        context = super().get_context_data(**kwargs)
        status = {}
        try:
            status = guardian_supervisor.status()
        except Exception:
            status = {"running": False}
        transcription_path = GUARDIAN_TRANSCRIPT if GUARDIAN_TRANSCRIPT.exists() else LEGACY_TRANSCRIPT
        console_tail = _tail_lines(transcription_path, limit=400)
        production_tail = console_manager.tail(400)
        last_report = status.get("last_report")
        if isinstance(last_report, (int, float)):
            last_report = datetime.fromtimestamp(last_report)
        else:
            last_report = None
        context.update(
            {
                "guardian_status": status,
                "console_tail": console_tail,
                "production_tail": production_tail,
                "last_report": last_report,
                "queue_state": status.get("queue") or {},
                "production": status.get("production") or {},
            }
        )
        return context


class CodeGraphDataView(LoginRequiredMixin, View):
    login_url = "core:index"

    def get(self, request: HttpRequest, *args, **kwargs) -> JsonResponse:
        refresh = str(request.GET.get("refresh", "")).lower() in {"1", "true", "yes"}
        repository_id = str(request.GET.get("repository") or "").strip() or None
        parent_ids = [value for value in str(request.GET.get("parents") or "").split(",") if value]
        payload = get_code_graph(
            force_refresh=refresh,
            repository_id=repository_id,
            parent_ids=parent_ids or None,
        )
        return JsonResponse(payload, status=200)


class ProfitLogicAuditView(LoginRequiredMixin, View):
    """Does the money path's LOGIC keep an edge or give it away?

    Sits beside the code graph because it answers the same kind of question
    about the same code: the graph shows what calls what, this shows whether
    the arithmetic along those calls can make money.

    It reports on the CODE, never on whether the system is profitable --
    whether an edge exists is a question for measurement, and no amount of
    reading can answer it.
    """

    login_url = "core:index"

    def get(self, request: HttpRequest, *args, **kwargs) -> JsonResponse:
        try:
            from services.profit_logic_audit import audit

            return JsonResponse(audit(), status=200)
        except Exception as exc:  # noqa: BLE001
            # A broken auditor must not take the panel down with it.
            return JsonResponse(
                {"verdict": "UNAVAILABLE",
                 "summary": f"{type(exc).__name__}: {exc}",
                 "findings": [], "counts": {"total": 0}},
                status=200)


class LiveGateMapView(LoginRequiredMixin, View):
    """Which gate is standing between a graduated strategy and a live trade.

    The chain has been shut at various times by a tail guardrail, a loss
    streak, a profit-factor floor, a model precision gate and a single
    poisoned row in a 24-row book. The map names the gate and shows the
    distance to its limit, which is the difference between "nothing is
    trading" and "this one number is 8 against a limit of 5".

    A BLOCK is a state, not a bug. Measured 2026-09-06 the tail guardrail was
    blocking at ES95 0.1241 against 0.10 and it was RIGHT -- the whole breach
    was one MOONBASE-USDC trade at -12.41%, and it cleared on its own. Reading
    a blocking gate as a threshold to raise switches off the guard doing its
    job.

    ``?live=0`` returns only the reference chain, which is cheap. The default
    evaluates the live gates, which constructs the training pipeline.
    """

    login_url = "core:index"

    def get(self, request: HttpRequest, *args, **kwargs) -> JsonResponse:
        include_live = str(request.GET.get("live", "1")).strip().lower() not in {
            "0", "false", "no", "off"}
        try:
            from services.live_gate_map import gate_map

            return JsonResponse(gate_map(include_live=include_live), status=200)
        except Exception as exc:  # noqa: BLE001
            # A diagnostic that 500s is a diagnostic nobody can read at the
            # moment they most need it.
            return JsonResponse(
                {"verdict": "UNAVAILABLE",
                 "error": f"{type(exc).__name__}: {exc}",
                 "stages": [], "live": None},
                status=200)


class HybridStorageSettingsView(LoginRequiredMixin, View):
    """Persistent, fail-safe controls for the local-to-GCS hybrid pipeline."""

    login_url = "core:index"
    flag_names = {
        "cloud_sync_enabled": "hybrid_cloud_sync_enabled",
        "cloud_snapshot_reads_enabled": "hybrid_cloud_snapshot_reads_enabled",
        "delete_local_after_verify": "hybrid_delete_local_after_verify",
    }

    @staticmethod
    def _enabled(db, key: str) -> bool:
        return (db.get_control_flag(key) or "0").strip().lower() in {
            "1", "true", "yes", "on",
        }

    def get(self, request: HttpRequest, *args, **kwargs) -> JsonResponse:
        db = get_db()
        provider = os.getenv("HYBRID_STORAGE_PROVIDER", "").strip().lower()
        bucket = os.getenv("HYBRID_BUCKET", "").strip()
        try:
            trigger_count = int(db._conn.execute(
                "SELECT COUNT(*) AS n FROM sqlite_master "
                "WHERE type='trigger' AND name LIKE '_cloud_capture_%'"
            ).fetchone()["n"])
        except Exception:
            trigger_count = 0
        restore_verified = self._enabled(db, "hybrid_restore_drill_verified")
        sync_enabled = self._enabled(db, self.flag_names["cloud_sync_enabled"])
        delete_verified = self._enabled(db, self.flag_names["delete_local_after_verify"])
        current_mode = (db.get_control_flag("hybrid_storage_mode") or "local").strip().lower()
        if current_mode not in {"local", "cloud", "hybrid"}:
            current_mode = "local"
        return JsonResponse({
            "settings": {
                "cloud_sync_enabled": sync_enabled,
                "cloud_snapshot_reads_enabled": self._enabled(
                    db, self.flag_names["cloud_snapshot_reads_enabled"]
                ),
                "delete_local_after_verify": delete_verified,
                "storage_mode": current_mode,
            },
            "status": {
                "gcs_configured": provider == "gcs" and bool(bucket),
                "capture_trigger_count": trigger_count,
                "capture_tables": trigger_count // 3,
                "scheduler_installed": False,
                "restore_drill_verified": restore_verified,
                "delete_after_verify_available": restore_verified and sync_enabled,
                "can_switch_to_cloud": restore_verified and sync_enabled,
                "can_switch_to_local": True,
            },
            "can_manage": bool(request.user.is_staff or request.user.is_superuser),
        })

    def post(self, request: HttpRequest, *args, **kwargs) -> JsonResponse:
        if not (request.user.is_staff or request.user.is_superuser):
            return JsonResponse({"detail": "Administrator access is required."}, status=403)
        try:
            payload = json.loads(request.body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return JsonResponse({"detail": "Invalid JSON body."}, status=400)
        updates = payload.get("settings") if isinstance(payload, dict) else None
        if not isinstance(updates, dict):
            return JsonResponse({"detail": "settings object is required."}, status=400)
        db = get_db()
        restore_verified = self._enabled(db, "hybrid_restore_drill_verified")
        sync_enabled = self._enabled(db, self.flag_names["cloud_sync_enabled"])

        # Check delete_local_after_verify precondition
        if updates.get("delete_local_after_verify"):
            if not (restore_verified and sync_enabled):
                return JsonResponse({
                    "detail": "Local deletion is locked until cloud sync is active and a restore drill has been verified."
                }, status=409)

        # Check storage_mode update
        if "storage_mode" in updates:
            target_mode = str(updates["storage_mode"]).strip().lower()
            if target_mode not in {"local", "cloud", "hybrid"}:
                return JsonResponse({
                    "detail": f"Invalid storage_mode: '{target_mode}'. Must be 'local', 'cloud', or 'hybrid'."
                }, status=400)
            if target_mode == "cloud" and not (restore_verified and sync_enabled):
                return JsonResponse({
                    "detail": "Cannot switch storage_mode to 'cloud': cloud sync and restore drill must both be verified first."
                }, status=409)
            if target_mode == "local":
                db.set_control_flag(self.flag_names["delete_local_after_verify"], "0")
            db.set_control_flag("hybrid_storage_mode", target_mode)

        for public_name, flag_name in self.flag_names.items():
            if public_name not in updates:
                continue
            value = updates[public_name]
            if not isinstance(value, bool):
                return JsonResponse({"detail": f"{public_name} must be boolean."}, status=400)
            db.set_control_flag(flag_name, "1" if value else "0")
        return self.get(request)


class CodeGraphRepositoryView(LoginRequiredMixin, View):
    login_url = "core:index"

    def get(self, request: HttpRequest, *args, **kwargs) -> JsonResponse:
        return JsonResponse(list_repositories(), status=200)

    def post(self, request: HttpRequest, *args, **kwargs) -> JsonResponse:
        try:
            payload = json.loads(request.body.decode("utf-8"))
            repository = create_repository(
                name=str(payload.get("name") or ""),
                source_type=str(payload.get("source_type") or "local"),
                location=str(payload.get("location") or ""),
                branch=str(payload.get("branch") or ""),
                activate=bool(payload.get("activate", True)),
            )
        except (ValueError, OSError) as exc:
            return JsonResponse({"detail": str(exc)}, status=400)
        return JsonResponse({"repository": repository}, status=201)


class CodeGraphRepositoryDetailView(LoginRequiredMixin, View):
    login_url = "core:index"
    http_method_names = ["post", "delete"]

    def post(self, request: HttpRequest, repository_id: str, *args, **kwargs) -> JsonResponse:
        try:
            repository = activate_repository(repository_id)
        except KeyError as exc:
            return JsonResponse({"detail": str(exc)}, status=404)
        return JsonResponse({"repository": repository}, status=200)

    def delete(self, request: HttpRequest, repository_id: str, *args, **kwargs) -> JsonResponse:
        try:
            delete_repository(repository_id)
        except KeyError as exc:
            return JsonResponse({"detail": str(exc)}, status=404)
        except ValueError as exc:
            return JsonResponse({"detail": str(exc)}, status=400)
        return JsonResponse({}, status=204)


class CodeGraphSourceView(LoginRequiredMixin, View):
    login_url = "core:index"

    def get(self, request: HttpRequest, *args, **kwargs) -> JsonResponse:
        repository_id = str(request.GET.get("repository") or "").strip()
        relative_path = str(request.GET.get("path") or "").strip()
        if not repository_id or not relative_path:
            return JsonResponse({"detail": "repository and path are required"}, status=400)
        try:
            return JsonResponse(read_repository_source(repository_id, relative_path), status=200)
        except KeyError as exc:
            return JsonResponse({"detail": str(exc)}, status=404)
        except FileNotFoundError as exc:
            return JsonResponse({"detail": str(exc)}, status=404)
        except ValueError as exc:
            return JsonResponse({"detail": str(exc)}, status=400)


def _safe_snapshot_name(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "-", value).strip("-")
    return cleaned or "node"


class CodeGraphSnapshotView(LoginRequiredMixin, View):
    login_url = "core:index"
    http_method_names = ["post"]

    def post(self, request: HttpRequest, *args, **kwargs) -> JsonResponse:
        try:
            payload = json.loads(request.body.decode("utf-8"))
        except Exception:
            return JsonResponse({"detail": "Invalid JSON payload"}, status=400)
        image = payload.get("image")
        node_id = payload.get("node_id")
        timestamp = str(payload.get("timestamp") or "").strip() or time.strftime("%Y%m%d-%H%M%S")
        if not image or not node_id:
            return JsonResponse({"detail": "image and node_id are required"}, status=400)
        if "," in image:
            image = image.split(",", 1)[1]
        try:
            binary = base64.b64decode(image)
        except Exception:
            return JsonResponse({"detail": "Unable to decode image payload"}, status=400)
        safe_ts = _safe_snapshot_name(timestamp)
        safe_node = _safe_snapshot_name(node_id)
        folder = SNAPSHOT_ROOT / safe_ts
        folder.mkdir(parents=True, exist_ok=True)
        file_path = folder / f"{safe_node}.png"
        file_path.write_bytes(binary)
        return JsonResponse({"saved": str(file_path)}, status=201)


class CodeGraphFilesView(LoginRequiredMixin, View):
    login_url = "core:index"

    def get(self, request: HttpRequest, *args, **kwargs) -> JsonResponse:
        repository_id = str(request.GET.get("repository") or "").strip() or None
        files = list_tracked_files(repository_id)
        return JsonResponse({"files": files}, status=200)


def _safe_int(value: Any, default: int, *, min_value: int | None = None, max_value: int | None = None) -> int:
    try:
        num = int(value)
    except Exception:
        num = default
    if min_value is not None:
        num = max(min_value, num)
    if max_value is not None:
        num = min(max_value, num)
    return num


def _serialize_c0d3r_session(session: C0d3rWebSession, message_count: int | None = None) -> Dict[str, Any]:
    return {
        "id": session.id,
        "title": session.title or "",
        "summary": session.summary or "",
        "key_points": session.key_points or [],
        "model_id": session.model_id or "",
        "last_active": session.last_active.isoformat() if session.last_active else None,
        "created_at": session.created_at.isoformat() if session.created_at else None,
        "updated_at": session.updated_at.isoformat() if session.updated_at else None,
        "message_count": message_count,
    }


def _serialize_c0d3r_message(message: C0d3rWebMessage) -> Dict[str, Any]:
    return {
        "id": message.id,
        "role": message.role,
        "content": message.content or "",
        "model_id": message.model_id or "",
        "created_at": message.created_at.isoformat() if message.created_at else None,
        "metadata": message.metadata or {},
    }


def _collect_system_context(request: HttpRequest) -> str:
    parts = [
        f"Server time: {timezone.now().isoformat()}",
        f"Server OS: {platform.system()} {platform.release()}",
        f"Python: {platform.python_version()}",
        f"Workspace: {ROOT}",
    ]
    if request.user and request.user.is_authenticated:
        parts.append(f"User: {request.user.get_username()}")
    return "\n".join(parts)


def _long_term_hits(user, prompt: str, *, limit: int = 4) -> List[str]:
    if not prompt:
        return []
    lower = prompt.lower()
    triggers = ("remember", "recall", "last time", "previous", "earlier", "do you remember", "what did we")
    if not any(t in lower for t in triggers):
        return []
    tokens = [tok for tok in re.findall(r"[a-z0-9]{4,}", lower) if tok not in {"remember", "recall", "previous", "earlier"}]
    qs = C0d3rWebMessage.objects.filter(session__user=user)
    if tokens:
        token_q = Q()
        for tok in tokens[:4]:
            token_q |= Q(content__icontains=tok)
        qs = qs.filter(token_q)
    hits = qs.order_by("-created_at")[:limit]
    snippets: List[str] = []
    for hit in hits:
        ts = hit.created_at.isoformat() if hit.created_at else ""
        snippets.append(f"{ts} {hit.role.capitalize()}: {hit.content}")
    return snippets


def _build_c0d3r_context(
    session: C0d3rWebSession,
    *,
    request: HttpRequest,
    prompt: str,
    max_chars: int = 12000,
) -> str:
    parts: List[str] = []
    summary = (session.summary or "").strip()
    if summary:
        parts.append("Rolling summary:\n" + summary)
    key_points = session.key_points or []
    if key_points:
        points = [str(p).strip() for p in key_points if str(p).strip()]
        if points:
            parts.append("Key points:\n" + "\n".join(f"- {p}" for p in points[:10]))
    system_info = _collect_system_context(request)
    if system_info:
        parts.append("System info:\n" + system_info)

    max_messages = _safe_int(os.getenv("C0D3R_WEB_CONTEXT_MESSAGES", "40"), 40, min_value=10, max_value=200)
    history = list(
        C0d3rWebMessage.objects.filter(session=session).order_by("-created_at")[:max_messages]
    )
    history.reverse()
    transcript_blocks: List[str] = []
    for entry in history:
        role = (entry.role or "").strip().lower()
        speaker = "Assistant" if role in {"assistant", "c0d3r"} else ("User" if role == "user" else role.capitalize())
        content = (entry.content or "").strip()
        if not content:
            continue
        transcript_blocks.append(f"{speaker}: {content}")

    if transcript_blocks:
        parts.append("Transcript (most recent last):\n" + "\n".join(transcript_blocks))

    long_hits = _long_term_hits(request.user, prompt)
    if long_hits:
        parts.append("Long-term recall:\n" + "\n".join(long_hits))

    combined = "\n\n".join([p for p in parts if p.strip()])
    if len(combined) <= max_chars:
        return combined
    return combined[:max_chars].rstrip() + "..."


def _update_c0d3r_summary(
    session_obj: C0d3rWebSession,
    *,
    user_text: str,
    assistant_text: str,
    c0d3r_session: C0d3rSession,
) -> None:
    if os.getenv("C0D3R_WEB_SUMMARY_ENABLED", "1").lower() in {"0", "false", "no", "off"}:
        return
    summary_payload = {
        "summary": session_obj.summary or "",
        "key_points": session_obj.key_points or [],
    }
    system = (
        "Return ONLY JSON with keys: summary (string, <=200 words), "
        "key_points (list of 10 short strings). "
        "Focus on the most important and most recent conversation facts."
    )
    prompt = (
        f"Current summary (<=200 words):\n{summary_payload['summary']}\n\n"
        f"Current key points:\n{summary_payload['key_points']}\n\n"
        f"New exchange:\nUser: {user_text}\nAssistant: {assistant_text}\n"
    )
    try:
        model_id = c0d3r_session._c0d3r._model_for_stage("executor")
        built = c0d3r_session._c0d3r._build_prompt("executor", prompt, system=system)
        response = c0d3r_session._c0d3r._invoke_model(model_id, built)
        try:
            payload = json.loads(response)
        except Exception:
            payload = {}
            start = response.find("{")
            end = response.rfind("}")
            if start != -1 and end > start:
                try:
                    payload = json.loads(response[start : end + 1])
                except Exception:
                    payload = {}
    except Exception:
        return
    new_summary = str(payload.get("summary") or summary_payload["summary"]).strip()
    words = new_summary.split()
    if len(words) > 200:
        new_summary = " ".join(words[:200])
    new_points = payload.get("key_points") or summary_payload["key_points"]
    if not isinstance(new_points, list):
        new_points = summary_payload["key_points"]
    new_points = [str(p).strip() for p in new_points if str(p).strip()]
    if len(new_points) > 10:
        new_points = new_points[:10]
    session_obj.summary = new_summary
    session_obj.key_points = new_points


class C0d3rSessionListView(LoginRequiredMixin, View):
    login_url = "core:index"

    def get(self, request: HttpRequest, *args, **kwargs) -> JsonResponse:
        sessions = (
            C0d3rWebSession.objects.filter(user=request.user)
            .annotate(message_count=Count("messages"))
            .order_by("-last_active", "-updated_at")
        )
        payload = [_serialize_c0d3r_session(s, message_count=s.message_count) for s in sessions]
        return JsonResponse({"items": payload, "count": len(payload)}, status=200)

    def post(self, request: HttpRequest, *args, **kwargs) -> JsonResponse:
        try:
            payload = json.loads(request.body.decode("utf-8")) if request.body else {}
        except Exception:
            payload = {}
        title = str(payload.get("title") or "").strip()
        if not title:
            title = f"Session {timezone.now().strftime('%Y-%m-%d %H:%M')}"
        session = C0d3rWebSession.objects.create(
            user=request.user,
            title=title,
            summary="",
            key_points=[],
            last_active=timezone.now(),
        )
        return JsonResponse({"item": _serialize_c0d3r_session(session, message_count=0)}, status=201)


class C0d3rSessionDetailView(LoginRequiredMixin, View):
    login_url = "core:index"

    def post(self, request: HttpRequest, session_id: int, *args, **kwargs) -> JsonResponse:
        try:
            payload = json.loads(request.body.decode("utf-8")) if request.body else {}
        except Exception:
            payload = {}
        try:
            session = C0d3rWebSession.objects.get(id=session_id, user=request.user)
        except C0d3rWebSession.DoesNotExist:
            return JsonResponse({"detail": "session not found"}, status=404)
        title = payload.get("title")
        if isinstance(title, str):
            session.title = title.strip()
        session.metadata = payload.get("metadata") or session.metadata
        session.save(update_fields=["title", "metadata", "updated_at"])
        return JsonResponse({"item": _serialize_c0d3r_session(session)}, status=200)

    def delete(self, request: HttpRequest, session_id: int, *args, **kwargs) -> JsonResponse:
        try:
            session = C0d3rWebSession.objects.get(id=session_id, user=request.user)
        except C0d3rWebSession.DoesNotExist:
            return JsonResponse({"detail": "session not found"}, status=404)
        session.delete()
        return JsonResponse({"deleted": True}, status=200)


class C0d3rMessageListView(LoginRequiredMixin, View):
    login_url = "core:index"

    def get(self, request: HttpRequest, session_id: int, *args, **kwargs) -> JsonResponse:
        try:
            session = C0d3rWebSession.objects.get(id=session_id, user=request.user)
        except C0d3rWebSession.DoesNotExist:
            return JsonResponse({"detail": "session not found"}, status=404)
        limit = _safe_int(request.GET.get("limit"), 200, min_value=1, max_value=500)
        before = request.GET.get("before")
        query = (request.GET.get("q") or "").strip()
        qs = C0d3rWebMessage.objects.filter(session=session)
        if before:
            try:
                before_dt = datetime.fromisoformat(str(before))
                qs = qs.filter(created_at__lt=before_dt)
            except Exception:
                pass
        if query:
            qs = qs.filter(content__icontains=query)
        messages = list(qs.order_by("-created_at")[:limit])
        messages.reverse()
        payload = [_serialize_c0d3r_message(m) for m in messages]
        return JsonResponse({"items": payload, "count": len(payload)}, status=200)


class EquationSearchView(LoginRequiredMixin, View):
    login_url = "core:index"

    def get(self, request: HttpRequest, *args, **kwargs) -> JsonResponse:
        query = str(request.GET.get("q") or "").strip()
        if not query:
            return JsonResponse({"detail": "q is required", "items": []}, status=400)
        limit = _safe_int(request.GET.get("limit"), 20, min_value=1, max_value=100)
        items: List[Dict[str, Any]] = []
        if graph_enabled():
            try:
                graph_hits = search_graph_equations(query, limit=limit)
                eq_ids = [hit.get("eq_id") for hit in graph_hits if hit.get("eq_id")]
                eq_map = {}
                if eq_ids:
                    from .models import Equation
                    for eq in Equation.objects.filter(id__in=eq_ids):
                        eq_map[str(eq.id)] = eq
                for hit in graph_hits:
                    eq_id = hit.get("eq_id")
                    eq = eq_map.get(str(eq_id)) if eq_id else None
                    items.append(
                        {
                            "id": eq_id or "",
                            "text": hit.get("equation") or (eq.text if eq else ""),
                            "latex": eq.latex if eq else "",
                            "disciplines": eq.disciplines or eq.domains if eq else hit.get("domain") or "",
                            "citations": eq.citations if eq else [],
                            "tool_used": eq.tool_used if eq else "",
                            "captured_at": eq.captured_at.isoformat() if eq and eq.captured_at else None,
                            "origin": "kuzu",
                        }
                    )
            except Exception:
                items = []
        if not items:
            from .models import Equation
            qs = (
                Equation.objects.filter(Q(text__icontains=query) | Q(latex__icontains=query))
                .order_by("-created_at")[:limit]
            )
            for eq in qs:
                items.append(
                    {
                        "id": eq.id,
                        "text": eq.text,
                        "latex": eq.latex,
                        "disciplines": eq.disciplines or eq.domains or [],
                        "citations": eq.citations or [],
                        "tool_used": eq.tool_used or "",
                        "captured_at": eq.captured_at.isoformat() if eq.captured_at else None,
                        "origin": "django",
                    }
                )
        return JsonResponse({"items": items, "count": len(items)}, status=200)


class C0d3rRunView(LoginRequiredMixin, View):
    """
    POST /api/c0d3r/run/

    Drives the C0d3rV2 agent for a single web turn.  The AI backend is the
    W1z4rD Vision Node by default; falls back to AWS Bedrock if the node is
    offline.  Codex CLI is no longer used.

    Request body (JSON):
      prompt       str   — user's request (required unless reset=true)
      session_id   int   — existing session pk (optional)
      reset        bool  — clear session and return (optional)
      backend      str   — "wizard" (default) | "bedrock" | "codex" |
                           "openai" | "freeloader"
    """
    login_url = "core:index"
    http_method_names = ["post"]

    def post(self, request: HttpRequest, *args, **kwargs) -> JsonResponse:
        try:
            payload = json.loads(request.body.decode("utf-8")) if request.body else {}
        except Exception:
            payload = {}

        prompt   = str(payload.get("prompt") or "").strip()
        reset    = bool(payload.get("reset"))
        from modelcontrol.views import _setting_value
        backend  = str(payload.get("backend") or _setting_value(request.user, "C0D3R_BACKEND") or "freeloader").lower().strip()
        if backend == "auto":
            backend = ""
        model = _setting_value(request.user, "C0D3R_MODEL")
        atf_models = [item.strip() for item in _setting_value(request.user, "AGENT_FREELOADER_MODELS").split(",") if item.strip()]
        from modelcontrol.wizard_brains import selected_wizard_brain
        wizard_brain = selected_wizard_brain(request.user, "operations")
        session_id = payload.get("session_id")

        if not session_id and not reset and not prompt:
            return JsonResponse({"detail": "prompt is required"}, status=400)

        # ── Resolve / create DB session record ────────────────────────────
        session_obj = None
        if session_id:
            try:
                session_obj = C0d3rWebSession.objects.get(id=session_id, user=request.user)
            except C0d3rWebSession.DoesNotExist:
                session_obj = None
        if session_obj is None:
            session_obj = C0d3rWebSession.objects.create(
                user=request.user,
                title=f"Session {timezone.now().strftime('%Y-%m-%d %H:%M')}",
                summary="",
                key_points=[],
                last_active=timezone.now(),
            )

        session_key = f"c0d3rv2:user:{request.user.id}:session:{session_obj.id}"

        # ── Handle reset ──────────────────────────────────────────────────
        if reset:
            C0d3rWebRun.objects.filter(
                session=session_obj, status__in=["queued", "running"],
            ).update(status="cancelled", completed_at=timezone.now())
            C0d3rWebMessage.objects.filter(session=session_obj).delete()
            session_obj.summary   = ""
            session_obj.key_points = []
            session_obj.last_active = timezone.now()
            session_obj.save(update_fields=["summary", "key_points", "last_active", "updated_at"])
            try:
                from tools.c0d3rV2.web_runner import _FLOW_CACHE
                _FLOW_CACHE.pop(session_key, None)
            except Exception:
                pass
            if not prompt:
                return JsonResponse(
                    {"output": "Session reset.", "model": "wizard-v1-local",
                     "session_id": session_obj.id},
                    status=200,
                )

        # Persist and acknowledge before any model/network work. The background
        # worker owns context construction, model invocation, and final writes.
        with transaction.atomic():
            C0d3rWebMessage.objects.create(
                session=session_obj, role="user", content=prompt, metadata={},
            )
            run = C0d3rWebRun.objects.create(
                session=session_obj, prompt=prompt, backend=backend,
                model=model or "", atf_models=atf_models,
                wizard_brain_id=wizard_brain["id"],
                wizard_endpoint=wizard_brain["endpoint"],
                wizard_chat_path=wizard_brain["chat_path"],
            )
        session_obj.last_active = timezone.now()
        session_obj.save(update_fields=["last_active", "updated_at"])
        from .c0d3r_async import submit_run
        transaction.on_commit(lambda: submit_run(str(run.id)))
        return JsonResponse(
            {
                "run_id": str(run.id), "status": "queued", "output": "",
                "model": "", "session_id": session_obj.id,
            },
            status=202,
        )


class C0d3rRunStatusView(LoginRequiredMixin, View):
    login_url = "core:index"
    http_method_names = ["get", "post"]

    def get(self, request: HttpRequest, run_id, *args, **kwargs) -> JsonResponse:
        try:
            run = C0d3rWebRun.objects.select_related("session").get(
                id=run_id, session__user=request.user,
            )
        except (C0d3rWebRun.DoesNotExist, ValueError):
            return JsonResponse({"detail": "run not found"}, status=404)
        from .c0d3r_async import run_progress
        response = JsonResponse({
            "run_id": str(run.id), "status": run.status,
            "output": run.output if run.status == "completed" else "",
            "model": run.model_id, "error": run.error,
            "session_id": run.session_id,
            "created_at": run.created_at.isoformat() if run.created_at else None,
            "started_at": run.started_at.isoformat() if run.started_at else None,
            "completed_at": run.completed_at.isoformat() if run.completed_at else None,
            "progress": run_progress(str(run.id)),
        })
        response["Cache-Control"] = "no-store, no-cache, must-revalidate"
        return response

    def post(self, request: HttpRequest, run_id, *args, **kwargs) -> JsonResponse:
        try:
            run = C0d3rWebRun.objects.get(id=run_id, session__user=request.user)
        except (C0d3rWebRun.DoesNotExist, ValueError):
            return JsonResponse({"detail": "run not found"}, status=404)
        from .c0d3r_async import cancel_run, run_progress
        stopped = cancel_run(str(run.id))
        return JsonResponse({
            "run_id": str(run.id), "status": "cancelled" if stopped else run.status,
            "stopped": stopped, "progress": run_progress(str(run.id)),
        })


def _tail_lines(path: Path, limit: int = 400) -> List[str]:
    if not path.exists():
        return []
    try:
        with path.open("r", encoding="utf-8", errors="ignore") as handle:
            lines = handle.readlines()
    except Exception:
        return []
    return [line.rstrip("\n") for line in lines[-limit:]]
