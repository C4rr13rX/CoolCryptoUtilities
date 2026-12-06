#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
from collections import deque
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

try:
    import psutil  # type: ignore
except Exception:
    psutil = None  # type: ignore

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "web") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "web"))

from monitoring_guardian.prompt_text import DEFAULT_GUARDIAN_PROMPT
try:
    from services.process_names import set_process_name
except Exception:  # pragma: no cover - standalone fallback
    def set_process_name(_: str) -> None:
        return

set_process_name("Guardian")

try:  # Optional dependency when running inside Django
    from services.guardian_state import consume_one_time_prompt, get_guardian_settings
    from services.guardian_status import (
        enqueue_slot,
        claim_slot,
        mark_slot_finished,
        mark_slot_running,
    )
except Exception:  # pragma: no cover - fallback for standalone CLI
    consume_one_time_prompt = None  # type: ignore
    get_guardian_settings = None  # type: ignore
    enqueue_slot = mark_slot_finished = mark_slot_running = claim_slot = None  # type: ignore

try:  # Optional but preferred for multi-process coordination
    from services.guardian_lock import GuardianLease
except Exception:  # pragma: no cover - fallback when services import fails
    GuardianLease = None  # type: ignore

TRANSCRIPT_DIR = Path("runtime/guardian/transcripts")
TRANSCRIPT_DIR.mkdir(parents=True, exist_ok=True)
RUN_REQUEST_PATH = Path("runtime/guardian/request_run")

if "DJANGO_SETTINGS_MODULE" not in os.environ:
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "coolcrypto_dashboard.settings")
try:  # pragma: no cover - guardian may already run inside Django
    import django

    django.setup()
except Exception:
    pass

from monitoring_guardian.recovery import RecoveryCoordinator


def _agent_send(prompt: str) -> str:
    """Run Guardian remediation through C0d3rV2 using the W1z4rD brain or configured backend."""
    from tools.ai_backend_mode import configured_backend
    from tools.c0d3rV2.delivery_runner import run_delivery_turn_detailed

    backend = configured_backend("wizard") or "wizard"
    detail = run_delivery_turn_detailed(
        prompt,
        session_key=f"guardian-recovery:{int(time.time())}",
        workdir=PROJECT_ROOT,
        backend=backend,
        system_context=(
            "You are the independent Guardian recovery agent operating through C0d3rV2 powered by the W1z4rD brain. "
            "Diagnose from evidence, make scoped repairs, test them, and do not hide failures. "
            "Never start duplicate services and never weaken authentication or safety controls."
        ),
        reset=True,
    )
    return str(detail.get("output") or detail.get("error") or "C0d3rV2 returned no repair output")

DEFAULT_CONFIG: Dict[str, object] = {
    "log_files": ["logs/system.log"],
    "report_interval_minutes": 120,
    "sample_tail_lines": 200,
}

SEARCH_HELP = (
    "Web search helper: import WebSearch from services.web_search. "
    "Use `WebSearch().search(\"topic\", limit=5)` to get title/url/snippet pairs "
    "and `WebSearch().fetch_text(url)` to pull page text when outside context is needed."
)


class LogFollower:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.position = 0
        self.buffer: deque[str] = deque(maxlen=1000)
        self._lock = threading.Lock()

    def read_new_lines(self) -> List[str]:
        if not self.path.exists():
            return []
        with self._lock:
            lines: List[str] = []
            try:
                with self.path.open("r", encoding="utf-8", errors="ignore") as stream:
                    stream.seek(self.position)
                    for line in stream:
                        cleaned = line.rstrip("\n")
                        lines.append(cleaned)
                        self.buffer.append(cleaned)
                    self.position = stream.tell()
            except Exception as exc:  # filesystem errors are non-fatal
                print(f"[guardian] unable to read {self.path}: {exc}", file=sys.stderr)
            return lines

    def tail(self, lines: int) -> List[str]:
        with self._lock:
            return list(self.buffer)[-lines:]


def detect_main_process() -> Optional[psutil.Process]:
    if psutil is None:
        return None
    for proc in psutil.process_iter(["pid", "cmdline", "name"]):
        try:
            cmdline = proc.info.get("cmdline") or []
            if not cmdline:
                continue
            if "main.py" in cmdline[-1] or any("main.py" in part for part in cmdline):
                return proc
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Continuous monitor for CoolCryptoUtilities.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).with_name("config.json"),
        help="Path to configuration JSON (defaults to monitoring_guardian/config.json if present, else example file).",
    )
    parser.add_argument("--health-once", action="store_true", help="Check/recover components once without running an AI report.")
    return parser.parse_args()


def load_config(path: Path) -> Dict[str, object]:
    if path.exists():
        with path.open("r", encoding="utf-8") as handle:
            return {**DEFAULT_CONFIG, **json.load(handle)}
    example = Path(__file__).with_name("config.example.json")
    if example.exists():
        with example.open("r", encoding="utf-8") as handle:
            return {**DEFAULT_CONFIG, **json.load(handle)}
    return DEFAULT_CONFIG.copy()


class Guardian:
    def __init__(
        self,
        config: Dict[str, object],
        *,
        prompt_provider: Optional[Callable[[], str]] = None,
        status_hook: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> None:
        root = Path(__file__).resolve().parents[1]
        self.followers: List[LogFollower] = [
            LogFollower((root / Path(str(path))).resolve())
            for path in config.get("log_files", DEFAULT_CONFIG["log_files"])  # type: ignore[index]
        ]
        self.report_interval = int(config.get("report_interval_minutes", 60)) * 60
        self.sample_tail = int(config.get("sample_tail_lines", 200))
        self.last_report_ts = 0.0
        self.shutdown = threading.Event()
        self._force_report = threading.Event()
        self.recent_events: deque[Tuple[float, str, str, str]] = deque(maxlen=4096)
        self.window_seconds = 30 * 60
        self._log_regex = re.compile(
            r"\[(?P<ts>[^]]+)\]\s+\[(?P<level>[A-Z]+)\]\s+(?P<src>[^:]+):\s+(?P<msg>.*)"
        )
        self.prompt_provider = prompt_provider
        self.status_hook = status_hook
        self.recovery = RecoveryCoordinator(agent_repair=_agent_send)

    def run(self) -> None:
        self.last_report_ts = time.time()
        self._consume_run_request()
        self._poll_logs()
        self._check_process_health()
        self._emit_report()
        try:
            while not self.shutdown.is_set():
                self._poll_logs()
                self._check_process_health()
                self._consume_run_request()
                now = time.time()
                if self._force_report.is_set() or now - self.last_report_ts >= self.report_interval:
                    self._emit_report()
                    self.last_report_ts = now
                    self._force_report.clear()
                time.sleep(10)
        except KeyboardInterrupt:
            print("[guardian] stopping...")
        finally:
            self.shutdown.set()
            self.recovery.close()

    def _poll_logs(self) -> None:
        aggregated: List[str] = []
        for follower in self.followers:
            aggregated.extend(follower.read_new_lines())
        if aggregated:
            self._extract_findings(aggregated)

    def _extract_findings(self, lines: Iterable[str]) -> None:
        for line in lines:
            parsed = self._parse_log_line(line)
            if not parsed:
                continue
            ts, level, msg = parsed
            self.recent_events.append((ts, line, self._normalize_message(msg), level))
        self._trim_events()

    def _trim_events(self) -> None:
        cutoff = time.time() - self.window_seconds
        while self.recent_events and self.recent_events[0][0] < cutoff:
            self.recent_events.popleft()

    def _parse_log_line(self, line: str) -> Optional[Tuple[float, str, str]]:
        match = self._log_regex.match(line)
        if not match:
            return None
        ts_str = match.group("ts")
        level = match.group("level").upper()
        try:
            dt = datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S")
            ts = dt.replace(tzinfo=timezone.utc).timestamp()
        except ValueError:
            return None
        msg = match.group("msg")
        return ts, level, msg

    def _normalize_message(self, message: str) -> str:
        normalized = re.sub(r"0x[0-9a-fA-F]+", "<hex>", message)
        normalized = re.sub(r"\d+", "<num>", normalized)
        return normalized

    def _check_process_health(self) -> None:
        try:
            component_state = self.recovery.tick()
            for name, state in component_state.items():
                if state.get("status") in {"down", "stale", "unknown"}:
                    self.recent_events.append((time.time(), f"{name}: {state}", f"{name}_unhealthy", "WARNING"))
        except Exception as exc:
            self.recent_events.append((time.time(), f"Recovery monitor error: {exc}", "recovery_monitor_error", "ERROR"))
        proc = detect_main_process()
        if proc is None:
            self.recent_events.append(
                (time.time(), "Main process not detected.", "main_missing", "WARNING")
            )
        else:
            try:
                _ = proc.cpu_percent(interval=0.01)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                self.recent_events.append(
                    (
                        time.time(),
                        "Unable to read main.py process metrics.",
                        "main_metrics_err",
                        "WARNING",
                    )
                )

    def _consume_run_request(self) -> None:
        if not RUN_REQUEST_PATH.exists():
            return
        try:
            RUN_REQUEST_PATH.unlink()
        except Exception:
            pass
        self._force_report.set()

    def _emit_report(self) -> None:
        # If there is a guardian queue item, process it first (one per cycle).
        queue_entry = claim_slot("guardian") if claim_slot else None
        if queue_entry:
            self._process_queue_entry(queue_entry)
            return

        unique_findings = self._gather_unique_findings()

        timestamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        report = (
            f"{'='*80}\n"
            f"HEALTH REPORT @ {timestamp}\n"
            f"{'-'*80}\n"
            f"{'-'*80}\n"
            f"{self._build_cli_prompt(unique_findings)}\n"
            f"{'='*80}"
        )
        response: str
        owner_id = f"guardian@{os.getpid()}:{threading.get_ident()}"
        ticket_id = enqueue_slot("codex", owner_id, {"findings": len(unique_findings)}) if enqueue_slot else None
        try:
            if GuardianLease is not None:
                lease = GuardianLease("guardian-codex", timeout=900, poll_interval=2.0)
                if not lease.acquire(cancel_event=self.shutdown):
                    if mark_slot_finished and ticket_id:
                        mark_slot_finished("codex", ticket_id, outcome="skipped", message="lease busy")
                    print("[guardian] codex session currently busy; skipping report this cycle.")
                    return
                try:
                    if mark_slot_running and ticket_id:
                        mark_slot_running("codex", ticket_id)
                    response = _agent_send(report)
                finally:
                    lease.release()
            else:
                response = _agent_send(report)
            if mark_slot_finished and ticket_id:
                mark_slot_finished("codex", ticket_id, outcome="success")
            print(response)
            if self.status_hook:
                try:
                    self.status_hook(
                        {
                            "timestamp": time.time(),
                            "findings": unique_findings,
                            "response": response,
                        }
                    )
                except Exception:
                    pass
        except Exception as exc:
            if mark_slot_finished and ticket_id:
                mark_slot_finished("codex", ticket_id, outcome="error", message=str(exc))
            raise

    def _gather_unique_findings(self, limit: int = 30) -> List[str]:
        cutoff = time.time() - self.window_seconds
        seen: set[str] = set()
        results: List[str] = []
        for ts, line, norm, level in reversed(self.recent_events):
            if ts < cutoff:
                continue
            if level not in {"WARNING", "ERROR"}:
                continue
            if norm in seen:
                continue
            seen.add(norm)
            results.append(line)
            if len(results) >= limit:
                break
        return results

    def _suggest_improvements(self) -> List[str]:
        return [
            "Tighten REST poll backoff by caching endpoint latencies.",
            "Increase dataset diversity by scheduling extra news scrapes for low-signal tokens.",
            "Re-run ghost evaluation with a lowered focus window to gather fresh positives.",
            "Profile TensorFlow CPU usage; adjust batch size dynamically under load.",
            "Add additional free news feeds (e.g., Binance Blog, GitHub releases) to the collector.",
            "Validate scheduler queue lengths and ensure backpressure is recorded to DB.",
            "Expand idle-work batches to include stable pairs for synthetic labeling.",
            "Cross-check fallback prices with on-chain listeners before accepting them.",
            "Run regression suite (pytest + lab regression) after each fix cycle.",
            "Review CoinCap DNS suppression timers; consider alternative price APIs.",
        ]

    def _build_cli_prompt(self, findings: List[str]) -> str:
        findings_snippet = "\n".join(f"- {line}" for line in findings) or "No warnings captured in this window."
        if self.prompt_provider:
            try:
                instructions = self.prompt_provider() or DEFAULT_GUARDIAN_PROMPT
            except Exception:
                instructions = DEFAULT_GUARDIAN_PROMPT
        else:
            instructions = DEFAULT_GUARDIAN_PROMPT
        return f"{findings_snippet}\n{instructions}\n{SEARCH_HELP}"

    def _process_queue_entry(self, entry: Dict[str, Any]) -> None:
        ticket_id = entry.get("ticket")
        owner = entry.get("owner") or "ux_robot"
        meta = entry.get("metadata") or {}
        title = meta.get("title") or "Guardian queue item"
        summary = meta.get("summary") or meta.get("details") or ""
        severity = meta.get("severity") or "info"
        body = meta.get("meta") or meta
        prompt = (
            f"Guardian queue item from {owner}\n"
            f"Severity: {severity}\n"
            f"Title: {title}\n"
            f"Summary: {summary}\n"
            f"Metadata: {body}\n"
            f"{SEARCH_HELP}"
        )
        owner_id = f"guardian@{os.getpid()}:{threading.get_ident()}"
        try:
            if GuardianLease is not None:
                lease = GuardianLease("guardian-codex", timeout=900, poll_interval=2.0)
                if not lease.acquire(cancel_event=self.shutdown):
                    if mark_slot_finished and ticket_id:
                        mark_slot_finished("guardian", ticket_id, outcome="skipped", message="lease busy")
                    print("[guardian] codex session busy; skipping queue item this cycle.")
                    return
                try:
                    if mark_slot_running and ticket_id:
                        mark_slot_running("guardian", ticket_id)
                    response = _agent_send(prompt)
                finally:
                    lease.release()
            else:
                response = _agent_send(prompt)
            print(response)
            if mark_slot_finished and ticket_id:
                mark_slot_finished("guardian", ticket_id, outcome="success")
        except Exception as exc:
            if mark_slot_finished and ticket_id:
                mark_slot_finished("guardian", ticket_id, outcome="error", message=str(exc))
            raise

    def request_report(self) -> None:
        self._force_report.set()


def main() -> None:
    args = parse_args()
    if args.health_once:
        coordinator = RecoveryCoordinator(agent_repair=None)
        try:
            print(json.dumps(coordinator.tick(), indent=2))
        finally:
            coordinator.close()
        return
    config = load_config(args.config)
    lease = None
    if GuardianLease is not None:
        lease = GuardianLease("guardian-process", poll_interval=2.0)
        if not lease.acquire():
            print("[guardian] unable to obtain guardian-process lease; exiting.")
            return
    try:
        guardian = Guardian(config, prompt_provider=_default_prompt_provider)
        guardian.run()
    finally:
        if lease:
            lease.release()


def _default_prompt_provider() -> str:
    # 1. Check secure vault first
    try:
        from tools.secret_vault import get_secret
        vault_prompt = get_secret('GUARDIAN_PROMPT')
        if vault_prompt:
            return vault_prompt
    except Exception:
        pass

    # 2. Check database settings
    if get_guardian_settings:
        try:
            settings = get_guardian_settings()
            one_time = consume_one_time_prompt() if consume_one_time_prompt else None
            if one_time:
                return one_time
            prompt = settings.get('default_prompt')
            if prompt and 'Keep upgrading the AI training' not in prompt:
                return prompt
        except Exception:
            pass
    return DEFAULT_GUARDIAN_PROMPT


if __name__ == '__main__':
    main()
