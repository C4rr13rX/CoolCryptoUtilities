from __future__ import annotations

import logging
import os
import signal
import subprocess
import threading
import time
from collections import deque
from pathlib import Path
from typing import Dict, Optional

from services.secure_settings import build_process_env
from services.env_loader import resolve_python_bin
from services.writable_paths import ensure_dir

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PYTHON = resolve_python_bin()
# -X utf8 BEFORE main.py, or it is an argument to main.py rather than to
# Python. main.py's own harden_stdio() covers stdout/stderr however it was
# started, but open()'s default encoding is fixed at interpreter startup, so
# only the flag reaches a bare open(path, "w") inside library code -- which is
# the Keras vocabulary write that once stopped every model save. See
# services/utf8_mode.py and tests/test_production_launches_with_utf8.py.
DEFAULT_COMMAND = [DEFAULT_PYTHON, "-X", "utf8", "-u", "main.py", "--action", "start_production", "--stay-alive"]
LOG_DIR = ensure_dir(REPO_ROOT / "logs", anchor=REPO_ROOT)
LOG_PATH = LOG_DIR / "console.log"
LOG_MAX_BYTES = int(os.getenv("CONSOLE_LOG_MAX_BYTES", str(50 * 1024 * 1024)))
PID_PATH = REPO_ROOT / "runtime" / "production.pid"


def _find_running_production_pid() -> Optional[int]:
    """Scan process table for any running production instances of main.py."""
    try:
        import psutil
        current_pid = os.getpid()
        for proc in psutil.process_iter():
            try:
                if proc.pid == current_pid:
                    continue
                cmdline = proc.cmdline()
                cmd_str = ' '.join(cmdline)
                if 'main.py' in cmd_str and 'start_production' in cmd_str:
                    return proc.pid
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess, OSError):
                continue
    except Exception:
        pass
    return None


def _is_pid_alive(pid: int) -> bool:
    """Check whether a process with *pid* is still running."""
    try:
        if os.name == "nt":
            import ctypes
            kernel32 = ctypes.windll.kernel32
            # A successful OpenProcess does not prove the process is active;
            # Windows can retain a signalled handle for a terminated process.
            handle = kernel32.OpenProcess(0x100000 | 0x0400, False, pid)
            if not handle:
                return False
            try:
                exit_code = ctypes.c_ulong()
                if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                    return False
                return exit_code.value == 259  # STILL_ACTIVE
            finally:
                kernel32.CloseHandle(handle)
        else:
            os.kill(pid, 0)
            return True
    except (OSError, PermissionError):
        return False


class ConsoleProcessManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._process: Optional[subprocess.Popen] = None
        self._started_at: Optional[float] = None
        self._stdin_lock = threading.Lock()
        self._bootstrap_thread: Optional[threading.Thread] = None
        self._log_thread: Optional[threading.Thread] = None

    def _read_pid(self) -> Optional[int]:
        """Read a previously-written PID file and return the PID if alive, or detect running instance."""
        try:
            if PID_PATH.exists():
                pid = int(PID_PATH.read_text().strip())
                if _is_pid_alive(pid):
                    return pid
                PID_PATH.unlink(missing_ok=True)
        except Exception:
            pass
        live_pid = _find_running_production_pid()
        if live_pid:
            self._write_pid(live_pid)
            return live_pid
        return None

    def _write_pid(self, pid: int) -> None:
        try:
            PID_PATH.parent.mkdir(parents=True, exist_ok=True)
            PID_PATH.write_text(str(pid))
        except Exception as exc:
            logger.warning("PID write failed (pid=%d): %s", pid, exc)

    def _clear_pid(self) -> None:
        try:
            PID_PATH.unlink(missing_ok=True)
        except Exception as exc:
            logger.warning("PID clear failed: %s", exc)

    def start(self, command: Optional[list[str]] = None, user=None) -> Dict[str, str]:
        cmd = command or DEFAULT_COMMAND
        with self._lock:
            # Check in-memory handle first.
            if self._process and self._process.poll() is None:
                return {"status": "running", "pid": str(self._process.pid)}
            # Check PID file — guards against duplicate spawns across reloads.
            existing_pid = self._read_pid()
            if existing_pid:
                return {"status": "running", "pid": str(existing_pid)}
            self._rotate_log_if_needed()
            env = build_process_env(user)
            env.setdefault("WALLET_ALLOW_AUTOMATION", "1")
            try:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(REPO_ROOT),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.PIPE,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                    start_new_session=True,
                    env=env,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            except Exception as exc:
                return {"status": "error", "message": str(exc)}
            self._process = proc
            self._started_at = time.time()
            self._write_pid(proc.pid)
            self._log_thread = threading.Thread(
                target=self._log_writer,
                args=(proc.stdout,),
                daemon=True,
            )
            self._log_thread.start()
            return {"status": "started", "pid": str(proc.pid)}

    def stop(self, graceful_timeout: float = 5.0) -> Dict[str, str]:
        with self._lock:
            if not self._process or self._process.poll() is not None:
                self._clear_pid()
                return {"status": "stopped"}
            try:
                os.killpg(os.getpgid(self._process.pid), signal.SIGINT)
            except Exception:
                self._process.terminate()
            waited = 0.0
            while self._process.poll() is None and waited < graceful_timeout:
                time.sleep(0.25)
                waited += 0.25
            if self._process.poll() is None:
                self._process.kill()
            if self._process.stdin:
                try:
                    self._process.stdin.close()
                except Exception:
                    pass
            self._process = None
            self._started_at = None
            self._clear_pid()
            return {"status": "stopped"}

    def status(self) -> Dict[str, Optional[str]]:
        with self._lock:
            if self._process:
                running = self._process.poll() is None
                if running:
                    uptime = None
                    if self._started_at:
                        uptime = f"{time.time() - self._started_at:.1f}"
                    return {
                        "status": "running",
                        "pid": str(self._process.pid),
                        "returncode": None,
                        "uptime": uptime,
                    }
                else:
                    # Stale exited child: check if another production instance is running.
                    live_pid = self._read_pid()
                    if live_pid:
                        self._process = None
                        self._started_at = None
                        return {
                            "status": "running",
                            "pid": str(live_pid),
                            "returncode": None,
                            "uptime": None,
                        }
                    return {
                        "status": "exited",
                        "pid": str(self._process.pid),
                        "returncode": str(self._process.returncode),
                        "uptime": None,
                    }
            existing_pid = self._read_pid()
            if existing_pid:
                return {"status": "running", "pid": str(existing_pid), "returncode": None, "uptime": None}
            return {"status": "idle", "pid": None, "returncode": None, "uptime": None}

    def tail(self, lines: int = 200) -> list[str]:
        if not LOG_PATH.exists():
            return []
        # Read from the end of the file to avoid loading the entire (potentially
        # multi-GB) log into memory — the old deque approach iterated every line.
        try:
            size = LOG_PATH.stat().st_size
        except OSError:
            return []
        # Read a generous chunk from the tail; 512 bytes/line is plenty.
        chunk_size = min(size, lines * 512)
        result_lines: list[str] = []
        with LOG_PATH.open("rb") as fh:
            fh.seek(max(0, size - chunk_size))
            if fh.tell() != 0:
                fh.readline()  # discard partial first line
            raw = fh.read()
        for line in raw.decode("utf-8", errors="replace").splitlines():
            result_lines.append(line)
        return result_lines[-lines:]

    def send(self, command: str) -> Dict[str, str]:
        payload = (command or "").strip()
        if not payload:
            return {"status": "noop"}
        with self._lock:
            proc = self._process
        if not proc or proc.poll() is not None or not proc.stdin:
            return {"status": "stopped"}
        with self._stdin_lock:
            try:
                proc.stdin.write(payload + "\n")
                proc.stdin.flush()
            except Exception as exc:
                return {"status": "error", "message": str(exc)}
        return {"status": "sent"}

    def _log_writer(self, pipe) -> None:
        """Read subprocess output and write to log with active size-based rotation."""
        f = None
        try:
            f = LOG_PATH.open("a", encoding="utf-8", errors="replace")
            while True:
                # Each iteration is fully guarded so the thread never dies
                try:
                    line = pipe.readline()
                except Exception:
                    # Encoding errors, broken pipe, etc. — skip this line
                    continue
                if not line:
                    break
                try:
                    # Sanitize: force through utf-8 replace to strip any bad chars
                    if isinstance(line, bytes):
                        line = line.decode("utf-8", errors="replace")
                    f.write(line)
                    f.flush()
                except Exception:
                    # If write itself fails, try sanitized version
                    try:
                        safe = line.encode("utf-8", errors="replace").decode("utf-8", errors="replace")
                        f.write(safe)
                        f.flush()
                    except Exception:
                        pass
                try:
                    if f.tell() > LOG_MAX_BYTES:
                        f.close()
                        f = None
                        self._rotate_log_if_needed()
                        f = LOG_PATH.open("a", encoding="utf-8", errors="replace")
                except Exception:
                    pass
        except Exception as exc:
            try:
                logger.warning("log writer thread error: %s", exc)
            except Exception:
                pass
        finally:
            if f and not f.closed:
                try:
                    f.close()
                except Exception:
                    pass
            try:
                pipe.close()
            except Exception:
                pass

    def _rotate_log_if_needed(self) -> None:
        if not LOG_PATH.exists():
            return
        if LOG_MAX_BYTES <= 0:
            return
        try:
            size = LOG_PATH.stat().st_size
        except OSError:
            return
        if size < LOG_MAX_BYTES:
            return
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        rotated = LOG_PATH.with_name(f"console-{timestamp}.log")
        try:
            LOG_PATH.rename(rotated)
            return
        except OSError:
            pass
        # Windows fallback: rename failed because another writer holds
        # the handle (typical for the production subprocess's stdout
        # pipe).  Truncate in place to a small tail snippet so disk
        # usage actually shrinks; without this the file grew to 1.8 GB
        # while rotation kept silently no-op'ing.
        try:
            keep_bytes = max(64 * 1024, LOG_MAX_BYTES // 100)
            with LOG_PATH.open("rb") as fh:
                fh.seek(max(0, size - keep_bytes))
                tail = fh.read()
            with LOG_PATH.open("r+b") as fh:
                fh.seek(0)
                fh.truncate()
                fh.write(b"# in-place rotated %s (rename blocked)\n"
                         % time.strftime("%Y-%m-%d %H:%M:%S").encode())
                fh.write(tail)
        except OSError as exc:
            try:
                logger.warning("console.log rotation failed: %s", exc)
            except Exception:
                pass


manager = ConsoleProcessManager()
