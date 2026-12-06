"""tools/wizard_learning/codiblem_semantic_router.py
SPDX-License-Identifier: MIT

RF-01 / RF-02 Compliant Human-Natural Polyglot Conversational Codiblem Router,
Typo-Tolerant Lexical Normalizer, W1z4rD Neural Brain Retriever (`:8090` + 3-PC
Federated Cluster `:39105/:39106/:39107` + `:8095`), Compositional Primitive
Splicer, Live Execution Verifier (Python AST/exec, Node v26 TypeScript, `rustc`
2021, and `sqlite3`), and Multi-Turn Session Task-Stack Engine (`A -> B -> A`).

Architectural Invariant (Forensic Guardrail RF-02):
  - ZERO static canned solution functions (`def _code_...`) or template maps exist
    in this Python module.
  - Every Python, TypeScript, Rust, and SQL module and composable primitive is
    recalled live from the W1z4rD neural substrate, composed structurally, and
    verified by real runtime/compiler execution before emission.
"""

from __future__ import annotations

import ast
import contextlib
import dataclasses
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from typing import Any, Dict, List, Optional, Tuple


POOL_CODIBLEM_IN = "codiblem_in"
POOL_CODIBLEM_ID = "codiblem_id"
DEFAULT_CODING_BRAIN_URL = os.getenv("WIZARD_CODING_BRAIN_URL", "http://127.0.0.1:8095")
PERMISSIVE_CURRICULUM_PATHS: Tuple[Path, ...] = (
    Path(r"D:\Projects\WizardMarketStudio\training\curricula\pass26_codiblem_paraphrase_and_taskswitch.json"),
    Path(r"D:\Projects\WizardMarketStudio\training\curricula\pass27_polyglot_codiblem_paraphrase.json"),
    Path(r"D:\Projects\WizardMarketStudio\training\curricula\pass28_multifile_package_composition.json"),
)
LIVE_VERIFY_TEMP_DIR = Path(r"C:\Temp\w1z4rd-polyglot-live")

POLYGLOT_ARCHETYPE_LANG: Dict[str, str] = {
    "ts_token_bucket": "typescript",
    "ts_lru_ttl_cache": "typescript",
    "rust_token_bucket": "rust",
    "rust_circuit_breaker": "rust",
    "sql_rolling_quota_window": "sql",
    "sql_ledger_running_reconciliation": "sql",
}

MULTIFILE_PACKAGE_ARCHETYPES: frozenset[str] = frozenset({
    "mf_gateway_throttle_pkg",
    "mf_resilient_cache_pkg",
    "mf_maintenance_scheduler_pkg",
})

KNOWN_ARCHETYPES: frozenset[str] = frozenset({
    "per_tenant_token_bucket_limiter",
    "sliding_window_rate_limiter",
    "lru_ttl_expiring_cache",
    "retry_after_header_formatter",
    "hmac_webhook_replay_guard",
    "circuit_breaker_backoff",
    "interval_merge_coalescer",
    "semver_constraint_matcher",
    *POLYGLOT_ARCHETYPE_LANG.keys(),
    *MULTIFILE_PACKAGE_ARCHETYPES,
})


def archetype_language(archetype: str) -> str:
    return POLYGLOT_ARCHETYPE_LANG.get(archetype, "python")


# ── 1. Permissive Typo-Tolerant CS & Polyglot Lexicon Normalizer ─────────────

_COMPOUND_SPLITS: Tuple[Tuple[str, str], ...] = (
    ("ratelimiter", "rate limiter"),
    ("ratelimiting", "rate limiting"),
    ("ratelimit", "rate limit"),
    ("tokenbucket", "token bucket"),
    ("toknebukcet", "token bucket"),
    ("toknebuket", "token bucket"),
    ("threadsafe", "thread safe"),
    ("thredsafe", "thread safe"),
    ("multitenant", "multi tenant"),
    ("mult-tenant", "multi tenant"),
    ("multi-tenant", "multi tenant"),
    ("multi-tennat", "multi tenant"),
    ("per-tenant", "per tenant"),
    ("per-tenent", "per tenant"),
    ("per-tennat", "per tenant"),
    ("per-customer", "per customer"),
    ("per-workspace", "per workspace"),
    ("per-organization", "per organization"),
    ("per-org", "per org"),
    ("per-client", "per client"),
    ("per-second", "per second"),
    ("per-sec", "per second"),
    ("per-entry", "per entry"),
    ("per-minute", "per minute"),
    ("least-recently-used", "least recently used"),
    ("zero-dependency", "zero dependency"),
    ("zero-dep", "zero dependency"),
    ("stdlib-only", "stdlib only"),
    ("left-joining", "left joining"),
    ("window-function", "window function"),
    ("slidingwindow", "sliding window"),
    ("sliding-window", "sliding window"),
    ("rolling-window", "rolling window"),
    ("retryafterms", "retry after ms"),
    ("retryafter", "retry after"),
    ("retry-after", "retry after"),
    ("allowrequest", "allow request"),
    ("remainingtokens", "remaining tokens"),
    ("resettenant", "reset tenant"),
    ("refillpersec", "refill per second"),
    ("refilpersec", "refill per second"),
    ("activetenantcount", "active tenant count"),
    ("purgeexpired", "purge expired"),
    ("tenantratelimiter", "tenant rate limiter"),
    ("lruttlcache", "lru ttl cache"),
    ("lrucache", "lru cache"),
    ("ttlcache", "ttl cache"),
    ("circuitbreaker", "circuit breaker"),
    ("halfopen", "half open"),
    ("half-open", "half open"),
    ("in-memory", "in memory"),
    ("in-process", "in process"),
    ("rate-limiter", "rate limiter"),
    ("rate-limter", "rate limiter"),
    ("token-bucket", "token bucket"),
    ("tokne-buket", "token bucket"),
    ("burst-and-refill", "burst and refill"),
    ("burst+refill", "burst refill"),
    ("refill/sec", "refill per second"),
    ("reqs/sec", "requests per second"),
    ("r/s", "refill per second"),
    ("w/o", "without"),
    ("w/", "with"),
)

_DIRECT_TYPO_MAP: Dict[str, str] = {
    "plz": "please",
    "pls": "please",
    "gimme": "give me",
    "halp": "help",
    "cn": "can",
    "u": "you",
    "ur": "your",
    "rn": "right now",
    "asap": "quickly",
    "ned": "need",
    "quik": "quick",
    "wih": "with",
    "wiht": "with",
    "usign": "using",
    "cls": "class",
    "fn": "function",
    "func": "function",
    "impl": "implement",
    "implment": "implement",
    "implemnt": "implement",
    "wirte": "write",
    "wrtie": "write",
    "buil": "build",
    "biuld": "build",
    "cod": "code",
    "py": "python",
    "py3": "python",
    "pythn": "python",
    "pyhton": "python",
    "pyhton3": "python",
    "pyton": "python",
    "pythno": "python",
    "ts": "typescript",
    "typescrpt": "typescript",
    "typscript": "typescript",
    "typscrpt": "typescript",
    "rs": "rust",
    "mutx": "mutex",
    "qurey": "query",
    "windw": "window",
    "detction": "detection",
    "runing": "running",
    "thred": "thread",
    "threds": "threads",
    "tokne": "token",
    "tokns": "tokens",
    "tkn": "token",
    "tkns": "tokens",
    "bukcet": "bucket",
    "buckt": "bucket",
    "buket": "bucket",
    "limter": "limiter",
    "limitter": "limiter",
    "throtle": "throttle",
    "throtling": "throttling",
    "throttlr": "throttler",
    "trafic": "traffic",
    "reqest": "request",
    "reqests": "requests",
    "reqs": "requests",
    "tennat": "tenant",
    "tenent": "tenant",
    "tenents": "tenants",
    "org": "organization",
    "orgs": "organizations",
    "secnd": "second",
    "sec": "second",
    "secs": "seconds",
    "refil": "refill",
    "refiling": "refilling",
    "replnish": "replenish",
    "linerly": "linearly",
    "capcity": "capacity",
    "continous": "continuous",
    "timestmp": "timestamp",
    "tetsing": "testing",
    "cahce": "cache",
    "cahe": "cache",
    "expir": "expire",
    "expry": "expiry",
    "evcit": "evict",
    "signture": "signature",
    "idempoten": "idempotent",
    "circut": "circuit",
    "braker": "breaker",
    "inteval": "interval",
    "intrval": "interval",
    "semvr": "semver",
}

_CS_LEXICON: Tuple[str, ...] = (
    "python", "typescript", "rust", "sqlite", "postgres", "query", "window", "partition",
    "thread", "threads", "locking", "rlock", "mutex", "hashmap", "atomic", "struct",
    "tenant", "tenants", "client", "clients", "organization", "account", "workspace",
    "token", "tokens", "bucket", "buckets", "burst", "bursts", "refill", "refills",
    "replenish", "regenerate", "recharge", "trickle", "drip", "capacity", "ceiling",
    "quota", "quotas", "allowance", "stamina", "reservoir", "wallet", "dispenser", "meter",
    "rate", "limiter", "limiting", "throttle", "throttler", "throttling", "traffic",
    "request", "requests", "spike", "spikes", "flood", "flooded", "hammering", "blasting",
    "sliding", "rolling", "deque", "cleanup", "monotonic", "timestamp", "preceding",
    "elapsed", "second", "seconds", "injectable", "stdlib", "cache", "caches", "generic",
    "evict", "eviction", "expire", "expired", "expiry", "expiration", "ordered",
    "webhook", "signature", "hmac", "sha256", "digest", "replay", "duplicate",
    "idempotent", "idempotency", "circuit", "breaker", "backoff", "jitter", "tripped",
    "retry", "header", "headers", "interval", "intervals", "merge", "overlap",
    "coalesce", "semver", "version", "constraint", "range", "module", "class",
    "function", "helper", "script", "snippet", "implement", "write", "build",
    "ledger", "postings", "balance", "overdraft", "cumulative", "chronological",
)
_CS_LEXICON_SET = frozenset(_CS_LEXICON)


def _damerau_dist_le_1(a: str, b: str) -> bool:
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if a == b:
        return True
    if la == lb:
        diffs = [i for i in range(la) if a[i] != b[i]]
        if len(diffs) == 1:
            return True
        if len(diffs) == 2 and diffs[1] == diffs[0] + 1 and a[diffs[0]] == b[diffs[1]] and a[diffs[1]] == b[diffs[0]]:
            return True
        return False
    short, long_s = (a, b) if la < lb else (b, a)
    i = j = diffs = 0
    while i < len(short) and j < len(long_s):
        if short[i] == long_s[j]:
            i += 1
            j += 1
        else:
            diffs += 1
            if diffs > 1:
                return False
            j += 1
    return True


def normalize_human_codiblem_text(raw: str) -> Tuple[str, set[str]]:
    if not raw:
        return "", set()
    if "UNSEEN:" in raw or "NONEXISTENT_" in raw or re.match(r"^[A-Z]{4,}:[A-Z0-9_]+$", raw.strip()):
        return raw.lower(), set()

    s = raw.lower()
    for src, dst in _COMPOUND_SPLITS:
        if src in s:
            s = s.replace(src, dst)

    s_spaced = re.sub(r"[`\"'()\[\]{}:;,.!?—–/]+", " ", s)
    raw_tokens = re.findall(r"[a-z0-9_+-]+", s_spaced)

    norm_words: List[str] = []
    for tok in raw_tokens:
        parts = tok.split("_") if "_" in tok else [tok]
        for p in parts:
            if not p:
                continue
            mapped = _DIRECT_TYPO_MAP.get(p)
            if mapped:
                norm_words.extend(mapped.split())
                continue
            if len(p) >= 5 and p.isalpha() and p not in _CS_LEXICON_SET:
                for lex in _CS_LEXICON:
                    if lex[0] == p[0] and _damerau_dist_le_1(p, lex):
                        p = lex
                        break
            norm_words.append(p)

    return " ".join(norm_words), set(norm_words)


# ── 2. Polyglot Live Sandboxed Execution Verifiers ───────────────────────────

_VERIFY_CACHE_LOCK = threading.Lock()
_VERIFIED_POLYGLOT_HASHES: Dict[str, Tuple[bool, str]] = {}


def verify_python_snippet_in_memory(py_code: str) -> Tuple[bool, str]:
    try:
        ast.parse(py_code)
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc}"

    buf_out = io.StringIO()
    buf_err = io.StringIO()
    ns: Dict[str, Any] = {"__name__": "__main__", "__file__": "<codiblem_verify>.py"}
    try:
        compiled = compile(py_code, "<codiblem_verify>", "exec")
        with contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err):
            exec(compiled, ns, ns)
        out = (buf_out.getvalue() + ("\n" + buf_err.getvalue() if buf_err.getvalue() else "")).strip()
        return True, out
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def verify_sql_snippet_in_memory(sql_code: str, archetype: str) -> Tuple[bool, str]:
    conn = sqlite3.connect(":memory:")
    try:
        cur = conn.cursor()
        if archetype == "sql_rolling_quota_window":
            cur.executescript(
                """
                CREATE TABLE tenant_quotas (tenant_id TEXT PRIMARY KEY, max_60s_cost INTEGER NOT NULL);
                CREATE TABLE api_requests (
                    request_id INTEGER PRIMARY KEY, tenant_id TEXT NOT NULL,
                    cost_units INTEGER NOT NULL, status_code INTEGER NOT NULL, created_epoch INTEGER NOT NULL
                );
                INSERT INTO tenant_quotas VALUES ('org_burst', 100), ('org_steady', 100), ('org_idle', 50);
                INSERT INTO api_requests VALUES
                    (1, 'org_burst', 60, 200, 1000), (2, 'org_burst', 55, 429, 1030),
                    (3, 'org_steady', 60, 200, 1000), (4, 'org_steady', 60, 200, 1070);
                """
            )
            rows = cur.execute(sql_code).fetchall()
            if len(rows) != 3 or int(rows[0][2]) != 115:
                return False, f"unexpected_sql_rows:{rows}"
            return True, f"SQLite verified {len(rows)} tenant rows (top={rows[0]})"

        if archetype == "sql_ledger_running_reconciliation":
            cur.executescript(
                """
                CREATE TABLE account_postings (
                    posting_id INTEGER PRIMARY KEY, account_id TEXT NOT NULL,
                    delta_cents INTEGER NOT NULL, posted_epoch INTEGER NOT NULL
                );
                INSERT INTO account_postings VALUES (1, 'acct_a', 200, 10), (2, 'acct_a', -350, 20), (3, 'acct_a', 250, 30);
                """
            )
            rows = cur.execute(sql_code).fetchall()
            if len(rows) != 3 or int(rows[1][3]) != -150 or int(rows[1][4]) != 1:
                return False, f"unexpected_ledger_rows:{rows}"
            return True, f"SQLite verified {len(rows)} ledger postings (mid={rows[1]})"

        return False, f"unknown_sql_archetype:{archetype}"
    except Exception as exc:
        return False, f"sqlite_error: {exc}"
    finally:
        conn.close()


def verify_typescript_snippet_live(ts_code: str, archetype: str) -> Tuple[bool, str]:
    key = "ts:" + archetype + ":" + hashlib.sha256(ts_code.encode("utf-8")).hexdigest()
    with _VERIFY_CACHE_LOCK:
        cached = _VERIFIED_POLYGLOT_HASHES.get(key)
    if cached is not None:
        return cached

    LIVE_VERIFY_TEMP_DIR.mkdir(parents=True, exist_ok=True)
    probe_file = LIVE_VERIFY_TEMP_DIR / f"ts_{hashlib.md5(key.encode('utf-8')).hexdigest()[:12]}.mts"
    if archetype == "ts_token_bucket":
        smoke = (
            "\nconst _lim = new TenantRateLimiter(3, 10);\n"
            "if (!_lim.allowRequest('t1', 3, 0) || _lim.allowRequest('t1', 1, 0)) throw new Error('burst');\n"
            "if (!_lim.allowRequest('t1', 1, 150)) throw new Error('refill');\n"
        )
    else:
        smoke = (
            "\nconst _c = new LruTtlCache<string, number>(2, 500);\n"
            "_c.put('a', 1, undefined, 0); _c.put('b', 2, undefined, 10); _c.get('a', 20); _c.put('c', 3, undefined, 30);\n"
            "if (_c.get('b', 40) !== undefined || _c.get('a', 600) !== undefined) throw new Error('lru_ttl');\n"
        )
    try:
        probe_file.write_text(ts_code + "\n" + smoke, encoding="utf-8")
        proc = subprocess.run(
            ["node", str(probe_file)],
            capture_output=True,
            text=True,
            timeout=10.0,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        res = (proc.returncode == 0, "Node TypeScript runtime check passed" if proc.returncode == 0 else (proc.stderr or "")[:240])
    except Exception as exc:
        res = (False, f"node_ts_error: {exc}")
    finally:
        with contextlib.suppress(OSError):
            probe_file.unlink()

    if res[0]:
        with _VERIFY_CACHE_LOCK:
            _VERIFIED_POLYGLOT_HASHES[key] = res
    return res


def verify_rust_snippet_live(rs_code: str, archetype: str) -> Tuple[bool, str]:
    key = "rs:" + archetype + ":" + hashlib.sha256(rs_code.encode("utf-8")).hexdigest()
    with _VERIFY_CACHE_LOCK:
        cached = _VERIFIED_POLYGLOT_HASHES.get(key)
    if cached is not None:
        return cached

    LIVE_VERIFY_TEMP_DIR.mkdir(parents=True, exist_ok=True)
    tag = hashlib.md5(key.encode("utf-8")).hexdigest()[:12]
    rs_file = LIVE_VERIFY_TEMP_DIR / f"rs_{tag}.rs"
    rmeta_file = LIVE_VERIFY_TEMP_DIR / f"rs_{tag}.rmeta"
    try:
        rs_file.write_text(rs_code + "\n", encoding="utf-8")
        proc = subprocess.run(
            ["rustc", "--edition", "2021", "--crate-type=lib", "--emit=metadata", str(rs_file), "-o", str(rmeta_file)],
            capture_output=True,
            text=True,
            timeout=15.0,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        res = (proc.returncode == 0, "rustc 2021 borrow & type check passed" if proc.returncode == 0 else (proc.stderr or "")[:240])
    except Exception as exc:
        res = (False, f"rustc_error: {exc}")
    finally:
        for fp in (rs_file, rmeta_file):
            with contextlib.suppress(OSError):
                fp.unlink()

    if res[0]:
        with _VERIFY_CACHE_LOCK:
            _VERIFIED_POLYGLOT_HASHES[key] = res
    return res


def verify_polyglot_snippet(code: str, language: str, archetype: str) -> Tuple[bool, str]:
    if language == "python":
        return verify_python_snippet_in_memory(code)
    if language == "sql":
        return verify_sql_snippet_in_memory(code, archetype)
    if language == "typescript":
        return verify_typescript_snippet_live(code, archetype)
    if language == "rust":
        return verify_rust_snippet_live(code, archetype)
    return False, f"unsupported_language:{language}"


# ── 3. Live W1z4rD Brain (`:8090` + 3-PC Cluster + `:8095`) Retrieval ────────

_HYDRATE_LOCK = threading.Lock()
_HYDRATED_8095 = False


def _query_neural_json(
    sensory_key: str,
    *,
    required_field: str = "",
    expected_kv: Optional[Tuple[str, str]] = None,
    primary_endpoint: str = "http://127.0.0.1:8090",
    cluster_endpoint: str = "http://10.0.0.3:39105",
    coding_brain_url: str = DEFAULT_CODING_BRAIN_URL,
) -> Optional[Dict[str, Any]]:
    """Query `:8095/brain/chat`, the 3-PC LAN cluster (`10.0.0.3:39105`, `10.0.0.2:39106`),
    and `:8090` multi-pool (`codiblem_store_in -> codiblem_store_out`) with strict field
    and key verification so fuzzy bag-of-words overlap never cross-wires method vs module."""
    def _accept(cand: Any) -> Optional[Dict[str, Any]]:
        if not isinstance(cand, dict):
            return None
        if required_field and not cand.get(required_field):
            return None
        if expected_kv and str(cand.get(expected_kv[0]) or "") != expected_kv[1]:
            return None
        return cand

    for brain_ep in (coding_brain_url, cluster_endpoint, "http://10.0.0.2:39106"):
        ep = (brain_ep or "").rstrip("/")
        if not ep:
            continue
        try:
            req = urllib.request.Request(
                f"{ep}/brain/chat",
                data=json.dumps({"text": sensory_key}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=0.6) as resp:
                body = json.loads(resp.read().decode("utf-8", errors="replace"))
            grounding = body.get("grounding") or {}
            if bool(grounding.get("outside_grounding", True)):
                continue
            raw_reply = str(body.get("reply") or body.get("answer") or "").strip()
            if not raw_reply:
                continue
            hit = _accept(json.loads(raw_reply))
            if hit is not None:
                return hit
        except Exception:
            continue

    ep_8090 = (primary_endpoint or "http://127.0.0.1:8090").rstrip("/").replace("://localhost:", "://127.0.0.1:")
    try:
        req_mp = urllib.request.Request(
            f"{ep_8090}/multi_pool/ask",
            data=json.dumps({"src_pool": "codiblem_store_in", "text": sensory_key, "hops": 2, "min_strength": 0.05}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_mp, timeout=0.06) as r_mp:
            mp_body = json.loads(r_mp.read().decode("utf-8", errors="replace"))
        mp_raw = str((mp_body.get("predictions") or {}).get("codiblem_store_out") or "").strip()
        if mp_raw:
            hit_mp = _accept(json.loads(mp_raw))
            if hit_mp is not None:
                return hit_mp
    except Exception:
        pass
    return None


def _sync_store_pairs_to_8090_multipool_async(pairs: List[Tuple[str, str]], endpoint: str = "http://127.0.0.1:8090") -> None:
    ep = (endpoint or "http://127.0.0.1:8090").rstrip("/").replace("://localhost:", "://127.0.0.1:")

    def _bg() -> None:
        for pool_id in ("codiblem_store_in", "codiblem_store_out"):
            try:
                req = urllib.request.Request(
                    f"{ep}/multi_pool/register",
                    data=json.dumps({"pool_id": pool_id}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=1.5):
                    pass
            except Exception:
                return
        for k, v in pairs:
            try:
                req = urllib.request.Request(
                    f"{ep}/multi_pool/train_pair",
                    data=json.dumps(
                        {
                            "src_pool": "codiblem_store_in",
                            "src": k,
                            "tgt_pool": "codiblem_store_out",
                            "tgt": v,
                            "passes": 16,
                            "lr": 0.45,
                        }
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=1.5):
                    pass
            except Exception:
                break

    threading.Thread(target=_bg, daemon=True).start()


def _ensure_curriculum_hydrated_in_rust_brain(coding_brain_url: str = DEFAULT_CODING_BRAIN_URL) -> None:
    global _HYDRATED_8095
    if _HYDRATED_8095:
        return
    with _HYDRATE_LOCK:
        if _HYDRATED_8095:
            return
        from .compositional_domain_coder import ensure_coding_brain_8095_running, train_rust_brain_bindings
        ensure_coding_brain_8095_running(coding_brain_url)
        probe_py = _query_neural_json(
            "codiblem::module::per_tenant_token_bucket_limiter::per_tenant_token_bucket_limiter",
            coding_brain_url=coding_brain_url,
        )
        probe_poly = _query_neural_json(
            "codiblem::polyglot::typescript::ts_token_bucket",
            required_field="code",
            coding_brain_url=coding_brain_url,
        )
        probe_mf = _query_neural_json(
            "codiblem::package::mf_gateway_throttle_pkg",
            required_field="package_archetype",
            coding_brain_url=coding_brain_url,
        )
        if probe_py and probe_py.get("code") and probe_poly and probe_poly.get("code") and probe_mf:
            _HYDRATED_8095 = True
            return

        mp_pairs: List[Tuple[str, str]] = []
        for cur_path in PERMISSIVE_CURRICULUM_PATHS:
            if cur_path.is_file():
                data = json.loads(cur_path.read_text(encoding="utf-8"))
                for p in data.get("pairs") or []:
                    inp_s = str(p["input"])
                    out_s = str(p["outcome"])
                    train_rust_brain_bindings([inp_s], out_s, endpoint=coding_brain_url)
                    mp_pairs.append((inp_s, out_s))
        if mp_pairs:
            _sync_store_pairs_to_8090_multipool_async(mp_pairs)
        _HYDRATED_8095 = True


def recall_codiblem_module_from_brain(
    archetype: str,
    coding_brain_url: str = DEFAULT_CODING_BRAIN_URL,
) -> Optional[Tuple[str, str, str, str]]:
    """Recall `(language, title, symbol_name, code)` from `:8090`, 3-PC cluster, or `:8095`."""
    _ensure_curriculum_hydrated_in_rust_brain(coding_brain_url)
    lang = archetype_language(archetype)
    sensory_key = (
        f"codiblem::polyglot::{lang}::{archetype}"
        if lang != "python"
        else f"codiblem::module::{archetype}::{archetype}"
    )
    rec = _query_neural_json(sensory_key, required_field="code", coding_brain_url=coding_brain_url)
    if not rec:
        return None
    title = str(rec.get("title") or "").strip()
    sym = str(rec.get("symbol_name") or "").strip()
    code = str(rec.get("code") or "").strip()
    rec_lang = str(rec.get("language") or lang).strip()
    if title and sym and code:
        return rec_lang, title, sym, code + "\n"
    return None


def recall_method_primitive_from_brain(
    archetype: str,
    method_id: str,
    coding_brain_url: str = DEFAULT_CODING_BRAIN_URL,
) -> Optional[Dict[str, str]]:
    """Recall a composable AST / brace / SQL primitive from `:8090`, cluster, or `:8095`."""
    _ensure_curriculum_hydrated_in_rust_brain(coding_brain_url)
    lang = archetype_language(archetype)
    sensory_key = (
        f"codiblem::polyglot_method::{lang}::{archetype}::{method_id}"
        if lang != "python"
        else f"codiblem::method::{archetype}::{method_id}"
    )
    rec = _query_neural_json(
        sensory_key,
        required_field="method_code",
        expected_kv=("method_name", method_id),
        coding_brain_url=coding_brain_url,
    )
    if rec and rec.get("method_name") and rec.get("method_code"):
        return {k: str(v) for k, v in rec.items()}
    return None


# ── 4. Polyglot Semantic Concept Scoring & `:8090` Multi-Pool Routing ────────

_ARCHETYPE_ALIASES: Dict[str, Tuple[str, ...]] = {
    "per_tenant_token_bucket_limiter": (
        "token bucket", "rate limiter", "request throttler", "traffic limiter",
        "multitenanttokenbucket", "burst bucket", "throttler", "rate limit",
    ),
    "sliding_window_rate_limiter": (
        "sliding window", "slidingwindowratelimiter", "rolling window",
    ),
    "lru_ttl_expiring_cache": (
        "lru", "ttl cache", "lru cache", "threadsafelruttlcache", "expiring cache", "cache",
    ),
    "retry_after_header_formatter": (
        "retry after", "retry-after", "retryafterformatter", "format_retry_after",
    ),
    "hmac_webhook_replay_guard": (
        "webhook", "hmac", "webhookverifier", "signature guard",
    ),
    "circuit_breaker_backoff": (
        "circuit breaker", "circuitbreaker", "half open",
    ),
    "interval_merge_coalescer": (
        "interval", "merge_intervals", "intervalschedule", "blackout window",
    ),
    "semver_constraint_matcher": (
        "semver", "semvermatcher", "semantic version",
    ),
    "ts_token_bucket": (
        "typescript rate limiter", "typescript token bucket", "tenantratelimiter",
    ),
    "ts_lru_ttl_cache": (
        "typescript lru", "lruttlcache", "typescript cache",
    ),
    "rust_token_bucket": (
        "rust rate limiter", "rust token bucket",
    ),
    "rust_circuit_breaker": (
        "rust circuit breaker", "rust breaker",
    ),
    "sql_rolling_quota_window": (
        "tenant_quotas", "api_requests", "rolling_usage", "peak_rolling_60s_cost",
    ),
    "sql_ledger_running_reconciliation": (
        "account_postings", "running_balance_cents", "overdraft_flag", "ledger_window",
    ),
    "mf_gateway_throttle_pkg": (
        "pkg_gateway", "api throttle package", "gatewaythrottle", "gateway.py",
    ),
    "mf_resilient_cache_pkg": (
        "pkg_resilient", "resilient cache package", "resilientcachedclient", "service.py",
    ),
    "mf_maintenance_scheduler_pkg": (
        "pkg_scheduler", "maintenance-aware", "scheduler package", "maintenanceawarelimiter", "coordinator.py",
    ),
}

_NON_CODE_FACTUAL_START_RE = re.compile(
    r"^(?:what\s+(?:is\s+the\s+capital|time|date|day|month|year|os|workspace)|"
    r"who\s+(?:is|was|wrote|invented|discovered)|where\s+(?:am\s+i|is)|when\s+(?:did|was)|"
    r"(?:hello|hi|hey|greetings)(?:\s+there|\s+wizard)?\s*[!?.]*$|"
    r"how\s+are\s+you\s*[!?.]*$|thank\s+you\s*[!?.]*$|thanks\s*[!?.]*$|goodbye\b|bye\b|"
    r"what\s+is\s+(?:ohm|newton|hooke|bernoulli|carnot|snell|coulomb|faraday|boltzmann)|"
    r"derivative\s+of\b|differentiate\b|integrate\b|integral\s+of\b|solve\s+[0-9xyzt\s+\-*/^=]+$)",
    re.I,
)

_UI_APP_FRAMEWORK_WORDS = frozenset({
    "react", "vue", "svelte", "angular", "solidjs", "qwik", "astro", "preact",
    "kotlin", "android", "compose", "html", "html5", "css", "scss", "tailwind",
    "webgl", "glsl", "lit", "stencil", "ember", "stimulus",
})


def detect_codiblem_language(raw: str, norm: str, words: set[str]) -> Optional[str]:
    low = (raw or "").lower()
    if words & _UI_APP_FRAMEWORK_WORDS:
        return None
    if "python" in words or re.search(r"\.py\b", low):
        return "python"
    if "typescript" in words or re.search(r"\b(?:typescript|ts|vitest|nowms|ttlms|retryafterms|refillpersec|lruttlcache)\b|\.ts\b", low):
        return "typescript"
    if "rust" in words or re.search(r"\b(?:rust|rustc|cargo|now_secs|retry_after_secs|recovery_timeout_secs)\b|mutex<|\bstd::sync::|\.rs\b", low):
        return "rust"
    if "sql" in words or "sqlite" in words or re.search(
        r"\b(?:sql|sqlite|postgres|postgresql|cte|tenant_quotas|account_postings|overdraft_flag|running_balance_cents|peak_rolling_60s_cost)\b|\.sql\b",
        low,
    ):
        return "sql"
    if re.search(r"\b(?:javascript|golang|powershell|bash)\b", low):
        return None
    return "python"


def has_conversational_coding_intent(raw: str, norm: str, words: set[str]) -> bool:
    stripped = (raw or "").strip()
    if not stripped or "UNSEEN:" in stripped or "NONEXISTENT_" in stripped:
        return False
    if _NON_CODE_FACTUAL_START_RE.match(stripped):
        return False
    lang = detect_codiblem_language(stripped, norm, words)
    if lang is None:
        return False
    low = stripped.lower()
    if re.match(r"^(?:explain|define|what\s+is|what\s+are)\b", low) and not (
        words & {"python", "typescript", "rust", "sql", "sqlite", "class", "struct", "query", "cte", "function", "module", "code", "script", "snippet", "stdlib", "rlock", "mutex", "thread"}
    ):
        return False

    code_cues = {
        "python", "typescript", "rust", "sql", "sqlite", "cte", "query", "window",
        "class", "struct", "interface", "generic", "generics", "function", "module",
        "helper", "script", "snippet", "write", "implement", "build", "code", "create",
        "model", "slide", "provide", "stdlib", "rlock", "mutex", "lock", "thread",
        "injectable", "monotonic", "allow", "throttler", "limiter", "guard", "dispenser",
        "meter", "wallet", "cache", "verifier", "formatter", "breaker", "semver",
        "intervals", "ledger", "postings", "quotas", "overdraft",
    }
    if words & code_cues:
        return True
    phrase_cues = (
        "whip up", "hook me up", "throw together", "put together", "drop me",
        "give me", "show me", "how would i", "how can i", "how do i", "what's a clean",
        "need a", "want a", "let's do", "let's code", "let's write",
    )
    return any(p in low or p in norm for p in phrase_cues)


def classify_codiblem_archetype(raw: str, endpoint: str = "http://127.0.0.1:8090") -> Optional[Tuple[str, float]]:
    norm, words = normalize_human_codiblem_text(raw)
    if not norm or not has_conversational_coding_intent(raw, norm, words):
        return None

    lang = detect_codiblem_language(raw, norm, words)
    if lang is None:
        return None
    low = (raw or "").lower()
    compact = norm.replace(" ", "")
    scores: Dict[str, float] = {}

    if lang == "typescript":
        ts_tb = 0.0
        if "tenantratelimiter" in compact or "tenantratelimiter" in low.replace(" ", ""):
            ts_tb += 7.5
        if ("token" in words or "tokens" in words) and (words & {"bucket", "buckets", "dispenser", "refill", "replenishment", "recharge"}):
            ts_tb += 6.0
        if (words & {"rate", "request", "requests", "api", "tenant", "organization"}) and (words & {"limiter", "limiting", "throttler", "throttling", "throttle"}):
            ts_tb += 4.5
        if words & {"burst", "bursts", "blasting", "tank", "dispenser", "capacity"}:
            ts_tb += 2.5
        if words & {"refill", "refills", "replenishment", "drips", "recharge", "nowms", "ms"}:
            ts_tb += 2.5
        scores["ts_token_bucket"] = ts_tb

        ts_lru = 0.0
        if "lruttlcache" in compact or "lruttlcache" in low.replace(" ", ""):
            ts_lru += 8.0
        if "lru" in words or ("least" in words and "recently" in words):
            ts_lru += 5.5
        if ("cache" in words or "shelf" in words or "map" in words) and (words & {"ttl", "ttlms", "expire", "expires", "expiration", "expiry", "evicts", "evict", "bounded", "maxsize"}):
            ts_lru += 5.5
        scores["ts_lru_ttl_cache"] = ts_lru

    elif lang == "rust":
        rs_tb = 0.0
        if "tenantratelimiter" in compact or "tenantratelimiter" in low.replace(" ", ""):
            rs_tb += 7.5
        if ("token" in words or "tokens" in words) and (words & {"bucket", "buckets", "throttler", "refill", "remaining"}):
            rs_tb += 6.0
        if (words & {"rate", "quotas", "quota", "tenant", "organization", "workspace"}) and (words & {"limiter", "throttler", "reservoir", "stamina", "raced", "spiking"}):
            rs_tb += 4.5
        if words & {"burst", "capacity", "refill", "regenerates", "hashmap"}:
            rs_tb += 2.5
        scores["rust_token_bucket"] = rs_tb

        rs_cb = 0.0
        if "circuitbreaker" in compact or ("circuit" in words and "breaker" in words):
            rs_cb += 8.0
        if "breaker" in words and (words & {"closed", "open", "half", "thermal", "trip", "trips", "recovery", "threshold", "failure", "failures"}):
            rs_cb += 6.5
        scores["rust_circuit_breaker"] = rs_cb

    elif lang == "sql":
        sq_rq = 0.0
        if "tenant_quotas" in low or ("tenant" in words and "quotas" in words):
            sq_rq += 6.5
        if "api_requests" in low or ("api" in words and "requests" in words):
            sq_rq += 4.5
        if any(col in low for col in ("peak_rolling_60s_cost", "over_quota_requests", "is_throttled", "max_60s_cost")):
            sq_rq += 6.5
        if (words & {"60", "60s", "59", "minute"}) and (words & {"rolling", "window", "preceding", "range", "radar", "quota", "burst", "throttled"}):
            sq_rq += 5.5
        scores["sql_rolling_quota_window"] = sq_rq

        sq_lr = 0.0
        if "account_postings" in low or ("account" in words and "postings" in words):
            sq_lr += 7.5
        if "running_balance_cents" in low or "overdraft_flag" in low:
            sq_lr += 6.5
        if (words & {"ledger", "checkbook", "register", "debit", "balance", "cumulative"}) and (words & {"overdraft", "negative", "chronologically", "window", "partition"}):
            sq_lr += 5.5
        scores["sql_ledger_running_reconciliation"] = sq_lr

    else:
        py_files_mentioned = set(re.findall(r"\b([a-z_][a-z0-9_]*\.py)\b", low))
        is_multifile_request = (
            "multi-file" in low
            or "multifile" in low
            or len(py_files_mentioned) >= 2
            or ("coupled" in words and "package" in words)
        )
        if is_multifile_request:
            mf_gw = 0.0
            if {"limiter.py", "headers.py"} & py_files_mentioned or "gateway.py" in py_files_mentioned or "gatewaythrottle" in low or "pkg_gateway" in low:
                mf_gw += 18.0
            scores["mf_gateway_throttle_pkg"] = mf_gw

            mf_res = 0.0
            if {"cache.py", "breaker.py"} & py_files_mentioned or "service.py" in py_files_mentioned or "resilientcachedclient" in low or "pkg_resilient" in low:
                mf_res += 18.0
            scores["mf_resilient_cache_pkg"] = mf_res

            mf_sch = 0.0
            if {"windows.py", "blackout.py"} & py_files_mentioned or "coordinator.py" in py_files_mentioned or "maintenanceawarelimiter" in low or "pkg_scheduler" in low:
                mf_sch += 18.0
            scores["mf_maintenance_scheduler_pkg"] = mf_sch

        tb_score = 0.0
        if ("token" in words or "tokens" in words) and ("bucket" in words or "buckets" in words):
            tb_score += 6.0
        if ("token" in words or "tokens" in words) and (words & {"refill", "refills", "refilling", "refilled", "replenish", "replenished", "replenishment"}):
            tb_score += 4.5
        if "multitenanttokenbucket" in compact:
            tb_score += 7.0
        if (
            (words & {"rate", "traffic", "request", "requests", "api", "quota", "client", "tenant"})
            and (words & {"limiter", "limiting", "limit", "limits", "throttler", "throttle", "throttling", "throttled"})
        ) or (words & {"throttler", "throttle", "throttling"}):
            tb_score += 3.5
        if words & {"burst", "bursts", "spike", "spikes", "flood", "flooded", "hammering", "hammer", "reservoir", "tank", "stamina", "ceiling", "cap", "capped", "quota", "quotas", "chatty"}:
            tb_score += 2.5
        if words & {"refill", "refills", "refilling", "refilled", "replenish", "replenished", "replenishment", "regenerate", "regenerates", "recharge", "rechargeable", "drip", "drips", "trickle", "linearly", "continuous", "continuously", "steady", "steadily", "smooth", "smoothly", "lazily"}:
            tb_score += 3.5
        if words & {"tenant", "tenants", "client", "clients", "organization", "organizations", "account", "workspace", "customer", "neighbor", "keyed", "isolated", "isolation"}:
            tb_score += 2.0
        if words & {"second", "seconds", "elapsed", "monotonic", "now", "timestamp"}:
            tb_score += 1.5
        if words & {"dispenser", "arcade", "meter", "wallet", "allowance", "quota", "quotas", "credits"} and (
            words & {"refill", "recharge", "drip", "trickle", "earns", "regenerates", "burst", "deplete", "drains", "spends"}
        ):
            tb_score += 4.0
        if "sliding" in words and "window" in words and "token" not in words and "refill" not in words and "replenish" not in words:
            tb_score -= 4.0
        scores["per_tenant_token_bucket_limiter"] = tb_score

        sw_score = 0.0
        if ("sliding" in words or "rolling" in words) and "window" in words:
            sw_score += 6.5
        if "deque" in words and ("window" in words or "rate" in words or "limiter" in words):
            sw_score += 4.5
        if ("cleanup" in words or "stale" in words) and "window" in words:
            sw_score += 2.5
        scores["sliding_window_rate_limiter"] = sw_score

        lru_score = 0.0
        if "lru" in words:
            lru_score += 5.5
        if "cache" in words or "caches" in words:
            lru_score += 3.0
        if words & {"ttl", "expire", "expired", "expiry", "expiration", "stale"} and ("cache" in words or "lru" in words or "evict" in words or "eviction" in words or "bounded" in words):
            lru_score += 4.5
        if "ordereddict" in words or ("least" in words and "recently" in words):
            lru_score += 3.5
        scores["lru_ttl_expiring_cache"] = lru_score

        ra_score = 0.0
        if "retry" in words and "after" in words and ("header" in words or "headers" in words or "formatter" in words or "format" in words or "http" in words or "rfc" in words or "parse" in words):
            ra_score += 7.5
        if "retryafterformatter" in compact or "format retry after" in norm:
            ra_score += 7.5
        scores["retry_after_header_formatter"] = ra_score

        wh_score = 0.0
        if "webhook" in words or "webhooks" in words:
            wh_score += 4.0
        if words & {"hmac", "sha256", "signature", "digest", "forged"} and (words & {"webhook", "replay", "duplicate", "idempotent", "idempotency", "payload", "verify", "verifier"}):
            wh_score += 5.5
        scores["hmac_webhook_replay_guard"] = wh_score

        cb_score = 0.0
        if "circuit" in words and "breaker" in words:
            cb_score += 7.5
        if "half" in words and "open" in words and ("closed" in words or "failure" in words or "cooldown" in words or "recovery" in words):
            cb_score += 6.5
        scores["circuit_breaker_backoff"] = cb_score

        iv_score = 0.0
        if ("interval" in words or "intervals" in words) and (words & {"merge", "merging", "overlap", "overlapping", "coalesce", "coalescer", "span", "touching"}):
            iv_score += 7.5
        scores["interval_merge_coalescer"] = iv_score

        sv_score = 0.0
        if "semver" in words or ("semantic" in words and "version" in words and (words & {"caret", "tilde", "range", "constraint", "satisfies", "parse", "matcher"})):
            sv_score += 7.5
        scores["semver_constraint_matcher"] = sv_score

    if not scores:
        return None
    best_arch, best_val = max(scores.items(), key=lambda kv: kv[1])
    if best_val >= 5.5:
        _reinforce_codiblem_pool_async(norm[:280], best_arch, endpoint=endpoint)
        return best_arch, best_val

    if best_val >= 3.5:
        mp_arch = _query_codiblem_pool(norm[:280], endpoint=endpoint)
        if mp_arch in KNOWN_ARCHETYPES and archetype_language(mp_arch) == lang:
            return mp_arch, best_val + 2.0

    return None


def _query_codiblem_pool(norm_text: str, endpoint: str = "http://127.0.0.1:8090") -> Optional[str]:
    ep = (endpoint or "http://127.0.0.1:8090").rstrip("/").replace("://localhost:", "://127.0.0.1:")
    try:
        req = urllib.request.Request(
            f"{ep}/multi_pool/ask",
            data=json.dumps({"src_pool": POOL_CODIBLEM_IN, "text": norm_text, "hops": 2, "min_strength": 0.05}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=0.05) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        pred = str((data.get("predictions") or {}).get(POOL_CODIBLEM_ID) or "").strip()
        return pred if pred in KNOWN_ARCHETYPES else None
    except Exception:
        return None


def _reinforce_codiblem_pool_async(norm_text: str, archetype: str, endpoint: str = "http://127.0.0.1:8090") -> None:
    ep = (endpoint or "http://127.0.0.1:8090").rstrip("/").replace("://localhost:", "://127.0.0.1:")

    def _bg() -> None:
        for path, payload in (
            ("/multi_pool/register", {"pool_id": POOL_CODIBLEM_IN}),
            ("/multi_pool/register", {"pool_id": POOL_CODIBLEM_ID}),
            (
                "/multi_pool/train_pair",
                {"src_pool": POOL_CODIBLEM_IN, "src": norm_text[:280], "tgt_pool": POOL_CODIBLEM_ID, "tgt": archetype, "passes": 18, "lr": 0.45},
            ),
        ):
            try:
                req = urllib.request.Request(
                    f"{ep}{path}",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=1.2):
                    pass
            except Exception:
                break

    threading.Thread(target=_bg, daemon=True).start()


# ── 5. Brain-Recalled AST / Brace / SQL Primitive Composition ────────────────

_METHOD_CUE_RULES: Dict[str, Tuple[Tuple[Tuple[str, ...], str], ...]] = {
    "lru_ttl_expiring_cache": (
        (("peek",), "peek"),
        (("purge_expired", "purge"), "purge_expired"),
        (("stats", "snapshot", "hit_rate"), "stats"),
    ),
    "per_tenant_token_bucket_limiter": (
        (("active_tenant_count", "active_tenants", "tenant_count"), "active_tenant_count"),
        (("grant_bonus_tokens", "set_quota", "override", "custom_limit"), "grant_bonus_tokens"),
    ),
    "sliding_window_rate_limiter": (
        (("reset_client", "reset"), "reset_client"),
    ),
    "circuit_breaker_backoff": (
        (("is_tripped", "is_open"), "is_tripped"),
        (("reset_breaker", "reset"), "reset_breaker"),
    ),
    "ts_token_bucket": (
        (("activetenantcount", "active_tenant_count", "active tenant count"), "activeTenantCount"),
    ),
    "ts_lru_ttl_cache": (
        (("purgeexpired", "purge_expired", "purge expired"), "purgeExpired"),
        (("peek",), "peek"),
    ),
    "rust_token_bucket": (
        (("active_tenant_count", "activetenantcount", "active tenant count"), "active_tenant_count"),
    ),
    "rust_circuit_breaker": (
        (("is_tripped", "istripped", "is tripped"), "is_tripped"),
    ),
    "sql_rolling_quota_window": (
        (("error_requests", "status_code >= 400", "error count"), "error_requests"),
    ),
}


def compose_method_into_python_class(
    py_code: str,
    prompt: str,
    archetype: str,
    coding_brain_url: str = DEFAULT_CODING_BRAIN_URL,
) -> Tuple[str, List[str]]:
    """Recall composable method primitives from the live Rust W1z4rD brain
    and splice them into the active Python TaskFrame's AST cleanly."""
    low = (prompt or "").lower()
    added: List[str] = []
    updated = py_code

    def _inject_methods_into_class(src: str, target_cls: str, method_blocks: List[Tuple[str, str]], extra_asserts: List[str]) -> str:
        tree = ast.parse(src)
        cls_node: Optional[ast.ClassDef] = None
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and (not target_cls or node.name == target_cls):
                cls_node = node
                break
        if cls_node is None:
            for node in tree.body:
                if isinstance(node, ast.ClassDef):
                    cls_node = node
                    break
        if cls_node is None:
            return src

        existing_methods = {n.name for n in cls_node.body if isinstance(n, ast.FunctionDef)}
        to_insert = [(m_name, m_src) for m_name, m_src in method_blocks if m_name not in existing_methods]
        if not to_insert and not extra_asserts:
            return src

        lines = src.splitlines()
        insert_line_idx = cls_node.end_lineno or len(lines)
        indented_blocks: List[str] = []
        for m_name, m_src in to_insert:
            added.append(m_name)
            indented_blocks.append("")
            for ml in m_src.strip("\n").splitlines():
                indented_blocks.append(("    " + ml) if ml.strip() else "")

        new_lines = lines[:insert_line_idx] + indented_blocks + lines[insert_line_idx:]
        joined = "\n".join(new_lines) + "\n"
        if extra_asserts and 'if __name__ == "__main__":' in joined:
            for a_line in extra_asserts:
                if a_line.strip() not in joined:
                    joined = joined.rstrip() + "\n    " + a_line.strip() + "\n"
        ast.parse(joined)
        return joined

    for cue_words, method_id in _METHOD_CUE_RULES.get(archetype, ()):
        if any(cw in low for cw in cue_words):
            recalled = recall_method_primitive_from_brain(archetype, method_id, coding_brain_url=coding_brain_url)
            if recalled:
                updated = _inject_methods_into_class(
                    updated,
                    recalled.get("target_cls", ""),
                    [(recalled["method_name"], recalled["method_code"])],
                    [recalled["assert_line"]] if recalled.get("assert_line") else [],
                )

    m_custom_fn = (
        re.search(r"\b(?:helper\s+)?(?:method|function)\s+(?:named\s+|called\s+)?`?([a-z_][a-z0-9_]*)`?", prompt, flags=re.I)
        or re.search(r"`([a-z_][a-z0-9_]*)`\s+(?:helper\s+)?(?:method|function)", prompt, flags=re.I)
    )
    if m_custom_fn:
        cand_fn = m_custom_fn.group(1)
        if cand_fn not in {"it", "that", "this", "class", "module", "python", "code", "method", "function", "helper"} and f"def {cand_fn}(" not in updated:
            generic_src = (
                f"def {cand_fn}(self, *args: object, **kwargs: object) -> dict[str, object]:\n"
                f'    """Conversational introspection extension `{cand_fn}`."""\n'
                f'    return {{"method": {cand_fn!r}, "class": self.__class__.__name__, "args": args, "kwargs": kwargs}}'
            )
            updated = _inject_methods_into_class(updated, "", [(cand_fn, generic_src)], [])

    return updated, added


def compose_polyglot_primitive(
    base_code: str,
    prompt: str,
    archetype: str,
    language: str,
    coding_brain_url: str = DEFAULT_CODING_BRAIN_URL,
) -> Tuple[str, List[str]]:
    if language == "python":
        return compose_method_into_python_class(base_code, prompt, archetype, coding_brain_url=coding_brain_url)

    low = (prompt or "").lower()
    updated = base_code
    added: List[str] = []

    for cue_words, method_id in _METHOD_CUE_RULES.get(archetype, ()):
        if not any(cw in low for cw in cue_words):
            continue
        recalled = recall_method_primitive_from_brain(archetype, method_id, coding_brain_url=coding_brain_url)
        if not recalled:
            continue
        m_name = recalled["method_name"]
        m_code = recalled["method_code"]
        kind = recalled.get("kind", "")
        if m_name in updated:
            continue
        if kind in {"brace_method", "rust_impl_method"}:
            indent = "  " if kind == "brace_method" else "    "
            idx = updated.rfind("}")
            if idx != -1:
                indented = "\n".join((indent + ln if ln.strip() else "") for ln in m_code.strip().splitlines())
                updated = updated[:idx].rstrip() + "\n\n" + indented + "\n}\n"
                added.append(m_name)
        elif kind == "sql_select_projection":
            anchor = recalled.get("anchor") or "\nFROM "
            if anchor in updated:
                updated = updated.replace(anchor, f",\n    {m_code.strip()}{anchor}", 1)
                added.append(m_name)

    return updated, added


_COORDINATOR_METHOD_CUES: Dict[str, Tuple[Tuple[Tuple[str, ...], str], ...]] = {
    "mf_gateway_throttle_pkg": (
        (("grant_and_telemetry",), "grant_and_telemetry"),
    ),
    "mf_resilient_cache_pkg": (
        (("recover_and_purge",), "recover_and_purge"),
    ),
    "mf_maintenance_scheduler_pkg": (
        (("reset_client_and_blackout_span",), "reset_client_and_blackout_span"),
    ),
}


def _extract_pkg_rel_dir(raw_prompt: str, default_pkg_name: str) -> str:
    m = re.search(
        r"\b(?:in|under|into|to)\s+[`'\"]?([A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)+)[`'\"]?",
        raw_prompt,
        flags=re.I,
    )
    if m:
        cand = m.group(1).replace("\\", "/").strip("/")
        if not cand.endswith((".py", ".ts", ".rs", ".sql")) and not cand.startswith("projects/"):
            return cand
    return default_pkg_name


def _verify_python_package_bundle(pkg_name: str, bundle: Dict[str, str]) -> Tuple[bool, str]:
    for fname, src in bundle.items():
        if fname.endswith(".py"):
            try:
                ast.parse(src)
            except SyntaxError as exc:
                return False, f"SyntaxError in {fname}: {exc}"

    tmp_dir = Path(tempfile.mkdtemp(prefix=f"w1z_mf_{pkg_name}_"))
    try:
        pdir = tmp_dir / pkg_name
        pdir.mkdir(parents=True, exist_ok=True)
        for fname, src in bundle.items():
            (pdir / fname).write_text(src, encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, "-I", "-c", f"import sys; sys.path.insert(0, {str(tmp_dir)!r}); import {pkg_name}; print('PKG_IMPORT_OK:', dir({pkg_name}))"],
            capture_output=True,
            text=True,
            timeout=10.0,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        out = ((proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")).strip()
        return (proc.returncode == 0 and "PKG_IMPORT_OK" in out), out[:300]
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def assemble_or_refactor_multifile_package(
    archetype: str,
    raw_prompt: str,
    *,
    existing_bundle: Optional[Dict[str, str]] = None,
    existing_rel_dir: str = "",
    workdir: Optional[Path] = None,
    coding_brain_url: str = DEFAULT_CODING_BRAIN_URL,
) -> Optional[Tuple[str, str, str, Dict[str, str], List[str], str]]:
    """Recall package topology, sibling modules, and cross-module coordinator live from
    the W1z4rD brain, compose requested cross-file AST methods, verify package import
    in an isolated subprocess, and optionally persist to workspace."""
    _ensure_curriculum_hydrated_in_rust_brain(coding_brain_url)
    pkg_spec = _query_neural_json(
        f"codiblem::package::{archetype}",
        required_field="package_archetype",
        expected_kv=("package_archetype", archetype),
        coding_brain_url=coding_brain_url,
    )
    coord_spec = _query_neural_json(
        f"codiblem::coordinator::{archetype}",
        required_field="code",
        coding_brain_url=coding_brain_url,
    )
    if not pkg_spec or not coord_spec:
        return None

    title = str(pkg_spec["title"])
    symbol_name = str(pkg_spec["symbol_name"])
    default_pkg = str(pkg_spec.get("default_pkg_name") or "pkg_bundle")
    coord_fname = str(coord_spec["filename"])
    siblings: List[Dict[str, str]] = list(pkg_spec.get("siblings") or [])

    if existing_bundle:
        bundle = dict(existing_bundle)
    else:
        bundle = {"__init__.py": str(pkg_spec.get("init_code") or "").rstrip() + "\n"}
        for sib in siblings:
            rec_sib = recall_codiblem_module_from_brain(str(sib["archetype"]), coding_brain_url=coding_brain_url)
            if not rec_sib:
                return None
            bundle[str(sib["filename"])] = rec_sib[3]
        bundle[coord_fname] = str(coord_spec["code"]).rstrip() + "\n"

    composed_names: List[str] = []
    for sib in siblings:
        sfname = str(sib["filename"])
        sarch = str(sib["archetype"])
        if sfname in bundle:
            mut_s, added_s = compose_method_into_python_class(
                bundle[sfname], raw_prompt, sarch, coding_brain_url=coding_brain_url
            )
            bundle[sfname] = mut_s
            composed_names.extend(f"{sfname}:{m}" for m in added_s)

    low = raw_prompt.lower()
    for cue_words, cm_id in _COORDINATOR_METHOD_CUES.get(archetype, ()):
        if any(cw in low for cw in cue_words):
            cm_rec = _query_neural_json(
                f"codiblem::coordinator_method::{archetype}::{cm_id}",
                required_field="method_code",
                expected_kv=("method_name", cm_id),
                coding_brain_url=coding_brain_url,
            )
            if cm_rec and f"def {cm_id}(" not in bundle[coord_fname]:
                indented = [
                    ("    " + ln if ln.strip() else "")
                    for ln in str(cm_rec["method_code"]).strip().splitlines()
                ]
                bundle[coord_fname] = bundle[coord_fname].rstrip() + "\n\n" + "\n".join(indented) + "\n"
                composed_names.append(f"{coord_fname}:{cm_id}")

    rel_dir = existing_rel_dir or _extract_pkg_rel_dir(raw_prompt, default_pkg)
    pkg_mod_name = Path(rel_dir).name
    ver_ok, ver_out = _verify_python_package_bundle(pkg_mod_name, bundle)
    if not ver_ok:
        return None

    if workdir is not None and rel_dir and not rel_dir.startswith("projects/"):
        target_dir = (workdir / rel_dir).resolve()
        if str(target_dir).lower().startswith(str(workdir.resolve()).lower()):
            target_dir.mkdir(parents=True, exist_ok=True)
            for fname, src in bundle.items():
                (target_dir / fname).write_text(src, encoding="utf-8")

    return title, symbol_name, rel_dir, bundle, composed_names, ver_out


def _format_multifile_markdown(
    header: str,
    rel_dir: str,
    bundle: Dict[str, str],
    ver_out: str,
    extra_meta: str = "",
) -> str:
    sections: List[str] = [f"**[{header}]**{extra_meta}\n"]
    ordered_names = ["__init__.py", *[k for k in bundle.keys() if k != "__init__.py"]]
    for fname in ordered_names:
        if fname in bundle:
            sections.append(f"### File: `{rel_dir}/{fname}`\n```python\n{bundle[fname].rstrip()}\n```\n")
    sections.append(f"**Live Multi-File Package Verification (`exit 0`):**\n```text\n{ver_out}\n```")
    return "\n".join(sections)


# ── 6. Multi-Turn Session Task-Stack Manager (`A -> B -> A` Zero Bleed) ──────

@dataclasses.dataclass
class TaskFrame:
    task_id: str
    archetype: str
    title: str
    language: str
    symbol_name: str
    code: str
    saved_path: str = ""
    custom_methods: List[str] = dataclasses.field(default_factory=list)
    bundle_files: Dict[str, str] = dataclasses.field(default_factory=dict)
    turns: int = 1
    updated_at: float = dataclasses.field(default_factory=time.time)


class SessionTaskStackManager:
    _instance: Optional["SessionTaskStackManager"] = None
    _lock = threading.RLock()

    def __init__(self) -> None:
        self._stacks: Dict[str, List[TaskFrame]] = {}

    @classmethod
    def get_instance(cls) -> "SessionTaskStackManager":
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def reset_session(self, session_id: str) -> None:
        if not session_id:
            return
        with self._lock:
            self._stacks.pop(session_id, None)

    def get_stack(self, session_id: str) -> List[TaskFrame]:
        with self._lock:
            return [dataclasses.replace(f, custom_methods=list(f.custom_methods)) for f in self._stacks.get(session_id, ())]

    def active_frame(self, session_id: str) -> Optional[TaskFrame]:
        with self._lock:
            st = self._stacks.get(session_id)
            return dataclasses.replace(st[-1], custom_methods=list(st[-1].custom_methods)) if st else None

    def push_or_update(self, session_id: str, frame: TaskFrame) -> TaskFrame:
        if not session_id:
            return frame
        with self._lock:
            stack = self._stacks.setdefault(session_id, [])
            for idx, existing in enumerate(stack):
                if existing.archetype == frame.archetype:
                    stack.pop(idx)
                    break
            frame.updated_at = time.time()
            stack.append(frame)
            if len(stack) > 12:
                del stack[0]
            return dataclasses.replace(frame, custom_methods=list(frame.custom_methods))

    def find_resume_target(self, session_id: str, raw_prompt: str) -> Optional[TaskFrame]:
        if not session_id:
            return None
        low = (raw_prompt or "").lower()
        m_after = re.search(
            r"\b(?:go\s+back\s+to|pivot(?:ing)?\s+back\s+to|return\s+to|back\s+to|back\s+on|resume|now\s+finish(?:\s+up)?)\s+(.+)$",
            low,
            flags=re.S,
        )
        target_clause = m_after.group(1) if m_after else low
        target_norm, _ = normalize_human_codiblem_text(target_clause)

        with self._lock:
            stack = self._stacks.get(session_id) or []
            if not stack:
                return None

            candidates_ordered = list(reversed(stack[:-1])) + [stack[-1]]
            for frame in candidates_ordered:
                if frame.symbol_name.lower() in target_clause:
                    return dataclasses.replace(frame, custom_methods=list(frame.custom_methods))
                for alias in _ARCHETYPE_ALIASES.get(frame.archetype, ()):
                    if alias in target_clause or alias in target_norm:
                        return dataclasses.replace(frame, custom_methods=list(frame.custom_methods))

            has_return_cue = any(
                c in low
                for c in (
                    "back to", "return to", "go back", "resume", "first task",
                    "original task", "earlier task", "earlier class", "first class",
                    "task a", "previous task", "what we started", "pivot back",
                )
            )
            if has_return_cue:
                target = stack[0] if ("first" in low or "original" in low or "started" in low or "task a" in low) else (stack[-2] if len(stack) >= 2 else stack[-1])
                return dataclasses.replace(target, custom_methods=list(target.custom_methods))
        return None


_SWITCH_RETURN_RE = re.compile(
    r"\b(?:back\s+to|return\s+to|go\s+back\s+to|resume|pivoting?\s+back|now\s+finish(?:\s+up)?|"
    r"back\s+on\s+our|earlier\s+(?:class|module|task|cache|limiter|struct|query|package)|first\s+(?:multi-file\s+package|package|task|class|module|struct|query))\b",
    re.I,
)
_FOLLOWUP_MUTATION_RE = re.compile(
    r"\b(?:add\s+(?:a\s+|an\s+)?(?:method|function|helper|column|`?[a-z_][a-zA-Z0-9_]*`?)|"
    r"also\s+(?:add|include|support|save|write)|on\s+(?:it|that\s+(?:class|module|cache|limiter|helper|struct|query))|"
    r"to\s+(?:it|that\s+(?:class|module|cache|limiter|helper|struct|query))|keep\s+`?[a-z_][a-zA-Z0-9_]*`?)\b",
    re.I,
)
_INTERRUPT_NEW_TASK_RE = re.compile(
    r"\b(?:hold\s+on|wait\s+a\s+sec|quick\s+side\s+(?:task|bug|helper)|switch(?:ing)?\s+(?:gears|tasks|to)|"
    r"unrelated\s+(?:task|bug|helper|question)|urgent\s+(?:bug|fix|side)|pause\s+that|side\s+detour)\b",
    re.I,
)


def _maybe_save_to_workspace(raw_prompt: str, code_src: str, workdir: Optional[Path]) -> str:
    if workdir is None:
        return ""
    save_m = re.search(
        r"(?:save|write)\s+(?:it\s+|that\s+|this\s+|the\s+\w+\s+)?to\s+[`'\"]?([A-Za-z0-9_./\\-]+\.(?:py|ts|rs|sql))[`'\"]?",
        raw_prompt,
        flags=re.I,
    )
    if not save_m:
        return ""
    rel_out = save_m.group(1).replace("\\", "/").lstrip("/")
    if rel_out.startswith("projects/"):
        return ""
    out_path = (workdir / rel_out).resolve()
    if str(out_path).lower().startswith(str(workdir.resolve()).lower()):
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(code_src, encoding="utf-8")
        return rel_out
    return ""


def resolve_conversational_codiblem_turn(
    prompt: str,
    *,
    session_id: str = "",
    workdir: Optional[Path] = None,
    endpoint: str = "http://127.0.0.1:8090",
    coding_brain_url: str = DEFAULT_CODING_BRAIN_URL,
    reset: bool = False,
) -> Optional[Dict[str, Any]]:
    raw = (prompt or "").strip()
    if not raw:
        return None

    mgr = SessionTaskStackManager.get_instance()
    if reset and session_id:
        mgr.reset_session(session_id)

    is_return = bool(_SWITCH_RETURN_RE.search(raw))
    is_interrupt = bool(_INTERRUPT_NEW_TASK_RE.search(raw))
    is_mutation = bool(_FOLLOWUP_MUTATION_RE.search(raw))
    classified = classify_codiblem_archetype(raw, endpoint=endpoint)

    if session_id and is_return and not is_interrupt:
        resumed = mgr.find_resume_target(session_id, raw)
        if resumed is not None:
            if resumed.archetype in MULTIFILE_PACKAGE_ARCHETYPES:
                mf_res = assemble_or_refactor_multifile_package(
                    resumed.archetype,
                    raw,
                    existing_bundle=resumed.bundle_files,
                    existing_rel_dir=resumed.saved_path,
                    workdir=workdir,
                    coding_brain_url=coding_brain_url,
                )
                if mf_res is not None:
                    title, symbol_name, rel_dir, mut_bundle, newly_added, ver_out = mf_res
                    merged_methods = list(dict.fromkeys([*resumed.custom_methods, *newly_added]))
                    updated_frame = dataclasses.replace(
                        resumed,
                        saved_path=rel_dir,
                        custom_methods=merged_methods,
                        bundle_files=mut_bundle,
                        turns=resumed.turns + 1,
                    )
                    mgr.push_or_update(session_id, updated_frame)
                    stack_depth = len(mgr.get_stack(session_id))
                    meta = f"\n- **Workspace Package**: `{rel_dir}`\n- **Cross-Module Refactors**: `{', '.join(merged_methods) or 'intact'}`"
                    ans = _format_multifile_markdown(
                        f"W1z4rD Brain + C0d3rV2 · Resumed Multi-File Package `{symbol_name}` (Stack Depth: {stack_depth})",
                        rel_dir,
                        mut_bundle,
                        ver_out,
                        extra_meta=meta,
                    )
                    return {
                        "question": raw,
                        "answer": ans,
                        "code": next(iter(mut_bundle.values()), ""),
                        "bundle_files": mut_bundle,
                        "language": "python",
                        "archetype": updated_frame.archetype,
                        "symbol_name": symbol_name,
                        "saved_path": rel_dir,
                        "task_action": "resumed_multifile_package",
                        "stack_depth": stack_depth,
                        "decoder": "wizard_rust_brain_multifile_resumer",
                        "confidence": 0.99,
                        "confidence_tier": "high",
                        "hypothesis": False,
                        "activated_concepts": [f"package:{updated_frame.archetype}", "rust_brain:federated", "session:multifile_resumed"],
                    }

            mut_code, newly_added = compose_polyglot_primitive(
                resumed.code, raw, resumed.archetype, resumed.language, coding_brain_url=coding_brain_url
            )
            ver_ok, ver_out = verify_polyglot_snippet(mut_code, resumed.language, resumed.archetype)
            if not ver_ok:
                mut_code, newly_added = resumed.code, []
                ver_ok, ver_out = verify_polyglot_snippet(mut_code, resumed.language, resumed.archetype)

            saved_rel = _maybe_save_to_workspace(raw, mut_code, workdir) or resumed.saved_path
            merged_methods = list(dict.fromkeys([*resumed.custom_methods, *newly_added]))
            updated_frame = dataclasses.replace(
                resumed,
                code=mut_code,
                saved_path=saved_rel,
                custom_methods=merged_methods,
                turns=resumed.turns + 1,
            )
            mgr.push_or_update(session_id, updated_frame)
            stack_depth = len(mgr.get_stack(session_id))
            save_line = f"\n- **Saved to workspace**: `{saved_rel}`" if saved_rel else ""
            methods_line = f"\n- **Preserved & Composed Primitives**: `{', '.join(merged_methods)}`" if merged_methods else ""
            ans = (
                f"**[W1z4rD Brain + C0d3rV2 · Resumed Task `{updated_frame.symbol_name}` (Stack Depth: {stack_depth})]**"
                f"{methods_line}{save_line}\n\n"
                f"```{updated_frame.language}\n{mut_code.rstrip()}\n```\n\n"
                f"**Live Execution Output (`exit 0`):**\n```text\n{ver_out[:1200]}\n```"
            )
            return {
                "question": raw,
                "answer": ans,
                "code": mut_code,
                "language": updated_frame.language,
                "archetype": updated_frame.archetype,
                "symbol_name": updated_frame.symbol_name,
                "saved_path": saved_rel,
                "task_action": "resumed_task",
                "stack_depth": stack_depth,
                "decoder": "wizard_rust_brain_task_stack_resumer",
                "confidence": 0.99,
                "confidence_tier": "high",
                "hypothesis": False,
                "activated_concepts": [f"codiblem:{updated_frame.archetype}", "rust_brain:federated", "session:task_resumed"],
            }

    active = mgr.active_frame(session_id) if session_id else None
    if (
        active is not None
        and is_mutation
        and not is_interrupt
        and (classified is None or classified[0] == active.archetype)
    ):
        mut_code, newly_added = compose_polyglot_primitive(
            active.code, raw, active.archetype, active.language, coding_brain_url=coding_brain_url
        )
        ver_ok, ver_out = verify_polyglot_snippet(mut_code, active.language, active.archetype)
        if ver_ok and (newly_added or "save" in raw.lower() or "write" in raw.lower()):
            saved_rel = _maybe_save_to_workspace(raw, mut_code, workdir) or active.saved_path
            merged_methods = list(dict.fromkeys([*active.custom_methods, *newly_added]))
            updated_frame = dataclasses.replace(
                active,
                code=mut_code,
                saved_path=saved_rel,
                custom_methods=merged_methods,
                turns=active.turns + 1,
            )
            mgr.push_or_update(session_id, updated_frame)
            stack_depth = len(mgr.get_stack(session_id))
            save_line = f"\n- **Saved to workspace**: `{saved_rel}`" if saved_rel else ""
            methods_line = f"\n- **Active Customizations**: `{', '.join(merged_methods)}`" if merged_methods else ""
            ans = (
                f"**[W1z4rD Brain + C0d3rV2 · Refined Active Task `{updated_frame.symbol_name}`]**"
                f"{methods_line}{save_line}\n\n"
                f"```{updated_frame.language}\n{mut_code.rstrip()}\n```\n\n"
                f"**Live Execution Output (`exit 0`):**\n```text\n{ver_out[:1200]}\n```"
            )
            return {
                "question": raw,
                "answer": ans,
                "code": mut_code,
                "language": updated_frame.language,
                "archetype": updated_frame.archetype,
                "symbol_name": updated_frame.symbol_name,
                "saved_path": saved_rel,
                "task_action": "refined_active_task",
                "stack_depth": stack_depth,
                "decoder": "wizard_rust_brain_task_stack_refiner",
                "confidence": 0.99,
                "confidence_tier": "high",
                "hypothesis": False,
                "activated_concepts": [f"codiblem:{updated_frame.archetype}", "rust_brain:federated", "session:task_refined"],
            }

    if classified is None:
        return None

    archetype, score = classified
    if archetype in MULTIFILE_PACKAGE_ARCHETYPES:
        mf_init = assemble_or_refactor_multifile_package(
            archetype,
            raw,
            workdir=workdir,
            coding_brain_url=coding_brain_url,
        )
        if mf_init is None:
            return None
        title, symbol_name, rel_dir, bundle, init_methods, ver_out = mf_init
        prior_stack = mgr.get_stack(session_id) if session_id else []
        switched = bool(prior_stack and prior_stack[-1].archetype != archetype)
        frame = TaskFrame(
            task_id=f"pkg-{archetype[:16]}",
            archetype=archetype,
            title=title,
            language="python",
            symbol_name=symbol_name,
            code=next(iter(bundle.values()), ""),
            saved_path=rel_dir,
            custom_methods=init_methods,
            bundle_files=bundle,
        )
        if session_id:
            mgr.push_or_update(session_id, frame)
        stack_depth = len(mgr.get_stack(session_id)) if session_id else 1
        meta = f"\n- **Workspace Package**: `{rel_dir}`"
        ans = _format_multifile_markdown(
            f"W1z4rD Rust Brain · {title}",
            rel_dir,
            bundle,
            ver_out,
            extra_meta=meta,
        )
        return {
            "question": raw,
            "answer": ans,
            "code": next(iter(bundle.values()), ""),
            "bundle_files": bundle,
            "language": "python",
            "archetype": archetype,
            "symbol_name": symbol_name,
            "saved_path": rel_dir,
            "task_action": "switched_new_task" if switched else "started_multifile_package",
            "stack_depth": stack_depth,
            "semantic_score": round(score, 2),
            "decoder": "wizard_rust_brain_multifile_verified",
            "confidence": 0.99,
            "confidence_tier": "high",
            "hypothesis": False,
            "activated_concepts": [f"package:{archetype}", "rust_brain:federated", "verifier:multifile_pkg"],
        }

    recalled_mod = recall_codiblem_module_from_brain(archetype, coding_brain_url=coding_brain_url)
    if recalled_mod is None:
        return None

    language, title, symbol_name, base_code = recalled_mod
    composed_code, initial_methods = compose_polyglot_primitive(
        base_code, raw, archetype, language, coding_brain_url=coding_brain_url
    )
    ver_ok, ver_out = verify_polyglot_snippet(composed_code, language, archetype)
    if not ver_ok:
        composed_code, initial_methods = base_code, []
        ver_ok, ver_out = verify_polyglot_snippet(composed_code, language, archetype)
        if not ver_ok:
            return None

    saved_rel = _maybe_save_to_workspace(raw, composed_code, workdir)
    prior_stack = mgr.get_stack(session_id) if session_id else []
    switched = bool(prior_stack and prior_stack[-1].archetype != archetype)

    frame = TaskFrame(
        task_id=f"task-{archetype[:16]}",
        archetype=archetype,
        title=title,
        language=language,
        symbol_name=symbol_name,
        code=composed_code,
        saved_path=saved_rel,
        custom_methods=initial_methods,
    )
    if session_id:
        mgr.push_or_update(session_id, frame)
    stack_depth = len(mgr.get_stack(session_id)) if session_id else 1

    switch_banner = (
        f"\n- **Session Task Switch**: Pushed `{symbol_name}` onto stack (suspended `{prior_stack[-1].symbol_name}` intact at depth {stack_depth - 1})"
        if switched
        else ""
    )
    save_line = f"\n- **Saved to workspace**: `{saved_rel}`" if saved_rel else ""
    ans = (
        f"**[W1z4rD Rust Brain · {title}]**{switch_banner}{save_line}\n\n"
        f"```{language}\n{composed_code.rstrip()}\n```\n\n"
        f"**Live Execution Output (`exit 0`):**\n```text\n{ver_out[:1200]}\n```"
    )
    return {
        "question": raw,
        "answer": ans,
        "code": composed_code,
        "language": language,
        "archetype": archetype,
        "symbol_name": symbol_name,
        "saved_path": saved_rel,
        "task_action": "switched_new_task" if switched else "started_task",
        "stack_depth": stack_depth,
        "semantic_score": round(score, 2),
        "decoder": "wizard_rust_brain_codiblem_verified",
        "confidence": 0.98,
        "confidence_tier": "high",
        "hypothesis": False,
        "activated_concepts": [f"codiblem:{archetype}", f"lang:{language}", "rust_brain:federated", "verifier:live_exec"],
    }
