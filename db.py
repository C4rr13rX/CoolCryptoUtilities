from __future__ import annotations

import json
import math
import os
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

try:
    import psycopg
    from psycopg.rows import dict_row
except Exception:  # pragma: no cover - psycopg optional for SQLite-only setups
    psycopg = None  # type: ignore
    dict_row = None  # type: ignore

PROJECT_ROOT = Path(__file__).resolve().parent


class TradingDatabase:
    """
    Backing store for trading data. Supports SQLite (legacy) and PostgreSQL
    (preferred). When TRADING_DB_VENDOR or DJANGO_DB_VENDOR is set to
    'postgres', psycopg is used with the POSTGRES_* env vars.
    """

    _DEFAULT_PATH = os.getenv(
        "TRADING_DB_PATH",
        str(PROJECT_ROOT / "storage" / "trading_cache.db"),
    )

    def __init__(self, path: Optional[str] = None) -> None:
        vendor_env = (os.getenv("TRADING_DB_VENDOR") or os.getenv("DJANGO_DB_VENDOR") or "sqlite").lower()
        # If an explicit path is provided, prefer a local SQLite db for isolation (used by tests and temp caches).
        if path is not None:
            self._vendor = "sqlite"
        else:
            self._vendor = "postgres" if vendor_env == "postgres" else "sqlite"
        self._lock = threading.RLock()
        # Buffered metrics writer state -- see record_metrics. Set up before
        # either vendor init so a connection failure cannot leave it missing.
        self._metrics_buffer: List[Tuple[float, str, str, str, float, str]] = []
        self._metrics_buffer_lock = threading.Lock()
        self._metrics_stop = threading.Event()
        self._metrics_flusher: Optional[threading.Thread] = None
        self._metrics_dropped = 0
        if self._vendor == "postgres" and psycopg is not None:
            try:
                self._init_postgres()
                return
            except Exception as exc:
                fallback_env = (os.getenv("ALLOW_SQLITE_FALLBACK", "0") or "0").lower()
                fast_baseline = (os.getenv("BRANDDOZER_FAST_BASELINE") or "").lower() in {"1", "true", "yes", "on"}
                test_mode = bool(os.getenv("PYTEST_CURRENT_TEST"))
                strict_postgres = (os.getenv("REQUIRE_POSTGRES") or os.getenv("STRICT_POSTGRES") or "0").lower() in {
                    "1",
                    "true",
                    "yes",
                    "on",
                }
                fallback_enabled = fallback_env not in {"0", "false", "off"} or fast_baseline or test_mode
                if strict_postgres:
                    fallback_enabled = False
                if not fallback_enabled:
                    raise
                self._vendor = "sqlite"
                _log_db_warning(
                    "postgres-init-failed; using sqlite fallback",
                    {"error": str(exc), "host": os.getenv("POSTGRES_HOST", "127.0.0.1")},
                )
        self._init_sqlite(path)

    def _init_sqlite(self, path: Optional[str]) -> None:
        candidate = Path(path or self._DEFAULT_PATH).expanduser()
        try:
            candidate.parent.mkdir(parents=True, exist_ok=True)
            self.path = str(candidate)
        except Exception:
            fallback = Path("trading_cache.db").absolute()
            fallback.parent.mkdir(parents=True, exist_ok=True)
            self.path = str(fallback)
        raw_conn = sqlite3.connect(self.path, check_same_thread=False, timeout=30)
        raw_conn.row_factory = sqlite3.Row
        self._conn = _LockedSqliteConnection(raw_conn, self._lock)
        self._init_schema()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS kv_store (
                    key TEXT PRIMARY KEY,
                    value TEXT
                );
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS control_flags (
                    key TEXT PRIMARY KEY,
                    value TEXT,
                    updated REAL DEFAULT (strftime('%s','now'))
                );
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS balances (
                    wallet TEXT NOT NULL,
                    chain  TEXT NOT NULL,
                    token  TEXT NOT NULL,
                    balance_hex TEXT,
                    asof_block INTEGER,
                    ts REAL,
                    decimals INTEGER,
                    quantity TEXT,
                    usd_amount TEXT,
                    symbol TEXT,
                    name TEXT,
                    updated_at TEXT,
                    stale INTEGER DEFAULT 0,
                    PRIMARY KEY (wallet, chain, token)
                );
                """
            )
            try:
                self._conn.execute("ALTER TABLE balances ADD COLUMN stale INTEGER DEFAULT 0;")
            except sqlite3.OperationalError:
                pass
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS transfers (
                    wallet TEXT NOT NULL,
                    chain  TEXT NOT NULL,
                    id     TEXT PRIMARY KEY,
                    hash   TEXT,
                    log_index INTEGER,
                    block INTEGER,
                    ts TEXT,
                    from_addr TEXT,
                    to_addr TEXT,
                    token TEXT,
                    value TEXT,
                    inserted_at REAL DEFAULT (strftime('%s','now'))
                );
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS prices (
                    chain TEXT NOT NULL,
                    token TEXT NOT NULL,
                    usd   TEXT,
                    source TEXT,
                    ts REAL,
                    PRIMARY KEY (chain, token)
                );
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS trading_ops (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL,
                    wallet TEXT,
                    chain TEXT,
                    symbol TEXT,
                    action TEXT,
                    status TEXT,
                    details TEXT
                );
                """
            )
            # 61,488 rows and no index at all: every "recent ghost trades" and
            # "did a live trade happen" question scanned the whole table
            # (161ms measured 2026-09-01), and the ghost path asks per tick.
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_trading_ops_wallet_ts
                ON trading_ops(wallet, ts);
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_trading_ops_status_ts
                ON trading_ops(status, ts);
                """
            )
            # fetch_trades ends in a bare "ORDER BY ts DESC LIMIT ?", and the two
            # indexes above only cover it when the caller filters on wallet or a
            # single status. The two shapes that do NOT -- since_ts (the
            # atf_static feedback read, limit=500, per decision cycle) and the
            # unfiltered read -- fell back to SCAN + USE TEMP B-TREE FOR ORDER BY
            # over 95,584 rows. Measured 2026-09-17: since_ts 0.224s, unfiltered
            # 1.13s warm and 20.195s cold, and fetch_trades runs on the asyncio
            # event loop. A leading ts index turns both into an ordered walk.
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_trading_ops_ts
                ON trading_ops(ts);
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS experiments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT,
                    status TEXT,
                    params TEXT,
                    results TEXT,
                    created REAL,
                    updated REAL
                );
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS model_versions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    version TEXT,
                    created REAL,
                    metrics TEXT,
                    path TEXT,
                    is_active INTEGER DEFAULT 0
                );
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS market_stream (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL,
                    chain TEXT,
                    symbol TEXT,
                    price REAL,
                    volume REAL,
                    raw TEXT
                );
                """
            )
            # Corroborating a quote reads this table per tick
            # (recent_prices / get_market_price, both symbol+chain+ts). It is
            # only cheap today because the feed outage kept the table at 10k
            # rows; a working feed writes ~300/hour per symbol.
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_market_stream_symbol_chain_ts
                ON market_stream(symbol, chain, ts);
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_market_stream_ts
                ON market_stream(ts);
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS trade_fills (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL,
                    chain TEXT,
                    symbol TEXT,
                    expected_amount REAL,
                    executed_amount REAL,
                    expected_price REAL,
                    executed_price REAL,
                    details TEXT
                );
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS trade_outcomes (
                    outcome_id TEXT PRIMARY KEY,
                    trade_id TEXT NOT NULL,
                    ts REAL NOT NULL,
                    wallet TEXT NOT NULL,
                    chain TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    session_id INTEGER NOT NULL,
                    base_token TEXT NOT NULL,
                    quote_token TEXT NOT NULL,
                    pnl_currency TEXT NOT NULL,
                    entry_price REAL NOT NULL,
                    exit_price REAL NOT NULL,
                    quantity REAL NOT NULL,
                    gross_profit REAL NOT NULL,
                    fee_cost REAL NOT NULL,
                    checkpoint REAL NOT NULL,
                    net_profit REAL NOT NULL,
                    status TEXT NOT NULL,
                    details TEXT
                );
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_trade_outcomes_wallet_ts
                ON trade_outcomes(wallet, ts);
                """
            )
            # Pre-emptive, and deliberately so. fetch_trade_outcomes (db.py:1025)
            # runs "FROM trade_outcomes {where} ORDER BY ts DESC LIMIT ?" and
            # {where} exists only when a wallet is passed, so the wallet-less
            # call is a bare sort with the same SCAN + TEMP B-TREE plan that cost
            # trading_ops 20s. It is harmless TODAY only because the table has
            # 237 rows (measured 0.002s) -- and it has 237 rows only because we
            # are not trading. It grows with every settled trade, so the stall
            # would arrive exactly when the system starts working.
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_trade_outcomes_ts
                ON trade_outcomes(ts);
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL,
                    stage TEXT,
                    category TEXT,
                    name TEXT,
                    value REAL,
                    meta TEXT
                );
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_metrics_stage_ts
                ON metrics(stage, ts);
                """
            )
            # The dashboards and the organism snapshot ask these tables the
            # same question -- "the newest N rows" -- with no stage/source
            # filter, and the composite indexes above cannot answer that: a
            # leading-column-free ORDER BY ts is a full scan plus a temp
            # b-tree sort. Measured 2026-09-01 on the live db: 24 rows cost
            # 229ms out of metrics (167,848 rows) and 129ms out of
            # feedback_events (162,731). That is charged to the event loop
            # every stream shares, once per bot per ORGANISM_SNAPSHOT_INTERVAL.
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_metrics_ts
                ON metrics(ts);
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS feedback_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL,
                    source TEXT,
                    severity TEXT,
                    label TEXT,
                    details TEXT
                );
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_feedback_source_ts
                ON feedback_events(source, ts);
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_feedback_ts
                ON feedback_events(ts);
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS advisories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL,
                    scope TEXT,
                    topic TEXT,
                    severity TEXT,
                    message TEXT,
                    recommendation TEXT,
                    meta TEXT,
                    resolved INTEGER DEFAULT 0,
                    resolved_ts REAL
                );
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_advisories_resolved_ts
                ON advisories(resolved, ts);
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS organism_snapshots (
                    ts REAL PRIMARY KEY,
                    payload TEXT
                );
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS pair_suppression (
                    symbol TEXT PRIMARY KEY,
                    reason TEXT,
                    strikes INTEGER DEFAULT 1,
                    last_failure REAL,
                    release_ts REAL,
                    metadata TEXT
                );
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS pair_adjustments (
                    symbol TEXT PRIMARY KEY,
                    priority INTEGER DEFAULT 0,
                    enter_offset REAL DEFAULT 0.0,
                    exit_offset REAL DEFAULT 0.0,
                    size_multiplier REAL DEFAULT 1.0,
                    margin_offset REAL DEFAULT 0.0,
                    allocation_multiplier REAL DEFAULT 1.0,
                    label_scale REAL DEFAULT 1.0,
                    updated REAL DEFAULT (strftime('%s','now')),
                    details TEXT
                );
        """
            )

    def _init_postgres(self) -> None:
        if psycopg is None:
            raise RuntimeError("psycopg is required for postgres backend.")
        host = os.getenv("POSTGRES_HOST", "127.0.0.1")
        port = os.getenv("POSTGRES_PORT", "5432")
        dbname = os.getenv("POSTGRES_DB", "coolcrypto")
        user = os.getenv("POSTGRES_USER", "coolcrypto")
        password = os.getenv("POSTGRES_PASSWORD", "coolcrypto_password")
        sslmode = os.getenv("POSTGRES_SSLMODE", "prefer")
        connect_timeout = int(os.getenv("POSTGRES_CONNECT_TIMEOUT", "5"))
        conn = psycopg.connect(
            host=host,
            port=port,
            dbname=dbname,
            user=user,
            password=password,
            sslmode=sslmode,
            connect_timeout=connect_timeout,
        )
        conn.autocommit = True
        self._conn = _PgConnection(conn)
        self._init_schema_postgres()

    def _init_schema_postgres(self) -> None:
        stmts = [
            """
            CREATE TABLE IF NOT EXISTS kv_store (
                key TEXT PRIMARY KEY,
                value TEXT
            );
            """,
            """
            CREATE TABLE IF NOT EXISTS control_flags (
                key TEXT PRIMARY KEY,
                value TEXT,
                updated DOUBLE PRECISION DEFAULT EXTRACT(EPOCH FROM NOW())
            );
            """,
            """
            CREATE TABLE IF NOT EXISTS balances (
                wallet TEXT NOT NULL,
                chain  TEXT NOT NULL,
                token  TEXT NOT NULL,
                balance_hex TEXT,
                asof_block BIGINT,
                ts DOUBLE PRECISION,
                decimals INTEGER,
                quantity TEXT,
                usd_amount TEXT,
                symbol TEXT,
                name TEXT,
                updated_at TEXT,
                stale INTEGER DEFAULT 0,
                PRIMARY KEY (wallet, chain, token)
            );
            """,
            """
            CREATE TABLE IF NOT EXISTS transfers (
                wallet TEXT NOT NULL,
                chain  TEXT NOT NULL,
                id     TEXT PRIMARY KEY,
                hash   TEXT,
                log_index BIGINT,
                block BIGINT,
                ts TEXT,
                from_addr TEXT,
                to_addr TEXT,
                token TEXT,
                value TEXT,
                inserted_at DOUBLE PRECISION DEFAULT EXTRACT(EPOCH FROM NOW())
            );
            """,
            """
            CREATE TABLE IF NOT EXISTS prices (
                chain TEXT NOT NULL,
                token TEXT NOT NULL,
                usd   TEXT,
                source TEXT,
                ts DOUBLE PRECISION,
                PRIMARY KEY (chain, token)
            );
            """,
            """
            CREATE TABLE IF NOT EXISTS trading_ops (
                id BIGSERIAL PRIMARY KEY,
                ts DOUBLE PRECISION,
                wallet TEXT,
                chain TEXT,
                symbol TEXT,
                action TEXT,
                status TEXT,
                details JSONB
            );
            CREATE INDEX IF NOT EXISTS idx_trading_ops_wallet_ts
            ON trading_ops(wallet, ts);
            CREATE INDEX IF NOT EXISTS idx_trading_ops_status_ts
            ON trading_ops(status, ts);
            CREATE INDEX IF NOT EXISTS idx_trading_ops_ts
            ON trading_ops(ts);
            """,
            """
            CREATE TABLE IF NOT EXISTS experiments (
                id BIGSERIAL PRIMARY KEY,
                name TEXT,
                status TEXT,
                params JSONB,
                results JSONB,
                created DOUBLE PRECISION,
                updated DOUBLE PRECISION
            );
            """,
            """
            CREATE TABLE IF NOT EXISTS model_versions (
                id BIGSERIAL PRIMARY KEY,
                version TEXT,
                created DOUBLE PRECISION,
                metrics JSONB,
                path TEXT,
                is_active BOOLEAN DEFAULT FALSE
            );
            """,
            """
            CREATE TABLE IF NOT EXISTS market_stream (
                id BIGSERIAL PRIMARY KEY,
                ts DOUBLE PRECISION,
                chain TEXT,
                symbol TEXT,
                price DOUBLE PRECISION,
                volume DOUBLE PRECISION,
                raw JSONB
            );
            CREATE INDEX IF NOT EXISTS idx_market_stream_symbol_chain_ts
            ON market_stream(symbol, chain, ts);
            CREATE INDEX IF NOT EXISTS idx_market_stream_ts ON market_stream(ts);
            """,
            """
            CREATE TABLE IF NOT EXISTS trade_fills (
                id BIGSERIAL PRIMARY KEY,
                ts DOUBLE PRECISION,
                chain TEXT,
                symbol TEXT,
                expected_amount DOUBLE PRECISION,
                executed_amount DOUBLE PRECISION,
                expected_price DOUBLE PRECISION,
                executed_price DOUBLE PRECISION,
                details JSONB
            );
            """,
            """
            CREATE TABLE IF NOT EXISTS trade_outcomes (
                outcome_id TEXT PRIMARY KEY,
                trade_id TEXT NOT NULL,
                ts DOUBLE PRECISION NOT NULL,
                wallet TEXT NOT NULL,
                chain TEXT NOT NULL,
                symbol TEXT NOT NULL,
                session_id BIGINT NOT NULL,
                base_token TEXT NOT NULL,
                quote_token TEXT NOT NULL,
                pnl_currency TEXT NOT NULL,
                entry_price DOUBLE PRECISION NOT NULL,
                exit_price DOUBLE PRECISION NOT NULL,
                quantity DOUBLE PRECISION NOT NULL,
                gross_profit DOUBLE PRECISION NOT NULL,
                fee_cost DOUBLE PRECISION NOT NULL,
                checkpoint DOUBLE PRECISION NOT NULL,
                net_profit DOUBLE PRECISION NOT NULL,
                status TEXT NOT NULL,
                details JSONB
            );
            CREATE INDEX IF NOT EXISTS idx_trade_outcomes_wallet_ts
            ON trade_outcomes(wallet, ts);
            CREATE INDEX IF NOT EXISTS idx_trade_outcomes_ts
            ON trade_outcomes(ts);
            """,
            """
            CREATE TABLE IF NOT EXISTS metrics (
                id BIGSERIAL PRIMARY KEY,
                ts DOUBLE PRECISION,
                stage TEXT,
                category TEXT,
                name TEXT,
                value DOUBLE PRECISION,
                meta JSONB
            );
            CREATE INDEX IF NOT EXISTS idx_metrics_stage_ts ON metrics(stage, ts);
            CREATE INDEX IF NOT EXISTS idx_metrics_ts ON metrics(ts);
            """,
            """
            CREATE TABLE IF NOT EXISTS feedback_events (
                id BIGSERIAL PRIMARY KEY,
                ts DOUBLE PRECISION,
                source TEXT,
                severity TEXT,
                label TEXT,
                details JSONB
            );
            CREATE INDEX IF NOT EXISTS idx_feedback_source_ts ON feedback_events(source, ts);
            CREATE INDEX IF NOT EXISTS idx_feedback_ts ON feedback_events(ts);
            """,
            """
            CREATE TABLE IF NOT EXISTS advisories (
                id BIGSERIAL PRIMARY KEY,
                ts DOUBLE PRECISION,
                scope TEXT,
                topic TEXT,
                severity TEXT,
                message TEXT,
                recommendation TEXT,
                meta JSONB,
                resolved BOOLEAN DEFAULT FALSE,
                resolved_ts DOUBLE PRECISION
            );
            CREATE INDEX IF NOT EXISTS idx_advisories_resolved_ts ON advisories(resolved, ts);
            """,
            """
            CREATE TABLE IF NOT EXISTS organism_snapshots (
                ts DOUBLE PRECISION PRIMARY KEY,
                payload JSONB
            );
            """,
            """
            CREATE TABLE IF NOT EXISTS pair_suppression (
                symbol TEXT PRIMARY KEY,
                reason TEXT,
                strikes INTEGER DEFAULT 1,
                last_failure DOUBLE PRECISION,
                release_ts DOUBLE PRECISION,
                metadata JSONB
            );
            """,
            """
            CREATE TABLE IF NOT EXISTS pair_adjustments (
                symbol TEXT PRIMARY KEY,
                priority INTEGER DEFAULT 0,
                enter_offset DOUBLE PRECISION DEFAULT 0.0,
                exit_offset DOUBLE PRECISION DEFAULT 0.0,
                size_multiplier DOUBLE PRECISION DEFAULT 1.0,
                margin_offset DOUBLE PRECISION DEFAULT 0.0,
                allocation_multiplier DOUBLE PRECISION DEFAULT 1.0,
                label_scale DOUBLE PRECISION DEFAULT 1.0,
                updated DOUBLE PRECISION DEFAULT EXTRACT(EPOCH FROM NOW()),
                details JSONB
            );
            """,
        ]
        with self._conn:
            for stmt in stmts:
                self._conn.execute(stmt)
    @contextmanager
    def _cursor(self):
        with self._lock:
            cur = self._conn.cursor()
            try:
                yield cur
            finally:
                cur.close()

    # ------------------------------------------------------------------
    # KV utilities (for model state)
    # ------------------------------------------------------------------

    def load_state(self) -> Dict[str, Any]:
        with self._cursor() as cur:
            cur.execute("SELECT value FROM kv_store WHERE key = ?", ("state",))
            row = cur.fetchone()
            if not row or row["value"] is None:
                return {}
            try:
                return json.loads(row["value"])
            except Exception:
                return {}

    def save_state(self, state: Dict[str, Any]) -> None:
        payload = json.dumps(state or {})
        with self._conn:
            self._conn.execute(
                "INSERT INTO kv_store(key, value) VALUES(?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                ("state", payload),
            )

    def set_json(self, key: str, payload: Any) -> None:
        data = json.dumps(payload or {})
        with self._conn:
            self._conn.execute(
                "INSERT INTO kv_store(key, value) VALUES(?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (str(key), data),
            )

    def get_json(self, key: str) -> Optional[Any]:
        with self._cursor() as cur:
            cur.execute("SELECT value FROM kv_store WHERE key=?", (str(key),))
            row = cur.fetchone()
        if not row or row["value"] is None:
            return None
        try:
            return json.loads(row["value"])
        except Exception:
            return None

    def get_json_many(self, keys: Sequence[str]) -> Dict[str, Any]:
        """Read many KV keys, bounding how long the database lock is HELD.

        The previous version acquired the lock once and then ran one
        ``execute`` per key inside that single acquisition. Reducing the
        number of acquisitions is the wrong target: the feed does not need
        the lock taken fewer times, it needs it RELEASED more often. Holding
        it across the whole list turned N short holds the feed could
        interleave between into one hold of the same total length that
        nothing can interleave, so the worst-case starvation scaled with
        ``len(keys)`` -- and the news call sites pass a cartesian product of
        days x symbols. Measured p682: one such call held the lock while
        every other thread in the process queued behind it.

        So: one statement per chunk, the lock released between chunks, and
        the JSON decode moved OUT of the locked region. The chunk also keeps
        the parameter count under SQLite's variable limit.
        """
        out: Dict[str, Any] = {}
        seen: set = set()
        wanted: list = []
        for k in keys:
            k = str(k)
            if k not in seen:
                seen.add(k)
                wanted.append(k)
        if not wanted:
            return out
        chunk_size = 400
        for start in range(0, len(wanted), chunk_size):
            chunk = wanted[start:start + chunk_size]
            placeholders = ",".join("?" * len(chunk))
            with self._cursor() as cur:
                cur.execute(
                    "SELECT key, value FROM kv_store WHERE key IN (%s)" % placeholders,
                    chunk,
                )
                rows = cur.fetchall()
            # Decode outside the lock -- json.loads on a wide read is not free.
            for row in rows:
                value = row["value"]
                if value is None:
                    continue
                try:
                    out[row["key"]] = json.loads(value)
                except Exception:
                    continue
        return out

    def set_json_many(self, payloads: Mapping[str, Any]) -> None:
        """Write many KV keys in one transaction, one lock acquisition."""
        if not payloads:
            return
        rows = [(str(k), json.dumps(v or {})) for k, v in payloads.items()]
        with self._conn:
            self._conn.executemany(
                "INSERT INTO kv_store(key, value) VALUES(?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                rows,
            )

    def set_control_flag(self, key: str, value: Any) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO control_flags(key, value, updated)
                VALUES(?, ?, strftime('%s','now'))
                ON CONFLICT(key) DO UPDATE SET
                    value=excluded.value,
                    updated=excluded.updated
                """,
                (str(key), "" if value is None else str(value)),
            )

    def get_control_flag(self, key: str) -> Optional[str]:
        with self._cursor() as cur:
            cur.execute("SELECT value FROM control_flags WHERE key=?", (str(key),))
            row = cur.fetchone()
        if not row:
            return None
        return row["value"]

    def clear_control_flag(self, key: str) -> None:
        with self._conn:
            self._conn.execute("DELETE FROM control_flags WHERE key=?", (str(key),))

    # ------------------------------------------------------------------
    # Market stream helpers
    # ------------------------------------------------------------------

    def list_market_pairs_since(self, start_ts: float) -> List[Tuple[str, str]]:
        with self._cursor() as cur:
            cur.execute(
                "SELECT DISTINCT symbol, chain FROM market_stream WHERE ts >= ?",
                (float(start_ts),),
            )
            rows = cur.fetchall()
        return [(row["symbol"], row["chain"]) for row in rows]

    def feed_tick_times(
        self,
        chain: str,
        *,
        since_ts: float,
        until_ts: float,
        exclude_symbol: Optional[str] = None,
        limit: int = 5000,
    ) -> List[float]:
        """Tick timestamps across the WHOLE feed in a window, ascending.

        Answers "was the pipeline up?" rather than "was this symbol covered?".
        A gap in one symbol means something completely different depending on
        that answer: if every other symbol was ticking, the symbol has lost
        coverage; if nothing ticked at all, the feed was down and the gap says
        nothing about the symbol.

        ``exclude_symbol`` leaves the symbol under test out, so its own ticks
        cannot make its own outage look survivable.
        """
        query = (
            "SELECT ts FROM market_stream WHERE chain=? AND ts > ? AND ts < ? "
            "AND price > 0"
        )
        params: List[Any] = [chain, float(since_ts), float(until_ts)]
        if exclude_symbol:
            query += " AND symbol <> ?"
            params.append(str(exclude_symbol))
        query += " ORDER BY ts ASC LIMIT ?"
        params.append(int(max(1, limit)))
        with self._cursor() as cur:
            cur.execute(query, tuple(params))
            rows = cur.fetchall()
        return [float(row["ts"]) for row in rows]

    def get_market_price(
        self,
        symbol: str,
        chain: str,
        *,
        ts: Optional[float] = None,
        after: bool = True,
    ) -> Optional[Tuple[float, float, Optional[float]]]:
        query = "SELECT price, ts, volume FROM market_stream WHERE symbol=? AND chain=?"
        params: List[Any] = [symbol, chain]
        if ts is not None:
            comparator = ">=" if after else "<="
            query += f" AND ts {comparator} ?"
            params.append(float(ts))
        order = "ASC" if after else "DESC"
        query += f" ORDER BY ts {order} LIMIT 1"
        with self._cursor() as cur:
            cur.execute(query, tuple(params))
            row = cur.fetchone()
        if not row:
            return None
        return float(row["price"]), float(row["ts"]), row["volume"]

    def recent_market_prices(
        self,
        symbol: str,
        chain: str,
        *,
        since_ts: Optional[float] = None,
        limit: int = 25,
    ) -> List[Tuple[float, float]]:
        """Recent (price, ts) pairs, newest first.

        Callers corroborating an external quote need a DISTRIBUTION, not one
        sample: market_stream interleaves sources, and a source publishing a
        different denomination makes consecutive ticks alternate between right
        and wrong (AERO 0.5138 vs 1.14; MAMO 0.0105 vs 0.1723). A single
        lookup turns that into a coin flip.
        """
        query = "SELECT price, ts FROM market_stream WHERE symbol=? AND chain=? AND price > 0"
        params: List[Any] = [symbol, chain]
        if since_ts is not None:
            query += " AND ts >= ?"
            params.append(float(since_ts))
        query += " ORDER BY ts DESC LIMIT ?"
        params.append(int(max(1, limit)))
        with self._cursor() as cur:
            cur.execute(query, tuple(params))
            rows = cur.fetchall()
        return [(float(r["price"]), float(r["ts"])) for r in rows]

    def average_volume(self, symbol: str, chain: str, start_ts: float) -> Optional[float]:
        with self._cursor() as cur:
            cur.execute(
                """
                SELECT AVG(volume) AS avg_volume
                FROM market_stream
                WHERE symbol=? AND chain=? AND ts >= ?
                """,
                (symbol, chain, float(start_ts)),
            )
            row = cur.fetchone()
        if not row or row["avg_volume"] is None:
            return None
        return float(row["avg_volume"])

    # ------------------------------------------------------------------
    # Fills / execution feedback
    # ------------------------------------------------------------------

    def record_trade_fill(
        self,
        *,
        chain: str,
        symbol: str,
        expected_amount: float,
        executed_amount: float,
        expected_price: float,
        executed_price: float,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO trade_fills(ts, chain, symbol, expected_amount, executed_amount, expected_price, executed_price, details)
                VALUES(strftime('%s','now'), ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    chain,
                    symbol,
                    float(expected_amount),
                    float(executed_amount),
                    float(expected_price),
                    float(executed_price),
                    json.dumps(details or {}),
                ),
            )

    def fetch_trade_fills(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self._cursor() as cur:
            cur.execute(
                "SELECT ts, chain, symbol, expected_amount, executed_amount, expected_price, executed_price, details FROM trade_fills ORDER BY id DESC LIMIT ?",
                (int(limit),),
            )
            rows = cur.fetchall()
        results: List[Dict[str, Any]] = []
        for row in rows:
            entry = dict(row)
            try:
                entry["details"] = json.loads(entry.get("details") or "{}")
            except Exception:
                entry["details"] = {}
            results.append(entry)
        return results

    def reference_hourly_volume_usd(self, symbol: str) -> Optional[float]:
        """Independent hourly traded volume for a pair, in USD.

        The market_stream tick feed publishes price only, so the swap guard has
        no volume of its own to compare a trade against. Discovery swap probes
        carry the DexScreener pair reading (``volume_24h_usd``) that the tick
        path drops; converted to an hourly rate it gives the guard a real
        denominator instead of a fabricated one. Returns None when the pair has
        never been probed.
        """
        try:
            with self._cursor() as cur:
                cur.execute(
                    "SELECT metadata FROM discovery_swapprobe WHERE UPPER(symbol) = ? "
                    "ORDER BY id DESC LIMIT 20",
                    (str(symbol or "").upper(),),
                )
                rows = cur.fetchall()
        except Exception:
            return None
        for row in rows:
            raw = row["metadata"] if "metadata" in row.keys() else None
            try:
                meta = json.loads(raw) if isinstance(raw, str) else (raw or {})
            except Exception:
                continue
            if not isinstance(meta, dict):
                continue
            try:
                daily = float(meta.get("volume_24h_usd") or 0.0)
            except (TypeError, ValueError):
                continue
            if daily > 0:
                return daily / 24.0
        return None

    def record_trade_outcome(
        self,
        *,
        outcome_id: str,
        trade_id: str,
        wallet: str,
        chain: str,
        symbol: str,
        session_id: int,
        base_token: str,
        quote_token: str,
        pnl_currency: str,
        entry_price: float,
        exit_price: float,
        quantity: float,
        gross_profit: float,
        fee_cost: float,
        checkpoint: float,
        net_profit: float,
        status: str,
        details: Optional[Dict[str, Any]] = None,
        ts: Optional[float] = None,
    ) -> bool:
        """Atomically commit one economically completed outcome.

        ``outcome_id`` is an idempotency key. Concurrent/stale bot processes
        can therefore never count the same position exit twice.
        """
        with self._conn:
            cur = self._conn.execute(
                """
                INSERT INTO trade_outcomes(
                    outcome_id, trade_id, ts, wallet, chain, symbol, session_id,
                    base_token, quote_token, pnl_currency, entry_price,
                    exit_price, quantity, gross_profit, fee_cost, checkpoint,
                    net_profit, status, details
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(outcome_id) DO NOTHING
                RETURNING outcome_id
                """,
                (
                    str(outcome_id),
                    str(trade_id),
                    float(ts if ts is not None else time.time()),
                    str(wallet),
                    str(chain),
                    str(symbol),
                    int(session_id),
                    str(base_token),
                    str(quote_token),
                    str(pnl_currency),
                    float(entry_price),
                    float(exit_price),
                    float(quantity),
                    float(gross_profit),
                    float(fee_cost),
                    float(checkpoint),
                    float(net_profit),
                    str(status),
                    json.dumps(details or {}),
                ),
            )
            return cur.fetchone() is not None

    def fetch_trade_outcomes(
        self,
        *,
        wallet: Optional[str] = None,
        limit: int = 200,
    ) -> List[Dict[str, Any]]:
        where = "WHERE wallet=?" if wallet else ""
        params: List[Any] = [str(wallet)] if wallet else []
        params.append(max(1, int(limit)))
        with self._cursor() as cur:
            cur.execute(
                f"""
                SELECT outcome_id, trade_id, ts, wallet, chain, symbol,
                       session_id, base_token, quote_token, pnl_currency,
                       entry_price, exit_price, quantity, gross_profit,
                       fee_cost, checkpoint, net_profit, status, details
                FROM trade_outcomes
                {where}
                ORDER BY ts DESC
                LIMIT ?
                """,
                params,
            )
            rows = cur.fetchall()
        outcomes: List[Dict[str, Any]] = []
        for row in rows:
            entry = dict(row)
            try:
                raw_details = entry.get("details")
                entry["details"] = raw_details if isinstance(raw_details, dict) else json.loads(raw_details or "{}")
            except Exception:
                entry["details"] = {}
            outcomes.append(entry)
        return outcomes

    def trade_outcome_summary(self, wallet: str) -> Dict[str, Any]:
        with self._cursor() as cur:
            cur.execute(
                """
                SELECT COALESCE(SUM(CASE WHEN status='closed' THEN 1 ELSE 0 END), 0) AS closed,
                       COALESCE(SUM(CASE WHEN status='annulled' THEN 1 ELSE 0 END), 0) AS annulled,
                       COALESCE(SUM(CASE WHEN status='closed' THEN entry_price * quantity ELSE 0.0 END), 0.0) AS entry_turnover_usd,
                       COALESCE(SUM(CASE WHEN status='closed' THEN exit_price * quantity ELSE 0.0 END), 0.0) AS exit_turnover_usd,
                       COALESCE(SUM(CASE WHEN status='closed' THEN gross_profit ELSE 0.0 END), 0.0) AS gross_profit,
                       COALESCE(SUM(CASE WHEN status='closed' THEN net_profit ELSE 0.0 END), 0.0) AS net_profit,
                       COALESCE(SUM(CASE WHEN status='closed' THEN checkpoint ELSE 0.0 END), 0.0) AS checkpoint,
                       COALESCE(SUM(CASE WHEN status='closed' THEN fee_cost ELSE 0.0 END), 0.0) AS fees,
                       COALESCE(SUM(CASE WHEN status='closed' AND net_profit > 0 THEN 1 ELSE 0 END), 0) AS profitable,
                       COALESCE(SUM(CASE WHEN status='closed' AND net_profit <= 0 THEN 1 ELSE 0 END), 0) AS unprofitable,
                       MAX(CASE WHEN status='closed' THEN ts ELSE NULL END) AS updated_at
                FROM trade_outcomes
                WHERE wallet=?
                """,
                (str(wallet),),
            )
            row = cur.fetchone()
        payload = dict(row or {})
        closed = int(payload.get("closed") or 0)
        profitable = int(payload.get("profitable") or 0)
        fees = float(payload.get("fees") or 0.0)
        entry_turnover = float(payload.get("entry_turnover_usd") or 0.0)
        exit_turnover = float(payload.get("exit_turnover_usd") or 0.0)
        return {
            "closed": closed,
            "annulled": int(payload.get("annulled") or 0),
            "profitable": profitable,
            "unprofitable": int(payload.get("unprofitable") or 0),
            "entry_turnover_usd": entry_turnover,
            "exit_turnover_usd": exit_turnover,
            "turnover_usd": entry_turnover + exit_turnover,
            "gross_profit": float(payload.get("gross_profit") or 0.0),
            "fee_cost": fees,
            "fees": fees,
            "net_profit": float(payload.get("net_profit") or 0.0),
            "checkpoint": float(payload.get("checkpoint") or 0.0),
            "win_rate": profitable / closed if closed else 0.0,
            "updated_at": payload.get("updated_at"),
        }

    def latest_market_prices(self, symbols: Iterable[str]) -> Dict[str, float]:
        wanted = sorted({str(s or "").strip().upper() for s in symbols if str(s or "").strip()})
        if not wanted:
            return {}
        out: Dict[str, float] = {}
        with self._cursor() as cur:
            for sym in wanted:
                cur.execute(
                    "SELECT price FROM market_stream WHERE symbol=? ORDER BY ts DESC LIMIT 1",
                    (sym,),
                )
                row = cur.fetchone()
                if row is not None:
                    val = row["price"] if hasattr(row, "keys") and "price" in row.keys() else row[0]
                    try:
                        px = float(val or 0.0)
                    except (TypeError, ValueError):
                        px = 0.0
                    if math.isfinite(px) and px > 0.0:
                        out[sym] = px
        return out

    def settled_live_outcome_summary(self) -> Dict[str, Any]:
        from services.trading_accounting import summarize_settled_live_cursor

        with self._cursor() as cur:
            return summarize_settled_live_cursor(cur)

    def closed_ghost_trade_ids(self, trade_ids: Iterable[str]) -> set[str]:
        wanted = sorted({str(t or "").strip() for t in trade_ids if str(t or "").strip()})
        if not wanted:
            return set()
        ph = ",".join("?" * len(wanted))
        with self._cursor() as cur:
            cur.execute(
                f"SELECT trade_id FROM trade_outcomes WHERE wallet='ghost' AND status='closed' AND trade_id IN ({ph})",
                wanted,
            )
            rows = cur.fetchall() or []
            out: set[str] = set()
            for r in rows:
                val = r["trade_id"] if hasattr(r, "keys") and "trade_id" in r.keys() else r[0]
                if val:
                    out.add(str(val))
            return out

    # ------------------------------------------------------------------
    # Balance operations
    # ------------------------------------------------------------------

    def upsert_balances(self, entries: Sequence[Dict[str, Any]]) -> None:
        if not entries:
            return
        with self._conn:
            self._conn.executemany(
                """
                INSERT INTO balances
                    (wallet, chain, token, balance_hex, asof_block, ts,
                     decimals, quantity, usd_amount, symbol, name, updated_at, stale)
                VALUES
                    (:wallet, :chain, :token, :balance_hex, :asof_block, :ts,
                     :decimals, :quantity, :usd_amount, :symbol, :name, :updated_at, :stale)
                ON CONFLICT(wallet, chain, token) DO UPDATE SET
                    balance_hex=excluded.balance_hex,
                    asof_block=excluded.asof_block,
                    ts=excluded.ts,
                    decimals=excluded.decimals,
                    quantity=excluded.quantity,
                    usd_amount=excluded.usd_amount,
                    stale=excluded.stale,
                    symbol=CASE WHEN excluded.symbol IS NOT NULL AND excluded.symbol!=''
                                THEN excluded.symbol ELSE balances.symbol END,
                    name=CASE WHEN excluded.name IS NOT NULL AND excluded.name!=''
                              THEN excluded.name ELSE balances.name END,
                    updated_at=excluded.updated_at;
                """,
                entries,
            )

    def fetch_balances(self, wallet: str, chain: str) -> List[sqlite3.Row]:
        with self._cursor() as cur:
            cur.execute(
                "SELECT * FROM balances WHERE wallet=? AND chain=? ORDER BY token",
                (_lower(wallet), _lower(chain)),
            )
            return cur.fetchall()

    def fetch_balances_flat(
        self,
        *,
        wallet: Optional[str] = None,
        chains: Optional[Iterable[str]] = None,
        include_zero: bool = False,
    ) -> List[sqlite3.Row]:
        where: List[str] = []
        params: List[Any] = []
        if wallet:
            where.append("wallet=?")
            params.append(_lower(wallet))
        if chains:
            chains_l = [_lower(ch) for ch in chains]
            placeholders = ",".join("?" for _ in chains_l)
            where.append(f"chain IN ({placeholders})")
            params.extend(chains_l)
        if not include_zero:
            where.append("(quantity IS NOT NULL AND quantity != '0')")
        clause = f"WHERE {' AND '.join(where)}" if where else ""
        query = f"""
            SELECT wallet, chain, token, quantity, usd_amount, symbol, updated_at
            FROM balances
            {clause}
            ORDER BY wallet, chain, token;
        """
        with self._cursor() as cur:
            cur.execute(query, params)
            return cur.fetchall()

    def delete_balances(self, wallet: str, chain: str, tokens: Sequence[str]) -> None:
        if not tokens:
            return
        params = [_lower(wallet), _lower(chain)] + [_lower(t) for t in tokens]
        placeholders = ",".join("?" for _ in tokens)
        with self._conn:
            self._conn.execute(
                f"DELETE FROM balances WHERE wallet=? AND chain=? AND token IN ({placeholders})",
                params,
            )

    def delete_balances_except(self, wallet: str, chain: str, keep_tokens: Sequence[str]) -> None:
        wallet_l = _lower(wallet)
        chain_l = _lower(chain)
        with self._conn:
            if keep_tokens:
                placeholders = ",".join("?" for _ in keep_tokens)
                params = [wallet_l, chain_l] + [_lower(tok) for tok in keep_tokens]
                query = f"DELETE FROM balances WHERE wallet=? AND chain=? AND token NOT IN ({placeholders})"
                self._conn.execute(query, params)
            else:
                self._conn.execute(
                    "DELETE FROM balances WHERE wallet=? AND chain=?",
                    (wallet_l, chain_l),
                )

    # ------------------------------------------------------------------
    # Transfer operations
    # ------------------------------------------------------------------

    def fetch_transfers(self, wallet: str, chain: str) -> Tuple[List[sqlite3.Row], int, Optional[str]]:
        wallet_l = _lower(wallet)
        chain_l = _lower(chain)
        with self._cursor() as cur:
            cur.execute(
                "SELECT * FROM transfers WHERE wallet=? AND chain=? ORDER BY block, log_index",
                (wallet_l, chain_l),
            )
            rows = cur.fetchall()
            cur.execute(
                "SELECT MAX(block) AS last_block, MAX(ts) AS last_ts FROM transfers WHERE wallet=? AND chain=?",
                (wallet_l, chain_l),
            )
            meta = cur.fetchone() or {"last_block": 0, "last_ts": None}
        return rows, int(meta["last_block"] or 0), meta["last_ts"]

    def fetch_transfers_since(self, wallet: str, chain: str, since_block: int) -> List[sqlite3.Row]:
        with self._cursor() as cur:
            cur.execute(
                "SELECT token FROM transfers WHERE wallet=? AND chain=? AND block>?;",
                (_lower(wallet), _lower(chain), int(since_block)),
            )
            return cur.fetchall()

    def popular_transfer_tokens(
        self,
        wallet: str,
        chain: str,
        *,
        limit: int = 8,
        since_ts: Optional[float] = None,
    ) -> List[sqlite3.Row]:
        """
        Return the most recently seen tokens for a wallet/chain, ordered by recency
        (inserted_at) and latest block height. Used by realtime refreshers so we can
        keep balances for actively traded tokens up-to-date without rescanning every
        asset on each tick.
        """
        wallet_l = _lower(wallet)
        chain_l = _lower(chain)
        lim = max(1, int(limit or 1))
        clause = "WHERE wallet=? AND chain=? AND token IS NOT NULL AND token <> ''"
        params: List[Any] = [wallet_l, chain_l]
        if since_ts is not None:
            clause += " AND COALESCE(inserted_at, 0) >= ?"
            params.append(float(since_ts))
        query = f"""
            SELECT
                token,
                MAX(block)          AS last_block,
                MAX(COALESCE(inserted_at, 0)) AS last_seen,
                COUNT(*)            AS cnt
            FROM transfers
            {clause}
            GROUP BY token
            ORDER BY last_seen DESC, last_block DESC, cnt DESC
            LIMIT ?
        """
        params.append(lim)
        with self._cursor() as cur:
            cur.execute(query, params)
            return cur.fetchall()

    def merge_transfers(self, wallet: str, chain: str, new_items: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        if not new_items:
            rows, last_block, last_ts = self.fetch_transfers(wallet, chain)
            return {
                "wallet": _lower(wallet),
                "chain": _lower(chain),
                "last_block": last_block,
                "last_ts": last_ts,
                "items": [dict(r) for r in rows],
            }
        wallet_l = _lower(wallet)
        chain_l = _lower(chain)
        transformed: List[Dict[str, Any]] = []
        for item in new_items:
            h = item.get("hash") or item.get("transactionHash") or ""
            log_idx = item.get("logIndex")
            if log_idx is None:
                uid = item.get("uniqueId")
                if isinstance(uid, str) and ":" in uid:
                    try:
                        log_idx = int(uid.rsplit(":", 1)[-1])
                    except Exception:
                        log_idx = None
            try:
                log_idx = int(log_idx)
            except Exception:
                log_idx = None
            uid = item.get("uniqueId")
            if isinstance(uid, str) and uid:
                dedupe_id = uid
            elif h and log_idx is not None:
                dedupe_id = f"{h}:{log_idx}"
            else:
                rc = ((item.get("rawContract") or {}).get("address")) or item.get("erc20Contract") or ""
                ts = ((item.get("metadata") or {}).get("blockTimestamp")) or item.get("timestamp") or ""
                dedupe_id = f"{h}:{rc}:{ts}"
            blk = item.get("blockNum") or item.get("blockNumber") or (item.get("metadata") or {}).get("block") or 0
            block_i = _hex_to_int(blk)
            ts_val = (item.get("metadata") or {}).get("blockTimestamp") or item.get("timestamp")
            token_addr = (
                (item.get("rawContract") or {}).get("address")
                or item.get("erc20Contract")
                or item.get("contract")
                or ""
            )
            transformed.append(
                {
                    "wallet": wallet_l,
                    "chain": chain_l,
                    "id": dedupe_id,
                    "hash": h,
                    "log_index": log_idx,
                    "block": block_i,
                    "ts": ts_val,
                    "from_addr": _lower(item.get("from") or item.get("fromAddress")),
                    "to_addr": _lower(item.get("to") or item.get("toAddress")),
                    "token": _lower(token_addr),
                    "value": item.get("value") if "value" in item else item.get("amount"),
                }
            )
        with self._conn:
            self._conn.executemany(
                """
                INSERT INTO transfers
                    (wallet, chain, id, hash, log_index, block, ts, from_addr, to_addr, token, value)
                VALUES
                    (:wallet, :chain, :id, :hash, :log_index, :block, :ts, :from_addr, :to_addr, :token, :value)
                ON CONFLICT(id) DO UPDATE SET
                    block=excluded.block,
                    ts=excluded.ts,
                    from_addr=excluded.from_addr,
                    to_addr=excluded.to_addr,
                    token=excluded.token,
                    value=excluded.value;
                """,
                transformed,
            )
        rows, last_block, last_ts = self.fetch_transfers(wallet_l, chain_l)
        return {
            "wallet": wallet_l,
            "chain": chain_l,
            "last_block": last_block,
            "last_ts": last_ts,
            "items": [dict(r) for r in rows],
        }

    # ------------------------------------------------------------------
    # Price operations
    # ------------------------------------------------------------------

    def fetch_price(self, chain: str, token: str) -> Optional[sqlite3.Row]:
        with self._cursor() as cur:
            cur.execute("SELECT * FROM prices WHERE chain=? AND token=?", (_lower(chain), _lower(token)))
            return cur.fetchone()

    def fetch_prices(self, chain: str, tokens: Sequence[str]) -> List[sqlite3.Row]:
        if not tokens:
            return []
        placeholders = ",".join("?" for _ in tokens)
        params = [_lower(chain)] + [_lower(t) for t in tokens]
        query = f"SELECT * FROM prices WHERE chain=? AND token IN ({placeholders})"
        with self._cursor() as cur:
            cur.execute(query, params)
            return cur.fetchall()

    def upsert_prices(self, entries: Sequence[Tuple[str, str, str, str, float]]) -> None:
        if not entries:
            return
        sanitized = self._sanitize_price_entries(entries)
        if not sanitized:
            return
        try:
            self._write_price_rows(sanitized)
            return
        except sqlite3.Error as exc:
            _log_db_warning(
                "bulk price upsert failed; retrying individually",
                {"error": str(exc), "rows": len(sanitized)},
            )
        failures: List[Tuple[Tuple[str, str, float, str, float], str]] = []
        for entry in sanitized:
            try:
                self._write_price_rows([entry])
            except sqlite3.Error as exc:
                failures.append((entry, str(exc)))
        if failures and len(failures) == len(sanitized):
            raise RuntimeError(f"price upsert failed: {failures[0][1]}") from None
        if failures:
            _log_db_warning(
                "dropped invalid price rows",
                {"failures": len(failures)},
            )
    def _write_price_rows(self, entries: Sequence[Tuple[str, str, float, str, float]]) -> None:
        if not entries:
            return
        with self._lock:
            with self._conn:
                self._conn.executemany(
                    """
                    INSERT INTO prices (chain, token, usd, source, ts)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(chain, token) DO UPDATE SET
                        usd=excluded.usd,
                        source=excluded.source,
                        ts=excluded.ts;
                    """,
                    entries,
                )

    def _sanitize_price_entries(
        self, entries: Sequence[Tuple[str, str, Any, Any, Any]]
    ) -> List[Tuple[str, str, float, str, float]]:
        sanitized: List[Tuple[str, str, float, str, float]] = []
        now = time.time()
        for entry in entries:
            if not isinstance(entry, (tuple, list)) or len(entry) != 5:
                continue
            chain, token, usd, source, ts = entry
            chain_l = _lower(chain)
            token_l = _lower(token)
            if not chain_l or not token_l:
                continue
            try:
                usd_float = float(usd)
            except Exception:
                continue
            if not math.isfinite(usd_float):
                continue
            try:
                ts_float = float(ts) if ts is not None else now
            except Exception:
                ts_float = now
            sanitized.append((chain_l, token_l, usd_float, str(source or "unknown"), ts_float))
        return sanitized

    # ------------------------------------------------------------------
    # Trading / experiment utilities
    # ------------------------------------------------------------------

    def log_trade(self, *, wallet: str, chain: str, symbol: str, action: str, status: str, details: Dict[str, Any]) -> int:
        with self._conn:
            cur = self._conn.execute(
                """
                INSERT INTO trading_ops(ts, wallet, chain, symbol, action, status, details)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (time.time(), wallet, chain, symbol, action, status, json.dumps(details or {})),
            )
            return cur.lastrowid

    def record_experiment(self, name: str, status: str, params: Dict[str, Any], results: Optional[Dict[str, Any]] = None) -> int:
        with self._conn:
            cur = self._conn.execute(
                """
                INSERT INTO experiments(name, status, params, results, created, updated)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (name, status, json.dumps(params or {}), json.dumps(results or {}), time.time(), time.time()),
            )
            return cur.lastrowid

    def update_experiment(self, exp_id: int, *, status: Optional[str] = None, results: Optional[Dict[str, Any]] = None) -> None:
        assignments: List[str] = []
        params: List[Any] = []
        if status is not None:
            assignments.append("status=?")
            params.append(status)
        if results is not None:
            assignments.append("results=?")
            params.append(json.dumps(results))
        assignments.append("updated=?")
        params.append(time.time())
        params.append(exp_id)
        with self._conn:
            self._conn.execute(
                f"UPDATE experiments SET {', '.join(assignments)} WHERE id=?",
                params,
            )

    def register_model_version(
        self,
        version: str,
        metrics: Dict[str, Any],
        path: str,
        *,
        activate: bool = False,
        provenance: Optional[str] = None,
    ) -> int:
        """Record one write of a model artifact.

        ``provenance`` names WHICH WRITER produced it -- "promotion",
        "bootstrap_build", "asset_vocab_expansion". Three code paths write
        models/active_model.keras and only promotion trains anything, so a row
        that does not say which one wrote it cannot attribute the next head
        regression to an artifact. It is folded into ``metrics`` rather than
        given a column so existing stores need no migration; callers read it
        back as ``json.loads(row["metrics"])["provenance"]``.
        """
        metrics = dict(metrics or {})
        if provenance:
            metrics.setdefault("provenance", str(provenance))
        with self._conn:
            cur = self._conn.execute(
                """
                INSERT INTO model_versions(version, created, metrics, path, is_active)
                VALUES (?, ?, ?, ?, ?)
                """,
                (version, time.time(), json.dumps(metrics or {}), path, bool(activate)),
            )
            if activate:
                self._conn.execute(
                    "UPDATE model_versions SET is_active=? WHERE id != ?",
                    (False, cur.lastrowid),
                )
            return cur.lastrowid

    def set_active_model(self, model_id: int) -> None:
        with self._conn:
            self._conn.execute("UPDATE model_versions SET is_active=?", (False,))
            self._conn.execute("UPDATE model_versions SET is_active=? WHERE id=?", (True, model_id))

    def purge_rejected_models(self) -> int:
        """
        Remove non-active candidate models from the registry to keep the store lean.
        """
        try:
            with self._conn:
                cur = self._conn.execute(
                    "DELETE FROM model_versions WHERE is_active=? AND version LIKE ?",
                    (False, "candidate-%"),
                )
                return int(getattr(cur, "rowcount", 0) or 0)
        except Exception:
            return 0

    _MARKET_STREAM_RETENTION_SEC = max(
        3600.0, float(os.getenv("MARKET_STREAM_RETENTION_SEC", str(24 * 3600)))
    )
    _market_stream_last_prune: float = 0.0

    def _maybe_prune_market_stream(self, now: float) -> None:
        """Drop market stream ticks past the retention window (default 24h), at most once every 30 minutes."""
        if now - self._market_stream_last_prune < 1800.0:
            return
        self._market_stream_last_prune = now
        cutoff = now - self._MARKET_STREAM_RETENTION_SEC
        try:
            with self._lock:
                with self._conn:
                    self._conn.execute("DELETE FROM market_stream WHERE ts < ?", (cutoff,))
        except Exception:
            pass

    def insert_market_sample(self, chain: str, symbol: str, price: float, volume: float, raw: Dict[str, Any]) -> None:
        now = time.time()
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO market_stream(ts, chain, symbol, price, volume, raw)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (now, chain, symbol, price, volume, json.dumps(raw or {})),
            )
        self._maybe_prune_market_stream(now)

    def fetch_market_samples(self, limit: int = 512) -> List[Dict[str, Any]]:
        with self._cursor() as cur:
            cur.execute(
                "SELECT ts, chain, symbol, price, volume, raw FROM market_stream ORDER BY ts DESC LIMIT ?",
                (limit,),
            )
            rows = cur.fetchall()
            # attempt to decode raw JSON lazily for convenience
            decoded = []
            for row in rows:
                raw = row["raw"]
                parsed = raw
                if isinstance(raw, str):
                    try:
                        parsed = json.loads(raw)
                    except Exception:
                        parsed = raw
                decoded.append(
                    {
                        "ts": row["ts"],
                        "chain": row["chain"],
                        "symbol": row["symbol"],
                        "price": row["price"],
                        "volume": row["volume"],
                        "raw": parsed,
                    }
                )
            return decoded

    def fetch_market_samples_for(self, symbol: str, limit: int = 512) -> List[Dict[str, Any]]:
        with self._cursor() as cur:
            cur.execute(
                """
                SELECT ts, chain, symbol, price, volume, raw
                FROM market_stream
                WHERE symbol = ?
                ORDER BY ts DESC
                LIMIT ?
                """,
                (symbol, limit),
            )
            rows = cur.fetchall()
        decoded: List[Dict[str, Any]] = []
        for row in rows:
            raw = row["raw"]
            parsed = raw
            if isinstance(raw, str):
                try:
                    parsed = json.loads(raw)
                except Exception:
                    parsed = raw
            decoded.append(
                {
                    "ts": row["ts"],
                    "chain": row["chain"],
                    "symbol": row["symbol"],
                    "price": row["price"],
                    "volume": row["volume"],
                    "raw": parsed,
                }
            )
        return decoded

    def fetch_recent_pairs(self, *, horizon_sec: int = 24 * 3600, limit: int = 200) -> List[Dict[str, Any]]:
        cutoff = time.time() - max(0, float(horizon_sec))
        query = """
            SELECT chain, symbol, MAX(ts) AS last_ts
            FROM market_stream
            WHERE ts >= ?
            GROUP BY chain, symbol
            ORDER BY last_ts DESC
            LIMIT ?
        """
        with self._cursor() as cur:
            cur.execute(query, (cutoff, int(limit)))
            rows = cur.fetchall()
        return [{"chain": row["chain"], "symbol": row["symbol"], "last_ts": row["last_ts"]} for row in rows]

    # ------------------------------------------------------------------
    # Metrics & feedback
    # ------------------------------------------------------------------

    def record_metrics(
        self,
        *,
        stage: str,
        metrics: Dict[str, Any],
        category: str = "general",
        meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        if not metrics:
            return
        ts = time.time()
        payload = json.dumps(meta or {})
        rows: List[Tuple[float, str, str, str, float, str]] = []
        for name, value in metrics.items():
            try:
                numeric_value = float(value)
            except Exception:
                continue
            if not math.isfinite(numeric_value):
                continue
            rows.append((ts, stage, category, str(name), numeric_value, payload))
        if not rows:
            return
        self._buffer_metrics(rows)

    # ------------------------------------------------------------------
    # Metrics write path: buffered, flushed off the caller's thread
    # ------------------------------------------------------------------
    #
    # `record_metrics` used to do a synchronous executemany plus a COMMIT
    # inline, and production calls it from the asyncio loop thread
    # (trading/metrics.py -> trading/bot.py _run_wallet_sync/_handle_sample).
    # Measured 2026-09-26 against the live store: **93.6 sqlite commits per
    # minute** from metrics alone, 5 rows each (28,029 rows / 5,618 distinct
    # ts in one hour), on a 41 GB WAL database. py-spy caught the loop thread
    # parked in that executemany twice. The loop cannot service the tape while
    # it waits on a commit, and the starvation is intermittent because the
    # commit latency is.
    #
    # So the row build stays on the caller (it is pure CPU and microseconds)
    # and the transaction moves to one daemon thread that coalesces every
    # pending call into a single executemany. That drops the commit rate by
    # roughly the flush interval times the call rate -- ~94/min to ~30/min at
    # the 2 s default -- and, more importantly, takes the loop thread off the
    # critical path entirely.
    #
    # Two things this deliberately does NOT do, both because the item that
    # scoped it falsified them with measurements first: it does not tune
    # sqlite (indexed reads were 6.5/0.0/0.1/0.4 ms) and it does not
    # checkpoint the WAL (BEGIN IMMEDIATE took the write lock in 0.5 ms, so
    # there is no contention to relieve). This is a throughput fix.

    #: Flush cadence for the buffered metrics writer.
    _METRICS_FLUSH_INTERVAL_SEC = max(
        0.1, float(os.getenv("METRICS_FLUSH_INTERVAL_SEC", "2.0"))
    )
    #: Hard cap on buffered rows. A process that stops draining must not grow
    #: without bound -- [20e2f185] warns that intermittent starvation already
    #: looks like a leak, and an unbounded buffer would make that real.
    _METRICS_BUFFER_MAX = max(
        1000, int(float(os.getenv("METRICS_BUFFER_MAX", "50000")))
    )

    def _buffer_metrics(self, rows: List[Tuple[float, str, str, str, float, str]]) -> None:
        """Queue metric rows for the background flusher. Never touches sqlite."""
        buffer_lock = getattr(self, "_metrics_buffer_lock", None)
        if buffer_lock is None:
            # Instances built before this attribute existed (or a subclass that
            # skipped __init__) still have to work: fall back to writing inline
            # rather than dropping the rows.
            self._flush_metric_rows(rows)
            return
        dropped = 0
        with buffer_lock:
            self._metrics_buffer.extend(rows)
            overflow = len(self._metrics_buffer) - self._METRICS_BUFFER_MAX
            if overflow > 0:
                del self._metrics_buffer[:overflow]
                dropped = overflow
                self._metrics_dropped += overflow
        if dropped:
            _log_db_warning(
                "metrics buffer overflow; oldest rows dropped",
                {"dropped": dropped, "total_dropped": self._metrics_dropped},
            )
        self._ensure_metrics_flusher()

    def _ensure_metrics_flusher(self) -> None:
        if self._metrics_stop.is_set():
            # Stopped means stopped: do not resurrect the thread, and do not
            # let it take a parting flush after a caller asked it to stand down.
            return
        thread = getattr(self, "_metrics_flusher", None)
        if thread is not None and thread.is_alive():
            return
        with self._lock:
            thread = getattr(self, "_metrics_flusher", None)
            if thread is not None and thread.is_alive():
                return
            try:
                thread = threading.Thread(
                    target=self._metrics_flush_loop,
                    name="metrics-flusher",
                    daemon=True,
                )
                thread.start()
            except Exception as exc:  # pragma: no cover - thread budget exhausted
                self._metrics_flusher = None
                _log_db_warning("metrics flusher could not start", {"error": str(exc)})
                return
            self._metrics_flusher = thread

    def _metrics_flush_loop(self) -> None:
        stop = self._metrics_stop
        while not stop.wait(self._METRICS_FLUSH_INTERVAL_SEC):
            self.flush_metrics()
        self.flush_metrics()

    def flush_metrics(self) -> int:
        """Write every buffered metric row. Returns the number written.

        Public and synchronous on purpose: read-your-writes matters to
        `fetch_metrics` and to tests, and both call this first.
        """
        buffer_lock = getattr(self, "_metrics_buffer_lock", None)
        if buffer_lock is None:
            return 0
        with buffer_lock:
            if not self._metrics_buffer:
                return 0
            rows = self._metrics_buffer
            self._metrics_buffer = []
        self._flush_metric_rows(rows)
        return len(rows)

    def _flush_metric_rows(
        self, rows: Sequence[Tuple[float, str, str, str, float, str]]
    ) -> None:
        if not rows:
            return
        try:
            with self._lock:
                with self._conn:
                    self._conn.executemany(
                        """
                        INSERT INTO metrics(ts, stage, category, name, value, meta)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        rows,
                    )
        except Exception as exc:
            _log_db_warning(
                "metrics insert failed",
                {"error": str(exc), "rows": len(rows)},
            )
        self._maybe_prune_metrics(rows[-1][0])

    #: Metrics older than this are dropped. They are diagnostics, not trading
    #: state -- nothing reads them beyond recent-window dashboards.
    _METRICS_RETENTION_SEC = max(
        3600.0, float(os.getenv("METRICS_RETENTION_SEC", str(48 * 3600)))
    )
    _metrics_last_prune: float = 0.0

    def _maybe_prune_metrics(self, now: float) -> None:
        """Drop metrics past the retention window, at most once an hour.

        The table grew at **100 rows per minute with no pruning at all** --
        144k a day, unbounded. Measured 2026-08-26: 191,548 rows spanning 5.1
        days inside a 3 GB database, alongside a production process climbing
        ~40 MB/minute. That matters here beyond tidiness: a strategy needs
        hours of uninterrupted uptime to accumulate the ghost trades that let
        it graduate, and an unbounded table eventually starves that run.

        Deliberately cheap: a timestamp check on the hot path, and a single
        DELETE at most hourly. Failures are swallowed -- losing a prune is
        recoverable, breaking a metrics write is not.
        """
        if now - self._metrics_last_prune < 3600.0:
            return
        self._metrics_last_prune = now
        cutoff = now - self._METRICS_RETENTION_SEC
        try:
            with self._lock:
                with self._conn:
                    self._conn.execute("DELETE FROM metrics WHERE ts < ?", (cutoff,))
        except Exception:
            pass

    def fetch_metrics(
        self,
        *,
        stage: Optional[str] = None,
        category: Optional[str] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        # Read-your-writes: the write path is buffered, so drain it first.
        self.flush_metrics()
        where: List[str] = []
        params: List[Any] = []
        if stage:
            where.append("stage=?")
            params.append(stage)
        if category:
            where.append("category=?")
            params.append(category)
        clause = f"WHERE {' AND '.join(where)}" if where else ""
        query = f"""
            SELECT ts, stage, category, name, value, meta
            FROM metrics
            {clause}
            ORDER BY ts DESC
            LIMIT ?
        """
        params.append(int(limit))
        with self._cursor() as cur:
            cur.execute(query, params)
            rows = cur.fetchall()
        out: List[Dict[str, Any]] = []
        for row in rows:
            meta_raw = row["meta"]
            try:
                meta = json.loads(meta_raw) if meta_raw else {}
            except Exception:
                meta = {}
            out.append(
                {
                    "ts": row["ts"],
                    "stage": row["stage"],
                    "category": row["category"],
                    "name": row["name"],
                    "value": row["value"],
                    "meta": meta,
                }
            )
        return out

    def record_feedback_event(
        self,
        *,
        source: str,
        severity: str,
        label: str,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        payload = json.dumps(details or {})
        try:
            with self._lock:
                with self._conn:
                    self._conn.execute(
                        """
                        INSERT INTO feedback_events(ts, source, severity, label, details)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (time.time(), source, severity, label, payload),
                    )
        except Exception as exc:
            _log_db_warning(
                "feedback insert failed",
                {"error": str(exc), "source": source, "label": label},
            )

    def fetch_feedback_events(
        self,
        *,
        sources: Optional[Sequence[str]] = None,
        severity: Optional[Sequence[str]] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        where: List[str] = []
        params: List[Any] = []
        if sources:
            placeholders = ",".join("?" for _ in sources)
            where.append(f"source IN ({placeholders})")
            params.extend(sources)
        if severity:
            placeholders = ",".join("?" for _ in severity)
            where.append(f"severity IN ({placeholders})")
            params.extend(severity)
        clause = f"WHERE {' AND '.join(where)}" if where else ""
        query = f"""
            SELECT ts, source, severity, label, details
            FROM feedback_events
            {clause}
            ORDER BY ts DESC
            LIMIT ?
        """
        params.append(int(limit))
        with self._cursor() as cur:
            cur.execute(query, params)
            rows = cur.fetchall()
        entries: List[Dict[str, Any]] = []
        for row in rows:
            details_raw = row["details"]
            try:
                details = json.loads(details_raw) if details_raw else {}
            except Exception:
                details = {}
            entries.append(
                {
                    "ts": row["ts"],
                    "source": row["source"],
                    "severity": row["severity"],
                    "label": row["label"],
                    "details": details,
                }
            )
        return entries

    def fetch_trades(
        self,
        *,
        limit: int = 200,
        statuses: Optional[Sequence[str]] = None,
        wallets: Optional[Sequence[str]] = None,
        symbol: Optional[str] = None,
        since_ts: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        where: List[str] = []
        params: List[Any] = []
        if statuses:
            placeholders = ",".join("?" for _ in statuses)
            where.append(f"status IN ({placeholders})")
            params.extend(statuses)
        if wallets:
            placeholders = ",".join("?" for _ in wallets)
            where.append(f"wallet IN ({placeholders})")
            params.extend(wallets)
        if symbol:
            where.append("symbol=?")
            params.append(symbol)
        if since_ts is not None:
            where.append("ts>=?")
            params.append(float(since_ts))
        clause = f"WHERE {' AND '.join(where)}" if where else ""
        query = f"""
            SELECT ts, wallet, chain, symbol, action, status, details
            FROM trading_ops
            {clause}
            ORDER BY ts DESC
            LIMIT ?
        """
        params.append(int(limit))
        with self._cursor() as cur:
            cur.execute(query, params)
            rows = cur.fetchall()
        trades: List[Dict[str, Any]] = []
        for row in rows:
            details_raw = row["details"]
            try:
                details = json.loads(details_raw) if details_raw else {}
            except Exception:
                details = {}
            trades.append(
                {
                    "ts": row["ts"],
                    "wallet": row["wallet"],
                    "chain": row["chain"],
                    "symbol": row["symbol"],
                    "action": row["action"],
                    "status": row["status"],
                    "details": details,
                }
            )
        return trades

    # ------------------------------------------------------------------
    # Advisory / recommendation helpers
    # ------------------------------------------------------------------

    def record_advisory(
        self,
        *,
        topic: str,
        message: str,
        severity: str = "info",
        scope: Optional[str] = None,
        recommendation: Optional[str] = None,
        meta: Optional[Dict[str, Any]] = None,
    ) -> int:
        payload = json.dumps(meta or {})
        ts = time.time()
        with self._conn:
            # An advisory represents a current condition, not an event log.
            # Refresh an existing open condition instead of accumulating a new
            # flashing warning every scheduler cycle.
            existing = self._conn.execute(
                """
                SELECT id FROM advisories
                WHERE resolved=? AND topic=? AND scope=?
                ORDER BY ts DESC LIMIT 1
                """,
                (False, topic, scope or ""),
            ).fetchone()
            if existing is not None:
                advisory_id = int(existing["id"])
                self._conn.execute(
                    """
                    UPDATE advisories
                    SET ts=?, severity=?, message=?, recommendation=?, meta=?
                    WHERE id=?
                    """,
                    (ts, severity, message, recommendation or "", payload, advisory_id),
                )
                return advisory_id
            cur = self._conn.execute(
                """
                INSERT INTO advisories(ts, scope, topic, severity, message, recommendation, meta, resolved)
                VALUES(?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (ts, scope or "", topic, severity, message, recommendation or "", payload, False),
            )
            return int(cur.lastrowid)

    def fetch_advisories(
        self,
        *,
        limit: int = 200,
        include_resolved: bool = False,
        severity: Optional[Sequence[str]] = None,
    ) -> List[Dict[str, Any]]:
        where: List[str] = []
        params: List[Any] = []
        if not include_resolved:
            where.append("resolved=?")
            params.append(False)
        if severity:
            placeholders = ",".join("?" for _ in severity)
            where.append(f"severity IN ({placeholders})")
            params.extend(severity)
        clause = f"WHERE {' AND '.join(where)}" if where else ""
        query = f"""
            SELECT id, ts, scope, topic, severity, message, recommendation, meta, resolved, resolved_ts
            FROM advisories
            {clause}
            ORDER BY resolved ASC, ts DESC
            LIMIT ?
        """
        params.append(int(limit))
        with self._cursor() as cur:
            cur.execute(query, params)
            rows = cur.fetchall()
        advisories: List[Dict[str, Any]] = []
        for row in rows:
            try:
                meta = json.loads(row["meta"] or "{}")
            except Exception:
                meta = {}
            advisories.append(
                {
                    "id": row["id"],
                    "ts": row["ts"],
                    "scope": row["scope"],
                    "topic": row["topic"],
                    "severity": row["severity"],
                    "message": row["message"],
                    "recommendation": row["recommendation"],
                    "meta": meta,
                    "resolved": bool(row["resolved"]),
                    "resolved_ts": row["resolved_ts"],
                }
            )
        return advisories

    def resolve_advisory(self, advisory_id: int) -> None:
        with self._conn:
            self._conn.execute(
                """
                UPDATE advisories
                SET resolved=?,
                    resolved_ts=strftime('%s','now')
                WHERE id=?;
                """,
                (True, int(advisory_id)),
            )

    # ------------------------------------------------------------------
    # Discovery helpers (Django-managed tables)
    # ------------------------------------------------------------------

    def discovery_status_counts(self) -> Dict[str, int]:
        try:
            with self._cursor() as cur:
                cur.execute(
                    "SELECT status, COUNT(*) as total FROM discovery_discoveredtoken GROUP BY status"
                )
                rows = cur.fetchall()
        except Exception:
            return {}
        return {row["status"]: int(row["total"]) for row in rows}

    def discovery_recent_events(self, limit: int = 50) -> List[Dict[str, Any]]:
        try:
            with self._cursor() as cur:
                cur.execute(
                    """
                    SELECT created_at, symbol, chain, source, bull_score, bear_score, liquidity_usd, volume_24h, price_change_24h
                    FROM discovery_discoveryevent
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    (int(limit),),
                )
                rows = cur.fetchall()
        except Exception:
            return []
        return [dict(row) for row in rows]

    def discovery_recent_honeypots(self, limit: int = 20) -> List[Dict[str, Any]]:
        try:
            with self._cursor() as cur:
                cur.execute(
                    """
                    SELECT created_at, symbol, chain, verdict, confidence
                    FROM discovery_honeypotcheck
                    WHERE verdict='honeypot'
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    (int(limit),),
                )
                rows = cur.fetchall()
        except Exception:
            return []
        return [dict(row) for row in rows]

    # ------------------------------------------------------------------
    # Organism snapshots
    # ------------------------------------------------------------------

    @staticmethod
    def _sanitize_for_json(obj):
        """Replace NaN/Inf with None so json.dumps produces valid JSON."""
        if isinstance(obj, float):
            if math.isnan(obj) or math.isinf(obj):
                return None
            return obj
        if isinstance(obj, dict):
            return {k: TradingDatabase._sanitize_for_json(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [TradingDatabase._sanitize_for_json(v) for v in obj]
        return obj

    def record_organism_snapshot(self, snapshot: Dict[str, Any]) -> None:
        ts = float(snapshot.get("timestamp") or time.time())
        payload = json.dumps(self._sanitize_for_json(snapshot))
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO organism_snapshots(ts, payload)
                VALUES(?, ?)
                ON CONFLICT(ts) DO UPDATE SET payload=excluded.payload
                """,
                (ts, payload),
            )

    def _cloud_snapshot_archive(self):
        """Cloud cold-read is opt-in; local SQLite remains the write source."""
        try:
            from services.cloud_snapshot_archive import get_cloud_snapshot_archive

            configured = (self.get_control_flag("hybrid_cloud_snapshot_reads_enabled") or "0")
            enabled = configured.strip().lower() in {"1", "true", "yes", "on"}
            if not enabled:
                return None
            return get_cloud_snapshot_archive(enabled=True)
        except Exception:  # noqa: BLE001
            _log_db_warning("cloud-snapshot-reader-unavailable", {})
            return None

    def fetch_latest_organism_snapshot(self) -> Optional[Dict[str, Any]]:
        with self._cursor() as cur:
            cur.execute("SELECT ts, payload FROM organism_snapshots ORDER BY ts DESC LIMIT 1")
            row = cur.fetchone()
        local_value = None
        local_ts = None
        if row:
            local_ts = float(row["ts"])
            try:
                local_value = json.loads(row["payload"])
            except Exception:
                pass
        archive = self._cloud_snapshot_archive()
        remote_ts = archive.latest_timestamp() if archive else None
        if archive and remote_ts is not None and (local_ts is None or remote_ts > local_ts):
            remote = archive.at_or_before(remote_ts)
            if remote:
                return remote["payload"]
        return local_value

    def fetch_organism_snapshot_at(self, ts: float) -> Optional[Dict[str, Any]]:
        with self._cursor() as cur:
            cur.execute(
                "SELECT ts, payload FROM organism_snapshots WHERE ts<=? ORDER BY ts DESC LIMIT 1",
                (float(ts),),
            )
            row = cur.fetchone()
        local_value = None
        local_ts = None
        if row:
            local_ts = float(row["ts"])
            try:
                local_value = json.loads(row["payload"])
            except Exception:
                pass
        archive = self._cloud_snapshot_archive()
        if archive:
            remote = archive.at_or_before(float(ts), after_ts=local_ts)
            if remote:
                return remote["payload"]
        return local_value

    def fetch_organism_history(
        self,
        *,
        start_ts: Optional[float] = None,
        end_ts: Optional[float] = None,
        limit: int = 200,
    ) -> List[Dict[str, Any]]:
        clauses = []
        params: List[Any] = []
        if start_ts is not None:
            clauses.append("ts >= ?")
            params.append(float(start_ts))
        if end_ts is not None:
            clauses.append("ts <= ?")
            params.append(float(end_ts))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        query = f"SELECT ts, payload FROM organism_snapshots {where} ORDER BY ts DESC LIMIT ?"
        params.append(int(limit))
        with self._cursor() as cur:
            cur.execute(query, params)
            rows = cur.fetchall()
        history: List[Dict[str, Any]] = []
        local_timestamps: set[float] = set()
        for row in rows:
            try:
                snapshot = json.loads(row["payload"])
                local_timestamps.add(float(row["ts"]))
                history.append((float(row["ts"]), snapshot))
            except Exception:
                continue
        missing = max(0, int(limit) - len(history))
        archive = self._cloud_snapshot_archive() if missing else None
        if archive:
            older = archive.history(
                start_ts=start_ts, end_ts=end_ts,
                exclude_ts=local_timestamps, limit=missing,
            )
            history.extend(
                (float(item["ts"]), item["payload"])
                for item in older
                if isinstance(item.get("payload"), dict)
            )
        history.sort(key=lambda item: item[0], reverse=True)
        return [snapshot for _, snapshot in history[:max(0, int(limit))]]

    # ------------------------------------------------------------------
    # Pair suppression (for unreliable market data)
    # ------------------------------------------------------------------

    def record_pair_suppression(
        self,
        symbol: str,
        reason: str,
        *,
        ttl_seconds: float = 6 * 3600,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        now = time.time()
        release_ts = now + max(float(ttl_seconds), 0.0)
        payload = json.dumps(metadata or {})
        symbol_u = symbol.upper()
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO pair_suppression (symbol, reason, strikes, last_failure, release_ts, metadata)
                VALUES(?, ?, 1, ?, ?, ?)
                ON CONFLICT(symbol) DO UPDATE SET
                    reason=excluded.reason,
                    strikes=pair_suppression.strikes + 1,
                    last_failure=excluded.last_failure,
                    release_ts=excluded.release_ts,
                    metadata=excluded.metadata;
                """,
                (symbol_u, reason, now, release_ts, payload),
            )

    def get_pair_suppression(self, symbol: str) -> Optional[Dict[str, Any]]:
        symbol_u = symbol.upper()
        with self._cursor() as cur:
            cur.execute(
                """
                SELECT symbol, reason, strikes, last_failure, release_ts, metadata
                FROM pair_suppression
                WHERE symbol=?
                """,
                (symbol_u,),
            )
            row = cur.fetchone()
        if not row:
            return None
        metadata = {}
        try:
            metadata = json.loads(row["metadata"] or "{}")
        except Exception:
            metadata = {}
        return {
            "symbol": row["symbol"],
            "reason": row["reason"],
            "strikes": int(row["strikes"] or 0),
            "last_failure": float(row["last_failure"] or 0.0),
            "release_ts": float(row["release_ts"] or 0.0),
            "metadata": metadata,
        }

    def is_pair_suppressed(self, symbol: str) -> bool:
        record = self.get_pair_suppression(symbol)
        if not record:
            return False
        release = float(record.get("release_ts") or 0.0)
        if release > time.time():
            return True
        self.clear_pair_suppression(symbol)
        return False

    def clear_pair_suppression(self, symbol: str) -> None:
        with self._conn:
            self._conn.execute(
                "DELETE FROM pair_suppression WHERE symbol=?",
                (symbol.upper(),),
            )

    # ------------------------------------------------------------------
    # Pair adjustments (trade/scheduler knobs)
    # ------------------------------------------------------------------

    def get_pair_adjustment(self, symbol: str) -> Optional[Dict[str, Any]]:
        with self._cursor() as cur:
            cur.execute(
                """
                SELECT symbol,
                       priority,
                       enter_offset,
                       exit_offset,
                       size_multiplier,
                       margin_offset,
                       allocation_multiplier,
                       label_scale,
                       updated,
                       details
                FROM pair_adjustments
                WHERE symbol=?
                """,
                (symbol.upper(),),
            )
            row = cur.fetchone()
        if not row:
            return None
        details = {}
        try:
            details = json.loads(row["details"] or "{}")
        except Exception:
            details = {}
        label_scale = row["label_scale"] if "label_scale" in row.keys() else None
        try:
            label_scale_value = float(label_scale) if label_scale is not None else 1.0
        except Exception:
            label_scale_value = 1.0
        return {
            "symbol": row["symbol"],
            "priority": int(row["priority"] or 0),
            "enter_offset": float(row["enter_offset"] or 0.0),
            "exit_offset": float(row["exit_offset"] or 0.0),
            "size_multiplier": float(row["size_multiplier"] or 1.0),
            "margin_offset": float(row["margin_offset"] or 0.0),
            "allocation_multiplier": float(row["allocation_multiplier"] or 1.0),
            "label_scale": label_scale_value,
            "updated": float(row["updated"] or 0.0),
            "details": details,
        }

    def upsert_pair_adjustment(
        self,
        symbol: str,
        *,
        enter_offset: Optional[float] = None,
        exit_offset: Optional[float] = None,
        size_multiplier: Optional[float] = None,
        margin_offset: Optional[float] = None,
        allocation_multiplier: Optional[float] = None,
        label_scale: Optional[float] = None,
        priority: Optional[int] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        current = self.get_pair_adjustment(symbol) or {}
        current_details = current.get("details", {})
        if not isinstance(current_details, dict):
            current_details = {}
        payload_details = details if details is not None else current_details
        payload = {
            "symbol": symbol.upper(),
            "enter_offset": enter_offset if enter_offset is not None else current.get("enter_offset", 0.0),
            "exit_offset": exit_offset if exit_offset is not None else current.get("exit_offset", 0.0),
            "size_multiplier": size_multiplier if size_multiplier is not None else current.get("size_multiplier", 1.0),
            "margin_offset": margin_offset if margin_offset is not None else current.get("margin_offset", 0.0),
            "allocation_multiplier": allocation_multiplier if allocation_multiplier is not None else current.get(
                "allocation_multiplier", 1.0
            ),
            "label_scale": label_scale if label_scale is not None else current.get("label_scale", 1.0),
            "priority": priority if priority is not None else current.get("priority", 0),
            "details": json.dumps(payload_details),
        }
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO pair_adjustments(symbol, priority, enter_offset, exit_offset,
                                             size_multiplier, margin_offset, allocation_multiplier,
                                             label_scale, details, updated)
                VALUES(:symbol, :priority, :enter_offset, :exit_offset,
                       :size_multiplier, :margin_offset, :allocation_multiplier,
                       :label_scale, :details, strftime('%s','now'))
                ON CONFLICT(symbol) DO UPDATE SET
                    priority=excluded.priority,
                    enter_offset=excluded.enter_offset,
                    exit_offset=excluded.exit_offset,
                    size_multiplier=excluded.size_multiplier,
                    margin_offset=excluded.margin_offset,
                    allocation_multiplier=excluded.allocation_multiplier,
                    label_scale=excluded.label_scale,
                    details=excluded.details,
                    updated=strftime('%s','now');
                """,
                payload,
            )

    def adjust_pair_allocation(self, symbol: str, delta: float, *, floor: float = 0.05, ceiling: float = 2.0) -> None:
        record = self.get_pair_adjustment(symbol) or {}
        multiplier = float(record.get("allocation_multiplier", 1.0))
        multiplier = max(floor, min(ceiling, multiplier + delta))
        self.upsert_pair_adjustment(symbol, allocation_multiplier=multiplier)

    def adjust_pair_size(self, symbol: str, delta: float, *, floor: float = 0.1, ceiling: float = 3.0) -> None:
        record = self.get_pair_adjustment(symbol) or {}
        multiplier = float(record.get("size_multiplier", 1.0))
        multiplier = max(floor, min(ceiling, multiplier + delta))
        self.upsert_pair_adjustment(symbol, size_multiplier=multiplier)

    def get_label_scale(self, symbol: str = "__GLOBAL__") -> float:
        record = self.get_pair_adjustment(symbol)
        if not record:
            return 1.0
        try:
            return float(record.get("label_scale", 1.0))
        except Exception:
            return 1.0

    def set_label_scale(self, scale: float, symbol: str = "__GLOBAL__") -> None:
        safe = max(0.5, min(7.0, float(scale)))
        self.upsert_pair_adjustment(symbol, label_scale=safe)


# ----------------------------------------------------------------------
# Singleton helpers
# ----------------------------------------------------------------------

_DB_SINGLETON: Optional[TradingDatabase] = None
_DB_LOCK = threading.Lock()


def get_db() -> TradingDatabase:
    global _DB_SINGLETON
    if _DB_SINGLETON is None:
        with _DB_LOCK:
            if _DB_SINGLETON is None:
                _DB_SINGLETON = TradingDatabase()
    return _DB_SINGLETON


def load_db() -> Dict[str, Any]:
    return get_db().load_state()


def save_db(state: Dict[str, Any]) -> None:
    get_db().save_state(state)


# ----------------------------------------------------------------------
# Local helpers (reuse from cache)
# ----------------------------------------------------------------------

def _log_db_warning(message: str, details: Optional[Dict[str, Any]] = None) -> None:
    try:
        from services.logging_utils import log_message as _log

        _log("database", message, severity="warning", details=details)
    except Exception:
        pass


def _lower(val: Optional[str]) -> str:
    return (val or "").lower()


def _translate_query(query: str) -> str:
    """
    Convert SQLite-style placeholders to psycopg-compatible placeholders.
    """
    import re

    def repl_named(match: re.Match[str]) -> str:
        name = match.group(1)
        return f"%({name})s"

    query = re.sub(r":([a-zA-Z_][a-zA-Z0-9_]*)", repl_named, query)
    query = query.replace("?", "%s")
    query = query.replace("strftime('%s','now')", "EXTRACT(EPOCH FROM NOW())")
    return query


class _LockedSqliteConnection:
    """
    Wrap sqlite3 connections so concurrent threads serialize access.
    """

    def __init__(self, conn: sqlite3.Connection, lock: threading.RLock) -> None:
        self._conn = conn
        self._lock = lock

    def __enter__(self):
        self._lock.acquire()
        self._conn.__enter__()
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            return self._conn.__exit__(exc_type, exc, tb)
        finally:
            self._lock.release()

    def cursor(self, *args, **kwargs):
        return self._conn.cursor(*args, **kwargs)

    def execute(self, *args, **kwargs):
        with self._lock:
            return self._conn.execute(*args, **kwargs)

    def executemany(self, *args, **kwargs):
        with self._lock:
            return self._conn.executemany(*args, **kwargs)

    def commit(self) -> None:
        with self._lock:
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __getattr__(self, name: str):
        return getattr(self._conn, name)


class _PgCursor:
    def __init__(self, cursor) -> None:
        self._cursor = cursor

    def execute(self, query: str, params: Optional[Any] = None):
        query_t = _translate_query(query)
        self._cursor.execute(query_t, params)
        return self

    def executemany(self, query: str, params_seq: Sequence[Any]):
        query_t = _translate_query(query)
        self._cursor.executemany(query_t, params_seq)
        return self

    def fetchone(self):
        row = self._cursor.fetchone()
        return row

    def fetchall(self):
        return self._cursor.fetchall()

    def close(self) -> None:
        self._cursor.close()

    def __iter__(self):
        return iter(self._cursor)

    @property
    def lastrowid(self):
        """
        Provide sqlite-compatible insert id support for psycopg.
        Falls back to SELECT LASTVAL() when the backend does not expose lastrowid.
        """
        try:
            lrid = getattr(self._cursor, "lastrowid", None)
            if lrid not in (None, 0):
                try:
                    return int(lrid)
                except Exception:
                    return lrid
        except Exception:
            pass
        try:
            with self._cursor.connection.cursor() as cur2:
                cur2.execute("SELECT LASTVAL()")
                row = cur2.fetchone()
                return int(row[0]) if row else None
        except Exception:
            return None


class _PgConnection:
    """
    Compatibility wrapper to mimic sqlite3.Connection for existing call sites.
    """

    def __init__(self, conn: Any) -> None:
        self._conn = conn
        self._conn.autocommit = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def cursor(self):
        return _PgCursor(self._conn.cursor(row_factory=dict_row))

    def execute(self, query: str, params: Optional[Any] = None):
        cur = self.cursor()
        cur.execute(query, params)
        return cur

    def executemany(self, query: str, params_seq: Sequence[Any]):
        cur = self.cursor()
        cur.executemany(query, params_seq)
        return cur

    def close(self) -> None:
        self._conn.close()

    def commit(self) -> None:
        try:
            self._conn.commit()
        except Exception:
            pass


def _hex_to_int(value: Any) -> int:
    if value is None:
        return 0
    if isinstance(value, int):
        return value
    s = str(value).strip().lower()
    if s.startswith("0x"):
        try:
            return int(s, 16)
        except Exception:
            return 0
    try:
        return int(s)
    except Exception:
        return 0
