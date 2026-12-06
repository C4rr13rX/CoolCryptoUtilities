# SQLite storage inventory

Inspected: 2026-11-12. Read-only metadata/schema inspection under `D:\Projects\CoolCryptoUtilities`; no row values were read and no files were changed by the inventory.

## Summary

- Found **30** `.db`, `.sqlite`, and `.sqlite3` files outside `.git`, virtual environments, `node_modules`, build outputs, and test caches.
- `storage/trading_cache.db` is the active system database: **158,438,395,904 bytes (147.6 GiB)**, 117 tables, with a **3,270,962,792-byte WAL** and **6,356,992-byte SHM** at inspection. The WAL is live SQLite state; never copy, move, checkpoint, vacuum, or remove its files independently while writers are active.
- Two news crawler stores total **90.8 MB** and have the same two table names. A read-only hash-based comparison (URL values were not printed) found 125,372 rows in the root store, 77,803 in the web store, 45,955 overlapping URL keys, and different metadata for every overlapping key. They are distinct runtime state, not byte-identical duplicates.
- Several small durable state stores hold learning, feedback, knowledge, or memory. Treat them as user/application data until each writer and recovery path is documented.
- Benchmark/test databases are archived separately as SQLite snapshots; zero-byte placeholders remain unarchived because they contain no database state. No deletion is approved by this inventory.

## Follow-up cloud archive (2026-11-13 UTC)

Using SQLite's online backup API, separate consistent snapshots were placed in the private GCS bucket `ccu-hybrid-20261112` under `database/sqlite_stores/<dataset>/<snapshot-id>/`. The first 11 additional archives are `polite_crawler_root`, `polite_crawler_web`, `model_feedback`, `knowledge_branddozer`, `knowledge_c0d3rv2`, `knowledge_c0d3rv2_delivery`, `memory_c0d3rv2`, `memory_c0d3rv2_delivery`, `memory_ctf`, `legacy_root_trading_cache`, and `legacy_web_trading_cache`; their snapshot ID is `20261113T012545Z`. `wizard_learning` was archived separately under snapshot ID `20261112T203000Z`. The 12 test/benchmark archives under `20261113T013208Z` are `test_trading_cache_fixture`, `benchmark_20260628_185409`, `benchmark_django_spectrum_20260628_185409`, `benchmark_20260629_011415`, `benchmark_20260629_013451`, `benchmark_20260629_115321`, `benchmark_20260630_100938`, `benchmark_20260630_150917`, `benchmark_20260630_201904`, `benchmark_20260701_012304`, `benchmark_20260701_142842`, and `campaign_benchmark_20260628_193145`. All 24 side-store manifests and compressed SQLite objects passed read-back checks for hashes, SQLite integrity, table lists, and row counts. The two crawler stores remain separate because overlapping URL rows differ. **These are verified backups, not live application cutovers. All local files remain in place and active applications have not been redirected.**

## File-by-file inventory

| Path | Main-file bytes | Tables | Last modified | Preliminary classification / action |
|---|---:|---:|---|---|
| `storage/trading_cache.db` | 158,438,395,904 | 117 | 2026-11-12 | Active production-like state; already has a cloud archive baseline. Requires CDC boundary, replay, and restore before cutover. WAL/SHM were present. |
| `storage/news_cache/polite_crawler.sqlite3` | 56,455,168 | 2 | 2026-11-11 | `robots` (0 rows), `urls` (125,372 rows); persistent crawler state/cache. |
| `web/storage/news_cache/polite_crawler.sqlite3` | 34,369,536 | 2 | 2026-11-12 | `robots` (0 rows), `urls` (77,803 rows); second runtime state. 45,955 URL keys overlap, all with different row metadata. Compare writer configs and choose a merge policy before combining. |
| `data/wizard_learning.sqlite3` | 3,506,176 | 4 | 2026-11-12 | `assessments`, `events`, `queue`, `revisions`; persistent learning data. Writer is `tools/wizard_learning/store.py`; migrate as its own dataset. |
| `runtime/agent_the_freeloader/feedback.sqlite3` | 12,963,840 | 2 | 2026-11-11 | `correction_events`, `model_feedback`; persistent model feedback. Writer is `tools/c0d3rV2/plugins/agent_the_freeloader/feedback.py`; retain and migrate separately. |
| `runtime/branddozer/research_harvester/knowledge.sqlite3` | 2,449,408 | 7 | 2026-08-01 | Knowledge/FTS and `project_policies`; persistent research data; compare against other harvester stores before merge. |
| `runtime/c0d3rv2/research_harvester/knowledge.sqlite3` | 36,864 | 7 | 2026-08-19 | Knowledge/FTS and `project_policies`; distinct runtime copy. |
| `runtime/c0d3rv2_delivery/research_harvester/knowledge.sqlite3` | 2,527,232 | 7 | 2026-07-28 | Knowledge/FTS and `project_policies`; distinct delivery runtime copy. |
| `runtime/c0d3rv2/lt_memory.sqlite3` | 139,264 | 1 | 2026-11-10 | `memory_turns`; persistent memory for this runtime. |
| `runtime/c0d3rv2_delivery/lt_memory.sqlite3` | 4,935,680 | 1 | 2026-11-11 | `memory_turns`; persistent delivery-runtime memory. |
| `runtime/memory_ctf/lt_memory.sqlite3` | 86,016 | 1 | 2026-07-12 | `memory_turns`; separate runtime memory. |
| `trading_cache.db` | 176,128 | 17 | 2026-10-31 | Small database-shaped copy with a subset of the main tables. `db.py` may select this path as an exceptional fallback if it cannot create the primary path; retain until that fallback is audited. |
| `web/storage/trading_cache.db` | 393,216 | 16 | 2026-09-02 | Older small database-shaped copy. Main Django settings point to `storage/trading_cache.db`; this copy’s role is unverified. |
| `runtime/pytest_cache/trading_cache_test.db` | 430,080 | 17 | 2026-11-01 | Test fixture/cache; not production data. Verify test harness regeneration before cleanup. |
| `runtime/agent_the_freeloader/benchmarks/20260628_185409/benchmark.sqlite3` | 86,016 | 2 | 2026-06-28 | Historical benchmark artifact (`events`, `jobs`); preserve as audit output or archive with benchmark files. |
| `runtime/agent_the_freeloader/benchmarks/20260628_185409/django-spectrum-instrument/db.sqlite3` | 135,168 | 11 | 2026-06-28 | Benchmark instrument database; historical artifact, not the app database. |
| `runtime/agent_the_freeloader/benchmarks/20260629_011415/benchmark.sqlite3` | 49,152 | 2 | 2026-06-28 | Historical benchmark artifact (`events`, `jobs`). |
| `runtime/agent_the_freeloader/benchmarks/20260629_013451/benchmark.sqlite3` | 114,688 | 2 | 2026-06-29 | Historical benchmark artifact (`events`, `jobs`). |
| `runtime/agent_the_freeloader/benchmarks/20260629_115321/benchmark.sqlite3` | 335,872 | 2 | 2026-06-30 | Historical benchmark artifact (`events`, `jobs`). |
| `runtime/agent_the_freeloader/benchmarks/20260630_100938/benchmark.sqlite3` | 208,896 | 2 | 2026-06-30 | Historical benchmark artifact (`events`, `jobs`). |
| `runtime/agent_the_freeloader/benchmarks/20260630_150917/benchmark.sqlite3` | 823,296 | 2 | 2026-06-30 | Historical benchmark artifact (`events`, `jobs`). |
| `runtime/agent_the_freeloader/benchmarks/20260630_201904/benchmark.sqlite3` | 180,224 | 2 | 2026-06-30 | Historical benchmark artifact (`events`, `jobs`). |
| `runtime/agent_the_freeloader/benchmarks/20260701_012304/benchmark.sqlite3` | 786,432 | 2 | 2026-07-07 | Historical benchmark artifact (`events`, `jobs`). |
| `runtime/agent_the_freeloader/benchmarks/20260701_142842/benchmark.sqlite3` | 32,768 | 2 | 2026-07-01 | Historical benchmark artifact (`events`, `jobs`). |
| `runtime/agent_the_freeloader/campaigns/20260628_193145/benchmark.sqlite3` | 167,936 | 2 | 2026-06-28 | Historical campaign benchmark artifact (`events`, `jobs`). |
| `data/market_data.db` | 0 | 0 | 2026-09-10 | Empty placeholder, not a valid populated SQLite database. |
| `data/trading.db` | 0 | 0 | 2026-09-06 | Empty placeholder. |
| `data/trading_bot.db` | 0 | 0 | 2026-09-11 | Empty placeholder. |
| `trading_bot.db` | 0 | 0 | 2026-09-11 | Empty placeholder. |
| `web/db.sqlite3` | 0 | 0 | 2026-03-12 | Empty placeholder. |

## Migration order

1. Keep the active trading DB local while completing change capture, watermark-safe archive, replay, and restore validation. Its current cloud archive is not a synchronized source of truth.
2. Identify the two crawler writer contexts. They have 45,955 overlapping URL keys with differing metadata; archive them separately until a conflict policy is selected. Do not merge by filename or table name alone.
3. Move durable state DBs one at a time: wizard learning, feedback, each harvester knowledge store, and each runtime memory store. Use per-dataset checksums/counts and preserve runtime boundaries unless an intentional merge is specified.
4. Treat benchmark/test databases as archived artifacts, not live databases. Empty placeholders need no data migration.
5. Only remove a local database after the application reads the cloud-backed replacement, a restore drill succeeds, and the local copy is verified redundant.
