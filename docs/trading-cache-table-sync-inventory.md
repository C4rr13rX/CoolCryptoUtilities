# Active SQLite table sync inventory

Generated: 2026-11-12 from a read-only connection to `storage/trading_cache.db`.

## Findings

- **117 application tables** were inventoried. No table had a SQLite change-capture trigger.
- The categories below are schema-based triage only; they do not prove application write behavior. No table is approved for local deletion based on this inventory.
- `Append candidate` means the table resembles an event/history log. Its writers still need inspection before treating it as immutable.
- `Mutable/unknown` tables need insert/update/delete capture or an equivalent source-of-truth strategy. Row-count snapshots alone cannot detect edits or deletes.
- Sensitive-column names are listed, never their values. Sensitive records need restricted bucket IAM and must not be served through public object URLs.

## Table inventory

| Table | Primary key | Time fields | Provisional sync shape | Sensitive columns | Existing triggers |
|---|---|---|---|---|---|
| addressbook_addressbookentry | id | created_at, updated_at | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| advisories | id | ts | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| agentresearch_agentmessage | id | created_at | Append candidate; verify source never edits/deletes rows | — | 0 |
| agentresearch_agentprofile | agent_id | created_at, last_active_at | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| agentresearch_agenttraderecord | id | — | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| agentresearch_alphatraderwallet | id | created_at, updated_at | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| agentresearch_arbitrageopportunity | id | created_at | Append candidate; verify source never edits/deletes rows | — | 0 |
| agentresearch_chainsettlementwallet | id | updated_at | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| agentresearch_ghosttrade | id | created_at | Append candidate; verify source never edits/deletes rows | — | 0 |
| agentresearch_ghosttradingsession | id | created_at | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| agentresearch_livegraduatedstrategy | strategy_id | — | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| agentresearch_marketresearchconfig | id | updated_at | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| agentresearch_marketsnapshot | id | created_at | Append candidate; verify source never edits/deletes rows | — | 0 |
| agentresearch_profitaccrualmarker | marker_id | created_at | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| agentresearch_profitvaultconfig | id | updated_at | Mutable/unknown; requires row-level insert/update/delete capture | ciphertext, encapsulated_key, nonce | 0 |
| agentresearch_strategylineagenode | strategy_id | created_at, updated_at | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| agentresearch_walletfollowtrade | id | timestamp | Append candidate; verify source never edits/deletes rows | — | 0 |
| auth_group | id | — | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| auth_group_permissions | id | — | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| auth_permission | id | — | Reference/migration candidate; low write rate, verify change policy | — | 0 |
| auth_user | id | — | Mutable/unknown; requires row-level insert/update/delete capture | password | 0 |
| auth_user_groups | id | — | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| auth_user_user_permissions | id | — | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| balances | id | ts, updated_at | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| branddozer_acceptancerecord | id | — | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| branddozer_backgroundjob | id | created_at, updated_at | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| branddozer_backlogitem | id | created_at, updated_at | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| branddozer_brandproject | id | created_at, updated_at | Mutable/unknown; requires row-level insert/update/delete capture | license_key | 0 |
| branddozer_changerequest | id | created_at, updated_at | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| branddozer_deliveryartifact | id | created_at | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| branddozer_deliveryproject | id | created_at, updated_at | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| branddozer_deliveryrun | id | created_at | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| branddozer_deliverysession | id | created_at | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| branddozer_gaterun | id | created_at | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| branddozer_governanceartifact | id | created_at | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| branddozer_raidentry | id | created_at | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| branddozer_releasecandidate | id | created_at | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| branddozer_researchclaim | id | created_at | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| branddozer_researchpaper | id | created_at, updated_at | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| branddozer_researchpaperrevision | id | created_at | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| branddozer_researchsource | id | created_at | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| branddozer_sprint | id | — | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| branddozer_sprintitem | id | created_at | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| c0d3r_web_messages | id | created_at | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| c0d3r_web_runs | id | created_at, updated_at | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| c0d3r_web_sessions | id | created_at, updated_at | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| control_flags | key | — | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| core_codegraphcache | id | updated_at | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| delegation_delegatedtask | id | created_at | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| delegation_delegationhost | id | created_at, updated_at | Mutable/unknown; requires row-level insert/update/delete capture | api_token | 0 |
| delegation_delegationlog | id | timestamp | Append candidate; verify source never edits/deletes rows | — | 0 |
| delegation_taskresourceprofile | id | — | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| discovery_discoveredtoken | id | — | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| discovery_discoveryevent | id | created_at, updated_at | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| discovery_honeypotcheck | id | created_at | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| discovery_swapprobe | id | created_at | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| django_admin_log | id | action_time | Append candidate; verify source never edits/deletes rows | — | 0 |
| django_content_type | id | — | Reference/migration candidate; low write rate, verify change policy | — | 0 |
| django_migrations | id | applied | Reference/migration candidate; low write rate, verify change policy | — | 0 |
| django_session | session_key | — | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| edgeforge_edgesearchconfig | id | updated_at | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| edgeforge_researchagentpass | id | created_at | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| edgeforge_strategyventure | id | created_at | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| edgeforge_workerlineage | id | created_at | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| equation_disciplines | id | — | Reference/migration candidate; low write rate, verify change policy | — | 0 |
| equation_gap_fills | id | created_at | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| equation_gap_fills_equations | id | — | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| equation_links | id | created_at | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| equation_sources | id | — | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| equation_variables | id | — | Reference/migration candidate; low write rate, verify change policy | — | 0 |
| equations | id | created_at | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| experiments | id | — | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| feedback_events | id | ts | Append candidate; verify source never edits/deletes rows | — | 0 |
| investigation_articles | id | created_at, updated_at | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| investigation_entities | id | created_at | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| investigation_evidence | id | — | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| investigation_projects | id | created_at, updated_at | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| investigation_relations | id | created_at | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| investigation_targets | id | created_at, updated_at | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| knowledge_documents | id | created_at | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| knowledge_queue_items | id | created_at | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| kv_store | key | — | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| label_queue_items | id | created_at | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| market_stream | id | ts | Retention-managed; source deletes rows older than retention | — | 0 |
| metrics | id | ts | Retention-managed; source deletes rows older than retention | — | 0 |
| model_versions | id | — | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| news_source_articles | id | created_at | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| news_sources | id | created_at, updated_at | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| ohlcv_bars | id | ts | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| ohlcv_datasets | id | created_at, updated_at | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| organism_snapshots | ts | ts | UPSERT updates conflicts; rowid watermark alone misses updates | — | 0 |
| pair_adjustments | symbol | — | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| pair_suppression | symbol | — | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| payouts_payout | id | created_at | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| payouts_payoutdestination | id | created_at, updated_at | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| prices | chain, token | ts | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| securevault_securesetting | id | created_at, updated_at | Mutable/unknown; requires row-level insert/update/delete capture | ciphertext, encapsulated_key, nonce, tag | 0 |
| system_logs | id | created_at | Retention-managed; source deletes stale rows | — | 0 |
| tech_matrix_records | id | created_at | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| textbook_pages | id | created_at | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| textbook_qa_candidates | id | created_at | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| textbook_sources | id | — | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| trade_fills | id | ts | Append candidate; verify source never edits/deletes rows | — | 0 |
| trade_outcomes | outcome_id | ts | Append candidate; verify source never edits/deletes rows | — | 0 |
| trading_ops | id | ts | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| tradingagent_agentconfig | id | updated_at | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| tradingagent_agentrun | id | — | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| tradingagent_constraint | id | created_at, updated_at | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| tradingagent_experiment | id | created_at, updated_at | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| tradingagent_lossrecovery | id | created_at, updated_at | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| transfers | id | ts, inserted_at | UPSERT updates existing transfer rows | — | 0 |
| u53rxr080t_agentsession | id | last_seen | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| u53rxr080t_finding | id | created_at | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| u53rxr080t_task | id | created_at, updated_at | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| unbounded_matrix_records | id | created_at | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| visual_label_queue_items | id | created_at | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |
| walletpanel_walletnftpreference | id | created_at, updated_at | Mutable/unknown; requires row-level insert/update/delete capture | — | 0 |

## Priority implications

- The active `organism_snapshots` path is the only table with a cloud read-through/incremental sync implementation so far. The current GCS index and a sampled payload were read successfully; the live dry-run found no rows beyond the archived rowid watermark. Its UPSERT conflict behavior still needs a change log before local eviction.
- Review of the actual `db.py` writers found retention deletes in `market_stream` and `metrics`, stale-row deletion in `system_logs`, and UPSERTs in `organism_snapshots` and `transfers`. Therefore, pure rowid high-water marks cannot keep these five tables reconciled; each needs tombstones or an explicit policy to retain only its current working window.
- The archive includes sensitive schema families such as user credentials, delegation host credentials, project license fields, and encrypted vault fields. Keep those objects private; do not mint public signed links for them.
- Before enabling a generic sync, define delete tombstones, update conflict rules, retry/idempotency, an audited high-water mark, and a restore drill. Avoid trigger installation on the live 147+ GiB database until WAL/write-impact and rollback are measured.
- The live SQLite file, WAL, and all rows remain unchanged by this inventory.

## Writer behavior confirmed in source

| Table | Observed write behavior | Consequence |
|---|---|---|
| `organism_snapshots` | `TradingDatabase.record_organism_snapshot` UPSERTs by `ts` | The rowid delta job finds new timestamps but cannot detect an updated timestamp already in GCS. Keep local precedence and do not evict. |
| `market_stream` | `insert_market_sample` inserts; `_maybe_prune_market_stream` deletes rows older than its retention window | Archive policy must either mirror deletes or define this as a rolling local-only cache. |
| `metrics` | Buffered inserts; `_maybe_prune_metrics` deletes rows beyond retention | Same retention policy problem; a baseline archive must not imply deleted rows are still live. |
| `system_logs` | Django logger inserts then deletes older rows after the per-component limit | This table is explicitly retention-managed. |
| `transfers` | `merge_transfers` UPSERTs conflict rows by transfer ID | Rowid watermark misses later metadata corrections. |
| `trade_fills` | `record_trade_fill` uses plain INSERT | Append candidate; still check ORM/admin cascades before eviction. |
| `trade_outcomes` | `record_trade_outcome` inserts with `ON CONFLICT DO NOTHING` | Strong append candidate; still verify no external delete path. |
| `feedback_events` | `record_feedback_event` inserts | Append candidate; still verify retention/admin delete paths. |

The source search also found create-only call sites for several Agent Research history rows, but foreign-key cascades and administrative cleanup were not ruled out. They remain provisional rather than approved for append-only sync.
