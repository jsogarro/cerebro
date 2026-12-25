# Data model and persistence

The persistence layer is SQLAlchemy 2.1 over an async engine (`asyncpg` on PostgreSQL, `aiosqlite` on SQLite), with Alembic migrations and a repository layer that applies the tenant filter. Models live in `src/models/db/`, repositories in `src/repositories/`, migrations in `alembic/versions/`.

## Summary

| Feature | Status | Entry point | Source |
|---|---|---|---|
| Async engine and session factory | Active | `init_db()` in the API lifespan | `src/models/db/session.py` (`init_db`, `get_session_factory`) |
| Request-scoped session | Active | `SessionDep` | `src/models/db/session.py` (`get_session`) |
| Soft-delete base model | Active | every `BaseModel` table | `src/models/db/base.py` (`BaseModel`) |
| Append-only guard (ORM, plus a PostgreSQL trigger on five of the six; `agent_evidence` admits one update: reducing an upload row's locator to its stored span) | Active | six durable tables | `src/models/db/append_only.py` (`register_append_only`) |
| Tenant filter in repositories | Active | every repository read and write | `src/repositories/base.py` (`BaseRepository.apply_organization_scope`), `src/repositories/tenant_scope.py` (`scope_to_organization`) |
| PostgreSQL row-level security policies | Active (PostgreSQL only) | migrations; context set by `get_tenant_context` | `alembic/versions/`, `src/middleware/tenant_context.py` (`set_postgres_tenant_context`) |
| Alembic migrations at container start | Active | `docker/entrypoint.sh` | `alembic/env.py`, `alembic/versions/` |
| SQLite table creation at startup | Active (SQLite only) | API lifespan | `src/api/main.py` (`lifespan`) |
| Online A/B experiment tables | Active (dark when no active experiment exists) | `DirectExecutionService`, `ExperimentOutcomeOutboxHandler` | `src/models/db/experiment.py`, `src/repositories/experiment_repository.py` |

## Engine and sessions

`src/models/db/session.py` holds a module-level engine and session factory.

- `init_db(database_url=None, **engine_kwargs)` builds the engine from `settings.DATABASE_URL`, creates an `async_sessionmaker` (`expire_on_commit=False`, `autoflush=False`, `autocommit=False`) and runs `SELECT 1` to test the connection. A second call logs `database_already_initialized` and returns. A failed connection test disposes the engine and re-raises. The API lifespan calls `init_db()` with no arguments.
- `create_engine` defaults: `pool_size=20`, `max_overflow=10`, `pool_timeout=30`, `pool_pre_ping=True`, `pool_recycle=3600`, pool class `AsyncAdaptedQueuePool`. When the URL contains `sqlite`, `init_db` sets `use_null_pool=True` and `NullPool` replaces the queue pool, with none of the pool arguments.
- `get_session_factory()` returns the factory and raises `RuntimeError("Database not initialized. Call init_db() first.")` before `init_db()` has run. The durable execution service, the outbox relay and the run event streams obtain sessions through this factory.
- `get_session()` is the FastAPI dependency; routes declare it as `SessionDep`, a function-scoped `Depends(get_session)`. It yields a session, commits when the request handler returns without raising, rolls back and re-raises on an exception and closes the session. Function scope runs that commit before the response is sent, so a 2xx means the write is durable and a failed commit returns a 500.
- `close_db()` disposes the engine and clears both module-level references.

## Model base classes

`src/models/db/base.py` defines `Base` (a `DeclarativeBase`), `BaseModel` and `PortableUUID` (exported as `UUID`). `PortableUUID` stores a native `UUID` on PostgreSQL and `CHAR(36)` elsewhere.

`BaseModel` is abstract and adds these columns to every table that extends it:

| Column | Type | Notes |
|---|---|---|
| `id` | `PortableUUID`, primary key | default `uuid.uuid4` |
| `created_at`, `updated_at` | `DateTime(timezone=True)` | server default `now()`; `updated_at` also has `onupdate` |
| `deleted_at` | `DateTime(timezone=True)`, indexed, nullable | soft delete marker |
| `created_by`, `updated_by` | `String(255)`, nullable | audit fields |

`BaseModel` also provides `is_deleted`, `soft_delete()`, `restore()` and `to_dict()`.

26 tables extend `Base` directly and carry their own columns:

| Table | Primary key | Append-only |
|---|---|---|
| `agent_run_config_snapshots` | `id`, `PortableUUID` | yes |
| `agent_run_events` | `id`, `PortableUUID` | yes |
| `agent_run_event_outbox` | `id`, `BigInteger` autoincrement (`Integer` on SQLite) | no, mutable by design |
| `agent_evidence` | `id`, `PortableUUID` | yes (admits reducing an upload row's locator to its stored span) |
| `agent_claim_supports` | `id`, `PortableUUID` | yes |
| `agent_execution_authorities` | `id`, `PortableUUID` | yes (ORM guard only) |
| `model_call_reservations` | `id`, `PortableUUID` | no |
| `uploaded_documents` | `id`, `PortableUUID` | no |
| `usage_ledger` | `id`, `PortableUUID` | no |
| `document_critiques` | `id`, `PortableUUID` | no |
| `critique_findings` | `id`, `PortableUUID` | no |
| `similarity_checks` | `id`, `PortableUUID` | no |
| `similarity_matches` | `id`, `PortableUUID` | no |
| `egress_events` | `id`, `PortableUUID` | no |
| `document_revisions` | `id`, `PortableUUID` | no |
| `revision_items` | `id`, `PortableUUID` | no |
| `agent_evaluation_results` | `id`, `PortableUUID` | yes |
| `mfa_recovery_codes` | `id`, `PortableUUID` | no |
| `personal_access_tokens` | `id`, `PortableUUID` | no |
| `works` | `id`, `PortableUUID` | no |
| `work_identifiers` | `id`, `PortableUUID` | no |
| `work_snapshots` | `id`, `PortableUUID` | no |
| `work_snapshot_unlinks` | `id`, `PortableUUID` | no |
| `library_passages` | `id`, `PortableUUID` | no |
| `passage_entities` | `id`, `PortableUUID` | no |
| `passage_entity_extractions` | `id`, `PortableUUID` | no |

The other 19 tables extend `BaseModel`, so they have soft deletion. `generated_reports` and `report_formats` redeclare `id` as `postgresql.UUID(as_uuid=True)` with `uuid4` as the default instead of `PortableUUID`.

`register_append_only` (`src/models/db/append_only.py`) is a class decorator that registers `before_update` and `before_delete` listeners raising `AppendOnlyViolationError`. It covers ORM unit-of-work writes only. Migration `c3f5a1d7b209` installs the function `reject_append_only_mutation()` and `BEFORE UPDATE OR DELETE` triggers on `agent_run_events` and `agent_run_config_snapshots`; migration `5d04cec6c232` installs the same trigger on `agent_evidence` and `agent_claim_supports`; migration `c5a9e2f7d1b4` installs it on `agent_evaluation_results`; migration `c7e4f1a2b9d0` replaces the `agent_evidence` trigger function with `reject_agent_evidence_mutation()`, which admits one `UPDATE` shape (reducing an `uploaded_document` row's `locator` to its stored span with no other column changed) and rejects every other update and every delete with the same error. The triggers are created on PostgreSQL only. `agent_execution_authorities` is decorated too but has no trigger.

## Tables

The models declare 45 tables.

| Table | Model class | Module | Tenant column | RLS policy | Append-only | Owner subsystem |
|---|---|---|---|---|---|---|
| `users` | `User` | `user.py` | `organization_id`, nullable | no | no | authentication |
| `mfa_recovery_codes` | `MfaRecoveryCode` | `user.py` | none (cascades from `users`) | no | no | authentication (TOTP MFA) |
| `personal_access_tokens` | `PersonalAccessToken` | `personal_access_token.py` | `organization_id`, not null | `tenant_isolation_personal_access_tokens` (FORCE) | no | authentication (personal access tokens) |
| `audit_logs` | `AuditLog` | `audit_log.py` | none | no | no | security and audit |
| `security_alerts` | `SecurityAlert` | `security_alert.py` | none | no | no | security and audit |
| `research_projects` | `ResearchProject` | `research_project.py` | `organization_id`, nullable | `tenant_isolation_research_projects` | no | research execution |
| `research_results` | `ResearchResult` | `research_result.py` | none | no | no | research execution |
| `workflow_checkpoints` | `WorkflowCheckpoint` | `workflow_checkpoint.py` | none | no | no | research execution |
| `generated_reports` | `GeneratedReport` | `generated_report.py` | `organization_id`, not null | yes (`f1c8a4d7e2b6`) | no | reports |
| `report_formats` | `ReportFormat` | `generated_report.py` | none | no | no | reports |
| `agent_runs` | `AgentRun` | `run_lifecycle.py` | `organization_id`, nullable | `tenant_isolation_agent_runs` | no | durable runs |
| `agent_run_tasks` | `AgentRunTask` | `run_lifecycle.py` | `organization_id`, nullable | `tenant_isolation_agent_run_tasks` | no | durable runs |
| `agent_task_attempts` | `AgentTaskAttempt` | `run_lifecycle.py` | `organization_id`, nullable | `tenant_isolation_agent_task_attempts` | no | durable runs |
| `agent_run_config_snapshots` | `AgentRunConfigSnapshot` | `run_config_snapshot.py` | `organization_id`, nullable | `tenant_isolation_agent_run_config_snapshots` | yes | durable runs |
| `agent_run_events` | `AgentRunEvent` | `run_event.py` | `organization_id`, nullable | `tenant_isolation_agent_run_events` | yes | durable runs |
| `agent_run_event_outbox` | `AgentRunEventOutbox` | `run_event.py` | `organization_id`, nullable | `tenant_isolation_agent_run_event_outbox` | no | durable runs |
| `agent_capability_grants` | `AgentCapabilityGrant` | `capability.py` | `organization_id`, nullable | `tenant_isolation_agent_capability_grants` | no | tool boundary |
| `agent_tool_invocations` | `AgentToolInvocation` | `tool_invocation.py` | `organization_id`, nullable | `tenant_isolation_agent_tool_invocations` | no | tool boundary |
| `model_call_reservations` | `ModelCallReservation` | `model_call_reservation.py` | `organization_id`, not null | `tenant_isolation_model_call_reservations` | no | model-call journal |
| `agent_artifacts` | `AgentArtifact` | `artifact.py` | `organization_id`, nullable | `tenant_isolation_agent_artifacts` | no | tool boundary and evidence |
| `agent_evidence` | `AgentEvidence` | `evidence.py` | `organization_id`, nullable | `tenant_isolation_agent_evidence` | yes (admits reducing an upload row's locator to its stored span) | tool boundary and evidence |
| `agent_claim_supports` | `AgentClaimSupport` | `claim_support.py` | `organization_id`, nullable | `tenant_isolation_agent_claim_supports` | yes | tool boundary and evidence |
| `agent_execution_authorities` | `AgentExecutionAuthority` | `execution_authority.py` | `organization_id`, not null | `tenant_isolation_agent_execution_authorities` | yes (ORM only) | execution authority |
| `uploaded_documents` | `UploadedDocument` | `uploaded_document.py` | `organization_id`, not null | `tenant_isolation_uploaded_documents` | no | document uploads |
| `usage_ledger` | `UsageLedger` | `uploaded_document.py` | `organization_id`, not null | `tenant_isolation_usage_ledger` | no | document uploads |
| `document_critiques` | `DocumentCritique` | `document_critique.py` | `organization_id`, not null | `tenant_isolation_document_critiques` | no | document critique |
| `critique_findings` | `CritiqueFinding` | `document_critique.py` | `organization_id`, not null | `tenant_isolation_critique_findings` | no | document critique |
| `similarity_checks` | `SimilarityCheck` | `similarity_check.py` | `organization_id`, not null | `tenant_isolation_similarity_checks` | no | similarity checks |
| `similarity_matches` | `SimilarityMatch` | `similarity_check.py` | `organization_id`, not null | `tenant_isolation_similarity_matches` | no | similarity checks |
| `egress_events` | `EgressEvent` | `similarity_check.py` | `organization_id`, not null | `tenant_isolation_egress_events` | no | similarity checks |
| `document_revisions` | `DocumentRevision` | `document_revision.py` | `organization_id`, not null | `tenant_isolation_document_revisions` | no | document revision |
| `revision_items` | `RevisionItem` | `document_revision.py` | `organization_id`, not null | `tenant_isolation_revision_items` | no | document revision |
| `agent_evaluation_results` | `AgentEvaluationResult` | `evaluation_result.py` | `organization_id`, nullable | `tenant_isolation_agent_evaluation_results` | yes | evaluation |
| `experiments` | `Experiment` | `experiment.py` | `organization_id`, nullable | `tenant_isolation_experiments` (FORCE) | no | online A/B experimentation |
| `experiment_variants` | `ExperimentVariant` | `experiment.py` | `organization_id`, nullable | `tenant_isolation_experiment_variants` (FORCE) | no | online A/B experimentation |
| `experiment_assignments` | `ExperimentAssignment` | `experiment.py` | `organization_id`, nullable | `tenant_isolation_experiment_assignments` (FORCE) | no | online A/B experimentation |
| `experiment_results` | `ExperimentResult` | `experiment.py` | `organization_id`, nullable | `tenant_isolation_experiment_results` (FORCE) | no | online A/B experimentation |
| `experiment_analyses` | `ExperimentAnalysis` | `experiment.py` | `organization_id`, nullable | `tenant_isolation_experiment_analyses` (FORCE) | no | online A/B experimentation |
| `works` | `Work` | `work.py` | `organization_id`, not null | `tenant_isolation_works` (FORCE) | no | cross-run paper identity |
| `work_identifiers` | `WorkIdentifier` | `work.py` | `organization_id`, not null | `tenant_isolation_work_identifiers` (FORCE) | no | cross-run paper identity |
| `work_snapshots` | `WorkSnapshot` | `work.py` | `organization_id`, not null | `tenant_isolation_work_snapshots` (FORCE) | no | cross-run paper identity |
| `work_snapshot_unlinks` | `WorkSnapshotUnlink` | `work.py` | `organization_id`, not null | `tenant_isolation_work_snapshot_unlinks` (FORCE) | no | cross-run paper identity |
| `library_passages` | `LibraryPassage` | `library_passage.py` | `organization_id`, not null | `tenant_isolation_library_passages` (FORCE) | no | passage library |
| `passage_entities` | `PassageEntity` | `passage_entity.py` | `organization_id`, not null | `tenant_isolation_passage_entities` (FORCE) | no | passage library (entity mentions) |
| `passage_entity_extractions` | `PassageEntityExtraction` | `passage_entity.py` | `organization_id`, not null | `tenant_isolation_passage_entity_extractions` (FORCE) | no | passage library (entity extraction completion) |

Authentication tables are described in [authentication and tenancy](04-authentication-and-tenancy.md), audit and alert tables in [security, audit and observability](12-security-audit-observability.md), research and checkpoint tables in [research execution](05-research-execution.md), report tables in [reports](11-reports.md), run and event tables in [durable runs and events](08-durable-runs-and-events.md) and capability, invocation, artifact, evidence and claim tables in [tool boundary and evidence](09-tool-boundary-and-evidence.md).

Tables dropped by migrations and absent from the models: `api_keys`, `password_history`, `user_sessions` and `mfa_settings` (migration `f8c9d0e1a2b3`), `agent_tasks` (migration `d2e6f0a4b8c1`), `oauth_accounts` (migration `e2b4d6f8a1c3`), and `agent_capability_approvals` (migration `f4c8a2e6b9d1`).

### `users`

Columns: `email` (`String(255)`), `username` (`String(100)`), `hashed_password`, `full_name`, `organization` (free text), `organization_id` (UUID, nullable, indexed), `role`, `is_active`, `is_superuser`, `is_verified`, `last_login`, `login_count`, `max_projects`, `api_rate_limit`. Both `email` and `username` carry a unique index. Migration `b5d7e9f1a3c2` adds the functional unique indexes `uq_users_email_lower` and `uq_users_username_lower` on `lower(email)` and `lower(username)`; they cover soft-deleted rows, so a deleted account's email or username is not reusable. Composite indexes: `idx_user_org_active` (`organization_id`, `is_active`), `idx_user_active`, `idx_user_login`. Relationships: `audit_logs` and `security_alerts` (the latter with `cascade="all, delete-orphan"`).

### `research_projects`

Columns: `title`, `query`, `domains` (JSON list), `status` (`ProjectStatus`: `draft`, `in_progress`, `completed`, `failed`, `cancelled`), `quality_score`, `user_id` (UUID, not null, indexed, no foreign key to `users`), `organization_id` (UUID, nullable, indexed), `workflow_id` and `metadata` (JSON, mapped to the attribute `project_metadata`). Relationships `results` and `checkpoints` use `lazy="selectin"` and `cascade="all, delete-orphan"`. Composite indexes: `idx_project_org_user_status`, `idx_project_user_status`, `idx_project_org_status`, `idx_project_workflow`, `idx_project_quality`.

### `research_results`

Columns: `project_id` (foreign key to `research_projects.id`), `result_type`, `content` (JSON), `confidence_score`, `agent_type`, `metadata` (JSON, attribute `result_metadata`) and `source_id` (`String(500)`, indexed; an external identifier such as a DOI or URL). Composite indexes: `idx_result_project_type`, `idx_result_agent`, `idx_result_confidence`, `idx_result_source`.

### `workflow_checkpoints`

Columns: `workflow_id`, `project_id` (foreign key to `research_projects.id`), `run_id` (nullable foreign key to `agent_runs.run_id`, added by migration `c3f5a1d7b209`), `checkpoint_data` (JSON), `phase`, `checkpoint_type` (default `automatic`), `checkpoint_version`, `is_recoverable` (default true), `recovery_metadata`, `execution_metrics`. A checkpoint has no organization column; its tenant is its project's organization. `CheckpointRepository.create_checkpoint` takes `run_id` and a required `organization_id` (see [durable runs and events](08-durable-runs-and-events.md)); rows written before runs were linked have a null `run_id`.

### `generated_reports` and `report_formats`

`generated_reports` stores report metadata: `project_id` (nullable foreign key to `research_projects.id`), `workflow_id`, `user_id` (nullable foreign key to `users.id`), `organization_id` (UUID, **not null**, indexed), `title`, `report_type`, `query`, `domains`, `configuration`, `formats_generated`, quality and count metrics, `generation_status` (default `pending`), generation timestamps, `generation_errors`, `agents_used`, `storage_path`, `file_sizes`, `executive_summary`, `content_preview`, `key_findings`, `is_public`, `access_count`, `last_accessed_at`. Composite indexes: `idx_generated_reports_org_project_created` and `idx_generated_reports_org_user_created`. `report_formats` holds one row per rendered format: `report_id` (foreign key with `ondelete="CASCADE"`), `format_type`, `mime_type`, `file_extension`, `encoding`, `file_path`, `file_size`, `file_hash`, `content_text`, `content_binary`, generation timing, `generator_version`. The `formats` relationship on `GeneratedReport` cascades `all, delete-orphan`. Neither table has a row-level security policy.

### Run, tool, evidence, claim and capability tables

- `agent_runs`, `agent_run_tasks`, `agent_task_attempts`: the run, task and attempt lifecycle; see [durable runs and events](08-durable-runs-and-events.md).
- `agent_run_config_snapshots`: the frozen configuration a run was admitted with, one row per run.
- `agent_run_events`, `agent_run_event_outbox`: the ordered event log and its delivery outbox.
- `agent_capability_grants`: capability grants issued at admission; see [tool boundary and evidence](09-tool-boundary-and-evidence.md).
- `agent_tool_invocations`: one row per mediated tool call, with idempotency key, trust labels, capability decision fields and lease columns.
- `model_call_reservations`: one row per reserved model call attempt a governed owner makes. `reserve()` enforces per-owner token/cost and daily spend checks before inserting, so a budget rejection leaves no row. A failed pre-dispatch check attempts to release the reservation as `released_unsent`; if that write fails, the row can remain open until reconciliation (`model_invocation.py:308,423`; `model_call_reservation_repository.py:647,663`). It holds ids, counts and a price digest, never prompts or responses. A call settles once out of `open` as `settled_known` (reported usage), `settled_unknown` (reserved amounts kept as an uncertain bound) or `released_unsent` (provably never sent). `ModelCallReservationRepository` filters every read and write by organization, locks the owner row to serialize concurrent reservations, and fences settlement; `DirectExecutionService._model_call_journal` constructs it with `ResearchRunJournalOwner` for durable research runs, and the critique and revision routes construct it with `DocumentJobJournalOwner` (`src/repositories/document_job_journal.py`), writing `document_job` rows under `critique:<id>` and `revision:<id>`.
- `agent_artifacts`: content-addressed outputs, including the final report of a run and source snapshots. Live `file://` snapshot artifacts point into `SOURCE_SNAPSHOT_DIR` (`src/core/acquisition/snapshots.py`); startup and `/ready` verify the store is readable, writable, and non-ephemeral in production. `scripts/backup_restore.py` captures a backup manifest under a PostgreSQL quiescence barrier (`pg_advisory_lock` + `REPEATABLE READ` + `SHARE` table locks on `agent_artifacts`, `agent_evidence`, `uploaded_documents`, `generated_reports`, `report_formats`), recording the Alembic revision, every live `file://` snapshot digest (skipping `invalidated` upload references), filesystem-backed `report_formats` exports, and non-secret key-version identifiers. `scripts/verify_restore.sh` restores into a disposable PostgreSQL container and snapshot directory, verifies every database-referenced digest byte-for-byte, and runs an authenticated run-evidence read.
- `agent_evidence`: citations of snapshot spans, each referencing an artifact and optionally the invocation that produced it.
- `agent_claim_supports`: one verdict row per material claim of an artifact.
- `agent_evaluation_results`: one evaluator outcome per row (`passed`, `failed`, `error` or `abstained`), appended on every evaluation. The canonical view of a run is the latest row per `(evaluator_id, evaluator_version, dimension, subject_id)` by the database `recorded_at`. A dimension with no row was not evaluated and is reported as `not_attempted`, never as a pass. `EvaluationResultRepository` requires an organization on every read and write.
- `works`, `work_identifiers`, `work_snapshots`, `work_snapshot_unlinks`: cross-run paper identity within an organization. `works` holds one row per paper; `work_identifiers` maps normalized `(organization_id, scheme, value)` pairs (`scheme` constrained to `'doi'`, `'arxiv'`, `'pmid'`) to `work_id` and records `asserted_by_content_sha256` so bad provider assertions can be removed via `WorkRepository.unlink_snapshot`; `work_snapshots` maps `(organization_id, work_id, content_sha256)` so distinct papers with identical snapshot bytes keep separate links; `work_snapshot_unlinks` records unlinked `(organization_id, content_sha256)` pairs so `backfill_works` skips them. `work_identifiers` and `work_snapshots` enforce a composite foreign key `(work_id, organization_id)` to `works (id, organization_id)`.
- `library_passages`: pgvector-backed (`vector(384)`) passage index for public run evidence and uploaded documents, storing digests, canonical numeric locators (no annotations), `source_type`, `embedding_space`, optional `first_seen_run_id` (`ON DELETE SET NULL`), and `document_id` (`REFERENCES uploaded_documents(id) ON DELETE CASCADE`, non-null iff `source_type = 'uploaded_document'`), with no passage text or `tsvector` column. Partial unique indexes separate public rows `(organization_id, content_sha256, locator, embedding_space) WHERE document_id IS NULL` from upload rows `(document_id, locator, embedding_space) WHERE document_id IS NOT NULL`.
- `passage_entities`: verified scientific entity mentions on public `library_passages` rows (composite foreign key `(passage_id, organization_id)` to `library_passages(id, organization_id) ON DELETE CASCADE`), storing closed-set `type` (`method`, `dataset`, `metric`, `task`), half-open span offsets `start`/`end` (2–80 chars), `surface_sha256`, lower-cased whitespace-collapsed `normalized`, `extractor`, and `extractor_version`, unique on `(organization_id, passage_id, type, start, end, extractor_version)`. `passage_entity_extractions` records completed `(organization_id, passage_id, extractor_version)` extractions (including zero-mention passages) with the same composite foreign key `ON DELETE CASCADE`.

## Tenancy in the data layer

Thirty-nine tables carry an `organization_id` column: `users`, `personal_access_tokens`, `research_projects`, `generated_reports`, `model_call_reservations`, the thirteen `agent_*` run, capability, invocation, artifact, evidence, claim, execution-authority and evaluation tables, the four work tables (`works`, `work_identifiers`, `work_snapshots`, `work_snapshot_unlinks`), `library_passages`, `passage_entities`, `passage_entity_extractions`, the nine document tables (`uploaded_documents`, `usage_ledger`, `document_critiques`, `critique_findings`, `similarity_checks`, `similarity_matches`, `egress_events`, `document_revisions`, `revision_items`), and the five experiment tables (`experiments`, `experiment_variants`, `experiment_assignments`, `experiment_results`, `experiment_analyses`). The `organization_id` column of `personal_access_tokens`, `generated_reports`, `model_call_reservations`, `agent_execution_authorities`, the four work tables, `library_passages`, `passage_entities`, `passage_entity_extractions` and the nine document tables is not null; every other tenant column is nullable.

**Row-level security.** Migrations `b7a9c2d4e8f1`, `c3f5a1d7b209`, `5d04cec6c232`, `e4b7c1a9d6f2`, `a7d2e9c4b1f8`, `b5e1c8d3a9f7`, `b8e3f1a5c7d9`, `c4d7a2e9f1b6`, `e7b2d4f9a1c3`, `d3a9c5b7e1f2`, `d8f2a9c4b6e1`, `c3d4e5f6a7b8` and `a8c4e2f1b6d9` enable row-level security and create a policy `tenant_isolation_<table>` on tenant tables. `f1c8a4d7e2b6` adds the same policy to `generated_reports`, drops the `purge_expired_*` policies, rewrites each predicate to `organization_id = NULLIF(current_setting('app.current_org_id', true), '')::uuid`, runs `FORCE ROW LEVEL SECURITY` on all existing tenant tables, and adds `maintenance_<command>_<table>` policies `TO cerebro_maint` on `agent_runs`, `agent_run_tasks`, `agent_task_attempts`, `agent_run_config_snapshots`, `agent_execution_authorities` (select), `agent_run_event_outbox` (select, update), `uploaded_documents` (select, delete where expired) and `egress_events` (select, delete where older than a day); `e7b2d4f9a1c3` creates `personal_access_tokens` with a `NULLIF` policy, `FORCE ROW LEVEL SECURITY`, and `cerebro_maint` select/update policies; `b2d6f9a1c4e8` drops the `cerebro_maint` policies and grants on `agent_run_tasks` and `agent_task_attempts`; `d3a9c5b7e1f2` creates `document_revisions` and `revision_items` with `NULLIF` policies and `FORCE ROW LEVEL SECURITY`; `e8f2a4c6d9b1` adds `maintenance_update_uploaded_documents` and `UPDATE (deletion_generation)` on `uploaded_documents` to `cerebro_maint`; `d8f2a9c4b6e1` adds `organization_id` and `FORCE ROW LEVEL SECURITY` on the five experiment tables; `c3d4e5f6a7b8` creates `library_passages` with a `NULLIF` tenant policy, `FORCE ROW LEVEL SECURITY`, and no privileges for `cerebro_maint` (retention purge reaches upload passage rows solely through `ON DELETE CASCADE`); `a8c4e2f1b6d9` creates `passage_entities` and `passage_entity_extractions` with `NULLIF` tenant policies, `FORCE ROW LEVEL SECURITY`, and no privileges for `cerebro_maint` (cascading from `library_passages`). Policies exist on PostgreSQL only. The setting is written by `set_postgres_tenant_context` and by `tenant_session` (`src/models/db/session.py`); execution-service and document-job sessions use `tenant_session`.

**Repository filter.**

- `BaseRepository.apply_organization_scope(query, organization_id)` adds `organization_id = :id` to a select or update. It fails closed in both directions: a model with an `organization_id` column accessed with `organization_id=None` raises `ValueError` unless the repository sets `allows_unscoped_access = True` (only `UserRepository` does); a model without the column accessed with an organization raises `ValueError`.
- `scope_to_organization(query, column, organization_id)` (`src/repositories/tenant_scope.py`) is the read filter for repositories that do not extend `BaseRepository`. A `None` organization returns the query unchanged, which lets the startup recovery scan read every tenant.
- `normalize_organization_id(value)` returns a `UUID` and raises `MissingOrganizationContextError` for `None`. Every write path calls it.
- `enforce_tenant_identity(tenant_id=..., organization_id=...)` raises `TenantMismatchError` when a contract's `tenant_id` is not a UUID or differs from the organization context.
- `get_run_organization_id(session, run_id)` returns the organization that owns a run, or `None`. The event, evidence and claim-support repositories compare it with the caller's organization before writing. `ArtifactRepository.create_artifact` and `ToolInvocationRepository.create_tool_invocation` only normalize the organization id and write the supplied value without comparing it to the run's.

Authentication, token claims and the HTTP dependencies that supply the organization are covered in [authentication and tenancy](04-authentication-and-tenancy.md).

## Repositories

`BaseRepository[ModelType]` (`src/repositories/base.py`) is generic CRUD over a `BaseModel` subclass. It is constructed with `BaseRepository(model, session)`, and its methods flush but never commit.

| Method | Key parameters |
|---|---|
| `create(**kwargs)` | flushes and refreshes the new entity |
| `get(id, include_deleted=False, load_relationships=None, organization_id=None)` | live rows only unless `include_deleted` |
| `get_many(filters=None, limit=None, offset=None, order_by=None, order_desc=False, include_deleted=False, load_relationships=None, organization_id=None)` | list values become `IN`, `None` becomes `IS NULL`; default order is `created_at` descending |
| `update(id, data, updated_by=None, organization_id=None)` | ignores `id` and `created_at` keys |
| `delete(id, soft=True, deleted_by=None, organization_id=None)` | soft delete sets `deleted_at`; `soft=False` removes the row |
| `exists(id=None, filters=None, include_deleted=False, organization_id=None)` | |
| `count(filters=None, include_deleted=False, organization_id=None)` | |
| `bulk_create(entities)` | one flush for the batch |
| `bulk_update(updates, updated_by=None, organization_id=None)` | one `SELECT` for the live rows in scope, then attribute updates in one flush |
| `bulk_delete(ids, soft=True, deleted_by=None, organization_id=None)` | soft delete is one `UPDATE`; hard delete goes through the ORM so cascades run |
| `search(search_term, search_fields, filters=None, limit=None, offset=None, organization_id=None)` | case-insensitive `contains` across the fields |
| `build_query()` | `select(model)` excluding soft-deleted rows |
| `apply_organization_scope(query, organization_id)` | described above |

Repository modules:

| Class | Model | Base | Notable methods |
|---|---|---|---|
| `UserRepository` | `User` | `BaseRepository`, `allows_unscoped_access = True` | `get_by_email`, `get_by_username`, `create_with_password`, `verify_credentials`, `update_password`, `update_last_login`, `toggle_active`, `verify_email`, `search_users`, `get_user_statistics` |
| `ResearchRepository` | `ResearchProject` | `BaseRepository` | `get_by_user`, `get_for_user`, `get_in_progress`, `update_status`, `update_quality_score`, `get_with_results`, `search_projects`, `get_statistics` |
| `ResultRepository` | `ResearchResult` | `BaseRepository` | `get_by_project`, `get_by_agent`, `bulk_create`, `get_high_confidence`, `aggregate_by_type`, `search_content`, `get_citations`, `get_sources`, `merge_duplicates`, `get_statistics`, `update_confidence_scores` |
| `CheckpointRepository` | `WorkflowCheckpoint` | `BaseRepository` | `create_checkpoint`, `get_latest`, `get_by_phase`, `get_recovery_point`, `list_checkpoints`, `restore_from_checkpoint`, `mark_error_checkpoint`, `get_checkpoint_statistics`, `cleanup_old`, `cleanup_expired` |
| `ReportRepository` | `GeneratedReport` | `BaseRepository` | `create_report`, `get_by_workflow_id`, `get_by_project_id`, `get_by_user_id`, `search_reports`, `mark_report_completed`, `update_report_status`, `increment_access_count`, `cleanup_old_reports`, `get_report_with_formats`, `delete_report` |
| `ReportFormatRepository` | `ReportFormat` | `BaseRepository` | `create_format`, `get_by_report_and_format`, `get_formats_for_report`, `verify_format_integrity`, `cleanup_orphaned_formats` |
| `RunLifecycleRepository` | `AgentRun`, `AgentRunTask`, `AgentTaskAttempt` | session only | `create_run`, `record_run_transition`, `get_run`, `list_non_terminal_runs`, `create_task`, `record_task_transition`, `get_tasks_for_run`, `create_attempt`, `record_attempt_transition`, `write_journaled_result`, `get_attempts_for_task` |
| `RunConfigSnapshotRepository` | `AgentRunConfigSnapshot` | session only | `create_snapshot`, `get_by_run`, `find_by_authority`; module function `hash_configuration` |
| `RunEventRepository` | `AgentRunEvent`, `AgentRunEventOutbox` | session only | `append_event`, `read_events_after`, `read_from_cursor` |
| `CapabilityRepository` | `AgentCapabilityGrant` | session only | `create_grant`, `get_grant`, `list_grants_for_task` |
| `ToolInvocationRepository` | `AgentToolInvocation` | session only | `create_tool_invocation`, `record_transition`, `get_tool_invocation`, `list_tool_invocations_for_attempt` |
| `ArtifactRepository` | `AgentArtifact` | session only | `create_artifact`, `get_artifact`, `list_artifacts_for_run`, `record_status_transition` |
| `EvidenceRepository` | `AgentEvidence` | session only | `record_evidence`, `get_evidence`, `list_evidence_for_run`; raises `EvidenceDigestMismatchError` |
| `ClaimSupportRepository` | `AgentClaimSupport` | session only | `record_claim_support`, `get_claim_support`, `list_claim_supports_for_claim` |
| `ExperimentRepository` | `Experiment`, `ExperimentVariant`, `ExperimentAssignment`, `ExperimentResult`, `ExperimentAnalysis` | session only | `create_experiment`, `get_experiment`, `list_experiments`, `find_active_experiment`, `assign_subject`, `assign_for_run`, `record_outcome`, `record_analysis` |
| `WorkRepository` | `Work`, `WorkIdentifier`, `WorkSnapshot`, `WorkSnapshotUnlink` | session only | `resolve_work`, `unlink_snapshot`; module function `backfill_works` |
| `LibraryPassageRepository` | `LibraryPassage` | session only | `upsert_public_passages`, `upsert_upload_passages`, `existing_public_locators`, `existing_upload_locators`, `list_passages`, `list_succeeded_run_ids_with_public_evidence`, `list_pending_upload_ids` |
| `PassageEntityRepository` | `PassageEntity`, `PassageEntityExtraction` | session only | `upsert_entities`, `mark_passage_extracted`, `list_extracted_passage_ids`, `get_work_entities` |

The "session only" repositories take an `AsyncSession` in the constructor and `organization_id` on every method. They write through the Pydantic contracts in `src/core/contracts/` (`Run`, `Task`, `Attempt`, `ToolInvocation`, `Artifact`, `Evidence`, `ClaimSupport`) and never re-implement the state machines. No module under `src/repositories/` exists for `audit_logs` or `security_alerts`. `src/repositories/__init__.py` re-exports `BaseRepository`, `CheckpointRepository`, `ResearchRepository`, `ResultRepository`, `RunConfigSnapshotRepository`, `RunEventRepository`, `RunLifecycleRepository`, `UserRepository`, `hash_configuration` and the tenant helpers; the remaining repositories are imported from their own modules.

## Migrations

Alembic scripts are in `alembic/versions/`; `alembic/env.py` reads `MIGRATION_DATABASE_URL` when set (the schema owner's login), otherwise `DATABASE_URL` (rewriting `postgres://` and `postgresql://` to `postgresql+asyncpg://`), then the `sqlalchemy.url` option of `alembic.ini`, then a localhost development URL. The revision chain, oldest first, has a single head, `a8c4e2f1b6d9`:

| Revision | Purpose |
|---|---|
| `4141aabbf97d` | initial schema: `users`, `api_keys`, `research_projects`, `agent_tasks`, `research_results`, `workflow_checkpoints` |
| `5bf6a31d1957` | `password_history`, `user_sessions`, `audit_logs`, `oauth_accounts`, `mfa_settings`, `security_alerts` |
| `e1c02ed69b45` | the five experiment tables |
| `9d8c7b6a5e4f` | nullable `organization_id` on `users`, `research_projects`, `agent_tasks`, with composite indexes |
| `b7a9c2d4e8f1` | row-level security policies on `research_projects` and `agent_tasks` |
| `c3f5a1d7b209` | `agent_runs`, `agent_run_tasks`, `agent_task_attempts`, `agent_run_config_snapshots`, `agent_run_events`, `agent_run_event_outbox`; `workflow_checkpoints.run_id`; append-only triggers and row-level security |
| `5d04cec6c232` | `agent_capability_grants`, `agent_capability_approvals`, `agent_artifacts`, `agent_tool_invocations`, `agent_evidence`, `agent_claim_supports`; append-only triggers and row-level security |
| `c5a9e2f7d1b4` | `agent_evaluation_results`; append-only trigger and row-level security |
| `7b1e4c9d2a08` | replaces the unconditional unique constraint on `agent_tool_invocations (attempt_id, idempotency_key)` with a partial unique index that excludes `denied` rows, plus a plain lookup index |
| `c4a8d1e2f307` | `generated_reports` and `report_formats` |
| `f8c9d0e1a2b3` | drops `mfa_settings`, `user_sessions`, `password_history`, `api_keys` |
| `a1b2c3d4e5f6` | `lease_owner_id` and `lease_expires_at` on `agent_tool_invocations`, and a partial index on pending statuses |
| `d2e6f0a4b8c1` | drops `agent_tasks` and its policy |
| `b5d7e9f1a3c2` | case-insensitive unique indexes on `users` |
| `f3b8a6d2c4e1` | aligns the experiment tables with their models (NOT NULL columns, timezone-aware timestamps, `deleted_at` indexes) |
| `d9a3c5e7b1f4` | report filter indexes |
| `e4b7c1a9d6f2` | `uploaded_documents`, `usage_ledger`; row-level security |
| `a7d2e9c4b1f8` | `document_critiques`, `critique_findings`; row-level security |
| `b5e1c8d3a9f7` | `agent_execution_authorities`; row-level security (the append-only guard is ORM-only, with no database trigger) |
| `b8e3f1a5c7d9` | `similarity_checks`, `similarity_matches`, `egress_events`; row-level security |
| `c4d7a2e9f1b6` | `model_call_reservations` with its CHECKs, unique call id per organization and tenant policy |
| `f1c8a4d7e2b6` | `NULLIF` tenant policies, `FORCE ROW LEVEL SECURITY`, `cerebro_maint` policies and grants |
| `d5a1c8e2b7f3` | `owner_instance_id`, `lease_expires_at` and `fencing_token` on `agent_runs`, with a non-negative token CHECK, a CHECK that owner and expiry are both set or both null, and an index on the expiry |
| `e7b2d4f9a1c3` | `personal_access_tokens` with `NULLIF` tenant policy, `FORCE ROW LEVEL SECURITY`, and `cerebro_maint` lookup/update policies |
| `c9d4a7e2b6f1` | `users.totp_secret_enc`, `totp_enabled`, `totp_last_step`; `mfa_recovery_codes` |
| `a9c3e5f7b1d2` | `server_default now()` on `created_at` and `updated_at` of `agent_runs`, `agent_run_tasks`, `agent_task_attempts`, `agent_capability_grants`, `agent_capability_approvals`, `agent_artifacts` and `agent_tool_invocations`, which the ORM omits from its INSERTs; also `oauth_accounts.first_connected_at`, whose default had been frozen to the migration's own timestamp |
| `b2d6f9a1c4e8` | drops `cerebro_maint`'s policies and grants on `agent_run_tasks` and `agent_task_attempts`; recovery reads only run rows as that role |
| `c4e8a1b3d5f7` | tenant-scoped project creation idempotency columns and partial unique index on `research_projects` |
| `c9f4a2d7e1b3` | `similarity_checks.document_text_sha256`; `document_critiques.similarity_check_id` (`ON DELETE SET NULL`, indexed) |
| `d8e4f2a6c9b1` | `episodic_events`, `episodic_sessions`; `NULLIF` tenant policies with `FORCE ROW LEVEL SECURITY` and retention-only `cerebro_maint` policies |
| `d3a9c5b7e1f2` | `document_revisions`, `revision_items`, `uq_critique_findings_critique_id`; `NULLIF` tenant policies with `FORCE ROW LEVEL SECURITY` |
| `e8f2a4c6d9b1` | `uploaded_documents.deletion_generation` (`>= 0`, default `0`); `captured_deletion_generation` (default `0`) on `document_critiques`, `similarity_checks`, `document_revisions`; `cerebro_maint` `UPDATE (deletion_generation)` policy/grant on expired `uploaded_documents` |
| `f7b2c8d9e3a4` | partial index `idx_agent_artifact_org_upload_uri` on `agent_artifacts (organization_id, storage_uri)` for `uploaded-document://` evidence artifacts |
| `d8f2a9c4b6e1` | `organization_id` and FORCE row-level security on the five experiment tables, tenant-scoped `uq_experiments_org_name`, `experiment_results.run_id`, and partial unique index `uq_experiment_result_exp_metric_run` |
| `a1f4c8e2d9b7` | extends `uploaded_documents.media_type` CHECK constraint (`ck_uploaded_documents_media_type`) to allow `'csv'` |
| `b2c3d4e5f6a7` | adds nullable `replay_scope_tag` column to `agent_tool_invocations` |
| `c7e4f1a2b9d0` | replaces the `agent_evidence` append-only trigger function with `reject_agent_evidence_mutation()` so clearing upload locator annotations to the stored canonical span is permitted, and converts `uq_agent_evidence_span` to a partial unique index excluding canonicalized `uploaded_document` rows (plus plain lookup index `ix_agent_evidence_span_lookup`) |
| `c7e1a3b9d4f2` | `works`, `work_identifiers`, `work_snapshots`, `work_snapshot_unlinks` with composite tenant FKs, uniqueness and CHECK constraints, and forced `NULLIF` tenant row-level security policies |
| `c3d4e5f6a7b8` | `vector` extension and `library_passages` (`vector(384)`, `ON DELETE CASCADE` from `uploaded_documents`, canonical-locator and source-type CHECKs, dialect-portable partial unique indexes, `NULLIF` tenant policy with `FORCE ROW LEVEL SECURITY`, no `cerebro_maint` grants) |
| `e2b4d6f8a1c3` | drops `oauth_accounts`, its seven indexes and the `oauth_provider` enum; on PostgreSQL `upgrade()` locks `oauth_accounts` in `ACCESS EXCLUSIVE` mode before counting rows, refusing with `RuntimeError` online (or `RAISE EXCEPTION` in offline `--sql` mode) naming `oauth_accounts` and the row count if any rows exist |
| `f4c8a2e6b9d1` | drops `agent_tool_invocations.capability_approval_id` (with its foreign key and check constraint) and drops `agent_capability_approvals` (with its RLS policy and indexes) |
| `a8c4e2f1b6d9` | `uq_library_passages_id_org`, `passage_entities`, and `passage_entity_extractions` with composite tenant FKs `(passage_id, organization_id)` to `library_passages(id, organization_id) ON DELETE CASCADE`, closed-type and span CHECKs, unique `(organization_id, passage_id, type, start, end, extractor_version)`, `NULLIF` tenant policies with `FORCE ROW LEVEL SECURITY`, and no `cerebro_maint` grants |

Migrations that create row-level security or triggers do so inside an `_is_postgresql()` guard; on another dialect they create tables and indexes only.

`docker/entrypoint.sh` runs the roles script and `alembic upgrade head` before starting the application, unless `SKIP_MIGRATIONS=1`. If the upgrade fails it prints the exit status and exits with it, so the container does not start; with no application command it exits with status 64. The `api` service in both compose files uses this entrypoint with `SKIP_MIGRATIONS=1`; the one-shot `db-roles` and `migrate` services apply the roles and run `alembic upgrade head` as `cerebro_migrator`, and `api` waits for `migrate` to complete.

Commands (the `Makefile` targets run them in the `migrate` service):

```bash
make db-init                                  # alembic upgrade head
make db-migrate                               # prompts for a message, then alembic revision --autogenerate
alembic upgrade head                          # apply every pending revision
alembic revision --autogenerate -m "message"  # create a revision from model changes
alembic heads                                 # list head revisions; one is expected
```

## SQLite and PostgreSQL differences

When `settings.DATABASE_URL` contains `sqlite`, the API lifespan calls `Base.metadata.create_all` for sixteen tables: `research_projects`, `research_results`, `workflow_checkpoints`, `agent_runs`, `agent_run_tasks`, `agent_task_attempts`, `agent_run_config_snapshots`, `agent_run_events`, `agent_run_event_outbox`, `agent_evaluation_results`, `model_call_reservations`, `experiments`, `experiment_variants`, `experiment_assignments`, `experiment_results` and `experiment_analyses`. No other table is created at startup, and migrations are not run by this path. On SQLite:

- there are no row-level security policies and no append-only triggers; the ORM guard in `append_only.py` still applies;
- the engine uses `NullPool`;
- `PortableUUID` columns are `CHAR(36)` and the outbox primary key is `Integer`;
- `set_postgres_tenant_context` is skipped, and the repository filter is the only tenant enforcement;
- the partial unique index on `agent_tool_invocations` declares `sqlite_where` as well as `postgresql_where`.

## Experiment tables

`ExperimentRepository` (`src/repositories/experiment_repository.py`) persists tenant-scoped online A/B experiments across `experiments`, `experiment_variants`, `experiment_assignments`, `experiment_results` and `experiment_analyses`. Every variant references an enabled entry in `ExecutableWorkflowCatalog`; unadmitted workflows or mismatched routing policies are rejected fail-closed. `assign_subject` computes a deterministic SHA-256 bucket over `(organization_id, subject_id, experiment_id)` and persists sticky assignments in `experiment_assignments`. At run admission, `DirectExecutionService` checks for an active running experiment for the caller's organization and workflow (remaining a no-op when none exists), records any assignment in `agent_run_config_snapshots` and `run.admitted`, and appends an `experiment_outcome` outbox row on terminal transitions. `ExperimentOutcomeOutboxHandler` (`src/api/services/experiment_outcome_handler.py`) drains that destination after sibling evaluation rows settle, recording `ExperimentResult` from `EvaluationResultRepository` (marking missing evaluations as `not_attempted` and unknown journal cost as `None`) and writing measured summary counts to `ExperimentAnalysis`.

## Source map

- `src/models/db/base.py`: `Base`, `BaseModel`, `PortableUUID`
- `src/models/db/session.py`: engine, session factories, `get_session`, `tenant_session`
- `src/models/db/append_only.py`: `register_append_only`, `AppendOnlyViolationError`
- `src/models/db/provenance_columns.py`: shared prompt-binding columns and CHECK builders
- `src/models/db/user.py`, `personal_access_token.py`, `audit_log.py`, `security_alert.py`: account and audit tables
- `src/models/db/research_project.py`, `research_result.py`, `workflow_checkpoint.py`: research tables
- `src/models/db/generated_report.py`: report tables
- `src/models/db/run_lifecycle.py`, `run_config_snapshot.py`, `run_event.py`: durable run tables
- `src/models/db/capability.py`, `tool_invocation.py`, `artifact.py`, `evidence.py`, `claim_support.py`, `work.py`: tool, evidence, claim and work-identity tables
- `src/models/db/experiment.py`: experiment tables
- `src/repositories/base.py`: `BaseRepository`
- `src/repositories/tenant_scope.py`: tenant filter and identity helpers
- `src/repositories/*_repository.py`: one module per repository class
- `src/middleware/tenant_context.py`: `TenantContext`, `set_postgres_tenant_context`
- `alembic/env.py`, `alembic/versions/`: migration environment and revisions
- `docker/entrypoint.sh`: migration-then-start entrypoint
- `src/api/main.py`: `lifespan` (`init_db`, SQLite table creation)
