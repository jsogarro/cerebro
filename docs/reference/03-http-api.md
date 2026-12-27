# HTTP API

The FastAPI application in `src/api/main.py` serves the HTTP and WebSocket API under the title "Research Platform API". Domain routers are mounted under `/api/v1`; the health probes and the `/ws` WebSocket routes are mounted at the root, and the supervisor and TalkHier (supervisor messaging, see [agents and supervisors](07-agents-and-supervisors.md#talkhier-api)) WebSocket routes sit under their routers' prefixes. Every request passes through the middleware stack described in [Conventions](#conventions) before it reaches a router.

## Summary

| Feature | Status | Entry point | Source |
|---|---|---|---|
| Health, readiness, liveness probes | Active | `GET /health`, `GET /ready`, `GET /live` | `src/api/routes/health.py` (`router`) |
| Prometheus metrics | Active | `GET /metrics` (metrics credential required) | `src/api/main.py` |
| Authentication | Active | `/api/v1/auth/*` | `src/api/auth/auth_router.py` (`router`) |
| User data erasure | Active | `DELETE /api/v1/users/{user_id}/gdpr` | `src/api/routes/users.py` (`delete_user_gdpr`) |
| Memory (tenant-scoped) | Active | `/api/v1/memory`, `/api/v1/memory/{memory_id}` | `src/api/routes/memory.py` (`router`) |
| Research projects | Active | `/api/v1/research/*` | `src/api/routes/research.py` (`router`) |
| Reports | Active | `/api/v1/reports/*` | `src/api/routes/reports.py` (`router`) |
| Query (MASR-routed execution) | Active | `/api/v1/query/*` | `src/api/routes/query_api.py` (`router`) |
| Direct agents | Active | `/api/v1/agents/*` | `src/api/routes/agent_api.py` (`router`) |
| MASR routing | Active | `/api/v1/masr/*` | `src/api/routes/masr_api.py` (`router`) |
| Supervisors | Active | `/api/v1/supervisors/*` | `src/api/routes/supervisor_api.py` (`router`) |
| TalkHier sessions | Active | `/api/v1/talkhier/*` | `src/api/routes/talkhier_api.py` (`router`) |
| Workflow catalogue | Active | `GET /api/v1/workflows`, `GET /api/v1/workflows/{workflow_id}` | `src/api/routes/workflows.py` (`list_workflows`, `get_workflow`) |
| Runs | Active | `POST /api/v1/runs`, `POST /api/v1/runs/{run_id}/cancel`, `GET /api/v1/runs`, `/runs/{run_id}` and its `/tasks`, `/artifacts`, `/evaluations`, `/event-history` | `src/api/routes/runs.py` (`router`) |
| Costs | Active | `GET /api/v1/costs` | `src/api/routes/costs.py` (`router`) |
| Library entities | Active | `GET /api/v1/library/works/{work_id}/entities` | `src/api/routes/library.py` (`router`) |
| Run evidence | Active | `GET /api/v1/runs/{run_id}/evidence`, `GET /api/v1/runs/{run_id}/evidence/{evidence_id}/excerpt` | `src/api/routes/run_evidence.py` (`router`) |
| Run event stream (SSE) | Active | `GET /api/v1/runs/{run_id}/events` | `src/api/routes/run_stream.py` (`stream_run_events`) |
| WebSockets | Active | `/ws`, `/ws/projects/{project_id}`, `/ws/cli/{project_id}`, `/ws/runs/{run_id}` | `src/api/routes/websocket.py` (`router`) |
| Idempotency keys | Active | `Idempotency-Key` header on `POST /api/v1/query/*` | `src/api/middleware/idempotency.py` (`IdempotencyMiddleware`) |
| Rate limiting | Active | every HTTP request outside the exempt paths | `src/api/middleware/rate_limiter.py` (`RateLimitMiddleware`) |
| Scope refinement | Active | `POST /api/v1/research/projects/{project_id}/refine` | `src/api/routes/research.py` (`refine_research_scope`) |

## Conventions

**Base path.** Domain routes live under `/api/v1`. Request and response bodies are JSON, except the report download (a file stream) and the run event stream (`text/event-stream`).

**Middleware order.** The order is in the [architecture overview](01-architecture-overview.md#request-path). Authentication runs outside rate limiting and idempotency, so both read the caller identity that authentication sets on the request.

**Authority reference and reference-free launch.** Request bodies that start execution accept either an explicit `authority_reference` (`authority_id` and `authority_version`) for fixed-run authority replay or omit it to launch through the trusted `WorkflowLaunchService` catalogue. Reference-free launches require an `Idempotency-Key` header (missing key returns `400` `IDEMPOTENCY_KEY_REQUIRED`). On the explicit reference path, an inaccessible or cross-tenant authority returns nondisclosing `404` `EXECUTION_AUTHORITY_UNAVAILABLE`; see [research execution](05-research-execution.md).

**Idempotency-Key.** `IdempotencyMiddleware` acts only on `POST` requests that carry an `Idempotency-Key` header and whose path starts with `/api/v1/query` (the default `path_prefixes`, which `src/api/main.py` does not override).

- The cache key is a SHA-256 over organization id, user id, HTTP method, path, the header value and a SHA-256 of the request body. A second request with the same header value but a different body is a different key, and so is the same header from a different user or organization.
- A response with status 200 to 299 is stored for 24 hours (`DEFAULT_IDEMPOTENCY_TTL_SECONDS`) and replayed for matching requests. Other responses are returned but not stored.
- While a request holds its key, a concurrent request with the same key receives `409` with code `IDEMPOTENCY_KEY_IN_PROGRESS`. The in-flight reservation lasts at most 300 seconds (`RESERVATION_TTL_SECONDS`).
- Storage is Redis through `ResilientIdempotencyStore`; when Redis is unreachable the store falls back to an in-process dictionary.

**Tenant isolation.** A resource that belongs to another organization is reported exactly like one that does not exist: research projects, executions, runs and reports return `404`. An execution authority that belongs to another organization is reported as `EXECUTION_AUTHORITY_UNAVAILABLE` with status `404` on query and launch routes (`launch_errors.py`) and `422` on `/api/v1/agents` routes (`agent_api.py`). See [authentication and tenancy](04-authentication-and-tenancy.md).

**OpenAPI documents.** `/openapi.json` is always mounted (FastAPI default). `/docs` and `/redoc` are served only when `DEBUG=true` (`FastAPI(docs_url=..., redoc_url=...)` in `src/api/main.py`). None of the three is in the public-route allowlist, so all require a bearer token.

## Authentication requirement

`AuthMiddleware` denies by default. A request must carry `Authorization: Bearer <access token>` unless its exact method and path appear in `PUBLIC_ROUTE_ALLOWLIST` (`src/middleware/auth_middleware.py`):

| Method | Path | Reason recorded in code |
|---|---|---|
| `GET` | `/health` | liveness and process health probe |
| `GET` | `/live` | liveness probe |
| `GET` | `/ready` | readiness probe |
| `GET` | `/ws/health` | WebSocket service health probe |
| `POST` | `/api/v1/auth/login` | authentication bootstrap |
| `POST` | `/api/v1/auth/register` | authentication bootstrap |
| `POST` | `/api/v1/auth/refresh` | authentication bootstrap |
| `POST` | `/api/v1/auth/forgot-password` | password recovery bootstrap |
| `POST` | `/api/v1/auth/reset-password` | password recovery bootstrap |
| `GET` | `/api/v1/auth/verify-email` | email verification bootstrap |

Every other path, including `/metrics`, `/docs`, `OPTIONS` requests that are not terminated by the CORS preflight handler and unknown paths, requires a valid token. A missing or malformed header returns `401` with code `AUTHENTICATION_REQUIRED`; an invalid or revoked token returns `401`; an unavailable key or revocation store returns `503` with code `AUTHENTICATION_SERVICE_UNAVAILABLE`.

The domain routers add `get_current_token` as a router-level or route-level dependency as well. Routers marked tenant-scoped below additionally resolve a `TenantContext` and return `403` when the token has no `organization_id` claim. WebSocket routes authenticate through a `token` query parameter instead of the header. See [authentication and tenancy](04-authentication-and-tenancy.md).

## Routers

| Prefix | Module | Router-level dependency | Tenant-scoped | Detail |
|---|---|---|---|---|
| none (`/health`, `/ready`, `/live`) | `src/api/routes/health.py` | none | no | [Health and metrics](#health-and-metrics) |
| `/api/v1/auth` | `src/api/auth/auth_router.py` | none; per-route as listed | no | [Auth](#auth) |
| `/api/v1/users` | `src/api/routes/users.py` | none; route uses `get_current_active_user` | no | [Users](#users) |
| `/api/v1/memory` | `src/api/routes/memory.py` | none; routes use `get_tenant_context` | yes | [Memory](#memory) |
| `/api/v1/research` | `src/api/routes/research.py` | none; `get_tenant_context` on every route | yes | [Research projects](#research-projects) |
| `/api/v1/reports` | `src/api/routes/reports.py` | none; `get_tenant_context` on routes | yes | [Reports](#reports) |
| `/api/v1` (`/documents/{document_id}/grammar`, `/reports/{report_id}/grammar`) | `src/api/routes/grammar.py` | none; `get_tenant_context` on routes | yes | [Grammar](#grammar) |
| `/api/v1/query` | `src/api/routes/query_api.py` | `get_current_token` | per route | [Query](#query) |
| `/api/v1/agents` | `src/api/routes/agent_api.py` | `get_current_token` | per route | [Agents](#agents) |
| `/api/v1/masr` | `src/api/routes/masr_api.py` | `get_current_token` | no | [MASR](#masr) |
| `/api/v1/supervisors` | `src/api/routes/supervisor_api.py` | none; `get_current_token` on each HTTP route | per route | [Supervisors](#supervisors) |
| `/api/v1/talkhier` | `src/api/routes/talkhier_api.py` | none; `get_current_token` on each HTTP route | per route | [TalkHier](#talkhier) |
| `/api/v1` (`/workflows`) | `src/api/routes/workflows.py` | none; route uses `get_current_token` | no | [Workflows](#workflows) |
| `/api/v1/runs` | `src/api/routes/runs.py` | none; `get_tenant_context` on each route | yes | [Run reads](#run-reads) |
| `/api/v1/costs` | `src/api/routes/costs.py` | none; `get_tenant_context` on route | yes | [Costs](#costs) |
| `/api/v1` (`/library/works/{work_id}/entities`) | `src/api/routes/library.py` | `get_current_token`; route uses `get_tenant_context` | yes | [Library](#library) |
| `/api/v1` (`/runs/{run_id}/evidence`) | `src/api/routes/run_evidence.py` | `get_current_token`; route uses `get_tenant_context` | yes | [Run reads](#run-reads) |
| `/api/v1` (`/runs/{run_id}/events`) | `src/api/routes/run_stream.py` | none; route uses `get_current_token` | yes | [Run events](#run-events) |
| none (`/ws...`) | `src/api/routes/websocket.py` | none; query-token dependency on WebSocket routes | per route | [WebSockets](#websockets) |

## Health and metrics

| Method | Path | Purpose | Success status | Notable errors |
|---|---|---|---|---|
| `GET` | `/health` | Returns `{"status": "healthy", "service": "research-platform-api"}`. | 200 | none |
| `GET` | `/ready` | Probes the database (`SELECT 1`), Redis (`PING`), the audit logger (its flush task is running), the JWT signing keys (the shared `JWTService` loads) and snapshot storage (`SOURCE_SNAPSHOT_DIR`), plus informational Qdrant (`/readyz`, or `disabled` when `SEMANTIC_MEMORY_ENABLED=false`) and grammar (`disabled` when `GRAMMAR_CHECK_URL` is blank, otherwise `ok` or `unavailable` from a bounded `/v2/languages` probe), each with a 2-second timeout. Returns `{"status": "ready" \| "not_ready", "service", "checks": {"database", "redis", "audit_logger", "jwt_keys", "snapshot_store", "qdrant", "providers", "grammar"}}`. The first five are gating (`ok` or `unavailable`). `qdrant`, `providers` (observed breaker state: `unconfigured`, `unknown`, or Gemini circuit state `closed`, `half_open`, `open` — never probed), and `grammar` are informational and never affect the status code. | 200 | 503 when any required check is `unavailable` |
| `GET` | `/live` | Returns `{"status": "alive"}`. | 200 | none |
| `GET` | `/metrics` | Prometheus exposition from `prometheus_client.make_asgi_app()`. Requires the metrics credential (`aud` `cerebro-metrics`, permission `metrics:read`); mounted only when `ENABLE_METRICS` is true. | 200 | 401, 403 |
| `GET` | `/ws/health` | WebSocket service statistics and dynamic UTC response timestamp. | 200 | none |

## Auth

All routes are mounted at `/api/v1/auth`. Behaviour, request fields and token handling are in [authentication and tenancy](04-authentication-and-tenancy.md).

| Method | Path | Purpose | Success status | Notable errors |
|---|---|---|---|---|
| `POST` | `/register` | Create an account and return user plus token pair. Public. | 201 | 400 password rejected, 409 email or username taken, 422, 503 |
| `POST` | `/login` | Authenticate with email and password. Public. | 200 | 401, 403 account disabled, 422, 429 locked out |
| `POST` | `/refresh` | Exchange a refresh token for a new token pair. Public. | 200 | 401, 503 |
| `POST` | `/logout` | Revoke the presented access token and its refresh record. | 204 | 401, 503 |
| `POST` | `/forgot-password` | Persist a reset token for an active account; the response does not reveal whether the account exists. Public. | 202 | 503 |
| `POST` | `/reset-password` | Set a new password from a reset token and revoke every session. Public. | 200 | 400, 404, 503 |
| `POST` | `/change-password` | Change the caller's password and revoke every session. | 200 | 400, 401, 404 |
| `GET` | `/verify-email` | Consume an email verification token (`token` query parameter). Public. | 200 | 400, 503 |
| `GET` | `/sessions` | List the caller's refresh sessions. | 200 | 401, 404 |
| `DELETE` | `/sessions/{device_id}` | End the refresh session registered for a device id. | 204 | 404 |
| `POST` | `/revoke-all` | Revoke every token issued to the caller up to the moment of the call. | 204 | 503 |
| `GET` | `/me` | Return the caller's profile. | 200 | 404 |

## Users

| Method | Path | Purpose | Success status | Notable errors |
|---|---|---|---|---|
| `DELETE` | `/api/v1/users/{user_id}/gdpr` | Erase a user's account, dependent DB rows, and memory across all tiers (including Qdrant vectors). Commits DB erasure first; if a configured memory store is unreachable, returns `503` with `erasure_status: "incomplete"` and `failed_stores` rather than silently reporting zero. The caller must be that user or a superuser. | 200 | 403, 503 token store unavailable or memory erasure incomplete |

## Memory

All routes are mounted at `/api/v1/memory`, require an authenticated tenant context (`get_tenant_context`), derive `organization_id` and `user_id` exclusively from the token, and label recalled content `derived_untrusted`.

| Method | Path | Purpose | Success status | Notable errors |
|---|---|---|---|---|
| `GET` | `/api/v1/memory` | List or search caller's organization-scoped memory entries (`tier`, `domain`, `q`, `limit` query params). | 200 | 401, 403, 503 |
| `POST` | `/api/v1/memory` | Store an organization-scoped memory entry in the requested tier (`working`, `episodic`, `semantic`, `procedural`). | 201 | 401, 403, 422, 503 |
| `GET` | `/api/v1/memory/{memory_id}` | Fetch one memory entry owned by the caller's organization. Foreign organization IDs return `404`. | 200 | 401, 403, 404, 503 |
| `DELETE` | `/api/v1/memory/{memory_id}` | Delete one memory entry (including Qdrant vector when semantic) owned by the caller's organization. Foreign organization IDs return `404`. | 204 | 401, 403, 404, 503 |

Behaviour and the rows deleted are in [authentication and tenancy](04-authentication-and-tenancy.md).

## Research projects

Mounted at `/api/v1/research`. Every route resolves `get_tenant_context`, so the token needs an `organization_id` claim (otherwise `403`).

| Method | Path | Purpose | Success status | Notable errors |
|---|---|---|---|---|
| `POST` | `/projects` | Create a project in explicit draft mode (default: one `DRAFT` project, zero runs; idempotent when `Idempotency-Key` is supplied) or atomic create-and-start mode (`auto_start=true`, `start=true`, `workflow_id`, or `authority_reference`). | 201 | 400 `IDEMPOTENCY_KEY_REQUIRED`, 403 `user_id` differs from the token subject, 404 unknown workflow/parent/authority, 409 idempotency/parent conflict, 422, 429, 503, 500 |
| `POST` | `/projects/{project_id}/start` | Start a governed run against an existing authorized project. Preserves the project if admission fails. | 200 | 400 `IDEMPOTENCY_KEY_REQUIRED`, 404 project/workflow/parent/authority not found, 409, 422, 429, 503, 500 |
| `GET` | `/projects` | List the caller's projects (`user_id`, `status`, `limit` 1-100 default 10, `offset`). | 200 | 403 `user_id` differs from the token subject |
| `GET` | `/projects/{project_id}` | Return one project, refreshing its status from the in-process execution record. | 200 | 404 |
| `GET` | `/projects/{project_id}/progress` | Return a `ResearchProgress`. | 200 | 404 |
| `POST` | `/projects/{project_id}/cancel` | Mark the project cancelled and cancel an in-flight execution when one exists. | 204 | 404 |
| `POST` | `/projects/{project_id}/refine` | Persist a refined `ResearchScope` on the project (merging explicitly supplied fields into any stored scope and committing before responding). Rejected with `409` when the project is in progress or has an active non-terminal run. | 200 | 404 project missing or outside caller tenant/user, 409 `PROJECT_RUN_ACTIVE`, 422 |
| `GET` | `/projects/{project_id}/results` | Return legacy persisted `research_results` rows, the latest durable `research_report` artifact for a linked run (surviving API restarts), or in-process execution results. | 200 | 404 when the project is missing or has no results yet |

`project_id` is a UUID.

**`POST /projects` request (`CreateResearchProjectRequest`).**

| Field | Type | Constraints |
|---|---|---|
| `title` | string | 1 to 200 characters |
| `query` | `ResearchQuery` | required |
| `user_id` | string or null | optional, deprecated; owner comes from the token and must match if supplied |
| `scope` | `ResearchScope` or null | optional |
| `authority_reference` | object or null | optional; triggers create-and-start on the reference authority path |
| `auto_start`, `start` | boolean | optional (default `false`); triggers single-transaction create-and-start via `WorkflowLaunchService` |
| `workflow_id`, `workflow_version` | string or null | optional; supplying `workflow_id` triggers create-and-start |
| `dry_run` | boolean | optional (default `false`); `true` is refused with `422` `DRY_RUN_UNAVAILABLE` on all six launch request bodies (`POST /api/v1/runs`, `POST /api/v1/query/research`, `POST /api/v1/query/analyze`, `POST /api/v1/query/synthesize`, `POST /api/v1/research/projects`, `POST /api/v1/research/projects/{project_id}/start`) |
| `mode`, `budget`, `provider_policy_id`, `parent_run_id` | object / string or null | optional launch controls |

By default (`auto_start=false`, `start=false`, `workflow_id=null`, `authority_reference=null`), `POST /projects` creates an explicit draft (`status=draft`, reported as `pending`) with zero runs, supporting optional `Idempotency-Key` deduplication via `creation_idempotency_key` and `creation_request_digest`. In create-and-start mode, the project insert and run admission share a single database transaction committed before dispatch; any admission or validation failure rolls back the transaction, leaving zero new projects and zero runs. Concurrent collisions on `uq_research_project_org_creation_idempotency` roll back and return the winning project and run handle when digests match, or `409` on digest mismatch.

**`ResearchQuery`** (`src/models/research_project.py`).

| Field | Type | Constraints |
|---|---|---|
| `text` | string | at least 1 character; whitespace-only is rejected; stored stripped |
| `domains` | list of strings | at least one; blank entries are dropped |
| `depth_level` | string | `survey`, `comprehensive` (default) or `exhaustive` |

**`ResearchScope`.**

| Field | Type | Default |
|---|---|---|
| `depth_level` | string | `comprehensive` |
| `domains` | list of strings | empty |
| `time_period_start`, `time_period_end` | datetime or null | null |
| `languages` | list of strings | `["en"]` |
| `geographic_scope` | list of strings | empty |
| `max_sources` | integer | 50; 1 to 1000 |
| `parameters` | object | empty |

**`ResearchProject` response.**

| Field | Type | Notes |
|---|---|---|
| `id` | UUID | generated |
| `title` | string | 1 to 500 characters |
| `query` | `ResearchQuery` | |
| `user_id` | string | |
| `status` | enum | `pending`, `planning`, `in_progress`, `completed`, `failed`, `cancelled`; a stored draft is reported as `pending` |
| `scope` | `ResearchScope` or null | hydrated from persisted project metadata when set |
| `plan` | object or null | |
| `created_at`, `updated_at` | datetime | |
| `started_at`, `completed_at` | datetime or null | |
| `error_message` | string or null | |
| `results` | object or null | |
| `metadata` | object | empty by default |

The `status` filter on `GET /projects` accepts the same enum; `planning` always returns an empty list because no stored row has that status.

**`ResearchProgress` response.**

| Field | Type | Default |
|---|---|---|
| `project_id` | UUID | |
| `total_tasks`, `completed_tasks`, `failed_tasks`, `in_progress_tasks`, `pending_tasks` | integer | 0 |
| `progress_percentage` | float | 0.0 |
| `estimated_time_remaining_seconds` | integer or null | null |
| `current_agent` | string or null | null |
| `current_agent_activities` | list of objects | empty |
| `last_updated` | datetime | current UTC time at construction |

For a project with an in-process execution the route reports four phases (`total_tasks` 4), `completed_tasks` as the progress percentage divided by 25, and `current_agent` as the execution's current phase. Without an execution record it reports one task, complete when the stored status is `completed`.

## Reports

Mounted at `/api/v1/reports`; every route is tenant-scoped, and every route answers `403` when the token's `sub` or `organization_id` is not a UUID. Generation, formats and storage are described in [reports](11-reports.md).

| Method | Path | Purpose | Success status | Notable errors |
|---|---|---|---|---|
| `POST` | `/generate` | Persist a pending report row and generate it in a background task. | 202 | 403 `user_id` differs from the token subject, 404 project not found, 500 |
| `GET` | `/statistics` | Aggregate counts and averages for the caller's reports. | 200 | 503, 500 |
| `GET` | `/{report_id}` | Return one report. | 200 | 404, 503 |
| `GET` | `/{report_id}/download/{format_type}` | Stream the report in one format as an attachment. | 200 | 404, 503 |
| `GET` | `` (`/api/v1/reports`) | List reports (`user_id`, `status_filter`, `report_type`, `page`, `page_size` 1-100 default 20). | 200 | 403, 503 |
| `POST` | `/search` | Search reports by term, type and minimum quality score. | 200 | 403, 503 |
| `DELETE` | `/{report_id}` | Delete a report. | 204 | 404, 503 |
| `GET` | `/{report_id}/integrity` | Verify the stored files of a report. | 200 | 503, 500 |

## Grammar

Mounted under `/api/v1`; both routes are owner-scoped (`get_tenant_context`), set `Cache-Control: no-store`, compute findings on read without persistence, and return `404` when `GRAMMAR_CHECK_URL` is blank. Accepted `language` values are `en-US` (default) and `en-GB`; any other value returns `422`. Concurrency is bounded to two in-flight checks per worker (`429` `grammar_busy` when full).

| Method | Path | Purpose | Success status | Notable errors |
|---|---|---|---|---|
| `GET` | `/documents/{document_id}/grammar` | Check an uploaded document (`language=en-US\|en-GB`). Findings carry exact character offsets (`raw_start`, `raw_end`), verbatim `text`, and `page` when page spans exist. | 200 | 404 dark/missing/expired/unowned, 422 invalid language or exceeds `GRAMMAR_MAX_CHARS`, 429 `grammar_busy`, 503 `grammar_checker_unavailable` |
| `GET` | `/reports/{report_id}/grammar` | Check the stored Markdown format of a report (`language=en-US\|en-GB`). Findings carry `section` from Markdown headings. | 200 | 404 dark/missing/unowned, 409 `markdown_format_missing`, 422 invalid language or exceeds `GRAMMAR_MAX_CHARS`, 429 `grammar_busy`, 503 `grammar_checker_unavailable` |

## Query

Mounted at `/api/v1/query`; `get_current_token` is a router-level dependency. Routes that start or read an execution also resolve `get_tenant_context`.

| Method | Path | Purpose | Success status | Notable errors |
|---|---|---|---|---|
| `POST` | `/research` | Start a governed workflow run via `WorkflowLaunchService` (reference-free, requires `Idempotency-Key`) or via explicit `authority_reference`. | 200 | 400 `IDEMPOTENCY_KEY_REQUIRED`, 404, 409, 422, 429, 503, 500 |
| `POST` | `/analyze` | Same launch/authority contract with analysis options (`analysis_type`, `depth`). | 200 | 400, 404, 409, 422, 429, 503, 500 |
| `POST` | `/synthesize` | Same launch/authority contract with synthesis options (`synthesis_focus`, `narrative_style`, `citation_style`). | 200 | 400, 404, 409, 422, 429, 503, 500 |
| `GET` | `/execution/{execution_id}/status` | Status of an execution in the caller's organization. | 200 | 404, 500 |
| `GET` | `/execution/{execution_id}/results` | Results of an execution in the caller's organization: `final_output` when completed, `{"error": "Execution failed", "details": [...]}` when failed, otherwise `{"status", "progress"}`. | 200 | 404, 500 |
| `POST` | `/execution/{project_id}/resume` | Refuse to resume: a checkpoint is a diagnostic snapshot. Start a new run instead. | none | 400 invalid UUID, 404 project not in the caller's organization, 409 `RESUME_UNSUPPORTED`, 500 |
| `POST` | `/literature` | Convenience wrapper over `/research` (`query` of at least 10 characters, `max_sources` 10-200, `depth` default `comprehensive`); supports reference-free launch with `Idempotency-Key` or explicit `authority_reference`. | 200 | 400, 404, 409, 422, 429, 503, 500 |
| `POST` | `/methodology` | Convenience wrapper over `/research` (`research_type`: `quantitative`, `qualitative`, `mixed`); supports reference-free launch with `Idempotency-Key` or explicit `authority_reference`. | 200 | 400, 404, 409, 422, 429, 503, 500 |
| `POST` | `/comparison` | Convenience wrapper over `/research` (`comparison_focus`: `approaches`, `theories`, `methods`, `findings`); supports reference-free launch with `Idempotency-Key` or explicit `authority_reference`. | 200 | 400, 404, 409, 422, 429, 503, 500 |
| `GET` | `/routing/strategies` | Fixed description of the five routing strategies; see [Fixed responses](#fixed-responses). | 200 | none |
| `GET` | `/routing/recommend` | Catalog-constrained routing preview (`WorkflowLaunchService.preview`) with pinned model catalog pricing provenance, `null` for unmeasured time and quality, and explicitly labeled heuristic scores. Zero admission and zero provider calls. | 200 | 400 invalid JSON context, 404 unknown workflow, 422, 500 |

`POST /research` (`IntelligentQueryRequest`) takes `query` (1 to 2000 characters), `domains`, `context`, `routing_strategy`, `quality_preference` and `cost_preference` (0 to 1), `enable_real_time_updates`, `timeout_seconds` (60 to 1800, default 300), deprecated `user_id` (ignored; owner and organization always come from the authenticated token), `session_id`, `authority_reference`, and optional launch controls (`workflow_id`, `workflow_version`, `dry_run` — `true` is refused with `422` `DRY_RUN_UNAVAILABLE` on `/research`, `/analyze`, `/synthesize`, `/api/v1/runs`, and `/api/v1/research/projects*` — `mode`, `budget`, `provider_policy_id`, `parent_run_id`). The response (`IntelligentQueryResponse`) carries `run_id`, `execution_id`, `query_id`, `workflow_id`, `workflow_version`, `dry_run`, `replayed`, `parent_run_id`, and the execution status fields without fabricating unmeasured estimates.

## Agents

Mounted at `/api/v1/agents`; `get_current_token` is a router-level dependency. The agent catalogue is described in [agents and supervisors](07-agents-and-supervisors.md).

| Method | Path | Tenant dependency | Purpose | Notable errors |
|---|---|---|---|---|
| `GET` | `` (`/api/v1/agents`) | `get_tenant_identity` | List agents with capabilities. | 500 |
| `GET` | `/{agent_type}` | none | Describe one agent. | 404, 500 |
| `POST` | `/{agent_type}/execute` | `get_tenant_context` | Execute one agent. Requires `authority_reference`. | 422, 500 |
| `POST` | `/chain` | `get_tenant_context` | Chain-of-agents (sequential). Requires `authority_reference`. | 422, 500 |
| `POST` | `/mixture` | `get_tenant_context` | Mixture-of-agents (parallel with aggregation). Requires `authority_reference`. | 422, 500 |
| `POST` | `/{agent_type}/validate` | none | Validate input for an agent type. | 500 |
| `GET` | `/{agent_type}/metrics` | `get_tenant_identity` | Metrics for one agent type. | 500 |
| `GET` | `/{agent_type}/health` | `get_tenant_identity` | Health of one agent type, from the caller's organization's executions. | 500 |
| `GET` | `/system/stats` | `get_tenant_identity` | Service statistics for the caller's organization. | 500 |
| `GET` | `/executions/active` | `get_tenant_identity` | Active executions of the caller's organization. | 500 |
| `POST` | `/literature-review/search` | `get_tenant_context` | Convenience wrapper over the literature-review agent. | 422, 500 |
| `POST` | `/citation/format` | `get_tenant_context` | Convenience wrapper over citation formatting. | 422, 500 |
| `POST` | `/synthesis/combine` | `get_tenant_context` | Convenience wrapper over synthesis. | 422, 500 |
| `POST` | `/workflows/literature-analysis` | `get_tenant_context` | Chain-of-agents literature workflow. | 422, 500 |
| `POST` | `/workflows/comprehensive-research` | `get_tenant_context` | Mixture-of-agents research workflow. | 422, 500 |
| `GET` | `/health/summary` | `get_tenant_identity` | Health summary across agent types, from the caller's organization's executions. | 500 |
| `GET` | `/performance/comparison` | `get_tenant_identity` | Performance comparison across agent types. | 500 |

`execute`, `chain` and `mixture` return `422` with code `EXECUTION_AUTHORITY_REQUIRED` when the body has no `authority_reference`, `EXECUTION_AUTHORITY_UNAVAILABLE` when no resolver can supply it for the caller's organization and the code of the authority error otherwise. `ChainOfAgentsRequest` and `MixtureOfAgentsRequest` accept `parameters` (lifted per worker by `PUBLIC_INPUT_KEYS`; `enable_validation` is not a field on `ChainOfAgentsRequest`), and `ChainOfAgentsResponse` includes `upstream_from: list[list[str]]`. When `max_sources` is lifted for `literature-review`, values outside the integer range `1` to `100` (or booleans) return `422`, as does a non-list/non-object `findings` parameter for `synthesis`. `/literature-review/search`, `/workflows/literature-analysis` and `/workflows/comprehensive-research` accept `authority_id` and `authority_version` as query parameters and pass `domains` (and `max_sources` on the first two) in `parameters`. `/citation/format` accepts `sources` as a list of source objects (`list[dict]`) and `style` (`APA`, `MLA`, or `Chicago`), and `/synthesis/combine` accepts `findings` as a list of objects, both with `authority_id` and `authority_version` in the JSON body (for example `{"sources": [{"title": "..."}], "style": "APA", "authority_id": "...", "authority_version": "..."}`). Giving only one of the two returns `422` with `AUTHORITY_REFERENCE_INCOMPLETE`. The caller's organization comes from the token, never from the request body.

## MASR

Mounted at `/api/v1/masr`; `get_current_token` is a router-level dependency and no route is tenant-scoped. Routing behaviour is in [MASR routing](06-masr-routing.md). Routes return `503` when the application has no `masr_routing_service` on `app.state`.

| Method | Path | Purpose | Success status | Notable errors |
|---|---|---|---|---|
| `POST` | `/route` | Routing decision for a query. | 200 | 400 `INVALID_REQUEST`, 500 `ROUTING_ERROR` |
| `POST` | `/estimate-cost` | Cost estimate with breakdown. | 200 | 500 `ESTIMATION_ERROR` |
| `POST` | `/evaluate-strategies` | Compare routing strategies. | 200 | 500 `EVALUATION_ERROR` |
| `POST` | `/analyze-complexity` | Query complexity features. | 200 | 500 `ANALYSIS_ERROR` |
| `GET` | `/strategies` | Available routing strategies. | 200 | 500 `STRATEGY_LIST_ERROR` |
| `GET` | `/models` | Available models and tiers. | 200 | 500 `MODEL_LIST_ERROR` |
| `POST` | `/feedback` | Acknowledge feedback on a routing decision; see [Fixed responses](#fixed-responses). | 200 | 400 `INVALID_FEEDBACK`, 500 `FEEDBACK_ERROR` |
| `GET` | `/status` | Router health and metrics. | 200 | 500 `STATUS_ERROR` |

## Supervisors

Mounted at `/api/v1/supervisors`. `get_current_token` is a dependency on every HTTP route; the column shows which routes also resolve a tenant context. Supervisors are described in [agents and supervisors](07-agents-and-supervisors.md).

| Method | Path | Tenant dependency | Purpose | Notable errors |
|---|---|---|---|---|
| `POST` | `/{supervisor_type}/execute` | `get_tenant_context` | Execute a task through one supervisor. | 400, 500 |
| `GET` | `` (`/api/v1/supervisors`) | none | List supervisors. | 500 |
| `GET` | `/{supervisor_type}` | none | Describe one supervisor. | 404, 500 |
| `GET` | `/{supervisor_type}/workers` | none | Workers managed by a supervisor. | 404, 500 |
| `POST` | `/{supervisor_type}/coordinate` | `get_tenant_context` | Coordinate specific workers for a task. | 400, 500 |
| `POST` | `/multi/orchestrate` | `get_tenant_context` | Orchestrate several supervisors. | 500 |
| `GET` | `/{supervisor_type}/stats` | none | Performance statistics. | 404, 500 |
| `GET` | `/{supervisor_type}/health` | none | Health of one supervisor. | 404, 500 |
| `POST` | `/optimize-allocation` | none | Optimize worker allocation. | 500 |
| `POST` | `/resolve-conflicts` | `get_tenant_context` | Resolve conflicting worker outputs. | 500 |
| `GET` | `/performance/compare` | none | Compare supervisors. | 500 |
| `POST` | `/experiment` | `get_tenant_context` | Run a coordination experiment. | 500 |

`supervisor_type` is a `SupervisorType` enum value; an unknown value is rejected by validation with `422`. A `ValueError` from the service answers `400` and any other failure `500`. In `POST /{supervisor_type}/execute` (`SupervisorExecuteResponse`), `refinement_rounds` is the number of completed worker passes, or `null` when the execution failed or reported no count.

## TalkHier

Mounted at `/api/v1/talkhier`. `get_current_token` is a dependency on every HTTP route; sessions are owned by the caller's user and organization. The session routes answer `503` when `app.state.talkhier_session_service` is missing.

| Method | Path | Tenant dependency | Purpose | Notable errors |
|---|---|---|---|---|
| `POST` | `/sessions` | `get_tenant_context` | Start a refinement session. | 500 |
| `GET` | `/sessions/{session_id}` | `get_tenant_context` | Session status. | 404, 500 |
| `POST` | `/sessions/{session_id}/round` | `get_tenant_context` | Execute a refinement round. | 404, 500 |
| `POST` | `/sessions/{session_id}/consensus` | `get_tenant_context` | Check consensus among participants. | 404, 500 |
| `POST` | `/sessions/{session_id}/close` | `get_tenant_context` | Close a session. | 404, 500 |
| `GET` | `/protocols` | none | List protocol configurations. | none |
| `POST` | `/validate` | none | Validate a communication structure. | 500 |
| `GET` | `/analytics` | `get_tenant_context` | Protocol analytics. | 500 |
| `POST` | `/coordinate` | `get_tenant_context` | Coordinate several sessions. | 404, 500 |
| `GET` | `/health` | `get_tenant_context` | Service health. | none |

## Workflows

| Method | Path | Purpose | Success status | Notable errors |
|---|---|---|---|---|
| `GET` | `/api/v1/workflows` | Lists the enabled entries of the trusted workflow catalogue (`workflow_id`, `workflow_version`, `name`, `description`, `task_types`, `input_schema`, `output_schema`, `routing_policy_id`, `supports_dry_run` (`false`), `max_cost_usd`) and the catalogue's `catalog_hash`. | 200 | 401 |
| `GET` | `/api/v1/workflows/{workflow_id}` | Returns one enabled workflow entry (optional `workflow_version` query parameter), or `404` `WORKFLOW_NOT_FOUND` when unknown or disabled. | 200 | 401, 404 |

The catalogue is deployment configuration (`src/api/services/workflow_catalog.py`), validated at startup without a model call: an enabled entry whose collaboration mode is unsupported, whose worker is not registered or whose budget disagrees with its policy raises `WorkflowCatalogError`. `WorkflowLaunchService` (`src/api/services/workflow_launch_service.py`) resolves a `WorkflowLaunchRequest` against it and serves reference-free launches on `/api/v1/query/*` and `/api/v1/research/projects*`. The request rejects unknown fields and ownership or authority keys (`user_id`, `tenant_id`, `authority_id` and the others in `RESERVED_LAUNCH_KEYS`), also inside `inputs`. Rejections carry `WorkflowLaunchRejectedError.http_status`: 400 missing idempotency key, 401 unauthenticated, 403 missing/invalid organization, 404 unknown/disabled workflow or inaccessible/missing parent run, 409 idempotency digest conflict or active parent run, 422 for a mode other than the workflow's (so `ensemble` is refused), a provider policy the workflow does not pin, invalid inputs, unsupported domain/shape, or a budget above the catalogue ceiling. `dry_run` and `parent_run_id` are part of the request and of the launch digest. The first entry allows only the provider configured by `RESEARCH_WORKFLOW_PROVIDER` (default `deepseek`).

## Run reads

All routes in `src/api/routes/runs.py` are scoped to the caller's organization through `get_tenant_context`. A run that does not exist and a run another organization owns both return `404`, and no child or cancel route answers for a run the caller cannot see. `RunReadService` (`src/api/services/run_read_service.py`) serves the read projections, `WorkflowLaunchService` (`src/api/services/workflow_launch_service.py`) serves `POST /api/v1/runs`, `DirectExecutionService.cancel_run` serves `POST /api/v1/runs/{run_id}/cancel`, and `list_run_evidence` (`src/api/services/evidence_service.py`) serves `/evidence` through `src/api/routes/run_evidence.py`.

| Method | Path | Purpose | Notable errors |
|---|---|---|---|
| `POST` | `/api/v1/runs` | Launch a governed live workflow run (or restart a terminal parent run via `parent_run_id`). Requires `Idempotency-Key`; rejects `dry_run=true` with `422` `DRY_RUN_UNAVAILABLE` (after resolving the required launch-service dependency, so an absent service still returns `503`), rejects unknown/forged identity fields (`extra="forbid"`) and reserved keys in `inputs`. Returns `201` with the persisted `RunSummary` plus `replayed`, `correlation_id`, and `catalog_hash`. | 400 `IDEMPOTENCY_KEY_REQUIRED`, 404 unknown workflow/project/parent, 409 idempotency conflict or active parent, 422 `DRY_RUN_UNAVAILABLE`, 429, 503 |
| `POST` | `/api/v1/runs/{run_id}/cancel` | Idempotently request cancellation of a run in the caller's organization (`running` moves to `cancelling` until stopped; `created`/`queued` moves to `cancelled`; already-`cancelling` or terminal runs return their current `RunSummary`). Never claims a vendor refund. | 404, 503 |
| `GET` | `/api/v1/runs` | The caller's runs, newest first. Query: `limit` (1 to 200, default 50), `cursor`, `workflow_id`, `status`. Returns `items` and `next_cursor`. | 400 invalid cursor, 422 unknown `status` |
| `GET` | `/api/v1/runs/{run_id}` | One run: workflow and routing policy versions, status and reason, `dry_run`, `parent_run_id`, timestamps and `objective` (the first task's objective, `null` before any task exists). | 404 |
| `GET` | `/api/v1/runs/{run_id}/tasks` | Tasks with their attempts nested. | 404 |
| `GET` | `/api/v1/runs/{run_id}/evidence` | Keyset-paginated evidence metadata (`run_id`, `items`, `next_cursor`, `has_more`). Query: `limit` (1 to 500, default 100), `cursor`. Each item carries `evidence_id`, `source_type`, `source_uri`, `locator`, `content_sha256`, `trust` and `acquired_at`; no snapshot body or snapshot artifact id is returned. | 400 invalid cursor, 404 |
| `GET` | `/api/v1/runs/{run_id}/evidence/{evidence_id}/excerpt` | Digest-verified, redacted, size-capped excerpt (`evidence_id`, `run_id`, `locator`, `content_sha256`, `availability`, `excerpt`) resolved from the run's content-addressed snapshot store or, for uploaded-document evidence, through `SourceAcquisitionService.read_excerpt`. Returns `availability: "unavailable"` and `excerpt: null` when the source or snapshot is missing, purged, invalidated, fails its digest check, or document encryption is unavailable; storage locations are never returned. | 404 |
| `GET` | `/api/v1/runs/{run_id}/artifacts` | Artifact metadata: kind as `type`, media type, digest, status, trust, plus digest-verified `content` (for `research_report` artifacts), latest bound `claims` (`ClaimSupportView`), and referenced `evidence_ids`. The storage location is not returned. | 404 |
| `GET` | `/api/v1/runs/{run_id}/evaluations` | The latest stored result per evaluator and subject (`rationale` is the evaluator's own text), `evaluator_states` (one entry per registered evaluator, `not_attempted` when it has no stored row), and `claim_supports` (latest `ClaimSupportView` verdict per claim). | 404 |
| `GET` | `/api/v1/runs/{run_id}/event-history` | The durable events as JSON in sequence order. Query: `limit`, `cursor`. Returns `items`, `has_more` and a `next_cursor` that is always the position after the last item, so a client that has read everything can resume from it later. | 400 invalid cursor, 404 |
| `GET` | `/api/v1/runs/{run_id}/provenance` | Read-only W3C PROV-JSON export (`application/json`, `Cache-Control: no-store` on 200, 404, and 413 responses) projecting the run, task attempts, tool invocations, snapshot and report artifacts, evidence rows, latest material claim verdicts, and worker software agents (`build_run_provenance` in `src/core/claims/run_provenance.py`). Omits excerpt text, claim text, tool input/output bodies (digests only), storage URIs, upload source URIs, prompt text, and configured secrets (listed in `cerebro:omitted` on the run activity); uploaded-document evidence emits only its canonical locator span with annotations stripped, and only external `http`/`https`/`doi` source URIs are emitted with userinfo removed, credential query/fragment/matrix parameters (including SAML, OAuth/PKCE/device-flow/verifier, OIDC, and CAS parameters), bare JWT/JWE values, Cerebro PAT (`crb_pat_`) tokens, and configured secrets (including URL-encoded, nested, and lowercased `doi:`/`doi.org` forms) redacted or dropped when decoding does not converge or a bounded JOSE header scan is exhausted, while external URIs still reveal what the run was about if shared. Worker agent, evidence, artifact, claim, run, attempt, and invocation node IDs (and `task_id` attributes) redact secrets (including bounded multi-round percent-decoded forms), bare JWT/JWE tokens, and credential tokens and namespace redacted node keys with full SHA-256 digests (`cerebro:<kind>.redacted.<sha256>`, and `cerebro:claim.redacted.<artifact_id>.<sha256>` / `cerebro:claim.redacted-artifact.<sha256>.<claim_id>` / `cerebro:claim.redacted-both.<art_sha256>.<claim_sha256>`) so distinct IDs never leak or collide. On PostgreSQL the route opens a route-owned `REPEATABLE READ` + RLS snapshot on the request connection, while direct `RunReadService.provenance()` and `load_run_provenance_records()` calls stay on the caller's connection, preserve caller RLS scope (never installing a tenant GUC on an unscoped or deny-all session), end any loader-owned `REPEATABLE READ` transaction opened on a clean session in `finally` without touching caller-owned transactions, and fail closed with `ProvenanceSnapshotIsolationError` before the first data read without rolling back when an active caller transaction is not `REPEATABLE READ` or `SERIALIZABLE`. Rejects runs over 5,000 nodes or 50,000 edges with `413` (`PROVENANCE_TOO_LARGE`) and counts. | 404, 413 |

`status_reason` and the `error`, `errors`, `details`, `detail` and `exception` keys of event payloads are returned only as a fixed reason from a known set, or `execution failed`; recorded exception text is not exposed. `evaluator_states` is computed over every stored result for the run, not the returned page. The bounded child collections (`tasks`, `artifacts`, `evaluations`) return `items` and `truncated`; `truncated` is `true` when more rows exist than `limit`. `/evidence` uses keyset pagination over `(acquired_at, id)` and returns `run_id`, `items`, `next_cursor` (`null` on the last page) and `has_more`. The run list cursor is a base64 token carrying a timezone-aware position and a checksum of the organization, `workflow_id` and `status` it was issued for. It is not signed or encrypted: the checksum stops a cursor being replayed with another filter or by another organization (rejected with `400`), and the position grants nothing because every read is scoped to the caller's organization first. `next_cursor` on the list is `null` on the last page. The `event-history` cursor is the same `RunEventCursor` token the stream uses and is bound to its run, so a stream `cursor` resumes the history and the reverse.

## Run events

| Method | Path | Purpose | Success status | Notable errors |
|---|---|---|---|---|
| `GET` | `/api/v1/runs/{run_id}/events` | Server-sent events for one run, read from the durable event log. `cursor` query parameter or `Last-Event-ID` header resumes from a position. | 200 | 400 invalid cursor, 403 token has no organization claim, 404 run not found in the caller's organization, 503 |

Each frame carries the cursor as the SSE `id`, the event type as `event` and the message as JSON `data`. Delivery is at least once; clients deduplicate on the frame's `idempotency_key`. Event semantics are in [durable runs and events](08-durable-runs-and-events.md).

## Costs

Mounted at `/api/v1/costs`; tenant-scoped via `get_tenant_context`.

| Method | Path | Purpose | Success status | Notable errors |
|---|---|---|---|---|
| `GET` | `/api/v1/costs` | Return the caller organization's UTC-day spend summary from `model_call_reservations`, including settled spend, unsettled/unknown reserved spend, total counted against `COST_DAILY_BUDGET_LIMIT`, remaining headroom, alert status, and per-run spend breakdown (`limit` 1–200, default 50). | 200 | 401, 403 token has no organization claim |

## WebSockets

Every mounted WebSocket route runs `require_authenticated_websocket`, which reads only the `token` query parameter (a `Bearer ` prefix is stripped). An `Authorization` header alone does not authenticate a WebSocket. Authentication failures close the connection with code 1008; an unavailable authentication service closes with 1011.

| Path | Purpose |
|---|---|
| `/ws` | General connection; clients send subscription messages for projects and user events. |
| `/ws/projects/{project_id}` | Subscribe to one project's updates; denied unless the project belongs to the caller. |
| `/ws/cli/{project_id}` | Text-oriented project updates for the command-line client (`format` query parameter, default `text`). |
| `/ws/runs/{run_id}` | Durable run events with `cursor` resume; the token must carry an organization claim. |
| `/api/v1/supervisors/coordination/ws` | Worker coordination progress (`coordination_id` query parameter). |
| `/api/v1/supervisors/{supervisor_type}/ws` | Live updates for one supervisor (`client_id` query parameter). |
| `/api/v1/talkhier/sessions/{session_id}/live` | Live updates for one TalkHier session. |
| `/api/v1/talkhier/interactive` | Interactive TalkHier dialogue. |
| `/api/v1/talkhier/coordination` | Monitoring of coordinated sessions. |

Message contracts, cursors and delivery guarantees are in [durable runs and events](08-durable-runs-and-events.md).

## Errors

**Envelope.** Every error response built by the application has the body `{"error": {"code": <string>, "message": <string>, "details": <object>}}` (`build_error_payload` in `src/api/middleware/error_envelope.py`). `details` is an empty object when there is nothing to add.

**Status to default code.** `ERROR_CODES_BY_STATUS` supplies the code when a route raises `HTTPException` with a plain string or no code.

| Status | `error.code` |
|---|---|
| 400 | `BAD_REQUEST` |
| 401 | `AUTHENTICATION_REQUIRED` |
| 403 | `FORBIDDEN` |
| 404 | `NOT_FOUND` |
| 409 | `CONFLICT` |
| 422 | `VALIDATION_ERROR` |
| 429 | `RATE_LIMIT_EXCEEDED` |
| 500 | `INTERNAL_SERVER_ERROR` |
| any other (501, 503, ...) | `API_ERROR` |

**Forwarded codes.** When `HTTPException.detail` is an object, `http_exception_handler` reads `code` (or `error_code`) for the code, `message` (or `error`) for the message, and `details` for the details. A string detail becomes the message. An object without a message yields the message `Request failed`.

**Validation (422).** `validation_exception_handler` returns code `VALIDATION_ERROR`, message `Invalid request` and `details.errors` holding the field error list.

**Unhandled errors (500).** `global_exception_handler` in `src/api/main.py` returns code `INTERNAL_SERVER_ERROR` and message `Internal server error`; the exception is logged, not returned. Several route handlers catch exceptions themselves and return `500` with a message that includes the exception text.

**Client-visible codes.**

| Code | Status | Emitted by |
|---|---|---|
| `AUTHENTICATION_REQUIRED` | 401 | `AuthMiddleware`, and any `401` raised by a route |
| `AUTHENTICATION_SERVICE_UNAVAILABLE` | 503 | `AuthMiddleware` when the key store or revocation store cannot be reached |
| `RATE_LIMIT_EXCEEDED` | 429 | `RateLimitMiddleware`; the login lockout in `/api/v1/auth/login` |
| `DAILY_SPEND_CAP_EXCEEDED` | 429 | Run launch admission routes when organization daily spend (including unknown/open reservations) meets or exceeds `COST_DAILY_BUDGET_LIMIT` |
| `IDEMPOTENCY_KEY_IN_PROGRESS` | 409 | `IdempotencyMiddleware` on `/api/v1/query` |
| `VALIDATION_ERROR` | 422 | request validation on every route |
| `DRY_RUN_UNAVAILABLE` | 422 | all six HTTP launch request bodies (`POST /api/v1/runs`, `POST /api/v1/query/research`, `POST /api/v1/query/analyze`, `POST /api/v1/query/synthesize`, `POST /api/v1/research/projects`, `POST /api/v1/research/projects/{project_id}/start`) when `dry_run=true`; preceded by `IdempotencyMiddleware` cached-response replay (which dispatches no new work) and by required route dependency resolution (such as an absent launch service returning `503`) |
| `EXECUTION_AUTHORITY_REQUIRED` | 422 | `/api/v1/agents` execution routes; the authority error raised by `/api/v1/query` routes |
| `EXECUTION_AUTHORITY_UNAVAILABLE` | 404 (query/launch routes), 422 (`/api/v1/agents`) | `/api/v1/query` and project launch routes (`404` via `launch_errors.py`) and `/api/v1/agents` execution routes (`422` via `agent_api.py`); also returned for an authority that belongs to another organization |
| `AUTHORITY_REFERENCE_INCOMPLETE` | 422 | `/api/v1/agents` convenience routes given only one of `authority_id` and `authority_version` |
| `INVALID_REQUEST` | 400 | `POST /api/v1/masr/route` on a `ValueError` |
| `ROUTING_ERROR` | 500 | `POST /api/v1/masr/route` |
| `ESTIMATION_ERROR` | 500 | `POST /api/v1/masr/estimate-cost` |
| `EVALUATION_ERROR` | 500 | `POST /api/v1/masr/evaluate-strategies` |
| `ANALYSIS_ERROR` | 500 | `POST /api/v1/masr/analyze-complexity` |
| `STRATEGY_LIST_ERROR` | 500 | `GET /api/v1/masr/strategies` |
| `MODEL_LIST_ERROR` | 500 | `GET /api/v1/masr/models` |
| `INVALID_FEEDBACK` | 400 | `POST /api/v1/masr/feedback` for an unknown routing id |
| `FEEDBACK_ERROR` | 500 | `POST /api/v1/masr/feedback` |
| `STATUS_ERROR` | 500 | `GET /api/v1/masr/status` |

MASR errors carry `error`, `error_code`, `details` and `suggestions` in the exception detail; the envelope keeps the code, message and `details`.

## Rate limiting

`RateLimitMiddleware` applies a fixed-window counter to every HTTP request outside its exempt paths.

- **Default limit.** `MAX_REQUESTS_PER_MINUTE` (default 100) per 60-second window. `ENABLE_RATE_LIMITING` (default `true`) switches the limiter off when `false`.
- **Exempt paths.** Any path that starts with `/health`, `/ready`, `/live`, `/metrics`, `/docs` or `/openapi.json`.
- **Key.** `user:<user id>` when authentication has set the caller identity, otherwise `ip:<client address>`. Unauthenticated requests (login, register) are therefore counted per client address.
- **Headers.** Allowed responses carry `X-RateLimit-Limit`, `X-RateLimit-Remaining` and `X-RateLimit-Reset`. `X-RateLimit-Reset` is the number of seconds until the window resets, not an epoch timestamp. A rejected request returns `429` with the same headers plus `Retry-After` (seconds) and `details` of `limit`, `remaining` and `reset_seconds`.
- **Storage.** Redis (`RedisRateLimitStore`); when Redis is unreachable the counters move to an in-process store (`ResilientRateLimitStore`), so each worker counts separately.
- **Client address.** `client_ip` in `src/api/client_ip.py` returns the socket peer. When the peer is inside a network listed in `TRUSTED_PROXIES` (empty by default, IPs or CIDRs), it walks `X-Forwarded-For` from the right and returns the first address that is not itself a trusted proxy. A malformed hop makes it return the peer. Entries to the left of that hop are never read.

The failed-login lockout is a separate counter described in [authentication and tenancy](04-authentication-and-tenancy.md).

## Fixed responses

These routes return values that do not come from live computation.

- `GET /api/v1/query/routing/strategies` returns a literal description of five strategies (`speed_first`, `cost_efficient`, `quality_focused`, `balanced`, `adaptive`) and `default_strategy` `balanced`.
- `POST /api/v1/masr/feedback` acknowledges a known routing id with `status: accepted`, `learning_updated: false`, `recorded: false` and `eligible: false`; the feedback values are discarded. An unknown routing id returns `400` `INVALID_FEEDBACK`.

## Library

| Method | Path | Purpose | Success status | Notable errors |
|---|---|---|---|---|
| `GET` | `/api/v1/library/works/{work_id}/entities` | Return verified scientific entity mentions (`method`, `dataset`, `metric`, `task`) for a tenant-owned work, grouped by type with counts; optional `extractor_version` query filter. Sets `Cache-Control: no-store`. | 200 | 401, 403, 404 unknown or foreign-tenant work, 422 |

## Source map

- `src/api/main.py`: application, middleware registration, router mounts, exception handlers, `docs_url`.
- `src/api/routes/`: one module per router: `health.py`, `users.py`, `research.py`, `reports.py`, `grammar.py`, `query_api.py`, `agent_api.py`, `masr_api.py`, `supervisor_api.py`, `talkhier_api.py`, `runs.py`, `costs.py`, `library.py`, `run_evidence.py`, `run_stream.py`, `workflows.py`, `websocket.py`.
- `src/api/auth/auth_router.py`: `/api/v1/auth` routes.
- `src/api/middleware/error_envelope.py`: error envelope, status-to-code map, handlers.
- `src/api/middleware/idempotency.py`: `Idempotency-Key` handling and stores.
- `src/api/middleware/rate_limiter.py`: fixed-window limiter and stores.
- `src/api/client_ip.py`: client address and `TRUSTED_PROXIES`.
- `src/middleware/auth_middleware.py`: `PUBLIC_ROUTE_ALLOWLIST`, `AuthMiddleware`, `get_current_token`.
- `src/middleware/tenant_context.py`: `TenantContext`, `get_tenant_context`, `get_tenant_identity`.
- `src/api/websocket/auth.py`: WebSocket token dependency and project access check.
- `src/models/research_project.py`: research request and response models.
- `src/core/config.py`: `DEBUG`, `CORS_ORIGINS`, `ENABLE_RATE_LIMITING`, `MAX_REQUESTS_PER_MINUTE`, `TRUSTED_PROXIES`.
