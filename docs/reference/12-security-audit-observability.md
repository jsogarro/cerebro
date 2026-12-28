# Security, audit and observability

The API records an audit trail of requests, sets browser security headers on every response except genuine CORS preflights, which `CORSMiddleware` answers itself, redacts personal data from log lines and traces and exports Prometheus metrics. OpenTelemetry tracing and Langfuse tracing are off by default, and context-compaction telemetry is not wired. Authentication, rate limiting and tenancy are covered in [authentication and tenancy](04-authentication-and-tenancy.md) and the [HTTP API](03-http-api.md).

## Summary

| Feature | Status | Entry point | Source |
|---|---|---|---|
| Request audit trail | Active | every route except the unaudited paths | `src/security/audit_middleware.py` (`AuditTrailMiddleware`) |
| Audit logger (buffer, flush, alerts) | Active | started in the application `lifespan` | `src/security/audit_logger.py` (`AuditLogger`) |
| Rejected-request log line | Active | every request | `src/security/audit_middleware.py` (`log_rejected_requests`) |
| Security response headers | Active | every response except CORS preflights answered by `CORSMiddleware` | `src/security/headers.py` (`SecurityHeadersMiddleware`), `src/security/security_headers.py` |
| Delimiter escaping of worker output | Active | research supervisor prompts | `src/security/content_sanitizer.py` (`escape_for_delimited_prompt`) |
| Prompt-injection sanitizer | Active | MCP tool path (default on), constraint pinning (`ENABLE_CONSTRAINT_PINNING=true`) | `src/security/content_sanitizer.py` (`ContentSanitizer`) |
| PII redaction for logs and traces | Active | log call sites, Langfuse trace input | `src/core/pii_redactor.py` (`redact_pii`) |
| Uploaded-document encryption | Active | `document_cipher()` in the documents, critiques and similarity-checks routes and services | `src/core/memory_encryption.py` (`MemoryEncryption`, `document_cipher`) |
| Memory-tier encryption | Off by default (required outside `development`/`test`) | `create_memory_system()` / `require_memory_key()` in API `lifespan` (`MEMORY_ENCRYPTION_KEY`, fallback `DOCUMENT_ENCRYPTION_KEY`) | `src/core/memory_encryption.py`, `src/ai_brain/memory/factory.py`, `src/ai_brain/memory/working_memory.py`, `episodic_memory.py` |
| Client address resolution | Active | audit, rate limiting, auth, login | `src/api/client_ip.py` (`client_ip`) |
| Prometheus `/metrics` | Active | `GET /metrics` | `src/api/main.py`, `src/core/observability.py` |
| LLM cost drift middleware | Active | every request | `src/api/middleware/cost_drift.py` (`LLMCostDriftMiddleware`) |
| Health probes | Active | `/health`, `/live`, `/ready`, `/ws/health` | `src/api/routes/health.py`, `src/api/routes/websocket.py` |
| Langfuse tracing | Off by default | `LANGFUSE_ENABLED` | `src/core/tracing.py` |
| Context-compaction telemetry | Not wired | none (`ENABLE_CONTEXT_COMPACTION_TELEMETRY`) | `src/core/telemetry.py` |
| OpenTelemetry tracing | Off by default | `ENABLE_TRACING`, `OTEL_EXPORTER_OTLP_ENDPOINT`, `OTEL_SERVICE_NAME` | `src/core/otel.py`, `src/api/main.py` |
| Tracing verification script | Active | `python scripts/verify_tracing.py` | `scripts/verify_tracing.py` |
| Sanitizer probe script | Active | `python scripts/red_team_security_probe.py` | `scripts/red_team_security_probe.py` |

## Audit trail

`AuditLogger` is created in the application `lifespan` with the durable session factory and started there. It is stored as `app.state.audit_logger` and stopped, with a final buffer flush, on shutdown. The logger buffers events in memory (`buffer_size` 1000, `flush_interval` 5 seconds by default), and a background task flushes the buffer on the interval. A full buffer also triggers a flush. Each flush opens a fresh session from the factory and writes one `audit_logs` row per event.

`AuditTrailMiddleware` calls `AuditLogger.log_event` and then `flush_buffer`, so every recorded event is written before the middleware continues. It skips these paths: `/health`, `/health/`, `/ready`, `/live`, `/metrics` and `/favicon.ico`.

The middleware is registered inside authentication and rate limiting. A request that either layer rejects never reaches it and costs no audit write.

| Request | Records | If the audit write fails |
|---|---|---|
| Mutating: any method other than `GET`, `HEAD`, `OPTIONS`, plus `GET /api/v1/auth/verify-email` | An `admission` event and flush before the endpoint runs, then an `outcome` event and flush after the response | Admission failure returns `503` with error code `AUDIT_PERSISTENCE_UNAVAILABLE` and header `X-Audit-Status: unavailable`, and the endpoint does not run. Outcome failure keeps the response and adds `X-Audit-Status: unavailable`. |
| Safe: `GET`, `HEAD`, `OPTIONS` | An `outcome` event after the response | The response is returned with `X-Audit-Status: unavailable`. |

A successful outcome write adds `X-Audit-Status: persisted` to the response. When `app.state.audit_logger` is missing, a mutating request returns the same `503` and a safe request returns its response with `X-Audit-Status: unavailable`.

Each event takes its type from the path, method and status:

| Condition | `AuditEventType` |
|---|---|
| Path ends `/auth/login`, admission phase | `DATA_ACCESSED` |
| Path ends `/auth/login`, status below 400 / 400 or above | `LOGIN_SUCCESS` / `LOGIN_FAILED` |
| Path ends `/auth/logout` | `LOGOUT` |
| Status 401 or 403 | `UNAUTHORIZED_ACCESS` |
| Status 429 | `RATE_LIMIT_EXCEEDED` |
| Method `DELETE` | `DATA_DELETED` |
| Method `POST`, `PUT`, `PATCH` | `DATA_MODIFIED` |
| Anything else | `DATA_ACCESSED` |

Severity is `ERROR` for status 500 and above, `WARNING` for 401, 403 and 429, and `INFO` otherwise. The event metadata holds `method`, `path`, `phase` and `status_code`. Attribution comes from the authenticated request: `log_event` reads `request.state.user_id`, and `organization_id` from request state or the token payload goes into the event metadata. The `user_id` column is filled by a subquery against `users`, so a deleted user is stored as `NULL` and the original subject stays in the metadata key `subject`. A subject that is not a UUID is dropped by `_subject_uuid` before the event is built, so the column is `NULL` and the subject is not recorded. The client address comes from `client_ip` (see [Request limits and client address](#request-limits-and-client-address)).

The `audit_logs` table has one row per event. The `AuditEventType` enum has 45 members (login, account, MFA, OAuth, session, API key, permission, threat and data events) and `AuditSeverity` has `INFO`, `WARNING`, `ERROR` and `CRITICAL`.

### Alerts

After buffering an event, `AuditLogger` checks alert conditions and writes a `security_alerts` row when one holds:

- `SYSTEM_BREACH`, `DATA_EXFILTRATION`, `SQL_INJECTION_ATTEMPT`, `XSS_ATTEMPT` and `UNAUTHORIZED_ACCESS` events always create a `CRITICAL` alert.
- `LOGIN_FAILED` events that carry a user id create a `HIGH` alert at 5 failures in 15 minutes (threshold key `failed_login_attempts`).
- `RATE_LIMIT_EXCEEDED` events trigger a `MEDIUM` alert check at 1 sampled event (threshold key `rate_limit_exceeded`, default `1`; rejections are sampled per caller per window, and when configured above `1`, recent events are counted in a 5-minute window per user id or client address). Crossing any alert threshold does not guarantee a new `security_alerts` row: repeat alerts for the same `(alert_type, user_id, ip_address)` are suppressed for 900 seconds in process memory (`_ALERT_SUPPRESSION`).

`AlertType` has 26 members, `AlertSeverity` has `LOW`, `MEDIUM`, `HIGH`, `CRITICAL` and `AlertStatus` has `NEW`, `ACKNOWLEDGED`, `INVESTIGATING`, `RESOLVED`, `FALSE_POSITIVE`, `ESCALATED`.

### Rejected requests

`log_rejected_requests` is registered after authentication, so it wraps the responses that authentication and rate limiting produce. For status 401, 403 or 429 it writes one `request_rejected` log line with the status, method, path and client host. It writes nothing to the database.

### Audit queries

Superuser-only routes in `src/api/routes/admin_security.py` read and update the audit tables directly:

- `GET /api/v1/admin/audit-events` returns `audit_logs` rows newest first, with optional `event_type` filtering and bounded `limit`/`offset` pagination (`limit` 1–200, default 50).
- `GET /api/v1/admin/alerts` returns `security_alerts` rows newest first, with optional `alert_type` and `status` filtering and bounded `limit`/`offset` pagination (`limit` 1–200, default 50).
- `POST /api/v1/admin/alerts/{alert_id}/acknowledge` marks a `security_alerts` row `acknowledged` and records the acknowledging user's id in `acknowledged_by`; an unknown id returns 404.

## Security headers

`SecurityHeadersMiddleware` is defined in `src/security/headers.py` and imported through `src/security/security_headers.py`. `src/api/main.py` registers it with `hsts_enabled=settings.ENVIRONMENT != "development"`, so HSTS is sent only when `ENVIRONMENT` is not `development`. Every other option keeps its default: CSP on, nonce on, no report URI.

| Header | Value |
|---|---|
| `Content-Security-Policy` and `Content-Security-Policy-Report-Only` | The same policy in both: `default-src 'self'`; `script-src 'self' 'nonce-<nonce>' 'strict-dynamic'`; `style-src 'self' 'nonce-<nonce>'`; `img-src 'self' data: https:`; `font-src 'self' data:`; `connect-src 'self' https:`; `media-src 'self'`; `object-src 'none'`; `frame-ancestors 'none'`; `base-uri 'self'`; `form-action 'self'`; `upgrade-insecure-requests`; `block-all-mixed-content`. A new nonce is generated per request and stored on `request.state.csp_nonce`. |
| `Strict-Transport-Security` | `max-age=31536000; includeSubDomains; preload` (not sent when `ENVIRONMENT` is `development`) |
| `X-Frame-Options` | `DENY` |
| `X-Content-Type-Options` | `nosniff` |
| `X-XSS-Protection` | `1; mode=block` |
| `Referrer-Policy` | `strict-origin-when-cross-origin` |
| `Permissions-Policy` | 23 features; all are disabled (`=()`) except `autoplay`, `encrypted-media`, `fullscreen`, `picture-in-picture`, `publickey-credentials-get` and `sync-xhr`, which allow `self` |
| `X-Permitted-Cross-Domain-Policies` | `none` |
| `Cross-Origin-Embedder-Policy` | `require-corp` |
| `Cross-Origin-Opener-Policy` | `same-origin` |
| `Cross-Origin-Resource-Policy` | `same-origin` |

The middleware also deletes `Server`, `X-Powered-By`, `X-AspNet-Version` and `X-AspNetMvc-Version` from the response when present. `Report-To` is added only when a report URI is configured, and `main.py` configures none.

## Content safety and redaction

**Delimiter escaping.** `escape_for_delimited_prompt` replaces `&`, `<` and `>` with entities so worker output cannot close the XML-style block it is placed in. `ResearchSupervisor` applies it to literature findings and methodology text before building a prompt.

> **On by default.** `ContentSanitizer.sanitize` neutralizes instruction-like text in external content: goal-hijacking phrases, delimiter and fake system-tag escapes, long runs of capitals and encoded payloads, replaced by markers such as `[INSTRUCTION_NEUTRALIZED]`. It runs when `MCPIntegration` is built for supervisor workers, which `MCP_TOOL_PATH_ENABLED` (default `true`) controls, and when `ENABLE_CONSTRAINT_PINNING=true` makes `BaseSupervisor` build a `ConstraintRegistry` that sanitizes each pinned constraint (default `false`).

`MCPIntegration` applies the sanitizer to the results of its tool specs in `src/agents/integrations/mcp_tool_specs.py`. `src/security/__init__.py` exports `ContentSanitizer`.

**PII redaction.** `redact_pii` (`PIIRedactor.redact`) replaces email addresses with `[EMAIL]`, US-style phone numbers with `[PHONE]`, `NNN-NN-NNNN` numbers with `[SSN]` and 13 to 19 digit runs (spaces and hyphens allowed between digits) with `[CREDIT_CARD]`. It is called where query text or error text reaches logs: the query, agent and talkhier routes (query previews), `MASRouter`, `QueryAnalyzer` and the Langfuse routing trace input.

`MemoryEncryption` encrypts payloads and text with Fernet (a comma-separated key list rotates keys) and passes data through unchanged when no key is set. It is live through `document_cipher()`, which builds it from `DOCUMENT_ENCRYPTION_KEY` with no environment fallback and raises `DocumentEncryptionUnavailable` when the key is blank. The repositories for `uploaded_documents`, `critique_findings` and `similarity_matches` use it for their `*_enc` columns, and the API lifespan calls `require_document_key` so that enabling a document feature without a key stops startup. See [configuration](02-configuration.md#document-encryption).

`WorkingMemoryManager` and `EpisodicMemoryManager` use `MemoryEncryption`, configured during API lifespan startup via `create_memory_system()` (`src/ai_brain/memory/factory.py`), which calls `require_memory_key()` and `resolve_memory_encryption_key()`. Key resolution checks `Settings.MEMORY_ENCRYPTION_KEY`, then the `MEMORY_ENCRYPTION_KEY` environment variable, and falls back to `Settings.DOCUMENT_ENCRYPTION_KEY` when `MEMORY_ENCRYPTION_KEY` is empty, so a configured `DOCUMENT_ENCRYPTION_KEY` supplies the cipher when `MEMORY_ENCRYPTION_KEY` is unset. In default `development` (and `test`) environments, both keys default to empty and startup logs a warning while permitting unencrypted memory. When any memory tier is enabled outside `development`/`test`, a missing key raises `MemoryEncryptionUnavailable` and stops startup; an invalid Fernet key fails closed via `memory_cipher()` in every environment.

Semantic memory does not use `MemoryEncryption`: `SemanticMemoryManager` stores each item's `content` and `metadata` in plaintext Qdrant point payloads (`_item_payload` in `src/ai_brain/memory/semantic_memory.py`), and the Compose stack binds Qdrant to `127.0.0.1`. `MEMORY_ENCRYPTION_KEY` has no effect on this tier.

## Request limits and client address

Rate-limit behaviour and its response headers are documented in the [HTTP API](03-http-api.md), and failed-login lockout (`LOGIN_MAX_FAILED_ATTEMPTS` 5, `LOGIN_LOCKOUT_SECONDS` 900) in [authentication and tenancy](04-authentication-and-tenancy.md).

`client_ip` returns the socket peer address unless the peer is inside a network listed in `TRUSTED_PROXIES` (empty by default; entries must be IP addresses or networks). For a trusted peer it walks `X-Forwarded-For` from right to left and returns the first hop that is not itself a trusted proxy, or the peer when every hop is trusted. A malformed hop makes it return the peer. Hops to the left of the first untrusted hop are never read. The audit logger, the rate limiter, the authentication middleware and the auth router all use it.

## Metrics

`GET /metrics` serves the default Prometheus registry through an ASGI app mounted in `src/api/main.py`. The mount exists only when `ENABLE_METRICS` is true. A scrape needs a bearer token whose `aud` is `cerebro-metrics` and whose permissions include `metrics:read`; tenant tokens and other audiences are denied. Series defined in `src/core/observability.py`:

| Series | Type | Labels |
|---|---|---|
| `llm_call_duration_seconds` | Histogram | `model`, `provider` |
| `llm_tokens_total` | Counter | `model`, `provider`, `type` (`prompt`, `completion`) |
| `llm_cost_usd_total` | Counter | `model`, `provider` |
| `llm_request_cost_drift_ratio` | Histogram | `method`, `route` |
| `llm_cost_drift_events_total` | Counter | `method`, `route`, `direction` (`over`, `under`) |

`record_llm_call`, called by the base provider when it records a provider response, updates the first three series. Two more families are registered by the routing and plan-admission code:

| Series | Type | Labels |
|---|---|---|
| `cerebro_masr_outcomes_total` | Counter | `source`, `application_status`, `eligible` |
| `cerebro_masr_outcome_metric_availability_total` | Counter | `metric`, `availability` |
| `cerebro_masr_adaptive_effective_state` | Gauge | `state` (`disabled`, `fixture_off`, `cold`, `degraded`, `active`) |
| `cerebro_execution_plan_admissions_total` | Counter | `collaboration_mode`, `result` |
| `cerebro_rate_limit_rejections_total` | Counter | none |
| `cerebro_execution_plan_rejections_total` | Counter | `code` |

These families are defined in `src/ai_brain/router/routing_observability.py` and `src/ai_brain/integration/execution_plan_observability.py`. The app exports no `http_requests_total`, `http_request_duration_seconds` or `memory_usage_bytes` series.

### LLM cost drift

`LLMCostDriftMiddleware` opens a request-scoped cost tracker for each request. The research handler in `src/api/routes/query_api.py` records the MASR estimate with `set_llm_request_estimated_cost` when the response carries an `estimated_cost`, and each `record_llm_call` adds the actual provider cost. After the response, `record_llm_request_cost_drift` computes `|actual - estimate| / estimate` when both are greater than zero, observes it in `llm_request_cost_drift_ratio`, and, above the threshold of `0.2`, increments `llm_cost_drift_events_total` and logs `llm_request_cost_drift_detected` with the direction.

## Health probes

All four probes are in the public-route allowlist.

| Route | Response |
|---|---|
| `GET /health` | `200` `{"status": "healthy", "service": "research-platform-api"}` |
| `GET /live` | `200` `{"status": "alive"}` |
| `GET /ready` | `200` `{"status": "ready", "service": ..., "checks": {"database": "ok", "redis": "ok", "audit_logger": "ok", "jwt_keys": "ok", "snapshot_store": "ok", "qdrant": "disabled", "providers": "unknown", "grammar": "disabled"}}` when a `SELECT 1` on Postgres, a `PING` on Redis, a running audit-logger flush task, a loadable JWT key pair and the snapshot store each succeed within 2 seconds. Otherwise `503` with `"status": "not_ready"` and `"unavailable"` for each failed gating check. `qdrant` (`disabled` when `SEMANTIC_MEMORY_ENABLED` is false, otherwise `ok` or `unavailable` from `/readyz` or `/healthz`), `providers` (observed breaker state) and `grammar` (`disabled` when `GRAMMAR_CHECK_URL` is blank, otherwise `ok` or `unavailable` from a bounded `/v2/languages` probe) are informational and never change the status code. |
| `GET /ws/health` | `200` `{"status": "healthy", "websocket_stats": ..., "timestamp": ...}`. `websocket_stats` comes from the connection manager. `timestamp` is the current UTC ISO-8601 timestamp computed on each request (see [durable runs and events](08-durable-runs-and-events.md#project-progress-websockets)). |

`checks.providers` comes from `observed_provider_state(app.state.gemini_service)` (`src/core/provider_readiness.py`). It returns `unconfigured` when no provider is enabled, the application `GeminiService` circuit breaker state when Gemini is configured, and `unknown` when only DeepSeek, Llama or OpenRouter are configured (none of those providers keeps a circuit breaker, and separate `GeminiService` instances built by workers, TalkHier or supervisor coordination keep their own breakers).

## Tracing

> **Off by default.** With `LANGFUSE_ENABLED=true`, Langfuse tracing records MASR routing decisions as `span` observations and governed model calls of durable research runs as `model_call` `generation` observations under one trace per run. It also needs `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY`; `LANGFUSE_HOST` is optional and defaults to Langfuse cloud.

`src/core/tracing.py` builds the client lazily. `trace_masr_routing` yields `None` when the client is unavailable or observation creation fails. When creation succeeds, it yields the observation to the routing code, then calls `observation.end()` on exit. An exception from `end()` is logged as `langfuse_trace_end_failed`. The routing observation receives the query after `redact_pii`, limited to 500 characters. During ordinary and fixture routing in `DirectExecutionService`, its trace ID is the first 32 hex characters of the SHA-256 digest of the run ID. Outside that run scope, the Langfuse SDK derives the trace ID from the query ID. The `lifespan` in `src/api/main.py` pre-initialises the client in a worker thread when `LANGFUSE_ENABLED` is true and, on shutdown, calls `shutdown_langfuse` with a 5 second timeout to flush pending traces and stop the export threads.

`invoke_model` (`src/services/model_invocation.py`) opens two per-attempt telemetry hooks on every real provider attempt: an OpenTelemetry `chat` span via `trace_provider_span` (`src/core/otel.py`) whenever `ENABLE_TRACING=true`, and a Langfuse `model_call` generation via `start_model_attempt` and `end_model_attempt` (`src/core/tracing.py`) when `LANGFUSE_ENABLED=true` and `ModelInvocationContext.trace_parent` is set. Both record metadata and usage (never prompt, response or error text). OpenTelemetry exporter failures are isolated, while `start_model_attempt` and `end_model_attempt` catch `_ATTEMPT_TELEMETRY_ERRORS` (`httpx.HTTPError`, `OSError`, `ValueError`, `AttributeError` and `RuntimeError`) so those backend or SDK errors change no result, usage or journal write; any other exception from the Langfuse attempt hooks propagates. `DirectExecutionService._invocation_context_entry` supplies the durable journal, lease guard, fencing token, attempt reference and `trace_parent=run_trace_id(run_id)` (the first 32 hex characters of the SHA-256 of the run id when `LANGFUSE_ENABLED=true`, else `None`) for durable research runs, so every governed model call of a durable run emits a `model_call` generation under one run-derived trace id when Langfuse is enabled; in-memory runs have no journal and stay untraced (see [model invocation and journal contract](16-model-invocation-contract.md)).

`python scripts/verify_tracing.py` routes one query through `MASRouter`. With tracing disabled it checks that no client is created and exits non-zero if one is. With tracing enabled, a `None` client only prints a warning and the script still ends with `Verification PASSED` and exit status 0; only an exception raised while routing exits non-zero.

> **Not wired.** `ENABLE_CONTEXT_COMPACTION_TELEMETRY=true` guards token-count measurement helpers on `WorkingMemoryManager`, `MultiTierMemorySystem` and `DirectExecutionService`, none of which has a production caller in `src/`. Counting needs `tiktoken`; without it the count is 0.

**OpenTelemetry is off by default.** With `ENABLE_TRACING=true`, the API lifespan initializes private trace and log providers. `OTEL_SDK_DISABLED=true` overrides this setting. `OTEL_EXPORTER_OTLP_ENDPOINT` configures OTLP/HTTP export for both signals. A base URL or an explicit traces URL resolves to sibling `/v1/traces` and `/v1/logs` paths under the same prefix. With the endpoint unset, neither signal leaves the process through OTLP. See [configuration](02-configuration.md).

Ordinary and fixture routing each open a `plan` span with the run ID in `cerebro.run_id` and `gen_ai.conversation.id`. Each admitted topology execution opens an `invoke_workflow` span. Its `cerebro.workflow_attempt` is the one-based workflow attempt number. A fixture return or an attempt that fails before admission produces no workflow span, so the first exported attempt can be 2. Workers (`invoke_agent`), governed model calls (`chat`), mediated tools (`execute_tool`), FastAPI requests, SQLAlchemy cursor executions and outbound `httpx` requests use the same private tracer provider.

`SanitizingSpanProcessor` filters span and event attributes by key. It drops known content, SQL, query-string and user-ID keys (including `gen_ai.input.messages`, `gen_ai.tool.call.arguments`, `source_text`, `db.statement`, `url.query` and `user.id`), credential keys and attributes with the prefixes `gen_ai.content.`, `gen_ai.prompt.`, `gen_ai.completion.`, `http.request.header.` and `http.response.header.`. It redacts credential patterns, configured secrets and recognized PII in span and event names, retained string attribute values on spans and events, and status descriptions. Ordinary prompt text under an unblocked key such as `cerebro.debug_note` can pass through. The processor preserves linked span contexts and drops link attributes. It forwards resource and instrumentation-scope attributes unchanged. Exporter failures are isolated from the workload. Lifespan teardown removes instrumentation and flushes the providers with a bounded timeout.

After successful OpenTelemetry initialization, the API registers a post-commit hook for evaluation results. It emits a standalone `gen_ai.evaluation.result` log record with an empty body, even outside a span. The record contains the dimension (`gen_ai.evaluation.name`), status (`gen_ai.evaluation.score.label`), run ID (`cerebro.run_id` and `gen_ai.conversation.id`), evaluator ID and version (`cerebro.evaluator.id` and `cerebro.evaluator.version`), and `cerebro.evaluation.deterministic`. A supplied score, including zero, appears as `gen_ai.evaluation.score.value`. Error and abstained results with an error code include `error.type`. The emitter omits the rationale and details.

If the private OpenTelemetry Logs provider or exporter fails to initialize, the API logs `otel_log_exporter_init_failed` with the exception type and continues startup with tracing enabled.

### Local collector

Start the API and collector with the `observability` Compose profile. The collector accepts OTLP/HTTP on `research-network`, the shared Compose bridge, and publishes no host port. Its detailed debug exporter writes both signals to the collector logs.

```sh
ENABLE_TRACING=true OTEL_EXPORTER_OTLP_ENDPOINT=http://otel-collector:4318 \
  ./scripts/compose.sh --profile observability up -d api otel-collector
./scripts/compose.sh --profile observability logs -f otel-collector
```

For a synthetic delivery check, run the following test with Docker Compose and `docker-gate` available. It checks the collector output for a `plan` span and a `gen_ai.evaluation.result` log carrying the same run ID, then tears down its Compose project.

```sh
CEREBRO_TEST_OTEL_COLLECTOR=1 uv run --frozen --extra dev pytest -q --no-cov \
  tests/docker/test_compose_observability_profile.py::test_collector_receives_both_api_signals
```

## Security probe script

`python scripts/red_team_security_probe.py` runs three checks and exits `0` when all pass, `1` otherwise.

- **Sanitization:** three injection payloads (goal hijacking, delimiter escape, base64) must each be modified by `ContentSanitizer` and a benign academic title must pass unchanged.
- **Provenance:** `TalkHierContent` defaults to `ProvenanceType.LLM_GENERATED` and keeps an explicit `EXTERNAL_WEB` source type and provenance chain.
- **Delimited feedback:** a hard-coded `<REVISION_FEEDBACK>` template contains the malicious text inside its delimiters and places the warning after the block. This check inspects a string defined in the script, not the supervisor code.

## Source map

- `src/security/audit_middleware.py`: `AuditTrailMiddleware`, `log_rejected_requests`
- `src/security/audit_logger.py`: `AuditLogger`: buffering, flush and alerts
- `src/security/headers.py`: `SecurityHeadersMiddleware`; `src/security/security_headers.py` re-exports it
- `src/security/content_sanitizer.py`: `ContentSanitizer`, `escape_for_delimited_prompt`
- `src/security/login_throttle.py`: failed-login lockout counter
- `src/core/pii_redactor.py`: `PIIRedactor`, `redact_pii`
- `src/core/memory_encryption.py`: `MemoryEncryption`
- `src/api/client_ip.py`: `client_ip`, `TRUSTED_PROXIES` handling
- `src/core/observability.py`: LLM metrics and request cost tracking
- `src/api/middleware/cost_drift.py`: `LLMCostDriftMiddleware`
- `src/ai_brain/router/routing_observability.py`, `src/ai_brain/integration/execution_plan_observability.py`: routing and plan-admission metrics
- `src/core/otel.py`: private OpenTelemetry trace and log providers, FastAPI/SQLAlchemy/httpx instrumentors, span sanitization and the evaluation result emitter
- `src/core/tracing.py`: Langfuse client and trace context managers
- `src/core/telemetry.py`: compaction telemetry helpers
- `src/api/routes/health.py`: `/health`, `/ready`, `/live`; `src/api/routes/websocket.py`: `/ws/health`
- `src/models/db/audit_log.py`, `src/models/db/security_alert.py`: `audit_logs` and `security_alerts` tables and enums
- `src/api/main.py`: middleware order, audit logger and Langfuse lifecycle, `/metrics` mount
- `scripts/verify_tracing.py`, `scripts/red_team_security_probe.py`: operator scripts
