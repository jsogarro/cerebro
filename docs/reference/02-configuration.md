# Configuration

Cerebro reads configuration from process environment variables, optional dotenv files and defaults declared on the `Settings` class. A few components read their own variables outside `Settings`. Every field declared on `Settings` is read by production code.

## Summary

| Feature | Status | Entry point | Source |
|---|---|---|---|
| Dotenv and environment loading | Active | import of `src.core.config` | `src/core/environment.py` (`load_environment`) |
| Application and HTTP settings | Active | `get_settings()` | `src/core/config.py` (`Settings`) |
| Authentication settings | Active | `get_settings()` | `src/core/config.py` (`Settings`) |
| Database and Redis settings | Active | `get_settings()` | `src/core/config.py` (`Settings`) |
| Agent and supervisor execution settings | Active | `get_settings()` | `src/core/config.py` (`Settings`) |
| MASR settings | Active | `get_settings()` | `src/core/config.py` (`Settings`) |
| Adaptive routing settings | Off by default | `get_settings()` | `src/core/config.py` (`Settings`) |
| Memory-informed routing settings | Off by default | `get_settings()` | `src/core/config.py` (`Settings`), `src/ai_brain/router/factory.py`, `src/ai_brain/memory/factory.py` |
| Multi-tier memory settings | Active | `create_memory_system()` | `src/ai_brain/memory/factory.py` |
| Providers and model router settings | Active | `get_settings()` | `src/core/config.py` (`Settings`) |
| MCP server and tool path settings | Active | `get_settings()` | `src/core/config.py` (`Settings`) |
| Uploaded documents, critique and similarity settings | Off by default | `get_settings()` | `src/core/config.py` (`Settings`) |
| Evaluation run and dispatch settings | Off by default | `get_settings()` | `src/core/config.py` (`Settings`) |
| Constraint pinning settings | Off by default | `get_settings()` | `src/core/config.py` (`Settings`) |
| Tracing and telemetry settings | Off by default | `get_settings()` | `src/core/config.py` (`Settings`) |
| Grammar checker settings | Off by default | `get_settings()` | `src/core/config.py` (`Settings`) |
| Gemini client variables (`GEMINI_MODEL` and related) | Wired | `GeminiConfig.from_env` | `src/services/gemini_config.py` (`GeminiConfig.from_env`) |
| Report variables | Active | `create_report_settings()` | `src/services/report_config.py` (`ReportSettings`) |
| CLI variables (`RESEARCH_*`) | Active | `research-cli` | `src/cli/config.py` (`CLIConfig.from_env`) |
| Document encryption key (`DOCUMENT_ENCRYPTION_KEY`) | Active | `require_document_key` at startup, `document_cipher()` | `src/core/memory_encryption.py` (`document_cipher`), `src/services/document_ingestion.py` |
| Memory encryption key (`MEMORY_ENCRYPTION_KEY`) | Active | `require_memory_key` at startup, `memory_cipher()` | `src/core/memory_encryption.py` (`memory_cipher`, `require_memory_key`) |
| Compose-level variables | Active | `docker compose` | `docker-compose.yml`, `docker-compose.production.yml` |

## How configuration loads

`src/core/environment.py` (`load_environment`) runs when `src.core.config` is imported. It also runs inside `GeminiConfig.from_env` and `ReportSettings.__init__`. It merges two dotenv files into the process environment:

1. Variables already present in the process environment are authoritative and are never overwritten.
2. `~/.env` (the home file) overrides values from the repository `.env`.
3. The repository `.env` (the project root) supplies the remaining values.
4. Fields with no value anywhere use the defaults declared on `Settings`.

Dotenv files are parsed as data, so `${VAR}` references are resolved against the process environment and the merged dotenv values only. A key written with an empty value (`KEY=`) is kept as an empty string. A key written without `=` is skipped. Setting `CEREBRO_DISABLE_DOTENV` to `1`, `true`, `yes` or `on` skips file loading entirely.

`Settings` is a `pydantic_settings.BaseSettings` subclass with `case_sensitive=True` and `extra="ignore"`. It declares no `env_file`, so the dotenv merge above is the only file loading. Unknown variables are ignored. Defaults are validated, so a validator error is raised at import even when the variable is unset. `get_settings()` returns the module-level `settings` instance built at import; there is no cache to clear.

List and mapping fields (`CORS_ORIGINS`, `TRUSTED_PROXIES`, `MASR_COMPLEXITY_WEIGHTS`, `MASR_COMPLEXITY_THRESHOLDS`, `OPENROUTER_TIER_MAPPING`, `ADAPTIVE_ROUTING_ALLOWED_EVALUATORS`) are parsed from JSON. `CORS_ORIGINS=["https://app.example"]` loads; a bare comma-separated or single URL value raises a settings error at import. `CONSTRAINT_TYPES` accepts a JSON array or a comma-separated string, and `TOOL_BOUNDARY_REPLAY_HMAC_PREVIOUS_KEYS` accepts a JSON array of `>= 32`-character strings or an empty value (`""`, normalized to `[]`).

## Settings read by code

A field is listed here when a production module outside `src/core/config.py` reads it (or indexes its section of `get_ai_brain_config()`). Test coverage in `tests/test_effective_configuration.py` enforces that every field declared on `Settings` appears in one of the tables on this page and that [Settings with no effect](#settings-with-no-effect) remains empty.

### Application and HTTP

| Setting | Default | Read by | Effect |
|---|---|---|---|
| `ENVIRONMENT` | `development` | `src/auth/jwt_service.py` (`JWTService.__init__`), `src/api/main.py` | `production` makes the JWT key files and `MAINTENANCE_DATABASE_URL` mandatory; any value other than `development` enables HSTS; `production` also arms the `SECRET_KEY` and `DATABASE_URL` validators |
| `DEBUG` | `false` | `src/api/main.py` (`app` construction) | serves `/docs` and `/redoc` when true; both URLs are disabled when false |
| `SECRET_KEY` | `MUST_SET_IN_ENV` (rejected by the validator) | `src/auth/mfa.py` (`hash_recovery_code`), `src/core/config.py` (`validate_secret_key`), `src/core/tools/boundary.py` (`_resolve_active_replay_hmac_key`) | validated to be at least 32 characters (and not the placeholder in `production`); keys the HMAC-SHA256 of MFA recovery codes and serves as the default tool-boundary replay HMAC key when `TOOL_BOUNDARY_REPLAY_HMAC_KEY` is unset; JWT signing uses the RSA key pair |
| `TOOL_BOUNDARY_REPLAY_HMAC_KEY` | unset (defaults to exact `SECRET_KEY` bytes) | `src/core/config.py` (`validate_tool_boundary_replay_hmac_key`), `src/core/tools/boundary.py` (`_resolve_active_replay_hmac_key`), `src/agents/integrations/mcp_tool_specs.py` (`_verification_hmac_keys`) | dedicated `>= 32`-character HMAC key (exact UTF-8 bytes preserved without stripping) for durable tool-boundary replay scope tags, redacted derived idempotency keys, and Crossref DOI/title verification digests; pin this to the current `SECRET_KEY` bytes before rotating `SECRET_KEY` so existing `v1:` replay tags, redacted derived keys, and stored Crossref verdicts remain valid across workers; durable stores and Crossref verification fail closed rather than falling back to a process-local key when neither this key nor a valid `SECRET_KEY` is configured |
| `TOOL_BOUNDARY_REPLAY_HMAC_PREVIOUS_KEYS` | `[]` | `src/core/config.py` (`validate_tool_boundary_replay_hmac_previous_keys`), `src/core/tools/boundary.py` (`_resolve_previous_replay_hmac_keys`, `canonical_replay_hmac_key`), `src/agents/integrations/mcp_tool_specs.py` (`_verification_hmac_keys`) | JSON array of prior `>= 32`-character replay/verification HMAC keys ordered newest-to-oldest (last entry is the oldest retained generation; an empty environment value `""` normalizes to `[]`); while non-empty, new reservations, scope tags, and Crossref verification digests write with the oldest retained key so mixed `A`-only and `B`+`previous=[A]` deployments converge atomically in both deployment orders while lookups and verification accept every retained generation; **retirement cutover (no rolling overlap):** because every worker still listing the outgoing key (including `B`+`previous=[A]` or `C`+`previous=[B, A]`) keeps writing under that outgoing key, before retiring a key you must stop new admissions, drain active attempts, stop every worker still listing the outgoing key, then start workers without the outgoing key (no rolling overlap between `B`+`previous=[A]` and `B`-only, or `C`+`previous=[B, A]` and `C`+`previous=[B]`) before resuming admissions; malformed or short entries fail closed |
| `LOG_LEVEL` | `INFO` | `src/api/main.py`, `src/core/observability.py` (`configure_logging`) | minimum level of the structlog events the API process emits; any invalid level stops the process at startup; Uvicorn's own logs do not follow it |
| `ENABLE_METRICS` | `true` | `src/api/main.py` | mounts the Prometheus `/metrics` ASGI endpoint when true |
| `CORS_ORIGINS` | `["http://localhost:3000", "http://localhost:8000"]` | `src/api/main.py` (`CORSMiddleware`) | `allow_origins` of the CORS middleware; a JSON array |
| `TRUSTED_PROXIES` | `[]` | `src/api/client_ip.py` (`client_ip`) | peers whose `X-Forwarded-For` header is believed; each entry is validated as an IP address or network; a JSON array |
| `ENABLE_RATE_LIMITING` | `true` | `src/api/main.py` (`RateLimitMiddleware`) | `enabled` flag of the rate-limit middleware |
| `MAX_REQUESTS_PER_MINUTE` | `100` | `src/api/main.py` (`RateLimitMiddleware`) | `requests_per_minute` of the rate-limit middleware |
| `RUN_MAX_CONCURRENT_PER_ORG` | `5` | `src/api/services/direct_execution_service.py` | maximum active runs admitted per organization (`>= 1`) |
| `RUN_MAX_DAILY_PER_ORG` | `100` | `src/api/services/direct_execution_service.py` | maximum runs admitted per organization per UTC day (`>= 1`) |
| `RUN_PINS_ENABLED` | `true` | `src/api/services/direct_execution_service.py` (`_persist_config_snapshot`) | pins model routes, generation policy, output schemas, evaluators and the routing catalog in each run's config snapshot; `false` omits general component pins, except `v2` research report admissions (`RESEARCH_REPORT_V2_ENABLED=true`) still pin `research_report_version` and worker prompt digests |
| `OUTBOX_HANDLER_TIMEOUT_SECONDS` | `20.0` | `src/api/main.py` (`lifespan`) | per-call timeout bound on registered outbox handlers (kept under the 60 s claim lease); see [durable runs and events](08-durable-runs-and-events.md) |

### Authentication

| Setting | Default | Read by | Effect |
|---|---|---|---|
| `LOGIN_MAX_FAILED_ATTEMPTS` | `5` | `src/api/auth/auth_router.py` (`get_login_throttle`) | failed logins per account identifier before lockout |
| `LOGIN_LOCKOUT_SECONDS` | `900` | `src/api/auth/auth_router.py` (`get_login_throttle`) | lockout window, measured from the first failure |
| `JWT_ACCESS_TOKEN_EXPIRE_MINUTES` | `15` | `src/auth/jwt_service.py` (`JWTService.__init__`) | access-token lifetime |
| `JWT_REFRESH_TOKEN_EXPIRE_DAYS` | `7` | `src/auth/jwt_service.py` (`JWTService.__init__`) | refresh-token lifetime |
| `METRICS_TOKEN_EXPIRE_DAYS` | `90` | `src/auth/jwt_service.py` (`JWTService.generate_metrics_token`) | lifetime of the minted `/metrics` scraper token |
| `JWT_PRIVATE_KEY_PATH` | `/secrets/jwt_private.pem` | `src/middleware/auth_middleware.py` (`get_jwt_service`), `src/auth/jwt_service.py` | RS256 private key file; in `production` the file must exist and load, otherwise the JWT service fails to initialise; in other environments a missing file produces a generated key pair, written to the path when it is writable |
| `JWT_PUBLIC_KEY_PATH` | `/secrets/jwt_public.pem` | `src/middleware/auth_middleware.py` (`get_jwt_service`), `src/auth/jwt_service.py` | RS256 public key file; same rules as the private key |
| `BCRYPT_ROUNDS` | `12` | `src/api/auth/auth_router.py` (`get_password_service`) | bcrypt cost factor |
| `PASSWORD_MIN_LENGTH` | `12` | `src/api/auth/auth_router.py` (`get_password_service`) | minimum password length |
| `PASSWORD_HISTORY_LIMIT` | `5` | `src/api/auth/auth_router.py` (`get_password_service`) | number of recent password hashes retained per user in Redis to reject reuse |
| `CHECK_PASSWORD_BREACHES` | `true` | `src/api/auth/auth_router.py` (`get_password_service`) | enables Have I Been Pwned k-anonymity password breach checks (`api.pwnedpasswords.com`) on register, reset and change; set `false` for isolated offline registration without outbound network calls |
| `ENABLE_MFA` | `false` | `src/api/auth/auth_router.py` (`_require_enrolment_enabled`) | allows new MFA enrolment; enforcement for enrolled accounts and `/mfa/disable` ignore it |
| `MFA_ISSUER` | `ResearchPlatform` | `src/auth/mfa.py` (`provisioning_uri`) | issuer name in the TOTP provisioning URI |

### Database and Redis

| Setting | Default | Read by | Effect |
|---|---|---|---|
| `DATABASE_URL` | local development URL (`localhost:5432`, database `research_db`) | `src/models/db/session.py` (`get_database_url`), `src/api/main.py` (`lifespan`) | SQLAlchemy async URL; a URL containing `sqlite` makes the lifespan create tables from the ORM metadata; in `production` the validator rejects URLs containing default credentials |
| `MAINTENANCE_DATABASE_URL` | unset | `src/models/db/session.py` (`_init_maintenance_engine`, `get_maintenance_session_factory`), `src/api/main.py` (`lifespan`) | URL of the `cerebro_maint` role for authority lookups, the outbox relay, run recovery scans, PAT lookups, run event wakeups and upload purge. Required for every PostgreSQL environment (`init_db` raises `RuntimeError` when unset); only SQLite falls back to the application session factory |
| `REDIS_URL` | `redis://localhost:6379/0` | `src/api/main.py`, `src/api/auth/auth_router.py`, `src/middleware/auth_middleware.py`, `src/api/routes/health.py`, `src/api/services/event_publisher.py`, `src/ai_brain/router/factory.py` | Redis for rate limiting, idempotency, login throttling, token blacklist, event pub/sub, health probe and adaptive routing state |

### Agent and supervisor execution

| Setting | Default | Read by | Effect |
|---|---|---|---|
| `AGENTS_MAX_CONCURRENT` | `20` | `src/api/services/agent_execution_service.py` (`AgentExecutionService`) | maximum in-flight executions admitted by `AgentExecutionService` (`>= 1`) |
| `AGENTS_MAX_SUPERVISORS` | `5` | `src/ai_brain/integration/masr_supervisor_bridge.py` (`ResourcePool`), `src/api/services/supervisor_coordination_service.py` (`orchestrate_multi_supervisor`) | maximum pooled supervisor instances per type and maximum supervisors allowed in a multi-supervisor orchestration request (`>= 1`) |
| `AGENTS_MAX_WORKERS_PER_SUPERVISOR` | `10` | `src/ai_brain/router/factory.py` (`settings_to_router_config`) | `max_agents`, the upper bound on agents per query |
| `AGENTS_DEFAULT_TIMEOUT` | `300` | `src/api/services/agent_execution_service.py`, `src/ai_brain/router/factory.py`, `src/ai_brain/router/masr.py`, `src/ai_brain/integration/masr_supervisor_bridge.py` | default timeout in seconds for direct agent executions (when omitted from the request), hierarchical MASR allocations (`timeout_seconds`) and `SupervisorExecutor.execute` (`>= 1`) |
| `AGENTS_MAX_RETRIES` | `3` | `src/agents/base.py` (`BaseAgent.execute_with_retry`) | maximum attempts for callers invoking `BaseAgent.execute_with_retry` on transient `ConnectionError`/`TimeoutError` (`>= 1`) |
| `MAX_PARALLEL_WORKERS` | `5` | `src/ai_brain/router/factory.py` (`settings_to_router_config`) | `max_parallel`, the upper bound on parallel workers per query |

### MASR

| Setting | Default | Read by | Effect |
|---|---|---|---|
| `MASR_DEFAULT_STRATEGY` | `balanced` | `src/ai_brain/router/factory.py` (`settings_to_router_config`) | `default_strategy` of the router |
| `MASR_ENABLE_CACHING` | `true` | `src/ai_brain/router/factory.py` (`settings_to_router_config`) | routing-decision cache on or off |
| `MASR_CACHE_MAX_SIZE` | `1000` | `src/ai_brain/router/factory.py` (`settings_to_router_config`) | routing cache capacity |
| `MASR_CACHE_EVICTION_BATCH_SIZE` | `100` | `src/ai_brain/router/factory.py` (`settings_to_router_config`) | entries evicted per eviction pass |
| `MASR_ENABLE_ADAPTIVE` | `true` | `src/ai_brain/router/factory.py` (`settings_to_router_config`) | older history-based strategy heuristic (`adaptive_strategy_enabled`); it applies once the metrics collector holds more than 100 history entries and never enables the Thompson-sampling allocator |
| `MASR_FAST_PATH_ENABLED` | `true` | `src/ai_brain/router/masr.py` (`MASRouter._should_use_fast_path`) | allows simple single-domain queries to bypass orchestration |
| `MASR_COMPLEXITY_WEIGHTS` | `linguistic` 0.15, `reasoning` 0.25, `domain` 0.20, `data` 0.15, `output` 0.15, `time` 0.05, `quality` 0.05 | `src/ai_brain/router/factory.py` (`settings_to_router_config`) | dimension weights passed to `QueryComplexityAnalyzer`; a JSON object |
| `MASR_COMPLEXITY_THRESHOLDS` | `simple` 0.12, `moderate` 0.22, `complex` 1.0 | `src/ai_brain/router/factory.py` (`settings_to_router_config`) | level cutoffs (`simple < moderate`) passed to `QueryComplexityAnalyzer`; validated at startup; a JSON object |
| `COST_MAX_PER_REQUEST` | `0.1` | `src/ai_brain/router/factory.py` (`settings_to_router_config`) | copied to `CostOptimizer.max_cost_per_request`, the ceiling the optimizer applies per request |
| `MULTI_DOMAIN_MERGE_STRATEGY` | `concat` | `src/ai_brain/integration/multi_domain_merge.py` (`resolve_multi_domain_merge_config`) | merge strategy (`concat` or `llm`) used by multi-domain `synthesis` plan nodes |
| `MULTI_DOMAIN_MERGE_PER_DOMAIN_CHAR_LIMIT` | `4000` | `src/ai_brain/integration/multi_domain_merge.py` (`resolve_multi_domain_merge_config`) | maximum characters retained per upstream domain output before merging |
| `COST_OPTIMIZATION_ENABLED` | `true` | `src/ai_brain/router/factory.py` (`settings_to_router_config`), `src/ai_brain/router/cost_optimizer.py` (`CostOptimizer.optimize`), `src/api/services/cost_read_service.py` | enables cost-minimized and cost-weighted model selection; when `false`, `CostOptimizer` bypasses cost weighting and selects the highest-quality model |
| `COST_DAILY_BUDGET_LIMIT` | `100.0` | `src/api/routes/workflows.py` (`_to_workflow_summary`), `src/api/services/direct_execution_service.py`, `src/repositories/model_call_reservation_repository.py`, `src/api/services/cost_read_service.py` | per-organization UTC daily spend cap (USD) covering research runs and document jobs (critique and revision), surfaced on authenticated workflow summaries (`budget.daily_budget_limit_usd`; `<= 0` marks readiness `unavailable` with `DAILY_SPEND_CAP_EXCEEDED`) and enforced before run admission (`429 DAILY_SPEND_CAP_EXCEEDED`) and before model-call reservation; unknown and open reservations count conservatively at their reserved upper bound against the daily cap, while per-run `cost_summary` (`GET /api/v1/runs/{run_id}`) aggregates lifetime run journal settlements (`known`, `pending`, `unknown`, `absent`) across UTC days |
| `COST_ENABLE_BUDGET_ALERTS` | `true` | `src/core/budget.py`, `src/api/services/direct_execution_service.py`, `src/repositories/model_call_reservation_repository.py`, `src/api/services/cost_read_service.py` | emits one daily budget threshold alert per organization and UTC day when counted spend reaches 80% of `COST_DAILY_BUDGET_LIMIT`; when `false`, alert emission is suppressed |

### Adaptive routing

> **Off by default.** With `ADAPTIVE_ROUTING_ENABLED=true`, the Thompson-sampling allocator adjusts worker counts and collaboration mode from observed outcomes. Durable state needs the Redis instance at `REDIS_URL`.

| Setting | Default | Read by | Effect |
|---|---|---|---|
| `ADAPTIVE_ROUTING_ENABLED` | `false` | `src/ai_brain/router/factory.py` (`settings_to_router_config`, `create_masr_router`, `MASRRuntime.create`) | turns on the Thompson-sampling allocator; the runtime then keeps its state in Redis through `RedisAdaptiveStateStore`; with the flag off the state store is in-memory |
| `ADAPTIVE_ROUTING_MIN_HISTORY` | `300` | `src/ai_brain/router/factory.py` (`settings_to_router_config`, `create_masr_router`, `MASRRuntime.create`) | `safety_sample_size` of the allocation engine |
| `ADAPTIVE_ROUTING_MAX_WORKER_ADJUST` | `2` | `src/ai_brain/router/factory.py` (`settings_to_router_config`, `create_masr_router`, `MASRRuntime.create`) | bound on the adaptive change to the worker count (plus or minus this value) |
| `ADAPTIVE_ROUTING_UPDATE_INTERVAL_SECONDS` | `300` | `src/ai_brain/router/factory.py` (`settings_to_router_config`, `create_masr_router`, `MASRRuntime.create`) | update frequency of the allocation engine |
| `ADAPTIVE_ROUTING_POSTERIOR_TEMP_ENABLED` | `true` | `src/ai_brain/router/factory.py` (`settings_to_router_config`, `create_masr_router`, `MASRRuntime.create`) | sharpens posteriors after enough samples to shift from exploration to exploitation |
| `ADAPTIVE_ROUTING_POSTERIOR_TEMP_THRESHOLD` | `150` | `src/ai_brain/router/factory.py` (`settings_to_router_config`, `create_masr_router`, `MASRRuntime.create`) | samples per experiment before sharpening applies |
| `ADAPTIVE_ROUTING_POSTERIOR_TEMP_FACTOR` | `3.0` | `src/ai_brain/router/factory.py` (`settings_to_router_config`, `create_masr_router`, `MASRRuntime.create`) | scale applied to the posterior parameters |
| `ADAPTIVE_ROUTING_SCHEMA_VERSION` | `1` | `src/ai_brain/router/factory.py` (`settings_to_router_config`, `create_masr_router`, `MASRRuntime.create`) | schema version of persisted adaptive state and outcomes |
| `ADAPTIVE_ROUTING_POLICY_VERSION` | `masr-adaptive-v1` | `src/ai_brain/router/factory.py` (`settings_to_router_config`, `create_masr_router`, `MASRRuntime.create`) | policy version of persisted adaptive state and of the evaluator eligibility policy |
| `ADAPTIVE_ROUTING_ALLOWED_EVALUATORS` | `{}` | `src/ai_brain/router/factory.py` (`settings_to_router_config`, `create_masr_router`, `MASRRuntime.create`) | evaluator name to allowed versions, for `EvaluatorEligibilityPolicy`; a JSON object |

### Multi-tier memory and memory-informed routing

> **Wired; memory-informed routing off by default.** `create_memory_system` in `src/ai_brain/memory/factory.py` constructs `MultiTierMemorySystem` in the API lifespan, attaches `app.state.memory_system`, wires `MASRouter.episodic_memory`, `MASRouter.procedural_memory` and `LLMWorkerAgentBase.procedural_memory`, and connects `SemanticMemoryManager` to Qdrant at `SEMANTIC_MEMORY_VECTOR_DB_URL`. `MEMORY_INFORMED_ROUTING_ENABLED` defaults to `false`; when `true`, `MASRouter` queries domain-filtered `DECISION_MADE` episodes and `LLMWorkerAgentBase` injects `derived_untrusted` procedural context.

| Setting | Default | Read by | Effect |
|---|---|---|---|
| `MEMORY_ENCRYPTION_KEY` | empty | `src/core/memory_encryption.py` (`memory_cipher`, `require_memory_key`), `src/ai_brain/memory/factory.py` | Fernet key (or comma-separated rotation list) encrypting working and episodic memory payloads; fails startup closed in non-development environments when any memory tier is enabled |
| `MEMORY_ENABLE_CROSS_TIER` | `true` | `src/ai_brain/memory/factory.py` (`build_memory_config`) | enables cross-tier retrieval across all four tiers |
| `MEMORY_MAX_RECALL_ITEMS` | `10` | `src/ai_brain/memory/factory.py` (`build_memory_config`) | maximum items returned per `intelligent_recall` |
| `MEMORY_CONSOLIDATION_INTERVAL` | `3600` | `src/ai_brain/memory/factory.py` (`build_memory_config`) | seconds between background memory consolidation passes |
| `WORKING_MEMORY_ENABLED` | `true` | `src/ai_brain/memory/factory.py` (`build_memory_config`) | enables Redis-backed working memory tier |
| `WORKING_MEMORY_DEFAULT_TTL` | `3600` | `src/ai_brain/memory/factory.py` (`build_memory_config`) | default item TTL in seconds |
| `WORKING_MEMORY_CONVERSATION_TTL` | `7200` | `src/ai_brain/memory/factory.py` (`build_memory_config`) | conversation context TTL in seconds |
| `WORKING_MEMORY_MAX_MESSAGES_IN_CONTEXT` | `50` | `src/ai_brain/memory/factory.py` (`build_memory_config`) | maximum messages retained per conversation context |
| `WORKING_MEMORY_MAX_MEMORY_MB` | `512` | `src/ai_brain/memory/factory.py` (`build_memory_config`) | configured working-memory budget in MB |
| `WORKING_MEMORY_CLEANUP_INTERVAL` | `300` | `src/ai_brain/memory/factory.py` (`build_memory_config`) | seconds between working-memory expiry sweeps |
| `EPISODIC_MEMORY_ENABLED` | `true` | `src/ai_brain/memory/factory.py` (`build_memory_config`) | enables episodic memory tier |
| `EPISODIC_MEMORY_RETENTION_DAYS` | `90` | `src/ai_brain/memory/factory.py` (`build_memory_config`) | days episodes are retained before cleanup |
| `EPISODIC_MEMORY_MAX_SESSION_DURATION_HOURS` | `24` | `src/ai_brain/memory/factory.py` (`build_memory_config`) | maximum episodic session duration in hours |
| `SEMANTIC_MEMORY_ENABLED` | `true` | `src/ai_brain/memory/factory.py` (`build_memory_config`), `src/api/routes/health.py` (`readiness_check`) | enables Qdrant semantic memory tier and `/ready` Qdrant probe |
| `SEMANTIC_MEMORY_VECTOR_DB_URL` | `http://localhost:6333` | `src/ai_brain/memory/factory.py` (`build_memory_config`), `src/api/routes/health.py` (`_check_qdrant`) | Qdrant base URL for semantic vector storage and readiness probes |
| `SEMANTIC_MEMORY_COLLECTION_NAME` | `cerebro_semantic` | `src/ai_brain/memory/factory.py` (`build_memory_config`) | Qdrant collection name |
| `SEMANTIC_MEMORY_EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | `src/ai_brain/memory/factory.py` (`build_memory_config`) | optional local sentence-transformer model name (falls back to offline `deterministic_hash_v1`) |
| `SEMANTIC_MEMORY_EMBEDDING_DIMENSION` | `384` | `src/ai_brain/memory/factory.py` (`build_memory_config`) | vector dimension for Qdrant collection and offline embeddings |
| `PROCEDURAL_MEMORY_ENABLED` | `true` | `src/ai_brain/memory/factory.py` (`build_memory_config`) | enables procedural memory tier |
| `PROCEDURAL_MEMORY_STORAGE_PATH` | `data/procedural_memory.json` | `src/ai_brain/memory/factory.py` (`build_memory_config`) | JSON storage path for learned procedures |
| `PROCEDURAL_MEMORY_MIN_CONFIDENCE` | `0.7` | `src/ai_brain/memory/factory.py` (`build_memory_config`) | minimum confidence threshold for task procedure lookup |
| `PROCEDURAL_MEMORY_MIN_USAGE_PROMOTION` | `5` | `src/ai_brain/memory/factory.py` (`build_memory_config`) | minimum usage count before procedure promotion |
| `MEMORY_INFORMED_ROUTING_ENABLED` | `false` | `src/ai_brain/router/factory.py` (`settings_to_router_config`, `create_masr_router`), `src/agents/llm_worker_base.py` (`_get_procedural_context`) | enables episodic routing priors and procedural prompt context; raises if enabled without attached memory |
| `MEMORY_ROUTING_MAX_WORKER_ADJUST` | `2` | `src/ai_brain/router/factory.py` (`settings_to_router_config`) | max ±N worker adjustment from episodic prior |
| `MEMORY_ROUTING_FRESHNESS_DAYS` | `30` | `src/ai_brain/router/factory.py` (`settings_to_router_config`) | decay window in days for episodic routing priors |
| `MEMORY_PROMPT_MAX_PROCEDURES` | `3` | `src/ai_brain/router/factory.py` (`settings_to_router_config`), `src/agents/llm_worker_base.py` (`_get_procedural_context`) | limit on `derived_untrusted` procedure lines injected into worker prompts |

### Providers and model router

| Setting | Default | Read by | Effect |
|---|---|---|---|
| `MODEL_PROVIDERS_ENABLED` | `true` | `src/core/config.py` (`get_ai_brain_config()["providers"]`) | emitted as `providers["enabled"]` in `get_ai_brain_config()` |
| `GEMINI_ENABLED` | `true` | `src/core/provider_readiness.py` (`configured_providers`, `provider_readiness`) | required (alongside `GEMINI_API_KEY`) for `configured_providers()["gemini"]`, which gates workflow readiness (`GET /api/v1/workflows`) and live launch admission (`503 PROVIDER_NOT_CONFIGURED`) when `gemini` is the selected workflow provider |
| `GEMINI_API_KEY` | unset | `src/api/main.py` (`lifespan`), `src/agents/llm_worker_base.py` (`_ensure_gemini_service`), `src/api/services/talkhier_round_executor.py`, `src/api/services/supervisor_coordination_service.py`, `src/core/provider_readiness.py` (`configured_providers`), `src/core/config.py` (`get_ai_brain_config`) | API key for `GeminiService` and the Gemini provider; required with `GEMINI_ENABLED=true` for live `gemini` workflow launches; when unset the lifespan logs a warning and non-plan workers return fallback text |
| `GEMINI_DEFAULT_MODEL` | `gemini-2.5-flash` | `src/core/config.py` (`get_ai_brain_config`) consumed by `src/agents/llm_worker_base.py` (`_build_plan_route`) | `default_model` of the Gemini provider on plan-backed routes |
| `RESEARCH_WORKFLOW_PROVIDER` | `deepseek` | `src/core/config.py` (`validate_research_workflow_provider`), `src/api/services/workflow_catalog.py` (`default_workflow_entries`) | provider allowlist for the default `research.single-worker` workflow; validated at startup against providers with an enabled routable model in the active model catalog (`deepseek`, `gemini`, `llama`). Non-fixture launches require the selected provider to be configured in `configured_providers()`, otherwise workflow readiness is `unconfigured` and live admission fails before dispatch (`503 PROVIDER_NOT_CONFIGURED`) with zero model calls |
| `RESEARCH_REPORT_V2_ENABLED` | `false` | `src/api/services/workflow_launch_service.py` (`_admit_new_launch`), `src/api/services/direct_execution_service.py` (`_persist_config_snapshot`) | opt-in switch for passage-bound `v2` research reports. When `true`, admits single-worker `literature_review` runs without edges or a supervisor (`research.single-worker`) on report version `v2`, pinning `research_report_version`, the report policy and the `v2` prompt digest in the run's config snapshot (even when `RUN_PINS_ENABLED=false`). Gates new admissions and writes only: setting it back to `false` returns new admissions to `v1`, while `decode_research_report_artifact` continues reading existing `v2` and legacy `v1` records with zero model calls (never deploy a `v1`-only reader over stored `v2` runs) |
| `DEEPSEEK_ENABLED` | `false` | `src/core/provider_readiness.py` (`configured_providers`, `provider_readiness`) | required (alongside `DEEPSEEK_API_KEY`) for `configured_providers()["deepseek"]`, which gates workflow readiness (`GET /api/v1/workflows`) and live launch admission (`503 PROVIDER_NOT_CONFIGURED`) when `deepseek` is the selected workflow provider |
| `DEEPSEEK_API_KEY` | unset | `src/core/provider_readiness.py` (`configured_providers`), `src/core/config.py` (`get_ai_brain_config`) consumed by `src/agents/llm_worker_base.py` (`_build_plan_route`) | key for the DeepSeek provider on plan-backed routes; required with `DEEPSEEK_ENABLED=true` for live `deepseek` workflow launches |
| `DEEPSEEK_ENDPOINT` | `https://api.deepseek.com/v1` | `src/core/config.py` (`get_ai_brain_config`) consumed by `src/agents/llm_worker_base.py` (`_build_plan_route`) | DeepSeek base URL on plan-backed routes |
| `DEEPSEEK_DEFAULT_MODEL` | `deepseek-v3` | `src/core/config.py` (`get_ai_brain_config`) consumed by `src/agents/llm_worker_base.py` (`_build_plan_route`) | `default_model` of the DeepSeek provider on plan-backed routes |
| `LLAMA_ENABLED` | `false` | `src/core/provider_readiness.py` (`configured_providers`, `provider_readiness`) | required for `configured_providers()["llama"]`, which gates workflow readiness (`GET /api/v1/workflows`) and live launch admission (`503 PROVIDER_NOT_CONFIGURED`) when `llama` is the selected workflow provider |
| `LLAMA_ENDPOINT` | `http://localhost:11434` | `src/core/config.py` (`get_ai_brain_config`) consumed by `src/agents/llm_worker_base.py` (`_build_plan_route`) | Ollama base URL on plan-backed routes |
| `LLAMA_DEFAULT_MODEL` | `llama3.3:70b` | `src/core/config.py` (`get_ai_brain_config`) consumed by `src/agents/llm_worker_base.py` (`_build_plan_route`) | `default_model` of the Llama provider on plan-backed routes |
| `LLAMA_KEEP_ALIVE` | `5m` | `src/core/config.py` (`get_ai_brain_config`) consumed by `src/agents/llm_worker_base.py` (`_build_plan_route`) | `keep_alive` sent to Ollama on plan-backed routes |
| `OPENROUTER_ENABLED` | `false` | `src/core/provider_readiness.py` (`configured_providers`, `provider_readiness`), `src/evals/cost_pilot.py` | required (alongside `OPENROUTER_API_KEY`) for `configured_providers()["openrouter"]` in provider readiness, live plan admission checks and the cost pilot |
| `OPENROUTER_API_KEY` | unset | `src/agents/llm_worker_base.py` (`_build_legacy_openrouter_route`), `src/core/provider_readiness.py`, `src/core/config.py` (`get_ai_brain_config`) consumed by `src/agents/llm_worker_base.py` (`_build_plan_route`) | key for the OpenRouter provider; the legacy multi-provider route also needs `MULTI_PROVIDER_ROUTING_ENABLED` |
| `OPENROUTER_ENDPOINT` | `https://openrouter.ai/api/v1/chat/completions` | `src/agents/llm_worker_base.py` (`_build_legacy_openrouter_route`), `src/core/config.py` (`get_ai_brain_config`) consumed by `src/agents/llm_worker_base.py` (`_build_plan_route`) | OpenRouter chat-completions URL |
| `OPENROUTER_TIER_MAPPING` | three tiers: `simple`, `balanced`, `complex` | `src/agents/llm_worker_base.py` (`_build_legacy_openrouter_route`), `src/core/config.py` (`get_ai_brain_config`) consumed by `src/agents/llm_worker_base.py` (`_build_plan_route`) | tier name to OpenRouter model slug; a JSON object |
| `MULTI_PROVIDER_ROUTING_ENABLED` | `false` | `src/agents/llm_worker_base.py` (`_build_legacy_openrouter_route`) | with `OPENROUTER_API_KEY`, routes non-plan worker calls through a `ModelRouter` with OpenRouter |
| `MODEL_ROUTER_HEALTH_CHECK_INTERVAL` | `300` | `src/ai_brain/providers/model_router.py` (`ModelRouter`), `src/agents/llm_worker_base.py` | seconds an observed provider failure suppresses calls in `ModelRouter._is_observed_unhealthy` (`>= 1`) |
| `MODEL_ROUTER_MAX_RETRIES` | `1` | `src/services/model_invocation.py` (`ModelInvocationContext`), `src/api/services/direct_execution_service.py` | maximum attempts for one governed model call; attempts beyond the first occur only after an unbilled transport error and each has its own reservation |

### MCP server and tool path

> **Tool path on by default; MCP server off by default.** Plan workers receive the mediated tool path (capability grants, audit store, source snapshots) unless `MCP_TOOL_PATH_ENABLED=false`. The bridge needs an explicit audit store or a session factory, otherwise `MASRSupervisorBridge._execute_plan_worker` raises `RuntimeError`; the API supplies its session factory only when the database initialized at startup.

| Setting | Default | Read by | Effect |
|---|---|---|---|
| `MCP_SERVER_ENABLED` | `false` | `src/api/main.py` (`lifespan`) | mounts the stateless Streamable HTTP MCP server at `/mcp` when true |
| `MCP_TOOL_PATH_ENABLED` | `true` | `src/ai_brain/integration/masr_supervisor_bridge.py` (`_mcp_tool_path_enabled`, `_execute_plan_worker`) | when true (the default), plan workers are configured with an `MCPIntegration` (capability grants, audit store, evidence recorder); when false, the bridge adds no such configuration |
| `SOURCE_SNAPSHOT_DIR` | `data/source_snapshots` | `src/ai_brain/integration/masr_supervisor_bridge.py` (`_execute_plan_worker`), `src/api/services/evidence_service.py` (`read_run_evidence_excerpt`, `_read_cited_passage_excerpt`), `src/api/main.py`, `src/api/routes/health.py`, `src/core/evaluation/registry.py`, `src/core/claims/crossref_metadata.py`, `src/core/library/ingestion.py` | root of the filesystem snapshot store for cited sources, resolved to an absolute path at startup; must persist across restarts so excerpt and `v2` `citation_handle` reads remain available (missing, purged or digest-mismatched snapshots return `availability="unavailable"` with no excerpt text) |
| `SOURCE_FETCH_MAX_PER_RUN` | `3` | `src/core/budget.py` (`BudgetLedger`), `src/agents/literature_review_agent.py` (`_fetch_full_text_sources`) | maximum full-text PDF fetches per run (`>= 0`; `0` disables fetching) |
| `DOI_LOOKUPS_PER_RUN` | `10` | `src/core/budget.py` (`BudgetLedger`), `src/core/claims/crossref_metadata.py` (`confirm_unbound_citations`) | maximum Crossref DOI lookups per run on the ledger (`doi_lookup` class, separate from `max_tool_invocations`) and per report with no run id (`>= 0`) |

### Uploaded documents, critique and similarity

> **Off by default.** See [uploaded documents](11a-documents.md) for the full ingestion, critique and similarity contract.

| Setting | Default | Read by | Effect |
|---|---|---|---|
| `DOCUMENT_UPLOADS_ENABLED` | `false` | `src/api/routes/documents.py`, `src/services/document_ingestion.py` | enables document upload routes; requires a valid `DOCUMENT_ENCRYPTION_KEY` at startup |
| `DOCUMENT_ENCRYPTION_KEY` | `""` | `src/core/memory_encryption.py` (`document_cipher`), `src/services/document_ingestion.py` (`require_document_key`) | Fernet key (or comma-separated rotation list) encrypting uploaded documents, critique/similarity rows and TOTP secrets |
| `DOCUMENT_MAX_BYTES` | `20971520` (20 MiB) | `src/services/document_ingestion.py` | maximum accepted upload byte size |
| `DOCUMENT_MAX_PAGES` | `300` | `src/services/document_ingestion.py` | maximum extracted PDF page count |
| `DOCUMENT_MAX_CHARS` | `2000000` | `src/services/document_ingestion.py` | maximum extracted text character count |
| `DOCUMENT_EXTRACT_TIMEOUT_S` | `60` | `src/services/document_ingestion.py` | timeout in seconds for document text extraction |
| `DOCUMENT_RETENTION_DAYS` | `30` | `src/services/document_ingestion.py` | days uploaded documents are retained before scheduled purge |
| `DOCUMENT_UPLOADS_PER_DAY` | `20` | `src/api/routes/documents.py` | per-organization daily upload cap |
| `DOCUMENT_PURGE_INTERVAL_S` | `3600` | `src/api/main.py` (`_start_document_purge`) | interval in seconds between retention purge sweeps |
| `DOCUMENT_CRITIQUE_ENABLED` | `false` | `src/api/routes/critiques.py`, `src/services/document_ingestion.py` | enables uploaded-document critique; requires `DOCUMENT_ENCRYPTION_KEY` and `PROVIDER_TERMS_VERIFIED_ON` |
| `DOCUMENT_REVISION_ENABLED` | `false` | `src/api/routes/revisions.py`, `src/services/revision_service.py`, `src/services/document_ingestion.py` | enables uploaded-document revision routes and requires `DOCUMENT_ENCRYPTION_KEY` at startup |
| `PROVIDER_TERMS_VERIFIED_ON` | `""` | `src/api/routes/critiques.py`, `src/api/routes/similarity_checks.py`, `src/services/similarity_service.py` | ISO date recording provider terms verification; gates outbound document critique and open-source similarity queries |
| `OPENALEX_API_KEY` | unset | `src/services/scholarly_retrieval.py` | optional API key sent to OpenAlex for scholarly retrieval and similarity search |
| `SIMILARITY_CHECKS_ENABLED` | `false` | `src/api/routes/similarity_checks.py`, `src/services/document_ingestion.py` | enables document similarity check routes; requires `DOCUMENT_ENCRYPTION_KEY` at startup |
| `SIMILARITY_OPEN_SOURCES_ENABLED` | `false` | `src/api/routes/similarity_checks.py`, `src/services/similarity_service.py` | enables open-source scholarly similarity lookup alongside corpus checks |
| `SIMILARITY_OPEN_SOURCE_GLOBAL_DAILY` | `50` | `src/services/similarity_service.py` | global UTC daily cap on open-source similarity checks |

### Evaluation runs and dispatch

| Setting | Default | Read by | Effect |
|---|---|---|---|
| `EVAL_RUN_DATABASE_URL` | unset | `src/evals/trial_setup.py` (`build_harvest_service`), `src/evals/cost_pilot.py` (`preflight`) | database the agent cost pilot writes its runs to; the API never reads it. The pilot refuses to start when it is unset or names the same database as `DATABASE_URL` (see [Live evaluations](../testing-guide.md#live-evaluations)) |
| `EVALUATION_DISPATCH_ENABLED` | `true` | `src/api/main.py`, `src/repositories/run_event_repository.py`, `src/core/run_pins.py` | adds an `evaluation` outbox destination to each `run.succeeded` event and registers the evaluation handler on the relay (`evaluation_delivery_state` on `GET /api/v1/runs/{run_id}` transitions from `queued` to `completed` or `failed`, or reports `disabled` when off with no stored results); see [durable runs and events](08-durable-runs-and-events.md) |
| `CLAIM_SUPPORT_FIXTURE_MANIFEST` | unset | `src/core/evaluation/registry.py`, `src/api/routes/reports.py` | path to a pinned expert-labelled claim-support manifest; registers the fixture claim-support evaluator when set |
| `CLAIM_SUPPORT_FIXTURE_MANIFEST_SHA256` | unset | `src/core/evaluation/registry.py`, `src/core/config.py` | pinned SHA-256 of `CLAIM_SUPPORT_FIXTURE_MANIFEST`; a mismatch or missing manifest path fails startup |
| `CITATION_CORPUS` | unset | `src/core/evaluation/registry.py` | path to a pinned registry corpus for citation checks; unset leaves citation evaluators unregistered |
| `CITATION_CORPUS_SHA256` | unset | `src/core/evaluation/registry.py`, `src/core/config.py` | pinned SHA-256 of `CITATION_CORPUS`; a mismatch or missing corpus path fails startup |

### Constraint pinning

> **Off by default.** With `ENABLE_CONSTRAINT_PINNING=true`, supervisors extract constraints from the original query before compaction and inject them into outgoing worker messages (`BaseSupervisor.send_talkhier_message`).

| Setting | Default | Read by | Effect |
|---|---|---|---|
| `ENABLE_CONSTRAINT_PINNING` | `false` | `src/agents/supervisors/base_supervisor.py` (`execute`, `send_talkhier_message`) | extracts constraints from the original query before compaction, logs the extraction and injects active constraints into outgoing worker messages |
| `CONSTRAINT_TYPES` | `["routing", "qa", "format", "security"]` | `src/agents/supervisors/base_supervisor.py` (`execute`) | constraint types to extract; accepts a JSON array or a comma-separated string; each element must be one of `routing`, `qa`, `format`, `security` |

### Tracing and telemetry

> **Off by default.** OpenTelemetry tracing (`ENABLE_TRACING=true`) and Langfuse tracing (`LANGFUSE_ENABLED=true`, plus both keys) are disabled; compaction telemetry (`ENABLE_CONTEXT_COMPACTION_TELEMETRY=true`) is disabled and none of its three measurement helpers has a production caller in `src/`. Setting `OTEL_EXPORTER_OTLP_ENDPOINT` alone does not activate OpenTelemetry tracing while `ENABLE_TRACING` is false, and setting `OTEL_SDK_DISABLED=true` overrides `ENABLE_TRACING=true`.

| Setting | Default | Read by | Effect |
|---|---|---|---|
| `ENABLE_TRACING` | `false` | `src/core/otel.py` (`is_otel_enabled`) | activates the private OpenTelemetry `TracerProvider` and FastAPI, SQLAlchemy, httpx and workflow/worker/provider/tool instrumentation in the API lifespan; overridden by `OTEL_SDK_DISABLED=true` |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | unset | `src/core/otel.py` (`init_otel`) | OTLP/HTTP trace endpoint (standard port `4318`; a base URL without `/v1/traces` has `/v1/traces` appended); supports standard OTLP collectors and Langfuse's OTLP endpoint; when unset with `ENABLE_TRACING=true`, spans stay in-process with no network export |
| `OTEL_SERVICE_NAME` | `cerebro-api` | `src/core/otel.py` (`init_otel`) | `service.name` resource attribute on the private OpenTelemetry `TracerProvider` |
| `ENABLE_CONTEXT_COMPACTION_TELEMETRY` | `false` | `src/core/telemetry.py` (`telemetry_enabled`) | guards token-count measurement helpers on `WorkingMemoryManager`, `MultiTierMemorySystem` and `DirectExecutionService` (none has a production caller in `src/`) |
| `LANGFUSE_ENABLED` | `false` | `src/core/tracing.py` (`_initialize_langfuse`), `src/api/main.py` (`lifespan`) | enables the Langfuse client, created eagerly at startup |
| `LANGFUSE_PUBLIC_KEY` | unset | `src/core/tracing.py` (`_initialize_langfuse`) | required when enabled; with a missing key the client is not created and a warning is logged |
| `LANGFUSE_SECRET_KEY` | unset | `src/core/tracing.py` (`_initialize_langfuse`) | required when enabled; same rule as the public key |
| `LANGFUSE_HOST` | unset | `src/core/tracing.py` (`_initialize_langfuse`) | Langfuse server URL; unset uses Langfuse cloud |

### Grammar checker

> **Off by default.** When `GRAMMAR_CHECK_URL` is blank, the document and report grammar routes return `404`, `/ready` reports `checks.grammar: "disabled"`, and both the research paper loop and direct execution runs record `status: "disabled"`.

| Setting | Default | Read by | Effect |
|---|---|---|---|
| `GRAMMAR_CHECK_URL` | `""` | `src/services/grammar_check.py` (`check_text`, `summarize_plan_grammar`), `src/api/routes/grammar.py` (`_require_enabled`), `src/api/routes/health.py` (`_check_grammar`), `src/agents/supervisors/research_quality_validator.py` (`_run_copyedit_pass`) | base URL of the self-hosted LanguageTool HTTP service; blank keeps grammar checking dark |
| `GRAMMAR_MAX_CHARS` | `400000` | `src/services/grammar_check.py` (`check_text`), `src/api/routes/grammar.py` (`_run_checked`) | maximum character length accepted for grammar checking (`too_long` / `422` above this limit) |

Notes on the provider rows:

- `configured_providers()` in `src/core/provider_readiness.py` checks `*_ENABLED` (plus `*_API_KEY` for `deepseek`, `gemini` and `openrouter`) to gate authenticated workflow readiness (`GET /api/v1/workflows`) and live launch admission (`ensure_provider_configured` in `src/api/services/direct_execution_service.py`, `503 PROVIDER_NOT_CONFIGURED`). Once a run is admitted, `DEEPSEEK_*`, `LLAMA_*` and `GEMINI_DEFAULT_MODEL` reach providers through `Settings.get_ai_brain_config()["providers"]` (also consulted at startup by `validate_research_workflow_provider`), where `_build_plan_route` in `src/agents/llm_worker_base.py` reads the primary provider entry and sets `enabled` to true on that single-provider `ModelRouter`.
- `OPENROUTER_TIER_MAPPING` maps `simple` to one slug and maps both `balanced` and `complex` to a second slug; the slugs are defined in `src/core/config.py`.
- `DATABASE_URL` defaults to a local development URL with default credentials. In `production` the validator rejects any URL containing `research:research123`, `postgres:postgres` or `:password@`.

See [LLM providers](10-llm-providers.md) for how workers choose a provider.

## Settings with no effect

No remaining declared-only `Settings` fields. Every field declared on `Settings` in `src/core/config.py` is read by production code and listed under [Settings read by code](#settings-read-by-code).

## Environment variables read outside Settings

### Gemini client

`GeminiConfig.from_env` reads the variables below. `GeminiService` calls it for every construction, including the production ones that pass `api_key` (`src/api/main.py`, `src/agents/llm_worker_base.py`, `src/api/services/talkhier_round_executor.py`, `src/api/services/supervisor_coordination_service.py`), and the `api_key` argument replaces `GEMINI_API_KEY`. Explicit `model_name` and keyword arguments override the environment.

| Variable | Default | Effect |
|---|---|---|
| `GEMINI_API_KEY` | required | API key; `from_env` raises `ValueError` when it is empty |
| `GEMINI_MODEL` | `gemini-2.5-flash` | model name |
| `GEMINI_TEMPERATURE` | `0.7` | sampling temperature |
| `GEMINI_TOP_P` | `0.9` | nucleus sampling |
| `GEMINI_TOP_K` | `40` | top-k sampling |
| `GEMINI_MAX_TOKENS` | `32768` | `max_output_tokens` |
| `GEMINI_RATE_LIMIT` | `10` | requests per period |
| `GEMINI_RATE_PERIOD` | `60` | period in seconds |
| `GEMINI_MAX_CONCURRENT` | `2` | concurrent requests |

No variable named `GEMINI_TIMEOUT` or `GEMINI_RETRY_*` is read anywhere in `src`.

### Reports

`src/services/report_config.py` (`ReportSettings`) is a separate `BaseSettings` class. Each field has a `validation_alias`, so the variable names below are the aliases; the `RESEARCH_` prefix declared on the class does not apply to aliased fields. The class is case-insensitive and also accepts the field name (for example `report_storage_path`) and the `RESEARCH_`-prefixed field name, at the `pydantic-settings` version pinned in `uv.lock`. Defaults are in the table; see [Reports](11-reports.md) for what each switch does.

| Variable | Default | Read by | Effect |
|---|---|---|---|
| `REPORT_STORAGE_PATH` | `./reports` | `src/services/report_generator.py`, `src/services/report_storage.py` | directory for generated report files |
| `REPORT_TEMPLATE_PATH` | `./src/templates/reports` | `src/services/template_renderer.py` | Jinja template directory |
| `ENABLE_PDF_GENERATION` | `true` | `src/services/report_output_generator.py` (`generate_pdf`) | false makes a PDF request fail |
| `ENABLE_LATEX_GENERATION` | `true` | `src/services/report_output_generator.py` (`generate_latex`) | false makes a LaTeX request fail |
| `PARALLEL_REPORT_GENERATION` | `true` | `src/services/report_output_generator.py` (`generate_formats`) | formats are generated concurrently when more than one is requested |
| `ENABLE_TEMPLATE_CACHE` | `true` | `src/services/template_renderer.py` (`_get_template`) | caches loaded templates in the renderer instance |
| `REQUIRE_CITATIONS` | `true` | `src/services/report_config.py` (`ReportQualityConfig.requires_citations`), `src/services/report_structure_builder.py` | a report without citations logs a warning |
| `ENABLE_VISUALIZATIONS` | `true` | `_visualization.html.j2` callers in the HTML templates | when false the HTML report omits the chart data tables |

### CLI

`src/cli/config.py` (`CLIConfig.from_env`) loads `~/.research-cli.env` when it exists, otherwise `.env.cli` in the working directory, and then reads these variables:

| Variable | Default | Effect |
|---|---|---|
| `RESEARCH_API_URL` | `http://localhost:8000` | API base URL; must start with `http://` or `https://`; a trailing slash is removed |
| `RESEARCH_API_TIMEOUT` | `30` | request timeout in seconds |
| `RESEARCH_OUTPUT_FORMAT` | `table` | one of `table`, `json`, `yaml`, `csv` |
| `RESEARCH_VERBOSE` | `false` | verbose output; `true`, `1` or `yes` enable it |
| `RESEARCH_COLOR` | `true` | coloured output; `true`, `1` or `yes` enable it |
| `RESEARCH_MAX_RETRIES` | `3` | retries for failed requests |
| `RESEARCH_AUTH_TOKEN` | unset | JWT stored in the configuration |

See [CLI and web clients](13-cli-and-web-clients.md) for the commands.

### Document encryption

`DOCUMENT_ENCRYPTION_KEY` (default empty, no fallback to another variable) is a Fernet key; a comma-separated list rotates keys (the first encrypts, all decrypt). `document_cipher()` builds a `MemoryEncryption` from it and raises `DocumentEncryptionUnavailable` when it is blank, so a missing key never stores plaintext. The TOTP secret (`users.totp_secret_enc`) uses the same cipher, so an enrolled account cannot sign in once its key is no longer in the list. The `*_enc` columns of `uploaded_documents`, `critique_findings`, `similarity_matches` and the document critique and similarity repositories use it. At startup `require_document_key` (called from the API lifespan) refuses to start when `DOCUMENT_UPLOADS_ENABLED`, `DOCUMENT_CRITIQUE_ENABLED` or `SIMILARITY_CHECKS_ENABLED` is true and the key is blank or not a valid Fernet key.

### Memory encryption

`MEMORY_ENCRYPTION_KEY` (default empty; falls back to `DOCUMENT_ENCRYPTION_KEY` when unset) is a Fernet key or comma-separated rotation list. `memory_cipher()` fails closed with `MemoryEncryptionUnavailable` whenever no valid key is configured, and `require_memory_key()` (called during API lifespan startup via `create_memory_system()`) refuses startup in non-development environments when any memory tier is enabled and no valid key is present. An invalid key fails startup closed in every environment.

### Database migrations

`alembic/env.py` reads `DATABASE_URL` from the process environment, rewrites a `postgres://` or `postgresql://` scheme to `postgresql+asyncpg://` and falls back to `sqlalchemy.url` in `alembic.ini` and then to the local development URL. It does not read `.env` files; the container entrypoint (`docker/entrypoint.sh`) runs `alembic upgrade head` before starting the application and refuses to start when the migration fails.

### Compose-level variables

Compose interpolates these variables from the shell or an `.env` file next to the compose file:

| Variable | Default | File | Effect |
|---|---|---|---|
| `API_HOST_PORT` | `8000` | `docker-compose.yml` | host port mapped to the API |
| `POSTGRES_HOST_PORT` | `5432` | `docker-compose.yml` | host port mapped to Postgres |
| `REDIS_HOST_PORT` | `6379` | `docker-compose.yml` | host port mapped to Redis |
| `QDRANT_HOST_PORT` | `6333` | `docker-compose.yml` | host port mapped to Qdrant on `127.0.0.1` |
| `NGINX_HTTP_HOST_PORT` | `80` | `docker-compose.yml` | host port for nginx HTTP |
| `NGINX_HTTPS_HOST_PORT` | `443` | `docker-compose.yml` | host port for nginx HTTPS |
| `WEB_HOST_PORT` | `3000` | `docker-compose.yml` | host port for the web workbench |
| `GEMINI_API_KEY` | empty | both | passed to the API container |
| `DEEPSEEK_API_KEY`, `OPENROUTER_API_KEY` | empty | `docker-compose.yml` | passed to the API container |
| `RESEARCH_WORKFLOW_PROVIDER` | `deepseek` | `docker-compose.yml` | passed to the API container |
| `SECRET_KEY` | placeholder in `docker-compose.yml`; no default in `docker-compose.production.yml` | both | passed to the API container |
| `TOOL_BOUNDARY_REPLAY_HMAC_KEY` | empty | `docker-compose.production.yml` | optional pinned `>= 32`-character replay/Crossref HMAC key passed to the API container so pinning survives `SECRET_KEY` rotation |
| `TOOL_BOUNDARY_REPLAY_HMAC_PREVIOUS_KEYS` | `[]` | `docker-compose.production.yml` | optional JSON array of prior `>= 32`-character replay/Crossref HMAC keys passed to the API container |
| `MASR_ENABLE_ADAPTIVE`, `ADAPTIVE_ROUTING_ENABLED`, `MEMORY_INFORMED_ROUTING_ENABLED` | `true`, `false`, `false` | `docker-compose.yml` | passed to the API container |
| `DB_PASSWORD` | none | `docker-compose.production.yml` | Postgres password, also embedded in `DATABASE_URL` |
| `REDIS_PASSWORD` | none | `docker-compose.production.yml` | Redis password, also embedded in `REDIS_URL` |
| `CORS_ORIGINS` | none | `docker-compose.production.yml` | passed to the API container |
| `GRAFANA_PASSWORD` | none | `docker-compose.production.yml` | Grafana admin password |
| `JWT_PRIVATE_KEY_FILE`, `JWT_PUBLIC_KEY_FILE` | none; compose stops with an error when either is unset | `docker-compose.production.yml` | host paths of the RSA key pair, exposed to the API as compose secrets and mounted at `/run/secrets` |

The production image starts `uvicorn` with `--workers 1`. `docker-compose.yml` mounts no `.env` file into `api`, so `Settings` fields not listed under `api.environment` (including `DEEPSEEK_ENABLED`, `LLAMA_ENABLED`, `RESEARCH_REPORT_V2_ENABLED`, `CHECK_PASSWORD_BREACHES` and `COST_DAILY_BUDGET_LIMIT`) keep their `Settings` defaults inside the container unless passed via a Compose override file.

## Example environment files

| File | Purpose |
|---|---|
| `.env.example` | local development template; copy to `.env` |
| `.env.production.example` | production template; copy and fill in |
| `.env.cli.example` | `research-cli` settings (`RESEARCH_*`); every key is read |

Every uncommented key in `.env.example` and `.env.production.example` is either read by production code (`Settings` / `GeminiConfig.from_env`) or interpolated by `docker-compose.yml` / `docker-compose.production.yml`. `.env.example` sets two local-development overrides relative to `Settings` defaults: `DEBUG=true` (default `false`) and `ENABLE_RATE_LIMITING=false` (default `true`). JWT signing in production uses the RSA key files named by `JWT_PRIVATE_KEY_FILE` and `JWT_PUBLIC_KEY_FILE` (mounted by `docker-compose.production.yml` at `/run/secrets/jwt_private.pem` and `/run/secrets/jwt_public.pem`).

## Validation and environment-dependent behaviour

`Settings` validators run at import:

| Field | Rule |
|---|---|
| `MASR_COMPLEXITY_THRESHOLDS` | must contain `simple` and `moderate` with `simple < moderate` |
| `TRUSTED_PROXIES` | every entry must parse as an IP address or network (`ipaddress.ip_network`, non-strict) |
| `SOURCE_SNAPSHOT_DIR` | expanded (`~`) and resolved to an absolute path against the working directory |
| `SECRET_KEY` | in `production` the placeholder `MUST_SET_IN_ENV` is rejected; in every environment a value shorter than 32 characters is rejected |
| `DATABASE_URL` | in `production`, a URL containing `research:research123`, `postgres:postgres` or `:password@` is rejected |
| `CONSTRAINT_TYPES` | a JSON array or comma-separated string is normalised to a list; every element must be one of `routing`, `qa`, `format`, `security`; an empty value loads as an empty list, which `ConstraintRegistry` replaces with all four types and logs `constraint_registry_empty_types_fallback` |
| `CLAIM_SUPPORT_FIXTURE_MANIFEST_SHA256`, `CITATION_CORPUS_SHA256` | setting a digest without its corresponding path is rejected at startup |
| `RUN_MAX_CONCURRENT_PER_ORG`, `RUN_MAX_DAILY_PER_ORG`, `AGENTS_MAX_CONCURRENT`, `AGENTS_MAX_SUPERVISORS`, `AGENTS_DEFAULT_TIMEOUT`, `AGENTS_MAX_RETRIES`, `MODEL_ROUTER_HEALTH_CHECK_INTERVAL` | must be `>= 1` |

`ENVIRONMENT` changes:

- `JWTService` treats `production` as requiring pre-provisioned RSA key files and fails closed when they are unreadable. Other values generate a key pair when the file is missing.
- `SecurityHeadersMiddleware` receives `hsts_enabled=True` for every value except `development`.
- `get_maintenance_session_factory` requires `MAINTENANCE_DATABASE_URL` in `production`.
- The `SECRET_KEY` and `DATABASE_URL` validators apply their production rules.

`DEBUG` controls only whether `/docs` and `/redoc` are served.

## Source map

- `src/core/config.py`: `Settings`, validators, `get_settings`, `get_ai_brain_config`
- `src/core/environment.py`: dotenv merge and precedence (`load_environment`)
- `src/services/gemini_config.py`: `GeminiConfig` and its `from_env` reader
- `src/services/report_config.py`: `ReportSettings` and report format, template and quality tables
- `src/cli/config.py`: `CLIConfig` and `RESEARCH_*` variables
- `src/core/memory_encryption.py`: `MemoryEncryption`, `document_cipher` (`DOCUMENT_ENCRYPTION_KEY`) and the `MEMORY_ENCRYPTION_KEY` fallback
- `src/ai_brain/router/factory.py`: maps `Settings` onto the MASR router configuration
- `alembic/env.py`: `DATABASE_URL` for migrations
- `.env.example`, `.env.production.example`, `.env.cli.example`: environment templates
- `docker-compose.yml`, `docker-compose.production.yml`: compose-level variables and literal service environment
