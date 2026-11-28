# Code that is not wired

This page lists code and settings present in the repository that no production path calls. Nothing listed here runs in the default configuration or when any setting is changed, unless a row says otherwise. "Production path" means the processes the repository starts: the API (`uvicorn src.api.main:app`) and the `research-cli` script. Other reference pages link here instead of repeating detail.

## Summary

| Feature | Status | Entry point | Source |
|---|---|---|---|
| Multi-tier memory | Not wired | none | `src/ai_brain/memory/` |
| A/B experimentation framework | Not wired | none | `src/ai_brain/experimentation/statistical/`, `src/models/db/experiment.py` |
| Learning and self-improvement | Not wired | none | `src/ai_brain/learning/supervision_feedback.py` |
| Model configuration manager | Not wired | none | `src/ai_brain/config/`, `configs/models/` |
| Prompt manager and versioning | Not wired | none | `src/prompts/` |
| Stub packages | Not wired | none | `src/research_platform/` |
| Orphan modules | Not wired | none | see [Orphan modules](#orphan-modules) |
| Dead execution attributes | Not wired | none | `src/api/services/direct_execution_service.py`, `src/core/config.py` |
| Settings with no effect | Not wired | none | `src/core/config.py` (`Settings`) |
| Unbacked web pages | Not wired | none | `cerebro/web/src/api/` |
| MCP server | Wired | `src/api/main.py` mount `/mcp` (`MCP_SERVER_ENABLED`) | `src/mcp/server.py` |
| Row-level security for execution-service sessions | Not wired | none | `src/api/services/direct_execution_service.py` |
| Model-call journal owner | Not wired | none | `src/repositories/model_call_reservation_repository.py`, `src/services/model_invocation.py` |
| Circuit state for providers other than Gemini | Not wired | none | `src/core/provider_readiness.py` |

## Multi-tier memory

> **Not wired.** `MultiTierMemorySystem` composes `WorkingMemoryManager`, `EpisodicMemoryManager`, `SemanticMemoryManager` and `ProceduralMemoryManager`. No production code constructs `MultiTierMemorySystem`, and `app.state.memory_system`, which `get_memory_system` in `src/api/routes/users.py` reads, is never assigned.

Consequences of the missing assignment:

- `MASRouter.episodic_memory`, `MASRouter.procedural_memory` and `LLMWorkerAgentBase.procedural_memory` stay `None`. The memory-informed worker adjustment in `MASRouter` and the procedural-memory prompt context in `LLMWorkerAgentBase` return `None` when their manager is `None`, so `MEMORY_INFORMED_ROUTING_ENABLED=true` changes nothing.
- The memory purge branch of the user-erasure route never runs, because `get_memory_system` always returns `None`.

Modules: `src/ai_brain/memory/multi_tier_memory.py`, `working_memory.py`, `episodic_memory.py`, `semantic_memory.py`, `procedural_memory.py`. The working and episodic managers also use `MemoryEncryption` through its `MEMORY_ENCRYPTION_KEY` fallback; the class itself is live for uploaded documents through `document_cipher()` (see [configuration](02-configuration.md#document-encryption)).

Settings: `WORKING_MEMORY_*`, `EPISODIC_MEMORY_*`, `SEMANTIC_MEMORY_*`, `PROCEDURAL_MEMORY_*`, `MEMORY_ENABLE_CROSS_TIER`, `MEMORY_MAX_RECALL_ITEMS` and `MEMORY_CONSOLIDATION_INTERVAL` are read only by `Settings.get_ai_brain_config`, whose single caller reads only its `providers` entry. `MEMORY_INFORMED_ROUTING_ENABLED` (default `false`), `MEMORY_ROUTING_MAX_WORKER_ADJUST`, `MEMORY_ROUTING_FRESHNESS_DAYS` and `MEMORY_PROMPT_MAX_PROCEDURES` are read, but only the memory paths above use them.

Tests that exercise it: `tests/test_memory_architecture_ttl.py`, `tests/test_context_compaction_telemetry.py`, `tests/test_pii_privacy.py`.

## A/B experimentation framework

> **Not wired.** `statistical/enhanced_statistical_engine.py` (`FrequentistAnalyzer`, `BayesianAnalyzer`, `EnhancedStatisticalEngine`) has no production caller apart from `MultiBanditOptimizer` and `BanditAlgorithm`, which `core/adaptive_allocation_engine.py` uses. `MASRouter` records terminal run outcomes into `AdaptiveAllocationEngine` in dark mode while `ADAPTIVE_ROUTING_ENABLED` defaults to `false` (leaving route selection unchanged). The offline evaluation and promotion scripts (`scripts/run_adaptive_routing_eval.py`, `scripts/evaluate_adaptive_routing_promotion.py`) are standalone entry points for `src/ai_brain/experimentation/eval/`. See [MASR routing](06-masr-routing.md).

The five tables `experiments`, `experiment_variants`, `experiment_assignments`, `experiment_results` and `experiment_analyses` are defined in `src/models/db/experiment.py` and created by Alembic migrations. No repository and no route reads or writes them.

Tests that exercise it: `tests/unit/ai_brain/experimentation/test_continuous_beta_update.py`.

## Learning and self-improvement

> **Not wired.** `SupervisionFeedbackLearner` in `src/ai_brain/learning/supervision_feedback.py` records execution feedback and recommends routing strategies. `MASRRoutingService.__init__` assigns one to `self.feedback_learner`, and no code calls a method on it.

`SELF_IMPROVEMENT_REFLECTION_FREQUENCY`, `SELF_IMPROVEMENT_PERFORMANCE_THRESHOLD`, `SELF_IMPROVEMENT_ENABLE_PROMPT_OPTIMIZATION`, `FINE_TUNING_ENABLED`, `FINE_TUNING_MIN_EXAMPLES`, `FINE_TUNING_QUALITY_THRESHOLD` and `FINE_TUNING_AUTO_TRIGGER` are read only by `Settings.get_ai_brain_config`.

## Model configuration manager

> **Not wired.** `ModelConfigManager` in `src/ai_brain/config/model_config_manager.py` loads `configs/models/base.yaml` and an environment file (`development.yaml` or `production.yaml`). It is constructed only by `ConfigurationIntegrationService` (`integration_service.py`) and by the module-level `get_model_config_manager`, and no production code calls either. `MASRouter`, `CostOptimizer` and the providers accept an optional `model_config_manager` argument that production code never passes, so the YAML files are never loaded.

Other modules in the group: `model_schemas.py` is in use: `ModelTier` and `RoutingStrategy` are imported by `MASRRoutingService` and `src/models/masr_api_models.py`. `supervisor_config.py` is imported by `MASRRoutingService`, which stores a `SupervisorConfigurationManager` in `self.config_manager`; nothing reads that attribute.

## Prompt manager and versioning

> **Not wired.** `PromptManager` in `src/prompts/manager.py` loads YAML templates from `src/prompts/templates/` (`agents`, `refinement`, `supervisors`, `workers`). The only production reference is `BaseSupervisor.coordinate_refinement_round`, which calls `get_prompt_manager()` with no configuration. That call raises `ValueError` because nothing initialises the manager, and no production code calls `coordinate_refinement_round`.

`src/prompts/versioning.py` (`PromptVersionManager`) is imported by `UnifiedExperimentManager`, which is itself not wired, and re-exported by `src/prompts/__init__.py`, which loads whenever `src.prompts.manager` is imported. No code constructs or calls it. The prompts the agents send come from Python modules under `src/services/prompts/`, imported by `src/agents/base.py`, `src/agents/literature_review_agent.py`, `src/agents/comparative_analysis_agent.py` and `src/services/gemini_service.py`. Prompt identity pinning is part of the tool boundary; see [tool boundary and evidence](09-tool-boundary-and-evidence.md).

Tests that exercise it: `tests/test_prompt_safety.py`, `tests/test_cache_ttl_expiry.py`.

## Delegation brief and prompt identity

> **Not wired.** The `DelegationContract` brief that `LLMWorkerAgentBase` appends to a plan worker's model prompt is not covered by recorded prompt identity: worker prompts are not pinned today, and the brief is added after the agent builds its prompt. See [research execution](05-research-execution.md).
## Literature analysis output

> **Not wired.** The literature prompt asks the model to cite each finding by the ref it was shown, but `LiteratureReviewAgent` does not check the model's output against the refs it sent. An unknown or missing source label is not rejected, and the output's bibliography counts are not tied to evidence coverage.

> **Not wired.** The rendered literature prompt is not pinned or hashed at admission: `prompt_version` (1.1.0) in the result metadata is a label only, so editing the template changes a run's prompt without changing anything the run recorded.

> **Always fails.** The talkhier, agents-execute and supervisor-pool paths construct `LiteratureReviewAgent` with no MCP integration, so they have no search tool and every call ends `failed` with `INSUFFICIENT_EVIDENCE` (reason `search_unavailable`).

## Stub packages

> **Not wired.** This package is a script target with no other caller.

| Package | Contents |
|---|---|
| `src/research_platform/` | `main()`, the `research-platform` script target; see [CLI and web clients](13-cli-and-web-clients.md) |

## Evaluation dispatch and results

> **Dark by default; no UI/API reader.** With `EVALUATION_DISPATCH_ENABLED` false (the default) no `evaluation` outbox row is written and no handler is registered, so no `agent_evaluation_results` row exists. When it is true, `ClaimsCoverageEvaluator` is registered, plus the fixture claim-support pass when `CLAIM_SUPPORT_FIXTURE_MANIFEST` is set and the four citation checks when `CITATION_CORPUS` is set. With neither configured, no claim ever leaves `not_attempted`. `AdaptiveOutcomeOutboxHandler` reads canonical terminal evaluation rows via `EvaluationResultRepository.list_evaluations_for_run` (`trigger="run.succeeded"`) for dark adaptive outcome recording. `evaluation_states` (`src/core/evaluation/registry.py`) is called only by tests, and no route lists the evaluation rows. A run-bound report reads only the latest claim-support rows (not the evaluation rows) to bind its citations.

The claim-support pass is fixture containment, not a model judge: a verdict stands only when an authored label's quote is contained in the evidence excerpt, and no live semantic judge exists. The derived cited report is not stored as an artifact; the minted citations and gaps are stored in the report row's `configuration`.

A report without a `run_id` keeps its project or caller citations as supplied and is labelled `citation_binding: unbound`. A report with a `run_id` takes no project and no supplied findings, insights, citations or recommendations (422), so its body is its title and query plus the run's minted citations; building the body from the run's own report is not done.

## Labelled MASR feedback export

> **No export or read route.** `POST /api/v1/masr/feedback` validates tenant ownership of `routing_id` and stores manual feedback in `MASRRoutingService.labelled_feedback` (bounded in-memory deque, lost on restart, never fed into live learning). `MASRRoutingService.get_labelled_feedback()` has no production caller or export route yet.

## Orphan modules

> **Not wired.** No production path imports these modules. Tests import most of them.

| Module | What it holds | Imported by |
|---|---|---|
| `src/services/evaluation_regression.py` | Golden-dataset regression scoring | `tests/regression/` |
| `src/services/text_alignment/` | Deterministic span alignment over source text | `tests/unit/services/test_text_alignment.py` |

## Dead execution attributes

> **Not wired.** Three names in the execution path and the settings are defined and never read. The live execution path is described in [research execution](05-research-execution.md).

- `DirectExecutionService._fast_path_provider` is initialised to `None`, never assigned a provider and only closed and reset in `close`.
- `Settings.TEMPORAL_HOST` and `Settings.OTEL_EXPORTER_OTLP_ENDPOINT` have no reader under `src/` outside `get_ai_brain_config` (tracked in #297; `config/production.py` and `config/staging.py` read their own copies).
- `Settings.MULTI_DOMAIN_MERGE_STRATEGY` (default `concat`) and `Settings.MULTI_DOMAIN_MERGE_PER_DOMAIN_CHAR_LIMIT` (default 4000) are read by no code under `src/`.

## Settings with no effect

93 of the 168 `Settings` fields are declared and read by no code that acts on them, apart from `get_ai_brain_config`. The full list, split from the settings that code does read, is in [configuration](02-configuration.md).

## Unbacked web pages

The web workbench pages for runs and run detail, and the run form on the workflows page, call API routes that are not mounted (`GET /api/v1/workflows` is). Its dashboard, memory, QA, costs and benchmarks pages call no API and show a "not available" notice, and the memory page has no sidebar link. The page-by-page table is in [CLI and web clients](13-cli-and-web-clients.md).

## MCP server

> **Wired.** `src/mcp/server.py::build_mcp_server` exposes read-only tools (`get_research_status`, `get_research_results`, `get_research_evidence`, requiring PAT scope `mcp:read`) and `start_research` (requiring PAT scope `mcp:start`, minting deterministic single-run execution authorities from operator-registered templates and admitting runs via the shared `start_intelligent_research` path with replay conflict detection) over stateless Streamable HTTP, mounted at `/mcp` inside `src/api/main.py` and enabled in Kubernetes (`k8s/configmap.yaml`) and Docker Compose (`MCP_SERVER_ENABLED=true`). Requests pass through `McpOriginMiddleware` (rejecting disallowed `Origin` headers with `403`), authentication (including `/mcp`-scoped personal access tokens), rate-limiting, and audit middleware. See [tool boundary and evidence](09-tool-boundary-and-evidence.md#mcp-server).

## Model-call journal owner

> **Not wired.** `ModelCallReservationRepository` has no `JournalOwner` implementation and no production caller, so no `ModelInvocationContext` built in production carries a `journal`, `guard`, `fencing_token` or `trace_parent`. Production research calls are governed by the run's ledger and the plan deadline only (`ExecutionPlanTopologyExecutor` supplies both to every worker), so a crash after dispatch leaves no durable record of the call and `model_call_reservations` stays empty. `DirectExecutionService` does not put a `ModelInvocationContext` in the plan task's context, and it does not reconcile interrupted runs against the journal.

With no `trace_parent` supplied, `invoke_model` opens no provider span even with `LANGFUSE_ENABLED=true`. Contract: [model invocation and journal contract](16-model-invocation-contract.md).

## Source map

- `src/ai_brain/memory/`: the four memory managers and `MultiTierMemorySystem`
- `src/ai_brain/experimentation/`: the adaptive allocation engine `MASRouter` uses, its statistical engine and the offline `eval/` gate
- `src/models/db/experiment.py`: the five experiment tables
- `src/ai_brain/learning/supervision_feedback.py`: `SupervisionFeedbackLearner`
- `src/ai_brain/config/`, `configs/models/`: model configuration manager and YAML files
- `src/prompts/`: `PromptManager`, versioning, templates
- `src/research_platform/`: stub packages
- `tests/architecture/test_module_reachability.py`: import-graph test that lists the modules no entry point reaches
- `src/api/services/direct_execution_service.py`: the dead execution attributes
- `src/repositories/model_call_reservation_repository.py`: the journal with no owner

## Row-level security for execution-service sessions

> **Not wired.** The roles, forced policies and `tenant_session` helper exist (see [authentication and tenancy](04-authentication-and-tenancy.md)), and every other background reader and writer uses them. The sessions that `direct_execution_service.py` opens from the application session factory do not set `app.current_org_id`, and its recovery and unscoped `get_run` reads do not use the maintenance factory.

Consequences:

- Under `cerebro_app` those sessions would read no rows and fail their inserts. The default compose stack therefore keeps `DATABASE_URL` on the `research` superuser, which bypasses row-level security, so for execution-service sessions the repository `organization_id` predicates are the effective boundary.
- A deployment that points `DATABASE_URL` at `cerebro_app` before these sessions adopt `tenant_session` loses run persistence.
- `reconcile_expired_runs` is cross-tenant but runs on the application factory, so under `cerebro_app` it would find no expired leases and leave interrupted runs and their open model-call reservations unsettled. It moves to the maintenance factory with the rest of this work.

## Circuit state for providers other than Gemini

> **Not wired.** `/ready` reports the circuit state of the application's Gemini service (`app.state.gemini_service`), the only provider that keeps a breaker. DeepSeek, Llama and OpenRouter have none, so with only those configured `checks.providers` is `unknown`. Other `GeminiService` instances (workers, TalkHier, supervisor coordination) keep their own breakers, which `/ready` does not read.
