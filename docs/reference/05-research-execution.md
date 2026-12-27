# Research execution

Research execution is the plan path: a research request is bound to a stored execution authority, routed by MASR (the Multi-Agent System Router), compiled into an immutable `ExecutionPlan`, admitted as a durable run and executed by plan-local workers. `DirectExecutionService` in `src/api/services/direct_execution_service.py` owns the path from admission to the final status.

## Summary

| Feature | Status | Entry point | Source |
|---|---|---|---|
| Start a routed execution | Active | `POST /api/v1/query/research` | `src/api/routes/query_api.py` (`intelligent_research_query`), `DirectExecutionService.start_research_execution` |
| Execution authority binding | Active | `authority_reference` request field | `src/api/services/execution_authority_resolver.py` (`PersistedExecutionAuthorityResolver`) |
| Workflow launch service | Active | `app.state.workflow_catalog`, `app.state.workflow_launch_service` (lifespan) | `src/api/services/workflow_launch_service.py`, `src/api/services/workflow_catalog.py` |
| Plan compilation | Active | `ExecutionPlanCompiler.compile` | `src/ai_brain/router/execution_plan_compiler.py` (`ExecutionPlanCompiler`) |
| Durable admission | Active | `DirectExecutionService.admit_trusted_execution`, `_admit_run` | `src/api/services/direct_execution_service.py` |
| Plan topology execution | Active | `MASRSupervisorBridge.execute_execution_plan` | `src/ai_brain/integration/execution_plan_topology.py` (`ExecutionPlanTopologyExecutor`) |
| Budget ledger | Active | `BudgetLedger` created per execution | `src/core/budget.py` (`BudgetLedger`, `BudgetExceededError`) |
| Status, results, resume | Active | `GET /api/v1/query/execution/{execution_id}/status`, `GET /api/v1/query/execution/{execution_id}/results`, `POST /api/v1/query/execution/{project_id}/resume` | `src/api/routes/query_api.py` |
| Cancellation | Active | `POST /api/v1/research/projects/{project_id}/cancel` | `src/api/routes/research.py` (`cancel_research_project`), `DirectExecutionService.cancel_execution` |
| Startup rehydration | Active | `restore_active_executions` during `lifespan` | `DirectExecutionService.restore_active_executions` |
| Terminal-outcome reconciliation | Active | `reconcile_pending_terminal_transitions` | `DirectExecutionService.reconcile_pending_terminal_transitions` |
| Fixture mode | Test seam (no HTTP entry) | `execution_policy.fixture_mode` argument | `DirectExecutionService.start_research_execution`, `src/ai_brain/router/routing_types.py` (`RoutingExecutionPolicy`) |
| Shared verification QA loop, multi-domain merge, and debate topology | Active (test-only catalogue variants) | `get_test_workflow_catalog()` | `src/agents/supervisors/verification_loop.py`, `src/ai_brain/integration/multi_domain_merge.py`, `src/ai_brain/integration/execution_plan_topology.py`, `src/api/services/workflow_catalog.py` |

## Entry points

| Route | Behaviour |
|---|---|
| `POST /api/v1/query/research` | For reference-free launches (no `authority_reference`), routes through `WorkflowLaunchService.launch` with required `Idempotency-Key` and authenticated `TenantContext`. When `authority_reference` is supplied, delegates to `start_intelligent_research` with fixed-run replay semantics. |
| `POST /api/v1/query/analyze`, `POST /api/v1/query/synthesize` | Translate into `IntelligentQueryRequest` and route through the same launch/authority contract as `/research`, preserving typed HTTP errors and authenticated ownership. |
| `POST /api/v1/query/literature`, `POST /api/v1/query/methodology`, `POST /api/v1/query/comparison` | Translate query parameters and optional `authority_reference` into `IntelligentQueryRequest` and forward `Idempotency-Key` through the same launch/authority contract as `/research`. |
| `POST /api/v1/research/projects` | Defaults to explicit draft creation (`status=draft`, zero runs, idempotent with `Idempotency-Key`). When `auto_start=true`, `start=true`, or `workflow_id` is supplied, inserts the project and admits its run in one SQLAlchemy `SessionDep` transaction (`dispatch=False`), commits both together, then schedules post-commit; concurrent collisions roll back cleanly and return the winning pair. Admission failures roll back leaving zero projects and zero runs. |
| `POST /api/v1/research/projects/{project_id}/start` | Admits and starts a governed run for an existing authorized project via `WorkflowLaunchService` (or explicit `authority_reference`), preserving the project untouched if admission fails. |
| `POST /api/v1/research/projects/{project_id}/cancel` | Marks the project cancelled in the database and cancels the matching in-flight execution. |
| `GET /api/v1/research/projects/{project_id}`, `GET .../progress`, `GET .../results` | Read project state from the database and from `active_executions`. |
| `POST /api/v1/research/projects/{project_id}/refine` | Persists a refined `ResearchScope` on the project (merging explicitly supplied fields and `parameters` into `project_metadata["scope"]`, and updating `domains` when set) and returns the updated `ResearchProject`; returns 404 when the project is missing or not owned by the caller/organization, and 409 `PROJECT_RUN_ACTIVE` when a run is active for the project. |

Request and response schemas are in [HTTP API](03-http-api.md); this page covers behaviour.

All launch routes share `src/api/services/launch_errors.py` (`map_launch_error` / `raise_launch_http_error`): malformed input or missing `Idempotency-Key` returns `400`/`422`, unauthenticated `401`, missing/invalid organization `403`, inaccessible authority or unknown workflow/foreign parent `404` (nondisclosing), idempotency/parameter/live-parent conflict `409`, capacity saturation or `RunCapExceededError` `429`, provider or persistence unavailability `503`, and unexpected bugs generic `500` with a `correlation_id` and no raw exception text.

## Execution authority

An execution starts only from a stored authority. `ExecutionAuthorityReference` (`src/models/execution_authority.py`) is the request field `authority_reference`: an `authority_id` of 1 to 255 characters and an `authority_version` of 1 to 100 characters, with extra fields forbidden. `ExecutionAuthorityBinding` is the trusted record it resolves to. It carries the fixed `Run` (including its `run_id`, `tenant_id` and `idempotency_key`), the `WorkflowDefinition` and `RoutingPolicy`, the allowed domains, the supervisor identity, the `WorkerAssignment` list, the routing edges, the `ProviderModelPolicy`, the `ExecutionBudget`, the stop conditions, the evaluator requirements, the deadline and the clock and plan-id factory used at compile time.

`DirectExecutionService._resolve_execution_authority` runs before MASR is called or any state is created:

- No `authority_reference` raises `ExecutionAuthorityRequiredError` (`EXECUTION_AUTHORITY_REQUIRED`).
- No configured resolver, a reference the resolver does not hold, a missing `organization_id` or a binding owned by another organization raises `ExecutionAuthorityUnavailableError` (`EXECUTION_AUTHORITY_UNAVAILABLE`). A cross-tenant reference raises the same error as an unknown one.

`PersistedExecutionAuthorityResolver.resolve_async` resolves an authority reference asynchronously against tenant-scoped `agent_execution_authorities` (`is_template=False`) only whenever a `session_factory` is configured, so authorities registered in another process are visible immediately and deleted, revoked, or template rows are never revived from stale cache state. The in-process cache is keyed by `(organization_id, authority_id, authority_version)`; committed registrations and successful DB lookups (`resolve_async`/`load_authority`) populate it for non-minted bindings only (never for minted per-run bindings), while direct `cache_binding` calls (such as `src/evals/trial_setup.py`) store whatever binding is passed. `resolve` remains synchronous for cache-only callers; `lifespan` constructs `PersistedExecutionAuthorityResolver` for lazy async DB resolution (`resolve_async`). A resolver placed on `app.state.execution_authority_resolver` before startup takes priority over the persisted one; `MappingExecutionAuthorityResolver` is the in-process resolver built from a fixed mapping of bindings.

`WorkflowLaunchService` (`src/api/services/workflow_launch_service.py`) is wired in `src/api/main.py` lifespan alongside the validated `ExecutableWorkflowCatalog` (`app.state.workflow_catalog`, `app.state.workflow_launch_service`). It validates launch requests against the catalog, computes a canonical launch digest, checks tenant-scoped idempotency on `agent_runs` (`uq_agent_run_tenant_idempotency`), validates optional terminal `parent_run_id` lineage, proposes a shape-constrained MASR route once, constructs a run-specific minted `ExecutionAuthorityBinding`, and delegates to `DirectExecutionService.admit_trusted_execution` (supporting caller-owned transactions with `dispatch=False` followed by post-commit `schedule_admitted_execution`).

All query launch wrappers (`/research`, `/analyze`, `/synthesize`, `/literature`, `/methodology` and `/comparison`) and project launch routes map execution and admission errors through `raise_launch_http_error` (`src/api/services/launch_errors.py`):

- `ExecutionAuthorityUnavailableError`: 404 `{"code": "EXECUTION_AUTHORITY_UNAVAILABLE"}`.
- Other `ExecutionAuthorityError` (such as `EXECUTION_AUTHORITY_REQUIRED`), `BudgetExceededError`, `ExecutionTopologyUnsupportedError` or `ValidationError`: 422 `{"code": ...}`.
- `ValueError` (such as plan compile drift): 400 `{"code": "BAD_REQUEST", ...}`.
- `RunAdmissionError` or `SQLAlchemyError`: 503 `{"code": "PERSISTENCE_UNAVAILABLE", ...}`.
- Concurrent-execution saturation (`RuntimeError` with `"Maximum concurrent executions"`): 429 `{"code": "CAPACITY_SATURATED", ...}`.
- Any other unexpected exception: 500 `{"code": "INTERNAL_SERVER_ERROR", "message": "Internal server error", "details": {"correlation_id": ...}}` with no raw exception text.

`AUTHORITY_REFERENCE_INCOMPLETE` is a separate code, emitted only by `_optional_authority_reference` in `src/api/routes/agent_api.py`, for an `authority_id` supplied without an `authority_version` or the reverse on the agent convenience routes.

## Routing proposal

`DirectExecutionService._propose_routing` calls `MASRouter.route(query=..., context=...)` with a context holding the query text, domains, project id and user id, merged with the caller's `context`. The returned MASR `RoutingDecision` is a proposal only: it cannot supply execution authority. See [MASR routing](06-masr-routing.md).

## Plan compilation

`ExecutionPlanCompiler.compile(proposal, binding)` returns an `ExecutionPlan` built entirely from the binding and raises `ValueError` when the proposal drifts from it:

- The proposal's collaboration mode must be a `CollaborationMode` whose entry in `COLLABORATION_MODE_SUPPORT` is `IMPLEMENTED`. `FAST_PATH`, `DIRECT`, `PARALLEL`, `HIERARCHICAL` and `DEBATE` are implemented; `ENSEMBLE` is `EXPLICITLY_REJECTED` (`src/core/contracts/execution_plan.py`).
- The proposal's routing strategy and collaboration mode must equal `binding.routing_policy`.
- The proposal's worker types, supervisor type, complexity-analysis domains and primary and fallback provider/model routes must equal the binding's.

The compiled plan has `plan_version` 1, no amendment and `compiled_at` from the binding's clock. `RoutingDecision` and `ExecutionPlan` validate their own shape: `FAST_PATH` and `DIRECT` require exactly one worker and no supervisor or edges, `PARALLEL` requires at least two workers, `HIERARCHICAL` requires a supervisor and `max_parallel_tasks` cannot exceed the worker count.

## Admission

`DirectExecutionService.start_research_execution` is idempotent per run. It resolves the binding, then returns the existing execution id when the run is already known: an admission still in flight (`_admissions_in_flight`), a live or restored execution (`_execution_ids_by_run_id`), or a run found in the database (`_durably_recorded_execution_id`, which includes terminal runs and ignores runs recorded under another organization). A lookup that cannot read the database raises `RunAdmissionError` rather than risk running the work twice.

For a new run, `_admit_new_execution` runs these steps in order:

1. `_propose_routing`, then `ExecutionPlanCompiler.compile`.
2. `MASRSupervisorBridge.admit_execution_plan`, which applies the topology admission rules below.
3. A capacity check: executions whose status is `pending` or `running` are counted, and `RuntimeError("Maximum concurrent executions (50) reached")` is raised at `max_concurrent_executions`. The value 50 is set in `DirectExecutionService.__init__` and is not read from settings. Finished executions remain in `active_executions` and do not count.
4. `_admit_run`, when a session factory is configured. In one transaction it writes the run (`created`, then `queued`), one task (`pending`, then `ready`), one attempt, one `CapabilityGrant` per tool in each worker's allowlist (from `PlanCapabilityIssuer.issue`), the config snapshot (through the resolver's `register`, or `RunConfigSnapshotRepository.create_snapshot`), and a `run.admitted` event with its outbox row. The `PinnedVersions` returned by `_persist_config_snapshot` is stored on `ExecutionStatus.pinned_versions` beside `capability_grants`, and `_durable_agent_task_context` places it on each worker task's context under `PINNED_VERSIONS_CONTEXT_KEY` (`src/core/capabilities/issuer.py`). A failed write raises `RunAdmissionError` and nothing is started. A conflict on the unique `(tenant_id, idempotency_key)` of `agent_runs` caused by another process that admitted the same run is coalesced onto that run's execution. Without a session factory nothing is written.
5. The execution is added to `active_executions` and `_execute_research_workflow` is started as a background task.

See [durable runs and events](08-durable-runs-and-events.md) for the tables and the event stream.

## Plan topology execution

`ExecutionPlanTopologyExecutor.admit` accepts a plan only when all of these hold, and otherwise raises `ExecutionTopologyUnsupportedError` (`EXECUTION_TOPOLOGY_UNSUPPORTED`):

- Single-worker modes (`DIRECT`, `FAST_PATH`) require exactly one domain. Multi-domain plans (`len(domains) > 1`) are admitted for `HIERARCHICAL` and `PARALLEL` modes when the total worker count is at least the domain count (`len(workers) >= len(domains)`) and `MULTI_DOMAIN_MERGE_STRATEGY` (`concat` or `llm`) and `MULTI_DOMAIN_MERGE_PER_DOMAIN_CHAR_LIMIT` settings are valid.
- `evaluator_requirements` may contain only supported entries (`verification_loop`, which requires a configured verifier on `ExecutionPlanTopologyExecutor`) and `stop_conditions` is exactly `("complete",)`.
- `budget.max_attempts_per_task` is at most 1.
- `fallback_mode` is `FAIL_CLOSED` with no fallback routes.
- The mode is `DIRECT`, `FAST_PATH`, `PARALLEL`, `HIERARCHICAL` or `DEBATE`. `DIRECT`, `FAST_PATH` and `PARALLEL` plans declare no supervisor and no edges. A `HIERARCHICAL` plan has edges whose relation is `delegates` or `depends_on`, a supervisor root with no incoming edge, every worker reachable from it and no cycle. A `DEBATE` plan has a supervisor root, at least three workers, valid DAG edges (`delegates`, `depends_on`, `critiques`, `adjudicates`), at least one `critiques` or `depends_on` edge between workers and an adjudication node combining at least two prior worker outputs.
- Every worker type is registered as an agent in the component registry.
- `check_plan_fits`: `max_total_tokens` is at least the worker count times `MIN_WORKER_CALL_TOKENS` (2000), otherwise `BudgetExceededError` is raised.

When `verification_loop` is declared in `evaluator_requirements`, each invoked worker runs through the shared bounded verification loop (`src/agents/supervisors/verification_loop.py`, PASS/REVISE, up to 2 rounds) with `<REVISION_FEEDBACK>` delimiters on REVISE, except deterministic `concat` multi-domain merge nodes (`MULTI_DOMAIN_MERGE_STRATEGY=concat`): a successful `concat` merge result receives a single verifier call, records `rounds: 1` (including on a `revise` verdict), and returns without running a revision round (while verifier failure or timeout fails the worker). Per-round records are stored on `PlanExecutionResult.verification_rounds`, `ExecutionStatus.verification_rounds`, terminal run events, and final report artifact metadata. Every client read surface projects those records through `public_verifier_rounds` (`src/api/services/run_read_service.py`) to `{"worker_id", "round", "verdict", "issue_count"}` — omitting issue text, `mast_labels`, and `mast_confidence` — on `ArtifactView.verification_rounds` (`GET /api/v1/runs/{run_id}/artifacts`, including invalidated artifacts), `GET /api/v1/runs/{run_id}/event-history`, and `GET /api/v1/runs/{run_id}/events` (SSE frames use `_public_payload`). When a report's content carries a `verification` map, every read surface (`GET /api/v1/runs/{run_id}/artifacts`, `GET /api/v1/query/execution/{execution_id}/results`, `GET /api/v1/research/projects/{project_id}/results`, and the MCP `get_research_results` payload) projects that map through `public_report_content` / `public_verification_summary` to `{worker_id: {"verdict", "rounds", "issue_count"}}`, and claim segmentation projects the canonical JSON through `public_report_text` after verifying stored bytes against `content_sha256`. Stored bytes and `ArtifactView.content_sha256` are unchanged; `ArtifactView.content_sha256` is always the SHA-256 of the stored artifact (verified before projection), and `ArtifactView.content_projection` reports `"public"` when `content` was projected or `"stored"` when returned verbatim. Multi-domain `synthesis` merge nodes honor `MULTI_DOMAIN_MERGE_STRATEGY` (`concat` or `llm`) and clip each upstream worker's text output (keyed by upstream `worker_id`) to `MULTI_DOMAIN_MERGE_PER_DOMAIN_CHAR_LIMIT` characters. The production catalogue (`default_workflow_entries()`) keeps the single-worker `research.single-worker` variant as the only default entry, with `tool_allowlist` `("mcp.academic_search", "mcp.format_citations", "citation.resolve_doi", "source.fetch")` (excluding `library.search`) and `allowed_outbound_hosts` covering the academic-search hosts, `api.crossref.org`, and `arxiv.org` (`ARXIV_PDF_HOST`). `get_test_workflow_catalog()` exposes trusted test-only variants (`research.verified-synthesis`, `research.multi-domain`, `research.debate`). Promoting a test-only variant into a new immutable `ExecutableWorkflowCatalog` requires an approved non-fixture decision from `WorkflowPromotionGate` (`src/evals/workflow_promotion.py`) bound to a verified `WorkflowComparisonReport` digest (`src/evals/workflow_comparison.py`) via `promote_workflow_variant`.

`FAST_PATH` is executed exactly like `DIRECT`: one worker, no separate call. A `HIERARCHICAL` plan's supervisor node is the root of the worker graph only; no supervisor object runs.

`execute` runs workers in waves. In each wave every worker whose dependencies have completed runs under `asyncio.gather`, bounded by a semaphore of `budget.max_parallel_tasks`. Dependencies come from edges between workers. Each worker runs through `MASRSupervisorBridge._execute_plan_worker`, which builds the agent class from the registry with a config holding the worker's `permission_scopes` and `tool_allowlist` and gives the worker task a timeout of `budget.task_timeout_seconds`. Each worker's wait for the semaphore and its call run under one limit, the smaller of the remaining time to `plan.deadline` and `budget.task_timeout_seconds`. A worker that exceeds it is cancelled and recorded as `timed_out` with code `TASK_TIMEOUT` (task limit) or `DEADLINE_EXCEEDED` (plan deadline); a worker that starts after the deadline is never dispatched, and its dependents are blocked. When `MCP_TOOL_PATH_ENABLED` is true the worker also receives an `MCPIntegration` built from the run's capability grants (default `true`).

The result maps each stable `worker_id` to that worker's output, and `workers_used` is the number of workers that ran. A `PlanProviderUnavailableError` from a worker records an observability event and propagates; the run fails with `failure_code` `PLAN_PROVIDER_UNAVAILABLE` after that one attempt. See [Worker outcomes and data handoff](#worker-outcomes-and-data-handoff) for what counts as success.

`BudgetLedger` is created once per execution when `_execute_research_workflow` first runs, and passed to every worker through the task context key `BUDGET_LEDGER_CONTEXT_KEY`, so a workflow retry draws on spend already recorded. Before each model call the ledger reserves the prompt estimate plus `max_tokens` and refuses a call that cannot fit; a call that errors, is cancelled or returns no usage is charged its reservation, and the ledger then refuses further calls. A reservation settles once; a repeated settlement changes nothing. Beside the run's `max_tool_invocations` ceiling (10 on `research.single-worker`), the ledger tracks per-class tool budgets selected by tool name (`TOOL_BUDGET_CLASSES` and `TOOL_CLASS_LIMIT_SETTINGS`): `source.fetch` charges the `source_fetch` class (capped by `SOURCE_FETCH_MAX_PER_RUN`, default 3) and `citation.resolve_doi` charges the `doi_lookup` class (capped by `DOI_LOOKUPS_PER_RUN`, default 10) rather than `max_tool_invocations`, and reaching either class cap marks remaining calls `skipped_cap` without raising `BudgetExceededError`. `usage_payload()` (embedded in `run.succeeded`, `run.failed`, and `run.budget_exceeded` event payloads) includes `tool_classes` mapping each registered tool class to its count (zero included). The executor checks `ledger.ensure_not_exceeded()` before each worker and after each wave. `BudgetExceededError` has code `BUDGET_EXCEEDED` and is never retried.

## Worker outcomes and data handoff

`classify_worker_result` normalizes every legacy `AgentResult` into a `WorkerOutcome` (`worker_id`, `status`, `code`, `reason`). Only `status == "success"` counts; the status is one of `success`, `failed`, `timed_out` or `invalid_output`, with these codes:

| Code | Status | Cause |
| --- | --- | --- |
| `WORKER_FAILED` | `failed` | The worker returned `failed`. |
| `WORKER_TIMEOUT` | `timed_out` | The worker returned `timeout`, `timed_out` or `timed-out`. |
| `WORKER_STATUS_UNKNOWN` | `failed` | Any other non-`success` status. |
| `ZERO_CONFIDENCE` | `invalid_output` | The worker reported `success` at confidence 0 or below, an abstention rather than a finding. |
| `OUTPUT_SCHEMA_VIOLATION` | `invalid_output` | The output does not validate against the worker's non-empty `output_schema` (JSON Schema draft 2020-12, local `$ref` only). `reason` names the path and keyword, never the content. |
| `UPSTREAM_PAYLOAD_TOO_LARGE` | `failed` | The rendered upstream data for the worker exceeds 64 KiB (`UPSTREAM_PAYLOAD_LIMIT_BYTES`); it is never truncated and the worker is not called. |
| `UPSTREAM_FAILED` | `blocked` | Reported in `failures` only: a predecessor did not succeed, so the worker never ran. |

`PlanExecutionResult.succeeded` is true only when no worker is blocked and every outcome succeeded. After a wave with any unsuccessful worker no further wave is scheduled. `failures` lists one content-free record per unsuccessful or blocked worker.

When the aggregate is not successful, `_fail_run_on_worker_outcomes` records run, task and attempt `failed` with event `run.failed` and failure code `WORKER_FAILED` (or the timeout code when a worker timed out, in which case the attempt is `timed_out`), without retrying the workflow. The event payload carries `failures` and `partial_worker_ids`, the workers that succeeded. The journaled `agent_results` keeps every worker's output as diagnostics, `final_output` stays unset, no final report or claim support is written, and `successful_executions` is not incremented.

A worker with direct predecessors receives their validated outputs in the reserved input key `upstream_results`: a mapping from each direct predecessor's `worker_id` to `{"worker_id", "task_id", "execution_plan_id", "output"}`. Siblings, descendants and unrelated workers never appear in it. `adapt_upstream_input` turns the mapping into what the worker class reads, as escaped `<upstream_result worker="...">` blocks of untrusted evidence: `previous_result` for a class with `upstream_input = UpstreamInput.SINGLE` (one parent) or `agent_outputs`, keyed by parent, for `UpstreamInput.KEYED`. A worker class that cannot consume its parent count is rejected at admission. Plans whose `workflow_definition_version` has a major version below 2 are rejected when they contain a dependency edge.

`RESERVED_RUNTIME_INPUT_KEYS` (`upstream_results`, `previous_result`, `agent_outputs`, `background`) belong to the runtime: client-supplied values for them are dropped before a worker is called, and `objective`, `output_schema`, `permission_scopes`, `tool_allowlist` and `provider_model_policy` are always set from the plan.

Each worker's task context carries a `DelegationContract` brief (`src/agents/delegation_contract.py`), which `brief_for_worker` builds from the assignment: the objective (a blank one is replaced by a generic line), the output schema, the tool allowlist and the permission scopes. `LLMWorkerAgentBase._generate_with_routing`, `_generate_tracked_with_routing` and `_generate_structured_with_routing`, the entries every LLM worker's model call passes through, append it as a `<delegation_brief>` block with each field escaped onto a single line. A context value that is not a `DelegationContract` instance is ignored, so a client-supplied dict is never rendered. `FinancialCalculatorAgent` receives the `DelegationContract` brief in `task.context` like other plan workers, but makes no model call and does not render it. Admission pins tracked worker prompt template versions and SHA-256 source digests in `agent_run_config_snapshots.pinned_versions` and `configuration["prompt_pins"]` and places `PinnedVersions` on the worker task context under `PINNED_VERSIONS_CONTEXT_KEY`. For tracked workers (`LiteratureReviewAgent`, `ComparativeAnalysisAgent`), `_generate_tracked_with_routing` appends `<REVISION_FEEDBACK>` and `<delegation_brief>` before binding and redacting, so `PromptBinding.rendered_sha256` hashes the exact final text sent to the model.

## Fixture mode

> **Test seam (no HTTP entry).** `start_research_execution` accepts `execution_policy` and `fixture_result` and returns the `execution_id` (`direct_execution_service.py:3138`); with `execution_policy.fixture_mode` set, `_execute_research_workflow` stores a copy of `fixture_result` as `final_output` and `agent_results` without running any worker (`direct_execution_service.py:3683-3684`). Read progress and execution metadata from `GET /api/v1/query/execution/{execution_id}/status` and the completed output from `GET /api/v1/query/execution/{execution_id}/results` (an empty fixture `{}` makes `/results` return `404` because the route checks `if not results`). No HTTP route passes them: `WorkflowLaunchService` rejects `fixture_mode` and `fixture_result` in launch-request inputs (its internal Python API can forward `fixture_result`), `intelligent_research_query` reaches `start_research_execution` through the kernel adapter whose call signature has neither argument, and `POST /api/v1/research/projects` passes `authority_reference` and `organization_id` (and `session` on the atomic `prepare_research_execution` path). The self-contained fixture workbench script is `scripts/run_fixture_workbench.sh` (it unsets provider keys, though user registration still invokes the password-breach lookup by default because `CHECK_PASSWORD_BREACHES` defaults to `true`).

When `execution_policy.fixture_mode` is set, `_propose_routing` calls `MASRouter.route` with the policy, and `_execute_research_workflow` requires `fixture_result` to be a dict (otherwise it raises `ValueError`), copies it into `final_output` and `agent_results`, sets `workers_used` to 0, records the succeeded transition with payload `{"fixture_mode": true}` and writes the checkpoint phase `fixture_completed`.

## Completion

On success `_execute_research_workflow` stores the topology result in `agent_results` and `final_output`, then calls `_persist_transition` for run, task and attempt `succeeded` with event `run.succeeded`. `_commit_transition` writes these in one transaction:

- The run, task and attempt transitions and the attempt's journaled result (`final_output`, `agent_results`, `errors`).
- A final-report `Artifact` of kind `research_report` and media type `application/json`, holding the canonical JSON of `final_output` and its SHA-256, with trust `DERIVED_UNTRUSTED` and storage URI prefix `memory://artifacts`.
- Claim-support records: `build_inventory` extracts the material claims from the persisted report text and `ClaimSupportResolver.resolve` is called with no verdicts, so each claim is recorded as `unsupported` with absent-evidence reason `NOT_ATTEMPTED`.
- The event and its outbox row.

A transaction that fails is retried up to `durable_write_max_attempts` (3) times, with a delay of `durable_write_retry_seconds` (0.1 s) doubled on each retry. A terminal write that still fails is parked in `_pending_terminal_outcomes`, the execution keeps a non-terminal status with the phase `awaiting_durable_confirmation`, and a background reconciler retries every `durable_reconcile_interval_seconds` (1 s) for up to `durable_reconcile_max_seconds` (300 s) before it logs `terminal_outcome_reconciliation_abandoned`. A write the durable record refuses as an illegal transition (`REJECTED`) realigns the in-memory status with the status the database holds. See [tool boundary and evidence](09-tool-boundary-and-evidence.md) for claim and evidence records.

## Status, results, resume, cancel

`ExecutionStatus.status` takes the values `pending`, `running`, `completed`, `failed` and `cancelled`. Status and results reads are scoped to the caller's organization: an execution of another organization, or one with no recorded owner, reads as not found (`_visible_execution`).

| Route | Behaviour |
|---|---|
| `GET /api/v1/query/execution/{execution_id}/status` | Returns `execution_id`, `status`, `progress_percentage`, `current_phase`, `supervisor_type`, `workers_used`, `routing_decision`, `execution_plan` (identifiers, collaboration mode, primary provider and model and the numeric budget; never scopes, tool allowlists or edges), `execution_time_seconds`, `errors` and `timestamp`. 404 when not visible. |
| `GET /api/v1/query/execution/{execution_id}/results` | `completed` returns `final_output`; `failed` returns `{"error": "Execution failed", "details": [...]}`; otherwise `{"status", "progress"}`. 404 when the execution is not visible or the returned value is empty. |
| `POST /api/v1/query/execution/{project_id}/resume` | 400 for a `project_id` that is not a UUID. 404 when `DirectExecutionService.resume_execution` returns `None` (no session factory, no `organization_id`, or the project is not in the caller's organization). Otherwise 409 with code `RESUME_UNSUPPORTED`: a checkpoint is a diagnostic snapshot, nothing re-dispatches work, and an interrupted run is failed as `PROCESS_INTERRUPTED`; start a new run. No execution is registered. |
| `POST /api/v1/research/projects/{project_id}/cancel` | Sets the project to `cancelled` in the database, and for the project's execution calls `cancel_execution`. |

`cancel_execution` applies to executions whose status is `pending` or `running`. It records the request on the run, task and attempt (`Run.request_cancellation`), which moves a `running` durable run to `cancelling`, leaves a run already `cancelling` (or `cancelled`) as it is, and moves any other non-terminal run (for example one still `queued`, before `run.started` is written) directly to `cancelled`. It appends `run.cancellation_requested` and sets the in-memory status and phase to `cancelled`. It returns `False` when the database cannot record the request. It then cancels the background workflow task when one exists, which cancels the in-flight worker calls and dispatches no further worker. Once the work has stopped, the workflow records `cancelled` on the run, task and attempt with `run.cancelled`. A workflow that still finishes after a move to `cancelling` cannot record success, because `cancelling` admits only `cancelled` and `failed`; `_finish_cancellation_that_won` turns that refused `succeeded` write into a `run.cancelled` attempt, so the execution ends `cancelled` if the write returns `RECORDED`. If that write returns `UNAVAILABLE`, it is parked for reconciliation and the outer `REJECTED` settle immediately realigns the in-memory status to `running` with phase `cancelling`; later reconciliation either confirms `cancelled` on `RECORDED` or adopts the durable state on `REJECTED` (and is not guaranteed to land).

`restore_active_executions` runs once during startup. It lists every non-terminal run (all organizations) on the maintenance session factory, then, under each run's own tenant session, rebuilds an `ExecutionStatus` for each from the run, task, attempt, capability-grant and journaled-result rows and adds it to `active_executions`. A run whose owner's lease has expired is reconciled as interrupted (below); a run under a live lease is left to its owner; a run with no owner on record (written before ownership existed) is failed only once it is past its deadline plus five minutes. It rebuilds status only; no code in `src` re-dispatches a restored run. `reconcile_pending_terminal_transitions` is the retry pass described under Completion.

**Ownership.** `_admit_run` acquires the run's lease in the admission transaction through `RunLifecycleRepository.acquire_lease`: a single conditional UPDATE on database time that succeeds only when the run has no owner or the owner's lease has expired, and raises `agent_runs.fencing_token` every time. The default lease is 30 seconds. While the workflow runs, `_hold_lease` renews it every 5 seconds and polls the durable run for a cancellation recorded by another process once a second; a renewal the database refuses (the lease expired or was taken over), or one that cannot be confirmed before the last confirmed lease would have expired, cancels the workflow task. Every lifecycle write by the owner (run, task and attempt transitions, the journaled result, and events) carries the token and is refused with `StaleFenceError` when it is not the run's live lease, so a worker that lost its lease cannot record an outcome; a refused write is `REJECTED` and the in-memory view is rebuilt from the durable rows. Run, task and attempt writes are also checked against the stored status (`InvalidTransitionError`), so a success that loses to a cancellation request is refused, and the workflow then records `cancelled`: a racing cancel and success end in exactly one terminal event. The task context carries a `ModelInvocationContext` with the fencing token, the attempt id and an ownership guard, so a model call made after the lease was lost is refused before it is reserved. A cancelled run's open model-call reservations are settled in the same transaction as `cancelled`. That settlement closes a call whose own settlement was lost as unknown; a call that completed at the moment of cancellation can therefore be recorded as an unknown charge instead of its reported usage, which overstates spend rather than hiding it. The lease outlives the workflow while a terminal write the database refused is waiting to land, and an owner cut off from the database for longer than the lease renews it on return unless a reconciler took the run over first. A graceful shutdown (`close`) expires the leases it holds so the next scan reconciles those runs at once.

**Interrupted runs.** `reconcile_expired_runs` (at startup, then every 15 seconds from `start_expired_run_reconciliation`) takes over each non-terminal run whose lease has expired: in one transaction it raises the fencing token, settles the run's open model calls (`ModelCallReservationRepository.reconcile_owner`: an unmarked call is released, a call that may have been sent becomes one unknown charge) and records the run, task and attempt as `failed` with reason and `failure_code` `PROCESS_INTERRUPTED`, plus one `run.interrupted` event whose payload carries the model-call totals. A lease renewed before the takeover wins, and two reconcilers racing for one run record one `run.interrupted` event (the loser's takeover is refused, which is not a failure). Takeover therefore happens between the lease time and the lease time plus the 15-second scan interval after the owner's last renewal. The reconciler and each run's heartbeat are supervised: an unexpected error is logged and the reconciler respawned after 5 seconds, while a crashed heartbeat cancels its run's work. Nothing is re-dispatched; restarting is a new run.

Metrics: `cerebro_run_ownership_expired_total`, `cerebro_run_recovery_skipped_total` (a run with no organization that recovery cannot reach), `cerebro_run_reconciliation_failures_total`, `cerebro_run_cancellation_delay_seconds` (request to recorded `cancelled`), `cerebro_outbox_rows{status}` (refreshed on each relay poll; `pending` and `failed` are the backlog) and `cerebro_outbox_dead_lettered_total`.

Progress updates are published to subscribed WebSocket clients when the execution starts, after routing, before the topology runs and when the execution ends, through `EventPublisher.publish_progress_update` (skipped when `project_id` is not a UUID). The durable event stream is separate; see [durable runs and events](08-durable-runs-and-events.md).

## Retries and checkpoints

`_execute_research_workflow` carries a tenacity `@retry` of up to 3 attempts (`_WORKFLOW_MAX_ATTEMPTS`) with exponential wait between 4 and 10 seconds. `BudgetExceededError` and `PlanProviderUnavailableError` are excluded from retry. A failure before the third attempt appends a `run.attempt_failed` event and re-raises, leaving the run `running`; the third failure, a budget failure or a provider failure records `failed` (event `run.failed`, or `run.budget_exceeded` with the ledger usage payload and `failure_code`).

`_checkpoint` writes a `WorkflowCheckpoint` row through `CheckpointRepository` and logs and continues when it fails or no session factory is configured. The phases written are `masr_routing` (after the routing decision and plan are stored on the status), `plan_topology_execution` (before the topology runs), `completed` and, in fixture mode, `fixture_completed`.

## Response of POST /api/v1/query/research

`IntelligentQueryResponse` is built from the `ExecutionStatus` immediately after admission. `routing_decision` is assigned by the background task `_execute_research_workflow`, so a response built before that task has run has `routing_decision` `{}`, `selected_agents` `[]`, `estimated_cost` and `estimated_quality` `null` and `supervisor_type` `research`. When the decision is present, `selected_agents` is `routing_decision["agent_allocation"]["worker_types"]` and `estimated_cost` and `estimated_quality` come from the same dictionary.

These fields are always the following on this path: `quality_scores` is `{}` (nothing on the plan path writes it), `confidence`, `routing_time_ms`, `routing_accuracy`, `cost_accuracy` and `completed_at` are `null`, `query_id` is the generated project id and `execution_time_seconds` and `total_time_seconds` both carry `ExecutionStatus.execution_time_seconds`. Use `GET .../status` for the recorded routing decision and plan summary.

## Multi-domain queries and merge configuration

`ExecutionPlanTopologyExecutor.admit` accepts multi-domain plans (`len(domains) > 1`) when the collaboration mode is `HIERARCHICAL` or `PARALLEL`, the plan's total worker count is at least the domain count (`len(workers) >= len(domains)`), and `resolve_multi_domain_merge_config()` (`src/ai_brain/integration/multi_domain_merge.py`) validates `MULTI_DOMAIN_MERGE_STRATEGY` (`concat` or `llm`) and `MULTI_DOMAIN_MERGE_PER_DOMAIN_CHAR_LIMIT`. Single-worker modes (`DIRECT`, `FAST_PATH`) and `DEBATE` reject multi-domain plans with `multi-domain plans require hierarchical or parallel mode`. Multi-domain `synthesis` merge nodes clip each upstream worker's text output (keyed by upstream `worker_id`) to `MULTI_DOMAIN_MERGE_PER_DOMAIN_CHAR_LIMIT` characters and merge using the configured strategy.

When a binding lists a different domain set than MASR proposes, `ExecutionPlanCompiler.compile` rejects the drift with `MASR proposal domains do not match authority`.

## Source map

- `src/api/services/direct_execution_service.py`: `DirectExecutionService`, `ExecutionStatus`, admission, durable transitions, cancellation, rehydration
- `src/api/routes/query_api.py`: query routes and response model
- `src/api/routes/research.py`: research project routes
- `src/api/services/research_kernel.py`: adapter between the routes and the service
- `src/api/services/execution_authority_resolver.py`: authority errors and resolvers
- `src/models/execution_authority.py`: `ExecutionAuthorityReference`, `ExecutionAuthorityBinding`
- `src/ai_brain/router/execution_plan_compiler.py`: `ExecutionPlanCompiler`
- `src/core/contracts/execution_plan.py`: `ExecutionPlan`, `RoutingDecision`, `ExecutionBudget`, collaboration-mode support table
- `src/ai_brain/integration/execution_plan_topology.py`: `ExecutionPlanTopologyExecutor`
- `src/ai_brain/integration/masr_supervisor_bridge.py`: `MASRSupervisorBridge.execute_execution_plan` and `_execute_plan_worker`
- `src/core/budget.py`: `BudgetLedger`, `BudgetExceededError`, `check_plan_fits`
- `src/core/capabilities/issuer.py`: `PlanCapabilityIssuer`
- `src/core/claims/`: `build_inventory`, `ClaimSupportResolver`, `ClaimSupportRecorder`
- `src/repositories/checkpoint_repository.py`: `CheckpointRepository`
