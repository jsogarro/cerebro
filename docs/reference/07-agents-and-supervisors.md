# Agents and supervisors

Cerebro has 17 worker agents, four domain supervisors, a direct agent API and a supervisor API. Worker agents are single-purpose classes that turn a task into a result. A supervisor owns a LangGraph workflow that sends tasks to its workers, runs a verification gate over their output and scores the outcome. The default research execution path (`POST /api/v1/query/...`) runs workers from a compiled execution plan and does not use supervisors; supervisors run behind `/api/v1/supervisors` and the TalkHier sessions (TalkHier is the structured, multi-round message protocol supervisors use to talk to their workers). The direct agent routes described here resolve a worker through `AgentFactory` and never run a supervisor. See the [architecture overview](01-architecture-overview.md) and [research execution](05-research-execution.md).

## Summary

| Feature | Status | Entry point | Source |
|---|---|---|---|
| 17 worker agents | Active | `AgentFactory.resolve_agent` | `src/core/kernel/component_keys.py` (`AGENT_KEYS`) |
| Direct agent API | Active | `/api/v1/agents/*` | `src/api/routes/agent_api.py` (`router`) |
| Chain-of-agents and mixture-of-agents | Active | `POST /api/v1/agents/chain`, `POST /api/v1/agents/mixture` | `src/api/services/agent_execution_service.py` (`AgentExecutionService`) |
| Four domain supervisors | Active | `/api/v1/supervisors/*`, TalkHier sessions | `src/agents/supervisors/` (`BaseSupervisor`) |
| Worker verification loop | Active | `BaseSupervisor._send_worker_verified` | `src/agents/supervisors/base_supervisor.py` |
| MAST failure labels | Active | `BaseSupervisor._run_verification` | `src/qa/mast.py` (`MASTLabeler`) |
| Supervisor API | Active | `/api/v1/supervisors/*` | `src/api/routes/supervisor_api.py` (`router`) |
| TalkHier API | Active | `/api/v1/talkhier/*` | `src/api/routes/talkhier_api.py` (`router`) |
| Worker tool-call loop | Active | `LLMWorkerAgentBase.execute` | `src/agents/llm_worker_base.py` (`_execute_model_tool_call`) |
| OpenRouter route for workers | Off by default | `MULTI_PROVIDER_ROUTING_ENABLED=true` | `src/agents/llm_worker_base.py` (`_build_legacy_openrouter_route`) |
| Constraint pinning | Off by default | `ENABLE_CONSTRAINT_PINNING=true` | `src/agents/supervisors/base_supervisor.py` (`BaseSupervisor.execute`) |
| Procedural memory context in worker prompts | Off by default | `MEMORY_INFORMED_ROUTING_ENABLED=true` (`procedural_memory` attached in API `lifespan`) | `src/agents/llm_worker_base.py` (`_get_procedural_context`) |

## Domains, supervisors and workers

`AGENT_KEYS` in `src/core/kernel/component_keys.py` lists the 17 agent keys. `build_application_component_registry` (`src/api/services/component_catalog.py`) binds each key to its class. `AgentFactory.resolve_agent(key, config)` resolves the class from the registry and instantiates it with `gemini_service`, `cache_client` and a `config` dict.

| Key | Class | Module | Domain | Supervisor |
|---|---|---|---|---|
| `literature_review` | `LiteratureReviewAgent` | `src/agents/literature_review_agent.py` | research | research |
| `comparative_analysis` | `ComparativeAnalysisAgent` | `src/agents/comparative_analysis_agent.py` | research | research |
| `methodology` | `MethodologyAgent` | `src/agents/methodology_agent.py` | research | research |
| `synthesis` | `SynthesisAgent` | `src/agents/synthesis_agent.py` | research | research |
| `citation` | `CitationAgent` | `src/agents/citation_agent.py` | research | research |
| `content_planning` | `ContentPlanningAgent` | `src/agents/content_agents.py` | content | content |
| `drafting` | `DraftingAgent` | `src/agents/content_agents.py` | content | content |
| `editing` | `EditingAgent` | `src/agents/content_agents.py` | content | content |
| `optimization` | `OptimizationAgent` | `src/agents/content_agents.py` | content | content |
| `data_analysis` | `DataAnalysisAgent` | `src/agents/analytics_agents.py` | analytics | analytics |
| `statistical_modeling` | `StatisticalModelingAgent` | `src/agents/analytics_agents.py` | analytics | analytics |
| `insight_synthesis` | `InsightSynthesisAgent` | `src/agents/analytics_agents.py` | analytics | analytics |
| `financial_analysis` | `FinancialAnalysisAgent` | `src/agents/finance_agents.py` | finance | finance |
| `valuation` | `ValuationAgent` | `src/agents/finance_agents.py` | finance | finance |
| `risk_assessment` | `RiskAssessmentAgent` | `src/agents/finance_agents.py` | finance | finance |
| `financial_calculator` | `FinancialCalculatorAgent` | `src/agents/financial_calculator_agent.py` | finance | none (deterministic wrapper around `finance_math`) |
| `verification` | `VerificationAgent` | `src/agents/verification_agent.py` | cross-cutting | every supervisor (QA gate) |

The `content` supervisor executes `content_planning` during `plan_content` via the shared verification loop and passes its output as `background` into the `drafting` phase.

`SUPERVISOR_KEYS` has four supervisors: `analytics`, `content`, `finance` and `research`. `DOMAIN_KEYS` has six domain keys: `analytics`, `content`, `finance`, `general`, `multimodal` and `research`. Every domain key resolves to a registered supervisor: `analytics`, `content` and `research` map to themselves, `finance` and `general` map to `research`, and `multimodal` maps to `content` (`service` is not registered because no service supervisor backs it). `MASRSupervisorBridge` resolves a domain through this map when MASR proposes a generic supervisor type (`general`, `parallel_coordinator` or `hierarchical_supervisor`). The `QueryDomain` values that MASR produces are in [MASR routing](06-masr-routing.md).

### Agent types exposed by the direct API

`AgentType` (`src/models/agent_api_models.py`) has ten values: `literature-review`, `citation`, `methodology`, `comparative-analysis`, `synthesis`, `financial-analysis`, `valuation`, `risk-assessment`, `financial-calculator` and `verification`. `API_AGENT_KEYS` maps each to the underscore key above. Seven workers have no `AgentType` and are reachable through supervisors and execution-plan runs (`MASRSupervisorBridge._execute_plan_worker`), not the direct agent API: `content_planning`, `drafting`, `editing`, `optimization`, `data_analysis`, `statistical_modeling` and `insight_synthesis`.

## Worker base

`BaseAgent` (`src/agents/base.py`) is the abstract base for workers and supervisors. `BaseAgent.__init__(gemini_service=None, cache_client=None, config=None)` stores the three arguments, an optional `mcp_integration` taken from `config["mcp_integration"]` and metrics and state objects. Subclasses implement `execute(task) -> AgentResult` and `validate_result(result) -> bool`. Other members:

- `handle_error(task, error)` returns a `failed` result with `output` `{"error", "error_type"}` and confidence 0.
- `execute_with_retry(task)` applies `task.timeout` and validates the result; it retries up to `AGENTS_MAX_RETRIES` attempts (default 3) with exponential back-off between 1 and 10 seconds for `ConnectionError` and `TimeoutError`, returning a `timeout` `AgentResult` once timeout retries are exhausted.
- `cache_result` and `get_cached_result` use `cache_client`.
- `build_execution_metadata` adds `agent_type`, `prompt_template` and `prompt_version`.

The data classes are in `src/agents/models.py` and are frozen dataclasses:

- `AgentTask`: `id`, `agent_type`, `input_data`, `context` (default empty), `timeout` (default 300) and `priority` (default 0).
- `AgentResult`: `task_id`, `status`, `output`, `confidence`, `execution_time` and `metadata`. `is_successful()` is true only for the status `success`.
- `AgentMessage`: `from_agent`, `to_agent`, `message_type`, `content` and `timestamp`.

`LLMWorkerAgentBase` (`src/agents/llm_worker_base.py`) is the base of the prompt-driven workers. A subclass sets `agent_type` and implements `_build_prompt(query, task)`.

- **Execution.** `execute` requires a non-empty `input_data["query"]`, runs the optional `_precompute` hook, builds the prompt, appends the tool block when the worker has registered tools, appends precomputed values as a `Precomputed exact values` block, generates and returns `output` with `content`, `analysis` and `agent_type` (plus `computed` when present).
- **Generation.** `_generate_with_routing` appends revision feedback and the delegation brief (`_with_brief`), then delegates to `_send_with_routing`, which picks a route (`_select_generation_route`). Tracked workers (`LiteratureReviewAgent`, `ComparativeAnalysisAgent`) use `_generate_tracked_with_routing`, which renders through `render_agent_prompt`, runs `_with_brief`, binds and redacts the final text with `bind_agent_prompt` (using the worker boundary's secret provider; pattern-based only under the default `NullSecretProvider`), verifies the template digest (requiring a matching digest pin from `PINNED_VERSIONS_CONTEXT_KEY` or the bound `MCPIntegration.pinned_versions` whenever `RUN_ID_CONTEXT_KEY` is present or the resolved integration identity is durable, or a matching `build_agent_prompt_registry()` entry otherwise, raising `PromptBindingRefusedError` on refusal), and dispatches the bound text through `_send_with_routing`. A task that carries `input_data["provider_model_policy"]` uses only that policy's primary provider and model; a failure raises `PlanProviderUnavailableError` and no other provider is tried. Otherwise, when `MULTI_PROVIDER_ROUTING_ENABLED` is true and `OPENROUTER_API_KEY` is set, a `ModelRouter` with OpenRouter generates (`max_tokens` 2000, temperature 0.7, tier `simple` below complexity 0.3, `balanced` below 0.7, `complex` otherwise) and a failed call falls back to Gemini. With neither, `GeminiService.generate_content` runs; confidence is 0.85 for non-empty text and 0.3 for empty text. With no model service, the result is a fixed message at confidence 0.3. See [LLM providers](10-llm-providers.md).
- **Budget.** When `task.context` holds a budget ledger (or a `ModelInvocationContext` under `MODEL_INVOCATION_CONTEXT_KEY`), every provider call goes through `invoke_model`, which reserves, dispatches and settles once; `BudgetExceededError` and `DeadlineExceededError` propagate. A route with no pinned price is refused before dispatch, and a plan provider missing from the router registry raises `PlanProviderUnavailableError`. A governed structured generation is one provider call: a parse failure or truncation fails with `PlanProviderUnavailableError` instead of re-asking with more tokens. A truncated, filtered or empty response is a failure: `_generate_with_routing` returns no content for it.
- **Structured output.** `_generate_structured_with_routing(prompt, schema, task)` routes the same way and validates against a Pydantic schema. `MethodologyAgent` and `SynthesisAgent` use it and return a built-in canned analysis, still with the status `success`, when structured generation raises.
- **Tools.** A worker overrides `_register_tools(registry)`; only `DataAnalysisAgent` registers a tool (`ArithmeticTool`). The model requests a tool with exactly `{"tool_call": {"name": ..., "arguments": {...}}}`; anything else is ordinary text. One tool call per execution is allowed (`MAX_TOOL_MODEL_TURNS` is 2 model turns), a second request ends in a failed result with `error_type` `tool_loop_limit`. If `config["tool_allowlist"]` is present, tools outside it return `tool_not_allowed`. The call goes through `ToolRegistry.execute` with the task's identity, capability grants and budget. Workers built from an execution plan receive the live MCP tool path unless `MCP_TOOL_PATH_ENABLED=false` (default `true`). Other failure codes are `malformed_tool_call`, `tool_execution_error`, `tool_call_failed` and `final_generation_failed`. See [tool boundary and evidence](09-tool-boundary-and-evidence.md).

> **Off by default.** API startup (`src/api/main.py` lifespan) assigns `LLMWorkerAgentBase.procedural_memory = memory_system.procedural_memory` (restoring the previous value on shutdown). When `MEMORY_INFORMED_ROUTING_ENABLED` is `true`, `_get_procedural_context` retrieves tenant-scoped strategies using trusted `task.context["organization_id"]` (failing closed when absent) and appends a `DERIVED_UNTRUSTED` `Past Successful Approaches` advisory block to the worker prompt.

## Worker behaviour notes

- **`LiteratureReviewAgent`.** It never asks a model to name sources. It calls the MCP integration's academic search. Only sources the tool boundary retrieved are analyzed, and when the search recorded evidence, only sources that became evidence (with inclusive `year_start`/`year_end` bounds enforced when provided). Eligible sources are deduplicated by canonical DOI, then provider identifier, then canonical URL, retaining provenance from collapsed duplicates, and ranked by deterministic query-term relevance (exact identifier matches first, then IDF-weighted title and abstract overlap). Up to 10 ranked sources are fitted into the resolved provider context window — capped by remaining `BudgetLedger` tokens whenever that remaining budget is smaller than the provider window and still exceeds the fixed output reserve plus prompt instructions (an already-exhausted ledger is left to propagate `BudgetExceededError`) — after reserving output tokens and prompt instructions. Between source selection and model analysis, the worker fetches full-text PDFs via `MCPIntegration.fetch_source` (`source_type=academic_paper`, `input_trust=external_untrusted`) for prompt entries whose source URL is on `arxiv.org` or `export.arxiv.org` with path `/abs/<id>` or `/pdf/<id>` and a well-formed ASCII arXiv identifier (deduplicated by arXiv id; never following DOI or publisher links), up to `SOURCE_FETCH_MAX_PER_RUN` distinct papers per run concurrently under one 30-second bound. Fetched full text is stored as content-addressed snapshots and evidence rows and never enters any model prompt. Each source reaches the prompt as an escaped, delimited block with its title, ref, SHA-256 excerpt digest, `bytes` locator (paired with `evidence_id` when recorded), and either the full abstract or a query-centered intact excerpt when the context budget requires truncation (prompt template `literature_review` 1.1.0). With no MCP integration (a Gemini service alone is not a search; search is available on the plan path and on the direct agent path inside the authority's tool, host and deadline limits — requiring `MCP_TOOL_PATH_ENABLED=true` and a unique permission-scoped worker assignment — while direct search records no evidence with `source_evidence: {"enabled": false}` and is not budgeted; the TalkHier and supervisor-pool paths construct `LiteratureReviewAgent` without an MCP integration, so calls there fail with reason `search_unavailable`), a failed or malformed search, no retrieved source, none that became evidence or satisfied year bounds, or zero sources fitting the available context budget, the result is `failed` with `error_code` `INSUFFICIENT_EVIDENCE`, `analysis_status` `no_evidence`, `data_source` `no_evidence`, the specific `reason`, and empty sources and findings; the model is not asked to name sources. A `None`, unparseable or raising model call after a successful search gives `failed` with `error_code` `ANALYSIS_FAILED` and preserves both the retrieved sources and `full_text` (any ordinary post-fetch failure likewise preserves `full_text` so committed evidence ids are not lost; `BudgetExceededError` and `asyncio.CancelledError` propagate); no canned findings exist. `LiteratureReviewAgent` does not cross-check the model's returned citation refs against the refs sent in the prompt, so unknown or missing source labels are not rejected and bibliography counts are not tied to evidence coverage. Output carries `analysis_status`, `source_evidence`, `full_text` (one entry per prompt entry in order with `ref`, `status` in `acquired`, `fetched_no_text`, `fetched_not_recorded`, `skipped_not_open_access`, `skipped_cap`, `denied`, `failed`, `search_evidence_id` when present, and `evidence_id` when `acquired`), and body-free `selection_diagnostics` (provider `context_window_tokens`, optional `budget_cap_tokens`, token/excerpt counters, per-source survival status, omitted sources, and low-cardinality reason counts, also recorded to Prometheus and structured logs without source bodies or credentials). Its model call runs through `_generate_tracked_with_routing`, verifying the assembled, redacted prompt against the admitted pin (or registry off a run) before sending; the pre-model `search_academic_sources` and `fetch_source` calls carry no prompt binding, while the post-model `format_citations` call carries that turn's `RenderedPrompt` so the tool boundary verifies it and records `prompt_binding` (replaying only within the same turn). Whole-result caching (24 hours) runs only when `cache_client` is configured without an `MCPIntegration` or a durable `ToolCallIdentity`; repeated mediated or durable tasks bypass the whole-result cache and execute again.
- **`ComparativeAnalysisAgent`.** Accepts numeric series in `comparison_data` across two or more criteria (or a parsed `TabularDataset` via `analyze_tabular_correlation`), routes correlation through the mediated MCP statistics tool (`src/mcp/tools/statistics_tool.py`), enforces a minimum of `n >= 10` finite paired observations per pair, defaults to Spearman rank correlation (Pearson is available when explicitly requested), applies Holm-Bonferroni multiple-testing correction across all tested pairs, computes Fisher-z / Bonett-Wright confidence intervals on `r`, and attaches the explicit `association, not causation` disclaimer in both structured output and narrative/report projections. Its model call runs through `_generate_tracked_with_routing`, verifying the assembled, redacted prompt before sending; its pre-model search and statistics (including the document-correlation route) calls carry no prompt binding, while the post-model methodology `format_citations` call carries the turn's `RenderedPrompt`.
- **`CitationAgent`.** It formats citations (accepting either formatted strings or mappings when building the bibliography), then checks each source's `title`, `authors`, `year`, and DOI. By default (`allow_model_fallback=True`), `_format_citations_with_mcp` falls back to `_format_citations_with_gemini` in two cases: when no `MCPIntegration` is present, and when `format_citations` fails or is denied. Setting the reserved runtime key `allow_model_fallback: False` (in `RESERVED_RUNTIME_INPUT_KEYS`, so neither the direct allowlist nor the plan path lets clients set it) turns both model fallbacks off: on missing integration or formatter failure/denial the worker returns `failed` with reason `citation_formatter_unavailable` and no citations or bibliography; on formatter success the bibliography is built by sorting the formatting step's citations directly without a second formatter call or local fallback builds. `allow_model_fallback` is part of the worker's cache key so a fallback-allowed model result is never served to a `False` task. On the direct chain path, every citation step that has a literature step before it runs with `allow_model_fallback: False`; a citation step with no literature step before it, and `POST /api/v1/agents/citation/execute`, keep the model fallbacks. When an `MCPIntegration` is present, `_resolve_doi` validates the DOI with `is_valid_doi` and queries Crossref through `MCPIntegration.resolve_doi` (caching lookup responses within the task by ASCII-lowercased, suffix-preserving DOI key, capped at 5 lookups per task; per-source comparison is never cached). `verified` (`doi_resolved`) is `True` only when Crossref resolved the DOI, the returned `crossref_doi` matches the source's DOI under ASCII-only case folding while preserving non-ASCII characters and the full suffix (including trailing slashes) — verified against the handler-computed pre-sanitization/pre-redaction `crossref_doi_digest` and `doi_matched` flag (after stripping any leading `doi:` or `doi.org` URI prefix via `doi_lookup_key` and validating with `is_valid_doi`, failing closed on malformed or redacted digests and falling back to `doi_lookup_key` only when those fields are absent) — and the source title matches the Crossref title with Jaccard token similarity ≥ 0.8 on non-empty token sets, verified against the handler-computed pre-sanitization/pre-redaction `title_fingerprints` (failing closed on malformed or redacted fingerprints and falling back to `titles_match` only when `title_fingerprints` is absent), while the stored evidence and audit records remain sanitized and redacted; Crossref resolution confirms only that a DOI names a work with that title, not that any claim is true. Each `verification_status` entry carries `doi_status` (`resolved`, `doi_missing`, `doi_malformed`, `doi_not_found`, `doi_mismatch`, `title_mismatch`, `doi_lookup_denied`, `doi_lookup_failed`, `doi_lookup_capped`, or `doi_lookup_unavailable` when no integration is configured), `doi_resolved`, and `evidence_id` (when recorded on a durable run); Crossref strings are stored as evidence and never copied into worker output (`doi_info` stays empty). `BudgetExceededError` and `asyncio.CancelledError` propagate out of `execute` rather than becoming ordinary failed results. Its MCP calls (`format_citations`, `resolve_doi`) carry no `RenderedPrompt`; its tracked prompt function in `AGENT_PROMPT_TEMPLATE_METADATA` (like those for `MethodologyAgent` and `SynthesisAgent`) is not called anywhere in `src/`. The shipped default workflow (`research.single-worker`) assigns only `literature_review` and no `citation` worker.
- **`ResearchQualityValidator.validate_sources`.** The research supervisor's source check asks one structured model call whether each of up to 10 sources exists, and keeps sources with `exists` true and confidence at least 0.7. No registry is consulted.
- **Finance workers.** `FinancialAnalysisAgent` calls `finance_math.financial_ratios` when `parameters.values` is a non-empty dict, and `ValuationAgent` calls `finance_math.dcf_gordon_growth` when `parameters` holds `fcf_next`, `growth_rate` and `discount_rate`; the exact values are appended to the prompt and returned in `output["computed"]`. `RiskAssessmentAgent` is prompt-only. None retrieves market data.
- **`FinancialCalculatorAgent`.** It does not call a model. It reads `parameters.operation` and runs `finance_math.calculate`; confidence is 1.0. Operations are listed in `finance_math.AVAILABLE_OPERATIONS`.
- **`VerificationAgent`.** It reviews `input_data["content"]` (or `previous_result`, `background` or the query) and answers with `VERDICT: PASS` or `REVISE` and an `ISSUES` list.
- **Content and analytics workers** build one prompt each (`ContentPlanningAgent`, `DraftingAgent`, `EditingAgent`, `OptimizationAgent`, `DataAnalysisAgent`, `StatisticalModelingAgent`, `InsightSynthesisAgent`). `DraftingAgent`, `EditingAgent`, `OptimizationAgent`, `StatisticalModelingAgent` and `InsightSynthesisAgent` inline prior-stage text from `input_data["previous_result"]` or `input_data["background"]` in `_build_prompt`; `ContentPlanningAgent` and `DataAnalysisAgent` do not. `CommunicationProtocol._send_message_to_agent` copies the message's `background` into `input_data["background"]`, and `LLMWorkerAgentBase.execute` appends `background` as a `Background context:` block to any worker prompt that has not already inlined it, so on the supervisor path all downstream content and analytics workers receive the prior stage's output.

### Input keys read by each worker

| Worker | Keys read from `input_data` |
|---|---|
| `literature_review` | `query` (required) |
| `citation` | `sources` (required), `style`, `export_formats` |
| `methodology` | `research_question` (required), `research_type`, `scope` |
| `synthesis` | `agent_outputs` (required) |
| `comparative_analysis` | `items` (at least 2), `criteria` (required with items), `comparison_data` |
| `financial_calculator` | `parameters.operation` (required) |
| all other `LLMWorkerAgentBase` workers | `query` (required), `previous_result`, `background`, `parameters` (finance), `content` (verification) |

Supervisors send each worker a TalkHier message; `CommunicationProtocol._send_message_to_agent` builds the task input from it: `query`, `research_question` and `text` all carry the message text, `background` copies `msg_content.background`, and the message's `intermediate_outputs` and `context` are merged on top. The direct agent API builds `input_data` itself (see [Direct agent API](#direct-agent-api)).

## Supervisors

`BaseSupervisor` (`src/agents/supervisors/base_supervisor.py`) extends `BaseAgent`. A subclass implements `_register_worker_types`, `_build_workflow_graph` and `_coordinate_workers`. `_build_workflow_graph` returns nothing; it compiles a LangGraph `StateGraph` onto `self.workflow_graph`. `execute` instantiates the registered workers from the component registry, builds a `SupervisionState`, runs the graph with `ainvoke` and returns an `AgentResult` whose `status` is `completed` when `consensus_score` reaches the supervisor's `quality_threshold` (default 0.85) and `partial` otherwise. The finance supervisor scores at most `min(0.9, 0.5 + 0.1 * 3) = 0.8`, because three worker results are recorded, so with the default threshold it returns `partial`; the content supervisor records up to four worker results and can reach `min(0.9, 0.5 + 0.1 * 4) = 0.9`, and the analytics supervisor can reach 0.92. Its `output` holds `worker_results`, `supervision_quality` and `coordination_metadata`.

| Supervisor | Graph nodes in order |
|---|---|
| `analytics` | `plan_analysis`, `coordinate_data_analysis`, `coordinate_modeling`, `coordinate_insights`, `evaluate_confidence` |
| `content` | `plan_content`, `coordinate_drafting`, `coordinate_editing`, `coordinate_optimization`, `evaluate_quality` |
| `finance` | `analyze_financials`, `coordinate_valuation`, `coordinate_risk`, `evaluate_quality` |
| `research` | `plan_research`, `coordinate_literature`, `validate_sources`, `coordinate_methodology`, `coordinate_analysis`, `coordinate_synthesis`, `coordinate_citation`, `draft_paper`, `graduate_review`, then `revise_paper` (looping back to `graduate_review`) or `evaluate_consensus` |

The research graph accepts the paper when the graduate review `overall_score` is at least 9.0 or the revision count reaches `max_paper_revisions` (default 2). After `evaluate_consensus` the graph has a `continue` edge back to `coordinate_literature`, taken while `consensus_score` is below `quality_threshold` and `refinement_round <= max_refinement_rounds` (default `2`, allowing up to `max_refinement_rounds` total passes).

`SupervisorFactory` (`supervisor_factory.py`) registers the four built-in `SupervisorSpecification` entries, resolving each class from the component registry. `register_supervisor` rejects a replacement for a built-in type. It also provides capability matching and a health monitor.

### Verification gate

Every worker call in a supervisor phase goes through `_send_worker_verified`, which calls `_run_worker_with_verification_loop`. The loop runs the worker, runs `_run_verification` on the response text, and when the verdict is `revise` and rounds remain, re-sends the task with the verifier's report appended inside an escaped `<REVISION_FEEDBACK>` block. `MAX_VERIFICATION_REVISION_ROUNDS` is 2 (the first attempt plus one revision). When the worker returns no response, the loop stops with a neutral `pass`.

`_run_verification` resolves a `VerificationAgent` from the component registry and parses the verdict with `parse_verdict`, which returns `pass` only for an explicit `PASS` verdict. A missing or unparseable verdict, or any verifier error, returns `revise`, so the gate fails closed. Empty content skips the verifier and returns `pass`. The final node of each supervisor runs the verifier once over the aggregated worker output: `_run_verification` in the analytics, content and finance supervisors, and an inline loop in the research supervisor's `evaluate_consensus` that exits after the first verdict without re-running workers. On `revise` the supervisor multiplies its quality score by 0.85 (the research supervisor applies the factor to both the consensus and quality scores). The base scores are `min(0.92, 0.6 + 0.11 * completed)` for analytics and `min(0.9, 0.5 + 0.1 * completed)` for content and finance, where `completed` is the number of worker results excluding the verification entry; research uses the consensus builder's scores.

`src/qa/mast.py` (`MASTLabeler`) labels each verification result with failure modes and returns them in `AgentResult.metadata` (`mast_failures`, `mast_confidence`, `verification_rounds`, `revision_history`). The labels are `FM-1.1` (disobey task specification), `FM-1.3` (step repetition), `FM-1.5` (unaware of termination conditions), `FM-2.6` (reasoning-action mismatch) and `FM-3.2` (no or incomplete verification).

Concrete supervisor graph phases call workers one at a time through `_send_worker_verified`. Content, analytics and finance graphs run one pass; the research graph runs its own bounded refinement loop via the `continue` edge after `evaluate_consensus`. On the supervisor API, `coordination_mode` shapes worker assignment on `/execute` and the coordination plan on `/coordinate`, while `supervision_strategy` sets response metadata; neither changes execution inside the supervisor graphs.

### Where supervisors run

Supervisors run when a request reaches `/api/v1/supervisors/{supervisor_type}/execute`, a TalkHier session or `SupervisorCoordinationService`. The `/query` path does not use supervisors; see the opening paragraph and the [architecture overview](01-architecture-overview.md).

## Direct agent API

The router in `src/api/routes/agent_api.py` is mounted at `/api/v1/agents` and requires a bearer token. Tenancy and authority are described in [authentication and tenancy](04-authentication-and-tenancy.md); the route inventory is in [HTTP API](03-http-api.md).

| Group | Routes |
|---|---|
| Catalogue | `GET /`, `GET /{agent_type}` |
| Execution | `POST /{agent_type}/execute`, `POST /chain`, `POST /mixture` |
| Per-agent utility | `POST /{agent_type}/validate`, `GET /{agent_type}/metrics`, `GET /{agent_type}/health` |
| Convenience | `POST /literature-review/search`, `POST /citation/format`, `POST /synthesis/combine`, `POST /workflows/literature-analysis`, `POST /workflows/comprehensive-research` |
| Monitoring | `GET /system/stats`, `GET /executions/active`, `GET /health/summary`, `GET /performance/comparison` |

**Authority.** `execute`, `chain`, `mixture` and the convenience routes require `authority_reference` (`authority_id` and `authority_version`). Without it the route returns 422 with `detail` `{"code": "EXECUTION_AUTHORITY_REQUIRED"}`. The reference must resolve for the caller's organization, otherwise 422 with the resolver's code (`EXECUTION_AUTHORITY_UNAVAILABLE` when no resolver is configured). The convenience routes take `authority_id` and `authority_version` as query or body parameters and return `AUTHORITY_REFERENCE_INCOMPLETE` when only one is given. The organization comes from the token and overrides any value in the request body.

**Single agent.** `AgentExecutionRequest` has `query` (1 to 2000 characters), `context`, `parameters`, `timeout_seconds` (30 to 1800, default 300), `quality_threshold`, `enable_refinement`, `max_refinement_rounds`, `user_id`, `session_id` and `authority_reference`. `AgentExecutionService.execute_single_agent` lifts keys from `request.parameters` to top-level `input_data` strictly by the per-worker allowlist `PUBLIC_INPUT_KEYS` (`src/core/kernel/component_keys.py`):

| Worker (`AgentType`) | Lifted public keys |
|---|---|
| `literature-review` | `domains`, `max_sources`, `year_start`, `year_end`, `depth_level` |
| `citation` | `sources`, `style`, `export_formats` |
| `comparative-analysis` | `items`, `criteria`, `comparison_data`, `alpha`, `confidence_level`, `correlation_method`, `generate_visual` |
| `methodology` | `research_question`, `research_type`, `scope` |
| `synthesis` | none (reads `agent_outputs`; `parameters["findings"]` is delivered through the upstream adapter below) |
| `verification` | `content` |
| `financial-analysis`, `valuation`, `financial-calculator` | none (read the nested `parameters` object directly) |
| `risk-assessment` | none (prompt-only; reads `query` directly, not `parameters`) |

Nothing else from `parameters` is lifted, and the six standard keys (`query`, `context`, `parameters`, `quality_threshold`, `enable_refinement`, `max_refinement_rounds`) are written after lifting so they win. Nested `parameters` stays intact for `financial-analysis`, `valuation` and `financial-calculator`. When `max_sources` is lifted, it must be an integer from `1` to `100` (booleans rejected); otherwise the request is refused with `422`. For `synthesis`, a caller's `parameters["findings"]` (a list of objects, else `422`) is wrapped as `UPSTREAM_RESULTS_KEY` entries (`finding_<n>: {"output": item}`), merged alongside any upstream step outputs, checked against the 64 KiB `UPSTREAM_PAYLOAD_LIMIT_BYTES` cap (failing with `UPSTREAM_PAYLOAD_TOO_LARGE` when exceeded), and passed through `adapt_upstream_input` so each finding arrives escaped and labelled untrusted in `agent_outputs`. The resolved `ExecutionAuthorityBinding` is threaded through the routes, `ResearchKernel`, registered workflow callables, and `AgentExecutionService`; when `MCP_TOOL_PATH_ENABLED` is `true` and the authority names exactly one permission-scoped worker matching the API type, the service builds the task first and attaches an `MCPIntegration` with `enable_fallback=False` and `SelfIssueLimits` bounded to that assignment's `tool_allowlist` (excluding persisting tools such as `source.fetch`), `allowed_outbound_hosts`, and `authority.deadline`. `ToolBoundary` caps each mediated tool call's timeout at the remaining grant lifetime (`grant.expires_at`). Direct executions have no durable run or budget ledger, so direct search writes no evidence (`source_evidence: {"enabled": false}`) and is not budgeted. The worker runs under `asyncio.wait_for` (defaulting to `AGENTS_DEFAULT_TIMEOUT`, 300 seconds, when `timeout_seconds` is omitted) and returns `AgentExecutionResponse` with `quality_score` equal to the worker's `confidence`. A timeout or exception becomes a response with status `failed`. The service allows up to `AGENTS_MAX_CONCURRENT` concurrent executions (default `20`); one more raises `RuntimeError`, which the route returns as a 500.

**Chain.** `ChainOfAgentsRequest` has `agent_chain` (2 to 5 agents), `context`, `parameters`, `pass_intermediate_results` (default true), `early_stopping` (default false), `quality_threshold` (default 0.85), and `timeout_per_agent_seconds` (30 to 900, default 180). Each step receives `parameters` (lifted by its own `PUBLIC_INPUT_KEYS` allowlist), the caller's authenticated `organization_id` (for active-execution tracking and per-organization metrics), and the resolved authority. When `pass_intermediate_results` is true, earlier successful steps are keyed `step_<n>:<worker_type>` and passed through `adapt_upstream_input` subject to the 64 KiB `UPSTREAM_PAYLOAD_LIMIT_BYTES` limit (failing the step with `UPSTREAM_PAYLOAD_TOO_LARGE` without truncation if exceeded): among the ten API-selectable `AgentType` workers, only `SynthesisAgent` (`UpstreamInput.KEYED`) accepts upstream output (receiving all earlier successful steps merged with any caller `parameters["findings"]`); the `UpstreamInput.SINGLE` content workers (`DraftingAgent`, `EditingAgent`, and `OptimizationAgent`) are plan/supervisor-only and not selectable via `AgentType`; all other API-selectable workers declare `UpstreamInput.NONE` and receive no upstream hand-off. For any citation step that has a literature step anywhere earlier in `agent_chain` (decided from the chain shape before any step runs), the runtime always sets `allow_model_fallback: False` (no model fallback on missing integration or formatter denial/failure, one formatter call, sorted bibliography), maps `sources_found` from the nearest earlier successful literature step (never a failed one) through `RetrievedSource.from_record(...).bibliography()` keeping only `doi`, `title`, `authors`, `year`, and `venue` (as `journal`) while dropping untitled records, merges caller `parameters.sources` first and unchanged (dropping any mapped record whose `canonical_doi` matches a caller source's DOI, keeping all records without a DOI), and checks the 64 KiB `UPSTREAM_PAYLOAD_LIMIT_BYTES` cap against the projected hand-off actually delivered (failing the step with `UPSTREAM_PAYLOAD_TOO_LARGE` and recording `[]` in `upstream_from` when exceeded). `ChainOfAgentsResponse` includes `upstream_from: list[list[str]]` naming the step keys delivered to each step (including the literature step when sources were mapped to a citation step, or `[]` when `pass_intermediate_results` is false or nothing was delivered). Early stopping ends the chain when a step's `quality_score` is below the threshold and sets `early_stopped` and `stopped_at_agent`. The final status is `completed`, `partial` or `failed` by how many steps failed, and `final_result` is the last step's output.

**Mixture.** `MixtureOfAgentsRequest` has `agent_types` (2 to 5), `context`, `parameters`, `aggregation_strategy` (`consensus`, `weighted_average` or `best_quality`; any other value uses `consensus`), `weight_by_confidence` (default true), `consensus_threshold` (default 0.8), `timeout_seconds` (60 to 1800, default 300) and `max_parallel` (1 to 5, default 3). Each child receives `parameters` (lifted by its own allowlist), the caller's authenticated `organization_id`, and the resolved authority. The service runs the agents through `BoundedTaskRunner(max_parallel)` inside `asyncio.timeout_at(deadline)`, so one deadline covers the whole mixture. Weights are confidence shares (or equal shares). `consensus_score` is `1 - stdev(confidences)`, and `consensus_achieved` compares it with the threshold.

**Convenience routes.** `/literature-review/search` passes `max_sources` and `domains` in `parameters`. `/citation/format` accepts `sources` as a list of source objects (`list[dict]`) and sends `style` in `parameters`. `/synthesis/combine` passes `findings` in `parameters` (delivered via the upstream adapter). `/workflows/literature-analysis` passes `domains` and `max_sources` in `parameters` for the chain `literature-review -> citation -> synthesis`. `/workflows/comprehensive-research` passes `domains` in `parameters` for the mixture.

**Validation.** `POST /{agent_type}/validate` is a length-and-type heuristic: it returns `valid` when a score from the query length and parameter types reaches 0.7, with `estimated_cost` set to `null`. It does not call the worker.

**Monitoring.** Counters live in `AgentExecutionService` process memory and reset on restart. `GET /`, `GET /{agent_type}/metrics`, `GET /system/stats`, `GET /executions/active` and `GET /performance/comparison`, `GET /{agent_type}/health` and `GET /health/summary` read per-organization counters through `get_tenant_identity`, so a caller sees only its organization's executions. Unmeasured `AgentMetricsResponse` fields (`average_cost_per_execution`, `total_cost_last_30_days`, `cost_efficiency_score`, `peak_usage_hour`, `most_common_domains`, `complexity_distribution`, `recent_success_rate` and `recent_average_quality`), `AgentInfo` catalogue scores (`reliability_score` and `quality_score`), `AgentListResponse.system_uptime_seconds`, `AgentExecutionResponse.refinement_rounds` and `AgentHealthStatus.success_rate_24h` return `null`. Agent health status and `error_rate` are derived from the measured lifetime `success_rate`, and `GET /performance/comparison` ranks measured lifetime metrics (`average_quality_score`, `success_rate`, `average_execution_time_ms`) while returning empty `rankings` and `best_performing: null` for `cost_efficiency`.

## Supervisor API

The router in `src/api/routes/supervisor_api.py` is mounted at `/api/v1/supervisors`. Every REST route requires a bearer token and the service is resolved from `app.state.supervisor_coordination_service` (503 when missing). `SupervisorType` accepts `research`, `content`, `analytics`, `service` and `general`; `finance` is not a value, so the finance supervisor cannot be addressed here.

| Route | Behaviour |
|---|---|
| `POST /{supervisor_type}/execute` | `SupervisorCoordinationService.execute_supervisor_task` assigns workers from a static catalogue, runs the supervisor through `RealSupervisorExecutor` and the MASR bridge and returns `SupervisorExecuteResponse`. `service` and `general` fall back to the `research` supervisor class. Sends a `task_completed` event to the caller's organization's WebSocket clients. In `SupervisorExecuteResponse`, `refinement_rounds` is the number of completed worker passes, or `null` when the execution failed or reported no count |
| `GET /`, `GET /{supervisor_type}`, `GET /{supervisor_type}/workers` | Static catalogue entries from `SupervisorRegistry` |
| `POST /{supervisor_type}/coordinate` | Builds a coordination plan and executes it |
| `POST /multi/orchestrate` | Runs each listed supervisor in sequence and synthesizes the results when `synthesis_required` is set |
| `GET /{supervisor_type}/stats`, `GET /{supervisor_type}/health` | In-memory counters; `cost_metrics` is `{}` |
| `POST /optimize-allocation` | Heuristic allocation by goal (`quality`, `speed`, `cost` or balanced); `expected_performance` and `optimization_score` return `null` |
| `POST /resolve-conflicts` | `majority_vote`, `quality_based` and `supervisor_override` with guidance are computed directly; other strategies ask a Gemini service and fall back to a concatenated consensus |
| `GET /performance/compare` | Ranks supervisors by the in-memory counters |
| `POST /experiment` | Returns 501 |
| `WS /coordination/ws` | Sends a fixed series of progress events (10, 30, 50, 70, 90 and 100 percent, one second apart) for a `coordination_id`; the events are not derived from execution state |
| `WS /{supervisor_type}/ws` | Sends the supervisor info, answers `ping` and `get_status` and receives `task_completed` events for the caller's organization |

The supervisor and worker catalogue in `SupervisorRegistry` (worker names such as `writer` and `data_analyst`, worker counts, initial success rate 0.95) is static metadata and is separate from the 17 agent classes. WebSocket routes authenticate with `require_authenticated_websocket`; events reach only connections whose principal belongs to the same organization.

## TalkHier API

The router in `src/api/routes/talkhier_api.py` is mounted at `/api/v1/talkhier` and requires a bearer token and a tenant context. Sessions live in `TalkHierStateManager.sessions`, a dictionary in process memory that is cleared on shutdown; a session is visible only to the user and organization that created it.

| Route | Purpose |
|---|---|
| `POST /sessions` | Creates a session: routes the query through MASR, creates a supervisor and returns the session ID and a WebSocket URL |
| `GET /sessions/{session_id}` | Session status |
| `POST /sessions/{session_id}/round` | Runs one refinement round |
| `POST /sessions/{session_id}/consensus` | Checks consensus among participants |
| `POST /sessions/{session_id}/close` | Closes the session |
| `GET /protocols` | Five protocol types: `standard` (3 rounds), `fast_track` (2), `deep_analysis` (5), `collaborative` (3), `supervised` (3) |
| `POST /validate` | Checks a message sequence against the protocol |
| `GET /analytics` | Protocol analytics (`timeout_rate` and `consensus_patterns.average_rounds_to_consensus` return `null`; `strategy_performance` returns `{}`) |
| `POST /coordinate` | Coordinates two or more sessions (`sequential`, `parallel` or `hierarchical`) |
| `GET /health` | Active-session count for the caller |
| `WS /sessions/{session_id}/live`, `WS /interactive`, `WS /coordination` | Live updates |

`TalkHierSessionRequest` carries its own thresholds: `quality_threshold` (default 0.85), `consensus_threshold` (default 0.8, range 0.5 to 1.0), `max_rounds` (default 3, range 1 to 10) and `timeout_seconds` (default 300).

## Constraint pinning

> **Off by default.** With `ENABLE_CONSTRAINT_PINNING=true`, `BaseSupervisor.execute` extracts routing, QA, format and security constraints from the original query into a request-local `ConstraintRegistry` and logs the count and extraction time. `CONSTRAINT_TYPES` (a JSON array or comma-separated list of `routing`, `qa`, `format` and `security`; default all four) selects the types, and an unknown value stops startup.

When `total_extracted > 0`, `BaseSupervisor.execute` binds that request-local `ConstraintRegistry` in `_ACTIVE_CONSTRAINT_REGISTRY` (`ContextVar`) for the duration of `_execute_supervision_workflow` (resetting it in `finally`) and records `pinned_constraints_count` in `state.supervision_metadata`. `BaseSupervisor.send_talkhier_message` reads `_ACTIVE_CONSTRAINT_REGISTRY` and calls `active_registry.inject(talkhier_content.content)` so extracted constraints are injected into outgoing worker messages.

## Adding a domain

A new domain touches these places:

1. Write the worker classes under `src/agents/`, subclassing `LLMWorkerAgentBase` (set `agent_type` and `_build_prompt`) or `BaseAgent`.
2. Add each worker name to the tuple in `AGENT_KEYS` (`src/core/kernel/component_keys.py`) and the class to `_AGENT_COMPONENTS` in `src/api/services/component_catalog.py`. `build_application_component_registry` indexes `AGENT_KEYS[name]`, so a class without a key raises `KeyError` when the registry is built.
3. Write a `BaseSupervisor` subclass in `src/agents/supervisors/` that implements `_register_worker_types`, `_build_workflow_graph` and `_coordinate_workers`, with worker phases that call `_send_worker_verified` and a final phase that calls `_run_verification`.
4. Add the supervisor name to `SUPERVISOR_KEYS` and the class to `_SUPERVISOR_COMPONENTS`, and add a `SupervisorSpecification` in `SupervisorFactory._register_builtin_supervisors`.
5. Add the domain name to `DOMAIN_KEYS` and `_DOMAIN_SUPERVISOR_NAMES`.
6. For routing, extend `QueryDomain` and its `domain_patterns` in `src/ai_brain/router/query_analyzer.py` and the domain maps in `MASRouter._get_domain_supervisor_types` and `_get_domain_worker_types`.
7. For direct API access, add an `AgentType` value; `API_AGENT_KEYS` then requires a matching `AGENT_KEYS` entry. For supervisor API access, add a `SupervisorType` value and `SupervisorRegistry` entries.

## Source map

- `src/agents/base.py`: `BaseAgent`
- `src/agents/models.py`: `AgentTask`, `AgentResult`, `AgentMessage` and related frozen dataclasses
- `src/agents/factory.py`: `AgentFactory`
- `src/agents/llm_worker_base.py`: `LLMWorkerAgentBase`, tool-call envelope, generation routing
- `src/agents/literature_review_agent.py`, `citation_agent.py`, `comparative_analysis_agent.py`, `methodology_agent.py`, `synthesis_agent.py`: research workers
- `src/agents/content_agents.py`, `analytics_agents.py`, `finance_agents.py`, `financial_calculator_agent.py`, `verification_agent.py`: other workers
- `src/agents/supervisors/base_supervisor.py`: `BaseSupervisor`, verification gate, `parse_verdict`
- `src/agents/supervisors/research_supervisor.py`, `content_supervisor.py`, `analytics_supervisor.py`, `finance_supervisor.py`: domain supervisors
- `src/agents/supervisors/supervisor_factory.py`: `SupervisorFactory`
- `src/agents/communication/communication_protocol.py`: `CommunicationProtocol`
- `src/qa/mast.py`: `MASTLabeler`
- `src/core/kernel/component_keys.py`, `src/api/services/component_catalog.py`: agent, supervisor and domain registries
- `src/api/routes/agent_api.py`, `src/models/agent_api_models.py`, `src/api/services/agent_execution_service.py`: direct agent API
- `src/api/routes/supervisor_api.py`, `src/api/services/supervisor_coordination_service.py`, `supervisor_registry.py`, `real_supervisor_executor.py`, `supervisor_progress_tracker.py`: supervisor API
- `src/api/routes/talkhier_api.py`, `src/api/services/talkhier_session_service.py`, `src/models/talkhier_api_models.py`: TalkHier API
- `src/ai_brain/compaction/constraint_registry.py`: `ConstraintRegistry`
