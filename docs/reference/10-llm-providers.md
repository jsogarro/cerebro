# LLM providers

Language-model calls go through two layers. `GeminiService` is the default client that workers, supervisors and the TalkHier services (the supervisors' multi-round messaging) call directly. The provider package (`BaseProvider` and a `ModelRouter`) serves execution-plan routes and the optional multi-provider route.

## Summary

| Feature | Status | Entry point | Source |
|---|---|---|---|
| `GeminiService` text and structured generation | Active | `LLMWorkerAgentBase._generate_with_routing`, supervisors, TalkHier services | `src/services/gemini_service.py` (`GeminiService`) |
| `GeminiService` rate limiting and circuit breaker | Active | every `GeminiService` call | `src/services/gemini_limiter.py` (`RateLimiter`), `src/services/gemini_service.py` (`generate_content_result`) |
| Plan-backed provider route | Active | tasks that carry `provider_model_policy` | `src/agents/llm_worker_base.py` (`_build_plan_route`) |
| Multi-provider OpenRouter route | Off by default | `MULTI_PROVIDER_ROUTING_ENABLED=true` with `OPENROUTER_API_KEY` | `src/agents/llm_worker_base.py` (`_build_legacy_openrouter_route`) |
| `ModelRouter` provider registry | Active | plan-backed and OpenRouter routes | `src/ai_brain/providers/model_router.py` (`ModelRouter`) |
| YAML model catalog (`configs/models`) | Active | `src/api/main.py` lifespan (`app.state.model_config_service`) | `configs/models/*.yaml`, `src/ai_brain/config/` (`ModelConfigManager`, `ConfigurationIntegrationService`) |
| DeepSeek, Llama and OpenRouter providers | Active | `ModelRouter` on plan-backed routes | `src/ai_brain/providers/` (`DeepSeekProvider`, `LlamaProvider`, `OpenRouterProvider`) |
| Gemini provider | Active | `ModelRouter` (plan-backed route naming `gemini`) | `src/ai_brain/providers/gemini_provider.py` (`GeminiProvider`) |
| OpenRouter slug validation | Active | `OpenRouterProvider.load_configuration` | `src/ai_brain/providers/openrouter_provider.py` (`validate_model_slugs`) |
| LLM call metrics | Active | `BaseProvider._postprocess_response` | `src/core/observability.py` (`record_llm_call`) |
| Model-call Langfuse generations | Off by default | `invoke_model` (`DirectExecutionService._invocation_context_entry`, `LANGFUSE_ENABLED=true`) | `src/services/model_invocation.py`, `src/core/tracing.py` (`run_trace_id`, `start_model_attempt`) |

## Gemini service

`GeminiService` wraps `ChatGoogleGenerativeAI` from LangChain. Production code builds it in five places: the application lifespan (`src/api/main.py`), `LLMWorkerAgentBase._ensure_gemini_service`, `src/api/services/talkhier_round_executor.py`, `src/api/services/supervisor_coordination_service.py` and `GeminiProvider.__init__` (positional `GeminiServiceClass(self.api_key)`). The first four call `GeminiService(api_key=settings.GEMINI_API_KEY)`. Passing `api_key` calls `GeminiConfig.from_env(api_key=...)`, so the defaults below apply unless overridden by `GEMINI_*` environment variables:

| Setting | Value |
|---|---|
| model | `gemini-2.5-flash` |
| temperature, top-p, top-k | 0.7, 0.9, 40 |
| `max_output_tokens` | 32768 |
| rate limit | 10 requests per 60 seconds |
| concurrent requests | 2 |
| attempts per call | 1; a retry is the caller's decision |
| SDK retries | 1 (`max_retries=1`; the SDK default of 6 would bill each resend under one reservation) |
| circuit breaker | opens after 5 consecutive provider-side failures (timeouts, connection errors, HTTP 5xx, 408, 429), 30 second cooldown, one trial call; request errors such as an oversized prompt do not count |

The `GEMINI_*` environment variables are read by `GeminiConfig.from_env`, which `GeminiService` uses unless a complete `config` is given; an `api_key` argument replaces only `GEMINI_API_KEY`. See [configuration](02-configuration.md).

- **Generation.** `generate_content_result(prompt, *, record_metrics=True, options=None)` returns a `GeminiResult` with the text, finish reason and the token counts the provider reported (`None` when it reported none), and records one `LLMCallMetrics` entry for the executed model; optional `GeminiGenerationOptions` override `model_name` (lazily constructing and caching a `ChatGoogleGenerativeAI` client per requested model), `max_output_tokens`, `temperature`, `top_p` and `top_k` for that call. `generate_content(prompt)` returns its text. A call while the breaker is open raises `GeminiCircuitOpenError`. `generate_structured_content(prompt, schema, max_retries=0, *, max_output_tokens=None)` appends Pydantic format instructions, forwards any `max_output_tokens` cap on every attempt and parses the reply with `PydanticOutputParser`; each re-ask allowed by `max_retries` is a new billed call.
- **Rate limiting.** `RateLimiter` is a token bucket plus a semaphore. Each call waits for a token and a free concurrency slot before the request.
- **Parsers and prompts.** `src/services/parsers/json_parser.py` (`parse_json_response`) tolerates Markdown fences around JSON. The prompt builders in `src/services/prompts/` (`agent_prompts`, `base_prompts`) are used by the literature and comparative agents.

### Without `GEMINI_API_KEY`

The lifespan in `src/api/main.py` skips building the service and logs a warning that `GEMINI_API_KEY` is not set and that agents use fallback responses. Workers built on `LLMWorkerAgentBase` then behave as follows:

- `_ensure_gemini_service` tries `GeminiService(api_key=None)`, which falls through to `GeminiConfig.from_env` and raises `ValueError`; the worker logs `gemini_service_unavailable` and keeps `gemini_service` as `None`.
- Text generation (`_generate_with_gemini`) returns the string `[<agent_type>] No language model configured; unable to produce a full <agent type with spaces>.` with confidence 0.3.
- Structured generation raises `ValueError("No language model configured")`.

## Provider abstraction

`src/ai_brain/providers/` holds one interface and four providers.

- **`BaseProvider`** (`base_provider.py`) defines `generate`, `stream`, `health_check`, request validation, per-model cost lookup (`estimate_cost`) and `_postprocess_response`, which updates success rate and latency and records the call. Request and response types are `ModelRequest` and `ModelResponse`; health is `ProviderHealthStatus`.
- **`ModelRouter`** (`model_router.py`) holds a `ProviderRegistry`. Its configuration is a dictionary with a `providers` mapping plus `health_check_interval` (default 300 seconds), `max_retries` and `enable_fallback`. For each provider with `enabled` not false it looks up the class through `PROVIDER_KEYS` (`deepseek`, `gemini`, `llama`, `openrouter`) in the component registry of `src/api/services/component_catalog.py` and instantiates it. An unknown name, or a provider whose constructor raises, is logged and skipped.
- **Health.** The first request to a provider runs its `health_check`, which sends a small real generation request; the result is cached for `health_check_interval`. An unhealthy provider makes `_try_provider` raise, and `route_and_generate` returns a failed `ModelResponse` with `provider="router"` and `error_type="routing_failure"`.
- **Fallback.** `route_and_generate` tries the primary route, then each entry of `fallback_models` when `enable_fallback` is true and the primary attempt returned a failed response. An unknown or unhealthy primary provider makes `_try_provider` raise, which returns the routing-failure response without trying any fallback. Worker routes always pass an empty `fallback_models`.

| Provider | Configuration keys | Models | Request limits |
|---|---|---|---|
| `DeepSeekProvider` | `endpoint` (default `https://api.deepseek.com/v1`), `api_key`, `default_model` (`deepseek-v3`) | `deepseek-v3`, `deepseek-coder`, `deepseek-math` | `max_tokens` up to 8000 |
| `LlamaProvider` (Ollama) | `endpoint` (default `http://localhost:11434`), `default_model` (`llama3.3:70b`), `keep_alive` (`5m`) | `llama3.3:70b`, `llama3.3:8b`, `codellama:34b` | `max_tokens` up to 4000 |
| `OpenRouterProvider` | `endpoint`, `api_key`, `tier_mapping` | tier-mapped workers and explicitly named OpenRouter models | `max_tokens` up to 8000 |
| `GeminiProvider` | `api_key` (required; the constructor raises `ValueError` without it), `default_model` (`gemini-2.5-flash`) | `gemini-2.5-flash`, `gemini-pro`, `gemini-pro-vision`, `gemini-ultra` | per-model limits from `model_specs` (`gemini-2.5-flash`: 1,000,000 context / 65,536 `max_tokens`; legacy models: 100,000 / 8,000) |

Behaviour specific to each provider:

- `LlamaProvider` lists the models Ollama has (`/api/tags`) before a request and pulls a missing model through `/api/pull`.
- `OpenRouterProvider` picks the model from `request.metadata["tier"]` through `tier_mapping` when no model name is given, and falls back to the `balanced` tier. Plan-backed calls always name a model.
- `DeepSeekProvider` and `LlamaProvider` return `Unsupported model: ...` for a model outside their tables. OpenRouter accepts an explicit model slug. A governed call requires a published price for that slug.
- `GeminiProvider` starts with an empty `supported_models` list and populates it on the first `generate` call through `ensure_configuration_loaded()` (`BaseProvider.load_configuration`), loading enabled Gemini models from `ModelConfigManager` when attached or falling back to its legacy `model_specs` table (`gemini-2.5-flash`, `gemini-pro`, `gemini-pro-vision`, `gemini-ultra`). Because `ModelRouter` constructs providers from `provider_config` alone without passing a `ModelConfigManager` (`model_router.py:113`), plan-backed routes validate Gemini model names against that legacy `model_specs` list rather than the startup YAML catalogue. When `GeminiService` is available it delegates generation there with `record_metrics=False` (so responses that reach `_postprocess_response` are recorded once, while validation rejections, unsupported-model rejections and SDK exceptions return `_create_error_response` without recording metrics) and passes a `GeminiGenerationOptions` carrying the validated requested `model_name`, `max_output_tokens` (capped to the model's `max_output_tokens`), `temperature`, `top_p` and `top_k`.
- `DeepSeekProvider`, `LlamaProvider`, `OpenRouterProvider` and `GeminiProvider` load their model tables on the first request. Because `ModelRouter` instantiates providers with `provider_config` only (no `ModelConfigManager`), they use the legacy tables in each class, which hold the context windows and per-1k-token costs used for cost estimates. Separately, application startup loads `configs/models/base.yaml` merged with `configs/models/{ENVIRONMENT}.yaml` through `ConfigurationIntegrationService` and `ModelConfigManager` with zero provider network calls, pinning a SHA-256 `catalog_hash` onto `MASRouter` and supporting atomic runtime reloads via `MASRouter.reload_configuration(...)`.

## How a worker picks a provider

`LLMWorkerAgentBase._select_generation_route` decides per call:

1. **Plan-backed task.** When `task.input_data["provider_model_policy"]` is present (attached by `ExecutionPlanTopologyExecutor` for a compiled execution plan), `_build_plan_route` builds a `ModelRouter` containing only the plan's primary provider. Its configuration is `settings.get_ai_brain_config()["providers"][<provider>]` with `enabled` forced to true, with `enable_fallback=False`. The routing decision names the primary provider and model and lists no fallbacks. A failed response or an exception raises `PlanProviderUnavailableError`; the worker never substitutes another provider.
2. **Multi-provider route.** Otherwise `_build_legacy_openrouter_route` applies.

   > **Off by default.** With `MULTI_PROVIDER_ROUTING_ENABLED=true`, non-plan worker calls go to a `ModelRouter` that holds an OpenRouter provider, with models picked by tier. It also needs `OPENROUTER_API_KEY`; `OPENROUTER_ENDPOINT` and `OPENROUTER_TIER_MAPPING` set the URL and the tier map.

   When the route returns a failed response or raises, an ungoverned worker with the default generation policy can fall back to `GeminiService`.
3. **Default.** With no policy and the flag off, the worker calls `GeminiService` directly (`_generate_with_gemini`, or `generate_structured_content` for structured output).

Request defaults on the router routes are `max_tokens=2000` and `temperature=0.7` for text, and `max_tokens=4000` for structured output with `response_format` set to a JSON object in the request metadata. The request metadata carries the tier from `_determine_tier`. When the task context carries a budget ledger, each routed call reserves its estimated tokens and cost before the provider is contacted and settles afterwards; a call the budget cannot hold raises `BudgetExceededError` first.

### Generation policy

Workers use temperature 0.7 and top-p 0.9 by default. A worker's `generation_policy` applies to text, structured output and the truncation retry. A task can supply a `GenerationOverride` under `GENERATION_OVERRIDE_CONTEXT_KEY` to set a seed, request cache bypass or require strict generation.

OpenRouter sends a configured seed and sets `provider.require_parameters` for strict requests. The router checks the provider before dispatch for both generation and streaming. Generation can try a supporting fallback. An unsupported stream raises `GenerationPolicyUnsupportedError` before its first chunk. Refused plan-backed calls fail with `PlanProviderUnavailableError`. A strict worker raises `GenerationPolicyUnsupportedError` if its legacy route would fall back to Gemini. When every candidate is refused before dispatch, the ledger and journal settle the reservation at zero.

The judge policy requests low reasoning effort, a 3,200-token cap and usage details. It omits temperature and top-p. Explicit OpenRouter routes can reserve calls to `openai/gpt-5.4-mini` and `x-ai/grok-4.3` using `MODEL_PRICING`. General model selection excludes both judge IDs regardless of case, routing suffix or OpenRouter prefix. An OpenRouter tier mapped to either judge uses the default worker model, `anthropic/claude-sonnet-4.6`. A reload requires at least one enabled worker on an enabled provider. A judge-only reload preserves the active catalog and its hash.

OpenRouter returns the served model, generation ID and available usage details in response metadata. The terminal generation record stores the ID’s SHA-256 digest in `generation_id_sha256`. Settlement uses the published model rate and reported tokens. The provider's own cost is available as `provider_cost_usd`. A strict call with a generation ID looks up the upstream provider and cache source at the generation endpoint, with one retry after 0.5 seconds. An explicit null cache source means a cache miss. Missing evidence leaves the cache state unknown. The request's cache-bypass flag records intent.

### Slug validation

`OpenRouterProvider.load_configuration`, which runs on the first request or health probe, calls `validate_model_slugs` when an API key and HTTP client exist and the provider config key `validate_slugs_on_startup` is true. That key defaults to true (no environment variable or `Settings` field sets it), so validation runs by default. Validation fetches the model catalog from the models endpoint derived from `endpoint` and compares each `tier_mapping` slug. A network error is logged and does not stop the provider. Stale slugs are logged at error level and reported in the health status metadata, which degrades `api_status`.

## Redaction and cost signals

- **Redaction.** `redact_pii` (`src/core/pii_redactor.py`) replaces e-mail addresses, phone numbers, US social security numbers and card-like digit runs with placeholders. Prompts and responses are not redacted on any provider call.
- **Content-free provider errors.** Provider HTTP errors and escaping provider exceptions (`ProviderHttpError` and `sanitize_provider_error` in `src/ai_brain/providers/base_provider.py`, applied across `DeepSeekProvider`, `OpenRouterProvider`, `GeminiProvider`, `LlamaProvider`, `GeminiService`, `ModelRouter` health history, `LLMWorkerAgentBase`, and `DirectExecutionService` retry/terminal events) report only the HTTP status code and safe error type/code tokens, never provider response bodies or raw error messages.
- **Metrics.** Every provider's `_postprocess_response` calls `record_llm_call`, which updates the Prometheus metrics `llm_call_duration_seconds`, `llm_tokens_total` and `llm_cost_usd_total` and logs `llm_call_completed`. Direct `GeminiService` calls also call `record_llm_call` by default (`record_metrics=True`), recording tokens and latency with `cost_usd=0.0`; `GeminiProvider` passes `record_metrics=False`, so responses that reach `_postprocess_response` (including a `success=False` fallback response when `gemini_service` is unset) are recorded once while validation rejections, unsupported-model rejections and SDK exceptions return `_create_error_response` without calling `record_llm_call`. Per-request cost drift (`llm_request_cost_drift_ratio`, `llm_cost_drift_events_total`) is computed from the same call records.
- **Langfuse.** When `LANGFUSE_ENABLED=true`, `invoke_model` opens one `model_call` generation per real attempt when its context carries a `trace_parent` (metadata and usage only; see [model invocation contract](16-model-invocation-contract.md)). For durable research runs, `DirectExecutionService._invocation_context_entry` sets `trace_parent` to `run_trace_id(run_id)`, grouping every governed model call of a run under one trace id; in-memory runs have no journal and stay untraced.

See [security, audit and observability](12-security-audit-observability.md) for the metrics endpoint and the middleware that records cost drift.

## Source map

- `src/services/gemini_service.py`: `GeminiService` generation and structured output
- `src/services/gemini_config.py`: `GeminiConfig` defaults and `from_env`
- `src/services/gemini_limiter.py`: `RateLimiter` token bucket
- `src/services/parsers/`: JSON response parser (`json_parser.py`)
- `src/services/prompts/`: prompt builders used by agents
- `src/ai_brain/providers/base_provider.py`: `BaseProvider`, request, response and health types
- `src/ai_brain/providers/model_router.py`: `ModelRouter`, provider registry, health caching
- `src/ai_brain/providers/gemini_provider.py`, `deepseek_provider.py`, `llama_provider.py`, `openrouter_provider.py`: provider implementations
- `src/api/services/component_catalog.py`: provider class registration
- `src/core/kernel/component_keys.py`: `PROVIDER_KEYS`
- `src/agents/llm_worker_base.py`: route selection and budget-metered generation
- `src/core/pii_redactor.py`: `redact_pii`
- `src/core/observability.py`: `record_llm_call` and LLM metrics
- `src/core/tracing.py`: Langfuse client, `run_trace_id`, `start_model_attempt` and `end_model_attempt`
