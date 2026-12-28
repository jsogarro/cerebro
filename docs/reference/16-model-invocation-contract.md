# Model invocation and journal contract

Every governed external model call passes through `invoke_model` in `src/services/model_invocation.py`. This page is the contract an owner (a research run, an evaluation job or a document job) satisfies to make governed calls. In production, two `JournalOwner` implementations exist: `DirectExecutionService` (`src/api/services/direct_execution_service.py`) implements the research-run owner whenever a durable `session_factory` is configured (`_model_call_journal` constructs `ModelCallReservationRepository` with `ResearchRunJournalOwner` in `src/repositories/run_lifecycle_repository.py` and `COST_DAILY_BUDGET_LIMIT`, `_invocation_context_entry` places a `ModelInvocationContext` carrying the ledger, journal, ownership guard, fencing token, attempt id, `MODEL_ROUTER_MAX_RETRIES` and `trace_parent=run_trace_id(run_id)` into the plan task context, `ExecutionPlanTopologyExecutor._invocation_context` folds in the plan deadline, and both cancellation and `reconcile_expired_runs` settle open rows via `journal.reconcile_owner`; in memory-only mode with no `session_factory`, calls are governed by the ledger and deadline only), and document critique and revision jobs use `DocumentJobJournalOwner` (`src/repositories/document_job_journal.py`, `owner_kind="document_job"`, `owner_id` `critique:<id>` or `revision:<id>`). `GeminiReviewModel` (`src/agents/critique/model.py`) refuses to send unless a governor is bound; the critique and revision routes bind it through `make_document_job_governor` (`src/services/critique_service.py`) after inserting the job row, and `run_job` reconciles open rows for the job it started on exit. Stand-alone evaluators in the default registry make no model call (`tests/test_evaluation_no_model_calls.py::test_standalone_evaluators_make_zero_transport_calls`); the evaluation pilot launches ordinary research runs whose calls are journalled under `research_run`, so no `evaluation_job` owner is wired.

## The context an owner supplies

`ModelInvocationContext` is a frozen dataclass. An owner puts it in `AgentTask.context` under `MODEL_INVOCATION_CONTEXT_KEY`; `ExecutionPlanTopologyExecutor` copies it to every worker task after folding in the plan deadline. A task with only a `BudgetLedger` under `BUDGET_LEDGER_CONTEXT_KEY` gets `ModelInvocationContext.for_ledger`. A task with neither makes ungoverned calls: typed result, no reservation, no journal row.

| Field | Meaning |
|---|---|
| `ledger` | The owner's `BudgetLedger`; in-process admission and the source of the run's `usage`. |
| `journal` | A `CallJournal` (`ModelCallReservationRepository` satisfies it); durable reserve, marker and settle. |
| `remaining_seconds` | Seconds left before the owner's deadline, or `None`. At zero or below, no call starts. Otherwise it bounds the provider request timeout. |
| `guard` | Raises when the owner is cancelled or lost its lease. Checked before the reservation and again before the dispatch marker. |
| `fencing_token` | Opaque; checked against the live owner's fencing token on `reserve` and `mark_may_have_sent`, recorded on the reservation row, and matched against that row's stored token (while `settlement_state` is `open`) on settlement. |
| `attempt_ref` | Opaque owning attempt, trigger or worker reference recorded on the row. |
| `max_attempts` | Attempts per call; default 1. A retry follows only an `UnbilledTransportError`, and each attempt has its own reservation and row. |
| `trace_parent` | A Langfuse trace id, or `None`. |
| `observer` | Optional run-scoped `GenerationObserver` shared across workflow attempts. |
| `workflow_attempt` | Workflow attempt assigned to a worker when its owner creates the context. |

A job-scoped owner builds its own context and `JournalOwner` and never reuses a research run's deadline or ledger. Document jobs (`DocumentJobJournalOwner`, `owner_id` `critique:<id>` or `revision:<id>`) pass a journal-only `ModelInvocationContext` (no `BudgetLedger`, no `trace_parent`), derive per-job token and cost ceilings from `reserved_units` and the job type's call bound, and enforce their deadline and deletion fence outside `invoke_model`.

## Order of one attempt

1. `price` is required whenever a ledger or journal is present; an unpriced route raises `BudgetExceededError` before anything is reserved. A zero-price fixture route is a `CallPrice(fixture=True)`.
2. `guard()` and the deadline are checked. A cancelled or expired owner reserves and sends nothing.
3. The ledger reserves tokens and cost; `journal.reserve` commits the row (`dispatch_state=reserved`).
4. `guard()` and the deadline are checked again; `journal.mark_may_have_sent` commits the dispatch marker. A failure at 3 or 4 releases the hold (`release_unsent` after a committed reservation) and sends nothing.
5. The provider call runs, and a provider span opens when `trace_parent` is set.
6. The response is normalised. Only a complete, non-empty response is `CallStatus.COMPLETE`.
7. Settlement runs under `asyncio.shield`, so a cancellation cannot interrupt it:
   - reported usage with a cost: `settle_known` and the ledger records the reported amounts;
   - an error, a cancellation, or missing usage: `settle_unknown` and the ledger keeps the full reservation and fails closed on cost for every later call of the run;
   - `UnbilledTransportError`: zero charge, settled as known zero.

Journal write failures after the call (`SQLAlchemyError`, `OSError`) are logged and swallowed, because the provider has been paid; the open row is later settled unknown by reconciliation. Any other exception from the journal propagates.

## Journal states

`model_call_reservations` rows move `dispatch_state` `reserved` → `may_have_sent` and `settlement_state` `open` → exactly one of `settled_known`, `settled_unknown`, `released_unsent`. A second settlement of a closed row changes nothing and returns `False`.

`ModelCallReservationRepository` is constructed with a session factory, an organization id and a `JournalOwner` whose `kind` is `research_run`, `evaluation_job` or `document_job`. `JournalOwner.lock` must select the owner row `FOR UPDATE` within the organization and return its `OwnerBudget` (ceilings, fencing token, liveness), raising `OwnerLostError` when the owner is missing. `reserve` and `mark_may_have_sent` serialize on that lock and check that the owner is live and that any supplied `fencing_token` matches the owner's current fencing token (raising `OwnerLostError` otherwise). Settlement (`settle_known`, `settle_unknown`, `release_unsent`) does not lock or check the live owner row; instead it conditionally updates the reservation row only when `settlement_state` is `open` and the row's stored `fencing_token` matches the caller's token (returning `False` otherwise). `reconcile_owner` locks the owner row without checking a fencing token and closes every still-open row for that owner, so a stale owner's later settlement finds the row closed and changes nothing.

`reconcile_owner` closes every open row of an interrupted owner: unmarked rows release as not sent, marked rows settle unknown and keep their reservation as an uncertain bound. It is idempotent. Uncertain spend is reported separately from known spend (`JournalTotals`) and is never recorded as provider-billed cost.

## Telemetry

For routed research calls and direct Gemini text and structured calls, the observer
records the assembled prompt’s SHA-256, strictness, cache bypass, sampling
parameters, reasoning effort and requested model. The seed comes from the provider
payload and is null when omitted. OpenRouter rejects seeds outside the integer
range from 0 through 2³¹ − 1 before dispatch. Recording shares the cancellation
shield with settlement and uses the journal’s `call_id`. Missing or malformed optional
metadata stays null. The terminal record stores the lowercase SHA-256 hex digest
of the provider generation ID’s UTF-8 bytes in `generation_id_sha256`. A missing,
empty or invalid ID yields null. `model_requested` and `model_observed` each
keep a model name in plaintext only if it appears in `MODEL_PRICING`.
`upstream_provider` keeps a registered provider identifier. For any other valid
identifier, the field contains `sha256:` followed by the lowercase
SHA-256 hex digest of its UTF-8 bytes. Absent or malformed identifiers yield null.
An unrecognized finish-reason token is recorded as `unknown`.
Calls that raise or are refused before dispatch produce no generation record.
Legacy structured retries reuse the first request’s primary route.
Governed structured Gemini calls require a complete result before schema parsing.

The terminal event’s optional `generation` object holds the final workflow
`attempt` (starting at 1), `records` and `truncated`. Each record carries its
worker’s assigned workflow attempt, including calls that start after a retry.
The observer retains the first 200 records across retries and
sets `truncated` on overflow. Prompt and response text are excluded. Token counts
and cost remain in the usage and journal data. Observer failures preserve the call
and workflow outcomes. If generation payload export fails, the terminal event omits
`generation`.

For durable research runs, `DirectExecutionService._invocation_context_entry` sets `trace_parent` with `run_trace_id(run_id)` (the first 32 hex characters of the SHA-256 of the run id when `LANGFUSE_ENABLED=true`, else `None`); in-memory runs have no journal and leave `trace_parent` as `None`. With a `trace_parent` and a Langfuse client, each real attempt opens one `model_call` generation observation under that trace and ends it on every exit, including cancellation. The observation carries the call id, attempt number, estimated tokens, outcome, provider, model, finish reason, usage certainty, request id and, when reported, token usage and cost. It never carries prompts, response text or provider error text. A missing parent, a disabled client or a failing backend (an HTTP, OS, value, attribute or runtime error from the span call) yields no span and changes no result, usage or journal write; any other exception from a span call propagates. See [security, audit and observability](12-security-audit-observability.md#tracing).

## Independent evaluation trials

For each trial, build a fresh authority with `build_trial_authority` and an
OpenRouter model route. Pass the authority reference and
`execution_policy=independent_trial_policy(run_key, trial_index)` to the
in-process research kernel. The policy requires a strict, seeded worker call,
disables adaptive and memory routing, and refuses a run when memory-informed
routing is enabled. Durable plan workers have no agent result cache. The
kernel rejects fixture mode before admission. The direct service accepts a
fixture policy together with an explicit fixture result.

`trial_record_from_payload` reads the final attempt in the `run.succeeded`
event. The workflow and observer must agree on the succeeding attempt. The
router decision must confirm that both adaptive and memory routing were disabled.
The ledger counts each dispatch before the provider call and discounts it on
`UnbilledTransportError` or `UsageCertainty.UNSENT`. Ambiguous dispatches stay
counted. The succeeding attempt must have one distinct record per counted
dispatch and explicit confirmation that the observer retained its full evidence.
Each call must be strict and report the
derived seed, a known upstream cache state and a consistent sampling temperature.
The trial record contains the trial index, attempt number, call count, observed
temperature, seed sent, and the pin and output SHA-256 digests supplied by the
caller. Its `cache_bypassed` flag is true only when every call requested bypass
and reported a cache miss. Older events missing verification evidence are refused.

## Source map

- `src/services/model_invocation.py`: the wrapper, `ModelInvocationContext`, `ModelCallResult`
- `src/repositories/model_call_reservation_repository.py`, `src/models/db/model_call_reservation.py`: the journal
- `src/repositories/document_job_journal.py`, `src/services/critique_service.py`, `src/agents/critique/model.py`: document-job journal owner, pinned pricing table, reply adapter, and governor
- `src/ai_brain/integration/execution_plan_topology.py`: folds the plan deadline into each worker's context
- `src/core/tracing.py`: `run_trace_id`, `start_model_attempt`, `end_model_attempt`
- Tests: `tests/test_provider_invocation_contract.py`, `tests/test_model_invocation_telemetry.py`, `tests/test_document_job_journal.py`, `tests/test_evaluation_no_model_calls.py`, `tests/integration/test_model_call_crash_accounting.py`, `tests/integration/test_document_job_journal.py`
