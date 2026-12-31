# Cerebro

**Cerebro is in alpha and under active development.**

Start with an evidence-backed literature review. A run searches academic
sources and saves findings with their references. With opt-in v2 reports,
you can reopen a run and inspect the passages cited by each finding.
See [Reports](docs/reference/11-reports.md) for setup and export options.

> An open-source workbench for building, running and evaluating
> source-grounded AI research workflows.

Cerebro turns a research objective into an explicit execution run, routes the
work to specialized agents, checks the result and records the operational
signals that show how the workflow behaved. The aim is a multi-agent research
system you can inspect and test.

Finance, academic research, analytics and content are implemented as agent
domains. Finance is a bundled example of domain specialization; see
[Scope](#scope) for what Cerebro is not.

## Project Status

Each reference page marks features as Active, Off by default or Not wired; the
[documentation index](docs/README.md) is the entry point.

| Area | Current state |
| --- | --- |
| Multi-agent execution | Plan-based. MASR (the Multi-Agent System Router) proposes a routing, a stored execution authority binds it and workers run per the compiled plan ([research execution](docs/reference/05-research-execution.md)) |
| Verification | The verification gate runs in supervisor execution (the supervisor API and the TalkHier and coordination services; TalkHier is the structured, multi-round message protocol supervisors use to talk to their workers), and on the query path for a compiled plan whose `evaluator_requirements` declares `verification_loop`; the shipped production catalogue has no such entry ([research execution](docs/reference/05-research-execution.md), [agents and supervisors](docs/reference/07-agents-and-supervisors.md)) |
| Multi-domain queries | Plan execution runs multi-domain `HIERARCHICAL` and `PARALLEL` topologies (while `DEBATE` is single-domain only) when a compiled plan declares them; the shipped production catalogue contains only the single-domain `research.single-worker` entry ([research execution](docs/reference/05-research-execution.md)) |
| Provider routing | `GeminiService` is the default client for calls outside a compiled plan. Plan-backed routes dispatch through `ModelRouter` to the provider named by the plan (`deepseek`, `llama`, `openrouter` or `gemini`). The multi-provider OpenRouter route is off by default ([LLM providers](docs/reference/10-llm-providers.md)) |
| API and CLI | Mounted under `/api/v1`; every route except an explicit public allowlist requires a bearer token ([HTTP API](docs/reference/03-http-api.md)) |
| Evidence model | Claim-support records are written per material claim of a final report (questions and short fragments are excluded, so a report can have none), initially recorded as unsupported with reason `not_attempted`; configuring `CLAIM_SUPPORT_FIXTURE_MANIFEST` and its SHA-256 (with `EVALUATION_DISPATCH_ENABLED` at its default `true`) causes `ClaimSupportEvaluationService` to append a second containment pass. Search evidence and source snapshots are recorded when the MCP tool path, on by default, returns records that carry both text and a source URI; the literature worker also snapshots arXiv PDF full text (up to `SOURCE_FETCH_MAX_PER_RUN` per run, stored as evidence and never sent to a model), and `citation.resolve_doi` resolves DOIs against Crossref through the tool boundary with durable evidence recording (confirming only that a DOI names a work with that title) ([tool boundary and evidence](docs/reference/09-tool-boundary-and-evidence.md)) |
| Durable runs | Each execution is a database run with an append-only event log, replayable over SSE and WebSocket ([durable runs and events](docs/reference/08-durable-runs-and-events.md)) |
| Fixture-backed execution | `DirectExecutionService.start_research_execution` exposes a fixture-mode test seam with no HTTP entry point (`WorkflowLaunchService` rejects `fixture_mode` and `fixture_result` in launch-request inputs, while its internal Python API can forward `fixture_result`). The self-contained fixture workbench script is `scripts/run_fixture_workbench.sh` (it unsets provider keys, though registration still checks the password-breach service by default because `CHECK_PASSWORD_BREACHES` defaults to `true`; [research execution](docs/reference/05-research-execution.md#fixture-mode)) |
| Visual workbench | The workflow, run, run-detail, research projects, agents, memory and cost pages call mounted routes; the agents page has no logs panel ([CLI and web clients](docs/reference/13-cli-and-web-clients.md)) |

## Why Cerebro

Cerebro is built around making the research process inspectable. A query
becomes an explicit workflow plan, not an opaque chat response. Task delegation,
status, latency and cost are visible. Evidence and provenance attach to claims
and artifacts, verification is bounded and its outcomes can be inspected, and
evaluation cases make changes in quality measurable.

## Current Capabilities

### Runtime

- MASR routing analyzes a query and selects a domain, collaboration mode,
  routing strategy and execution path.
- Domain supervisors for Research, Content, Analytics and Finance coordinate
  workers. The supervisor API serves Research, Content, Analytics, Service and
  General, not Finance.
- Verification applies a PASS/REVISE quality gate to supervisor results.
- Plan execution keeps the primary path in process:
  `API -> DirectExecutionService -> MASR proposal -> ExecutionPlan -> workers`.

### Engineering Surface

- FastAPI endpoints for routed queries, direct agent execution, routing
  inspection, research projects, reports and WebSocket updates.
- A Click/Rich CLI for health checks, routed queries, routing estimates, direct
  agent calls, chains and research-project operations.
- Optional Langfuse tracing, Prometheus metrics, structured logging, PostgreSQL,
  and Redis integration.
- Docker Compose and Kubernetes assets for local and deployed environments.

### Included Domains

| Domain | Workers | Intended role |
| --- | --- | --- |
| Research | literature review, comparative analysis, methodology, synthesis, citation | General research decomposition and synthesis |
| Analytics | data analysis, statistical modeling, insight synthesis | Analysis of user-provided data and context |
| Content | planning, drafting, editing, optimization | Structured content production |
| Finance | financial analysis, valuation, risk assessment | Example specialization over user-provided figures and assumptions |

The Finance domain does not retrieve live market data, filings, news or
transcripts. Its deterministic calculator handles a small set of financial
math operations; LLM workers provide narrative analysis.

## Quick Start

### Prerequisites

- Python 3.11+
- Node.js 20.19+ (in 20.x) or 22.12+ (`^20.19.0 || >=22.12.0`, required by Vite) and `npm`
- Docker and Docker Compose (`docker compose`)
- `uv`, or a standard Python virtual environment

### Install

```bash
git clone https://github.com/jsogarro/cerebro.git
cd cerebro
uv venv && . .venv/bin/activate
uv pip install -e ".[dev]"
npm --prefix cerebro/web ci
(cd cerebro/web && npx playwright install chromium)
```

If `uv` is unavailable:

```bash
./scripts/setup-python-env.sh
. .venv/bin/activate
```

Create local configuration:

```bash
cp .env.example .env
cp .env.cli.example .env.cli
```

Python processes load optional dotenv values with this precedence:
an already-exported process variable, then `~/.env`, then the repository
`.env`, then the application default. Exported empty values are preserved.
Dotenv files are parsed as data and are not shell-sourced. Keep them
uncommitted and restrict secret-bearing files (for example,
`chmod 600 ~/.env .env`).

### Verify Offline

Run the self-contained fixture workbench before configuring any live provider.
It unsets provider keys, sets `CEREBRO_DISABLE_DOTENV=true`,
`CHECK_PASSWORD_BREACHES=false` and `FIXTURE_BLOCK_OUTBOUND=1`, starts
disposable isolated PostgreSQL and Redis containers, applies roles and Alembic
migrations, and runs both the legacy manifest-backed journey and the opt-in `v2`
no-manifest cold-reopen journey serially (`--workers=1`) with zero external
requests or charges:

```bash
FIXTURE_PROFILE=all bash scripts/run_fixture_workbench.sh
```

Run one profile at a time with `FIXTURE_PROFILE=legacy` or
`FIXTURE_PROFILE=no-manifest`:

```bash
FIXTURE_PROFILE=legacy bash scripts/run_fixture_workbench.sh
FIXTURE_PROFILE=no-manifest bash scripts/run_fixture_workbench.sh
```

Run the offline browser contract and accessibility suites serially
(`--workers=1`) without Docker:

```bash
npm --prefix cerebro/web run test:e2e:contract -- --workers=1
npm --prefix cerebro/web run test:e2e -- \
  tests/e2e/workflows.spec.ts \
  tests/e2e/runs.spec.ts \
  tests/e2e/run-detail.spec.ts \
  tests/e2e/workbench-contracts.spec.ts \
  tests/e2e/a11y-axe.spec.ts \
  --workers=1
```

Run Playwright profiles and browser suites one at a time with `--workers=1`
because global setup writes origin-scoped auth state to
`cerebro/web/test-results/.auth/signed-in.json`. Fixture timings measure
deterministic local test adapters, not live provider latency or answer quality.

### Configure Providers, Cost Limits and Opt-In v2 Reports

#### Provider Configuration

The production workflow catalog (`GET /api/v1/workflows`) exposes
`research.single-worker` (version `1`), whose allowed provider is
`RESEARCH_WORKFLOW_PROVIDER` (`deepseek` by default; `gemini` and `llama` are
the other routable catalog providers). Live admission checks
`configured_providers()` before dispatch:

- `deepseek` (default): set `DEEPSEEK_ENABLED=true` (default `false`) and
  `DEEPSEEK_API_KEY`.
- `gemini`: set `RESEARCH_WORKFLOW_PROVIDER=gemini` and `GEMINI_API_KEY`
  (`GEMINI_ENABLED` defaults to `true`).
- `llama`: set `RESEARCH_WORKFLOW_PROVIDER=llama` and `LLAMA_ENABLED=true`
  (with Ollama at `LLAMA_ENDPOINT`, default `http://localhost:11434`).

When the selected provider is unconfigured, `GET /api/v1/workflows` marks the
workflow `unconfigured` (`PROVIDER_NOT_CONFIGURED`), the workbench blocks
submission, and API launch requests fail closed (`503`
`PROVIDER_NOT_CONFIGURED`) with zero model calls. Readiness reflects server
settings without probing remote endpoints (`probed: false`), and plan-backed
workers never fall back to another provider. `GEMINI_API_KEY` also enables
direct `GeminiService` calls outside compiled plans.

#### Charging and Cost Accounting

Live runs execute against the configured provider and incur real provider
charges (`dry_run: true` is refused with `422` `DRY_RUN_UNAVAILABLE`).
`research.single-worker` sets a `1.00` USD catalog ceiling (`50,000` tokens,
`10` tool invocations, `120` s task timeout) that a request can narrow via
`budget.max_cost_usd` but never widen, alongside organization caps
(`COST_DAILY_BUDGET_LIMIT`, default `100.0` USD per UTC day;
`RUN_MAX_CONCURRENT_PER_ORG`, default `5`; `RUN_MAX_DAILY_PER_ORG`, default
`100`). Unaffordable initial budgets (`422` `BUDGET_EXCEEDED`) and exhausted
daily caps (`429` `DAILY_SPEND_CAP_EXCEEDED`) make zero model calls.

Each governed call reserves tokens and estimated USD from `MODEL_PRICING` before
dispatch and settles afterward. `MODEL_ROUTER_MAX_RETRIES` caps total attempts
per call including the initial attempt (default `1`, no retry); each retry after
an unbilled transport error takes a separate reservation. Actual provider
billing can still exceed the preflight limit if a provider bills tokens outside
the published rate or output-token ceiling (see
[live Gemini smoke](docs/live-smoke.md)) or if active calls span a UTC day
boundary. `GET /api/v1/runs/{run_id}` reports a lifetime per-run `cost_summary`
(`known`, `pending`, `unknown` or `absent`) and never substitutes organization
daily totals (`GET /api/v1/costs`).

#### Opt-In v2 Reports and Unavailable Evidence

Report version `v1` is the default (`RESEARCH_REPORT_V2_ENABLED=false`). Set
`RESEARCH_REPORT_V2_ENABLED=true` before admitting a run to opt
`research.single-worker` (`literature_review` without edges or a supervisor)
into `v2` reports, pinning `research_report_version` and the `v2` prompt digest
in the run snapshot at admission.

In **Runs** (`/app/runs/:id`), **Inspect citation** resolves each finding's
opaque `citation_handle` on demand
(`GET /api/v1/runs/{run_id}/evidence/{evidence_id}/excerpt`) with zero model
calls on reopen. Resolving a passage verifies its stored snapshot digest; it
does not prove a claim is supported. Claims remain `not_attempted` (unassessed)
unless an evaluator runs, so review each cited passage manually.

Ambiguous bare source references remain visible on the finding as unresolved
with zero excerpt requests. If a source snapshot or upload is missing, expired
or purged, if `SOURCE_SNAPSHOT_DIR` is not persisted across restarts, or if
digest or version-marker verification fails, the report or excerpt returns
`unavailable` with no passage text. Open browser excerpts are not cached and
clear after 30 seconds (or immediately on close, navigation, account change or
observed purge). See [Reports](docs/reference/11-reports.md).

#### Rollback

Stop new `v2` launches, let active runs and queued outbox evaluations drain, set
`RESEARCH_REPORT_V2_ENABLED=false` and restart the API while retaining
PostgreSQL storage and `SOURCE_SNAPSHOT_DIR`. Keep the `v2`-capable reader
deployed: `RESEARCH_REPORT_V2_ENABLED` gates new admissions and writes only, so
existing `v2` and legacy `v1` runs remain reopenable from **Runs** with zero
model calls while new admissions use `v1`. Never deploy a `v1`-only reader over
stored `v2` history.

### Run

Start the Compose stack:

```bash
./scripts/compose.sh up -d
```

The wrapper passes the project `.env` and then `~/.env` to Docker Compose with
absolute paths; exported shell variables remain highest priority. Plain
`docker compose` remains supported, though it does not load `~/.env`
automatically. MASR routing runs in-process in the `api` container (`127.0.0.1:8000`),
and `nginx` serves the workbench and proxies `/api` and `/ws` at
`http://localhost` (do not open port `3000` directly, as the static `web`
container has no `/api` proxy).

`docker-compose.yml` forwards `GEMINI_API_KEY`, `DEEPSEEK_API_KEY`,
`OPENROUTER_API_KEY` and `RESEARCH_WORKFLOW_PROVIDER` into `api`. Settings
omitted from `api.environment` in `docker-compose.yml` (such as
`DEEPSEEK_ENABLED`, `LLAMA_ENABLED`, `RESEARCH_REPORT_V2_ENABLED`,
`CHECK_PASSWORD_BREACHES` and `COST_DAILY_BUDGET_LIMIT`) use their `Settings`
defaults inside the container unless passed via a local Compose override file,
or run the API and Vite dev server directly on the host against PostgreSQL
(`DATABASE_URL` and `MAINTENANCE_DATABASE_URL` required; see
[development setup](docs/development-setup-guide.md) and
[configuration](docs/reference/02-configuration.md)):

```bash
uvicorn src.api.main:app --host 127.0.0.1 --port 8000
npm --prefix cerebro/web run dev
```

Adaptive Thompson routing is off by default. The scripts that evaluate it and
produce a promotion report are described in the
[testing guide](docs/testing-guide.md#adaptive-routing-evaluation).

Check health:

```bash
research-cli health
```

Run the repository smoke test:

```bash
./scripts/smoke_test.sh
```

The script boots a disposable SQLite API in `tmux`, mints a bearer token for its
project checks, and currently fails its final `POST /api/v1/query/research`
check with `400` (`IDEMPOTENCY_KEY_REQUIRED`) because it omits
`Idempotency-Key` and `authority_reference`
([development setup](docs/development-setup-guide.md#smoke-tests)).

### Register, Sign In and Launch a Run

The workbench provides `/login` and has no browser registration form. Bootstrap
a local account once through `POST /api/v1/auth/register` (passwords require at
least 12 characters with uppercase, lowercase, digit and special characters; set
`CHECK_PASSWORD_BREACHES=false` on the API when registering offline without
internet access):

```bash
curl -fsS -X POST "http://localhost:8000/api/v1/auth/register" \
  -H "Content-Type: application/json" \
  -d '{
    "email": "<email>",
    "username": "<username>",
    "password": "<strong-passphrase>",
    "confirm_password": "<strong-passphrase>",
    "accept_terms": true
  }'
```

Registration provisions a tenant `organization_id` on the account. Sign in
through the browser at `http://localhost/login` (Compose `nginx`) or
`http://localhost:5173/login` (Vite dev server), entering your 6-digit
authenticator or recovery code if MFA is enrolled, and use **Workflows**
(`/app/workflows`) as the primary launch route. In non-production setups without
persistent files at `JWT_PRIVATE_KEY_PATH` and `JWT_PUBLIC_KEY_PATH`, restarting
the API rotates its ephemeral signing key and requires signing in again.

To obtain a bearer token for API and CLI calls:

```bash
TOKEN=$(curl -fsS -X POST "http://localhost:8000/api/v1/auth/login" \
  -H "Content-Type: application/json" \
  -d '{"email": "<email>", "password": "<strong-passphrase>"}' \
  | python3 -c 'import json, sys; print(json.load(sys.stdin)["tokens"]["access_token"])')
export RESEARCH_AUTH_TOKEN="$TOKEN"
```

Before launching, confirm the active provider, `budget.max_cost_usd` limit and
`COST_DAILY_BUDGET_LIMIT`: submitting a run from **Workflows**
(`/app/workflows`), `POST /api/v1/runs` or `POST /api/v1/query/*` executes live
calls against the configured provider and incurs real provider charges. Launch
the catalog workflow over HTTP (`Idempotency-Key` is required) and inspect the
run:

```bash
curl -fsS -X POST "http://localhost:8000/api/v1/runs" \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -H "Idempotency-Key: $(python3 -c 'import uuid; print(uuid.uuid4())')" \
  -d '{
    "workflow_id": "research.single-worker",
    "objective": "Compare retrieval-augmented generation evaluation methods in peer-reviewed studies",
    "budget": {"max_cost_usd": "0.25"}
  }'
research-cli runs list
research-cli runs detail "<run-id>"
```

### Submit a Routed Query

```bash
export RESEARCH_AUTH_TOKEN="$TOKEN"
research-cli agents query \
  "Compare the strongest arguments for and against retrieval-augmented generation" \
  --authority-id "<authority-id>" --authority-version "<authority-version>"
```

The same request with `curl` (the CLI sends `domains` only when `-d` is passed):

```bash
curl -X POST "http://localhost:8000/api/v1/query/research" \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Compare the strongest arguments for and against retrieval-augmented generation",
    "domains": ["research"],
    "authority_reference": {"authority_id": "<authority-id>", "authority_version": "<authority-version>"}
  }'
```

The token needs an organization claim. When `authority_reference` is omitted,
`POST /api/v1/query/research` launches from the workflow catalogue and requires
an `Idempotency-Key` header (omitting the header returns `400`
`IDEMPOTENCY_KEY_REQUIRED`). When `authority_reference` is supplied as shown
above, it must name an execution authority stored for that organization:
register one directly against the database with
`research-cli authority register --file <path> --organization-id <uuid>`; an
unknown or cross-tenant reference returns `404` `EXECUTION_AUTHORITY_UNAVAILABLE`
([research execution](docs/reference/05-research-execution.md#execution-authority)).
The
[development setup guide](docs/development-setup-guide.md#get-an-access-token)
covers obtaining a token. On a new admission, the endpoint starts execution
asynchronously and returns execution metadata (a matching retry returns the
existing execution handle without scheduling new work); several response fields
are fixed or `null` on this path and are listed in the same page.

## Architecture

### Current Runtime

```mermaid
flowchart TD
    Client[API or CLI] --> Start[DirectExecutionService.start_research_execution]
    Start --> Auth[Resolve execution authority]
    Auth --> Router[MASR router: proposal only]
    Router --> Compile[ExecutionPlanCompiler]
    Compile --> Admit[Admit durable run]
    Admit --> Workers[Plan workers]
    Workers --> Done[Succeeded transition, report artifact, claim-support records]
    Admit -. events .-> Stream[SSE and WebSocket streams]
```

### Core concepts

- **Run, task and attempt**: the durable records of one execution; see
  [durable runs and events](docs/reference/08-durable-runs-and-events.md).
- **Execution plan**: the immutable plan compiled from a routing proposal and a
  stored authority; see [research execution](docs/reference/05-research-execution.md).
- **Evidence and artifact**: source snapshots, cited spans and the final report
  artifact; see [tool boundary and evidence](docs/reference/09-tool-boundary-and-evidence.md).
- **Claim support**: one record per material claim of a report; see the same page.

Related pages:

- [Documentation index](docs/README.md), which links all fifteen reference pages
- [Troubleshooting](docs/troubleshooting.md)
- [Architecture overview](docs/reference/01-architecture-overview.md)
- [Configuration](docs/reference/02-configuration.md)
- [HTTP API](docs/reference/03-http-api.md)
- [Agents and supervisors](docs/reference/07-agents-and-supervisors.md)
- [CLI and web clients](docs/reference/13-cli-and-web-clients.md)

## Repository Layout

```text
cerebro/
├── src/
│   ├── agents/            # Workers, supervisors, verification
│   ├── ai_brain/          # MASR, query analysis, provider routing
│   ├── api/               # FastAPI routes and execution services
│   ├── cli/               # Click/Rich command-line client
│   ├── core/              # Configuration and shared runtime services
│   ├── mcp/               # MCP servers and tool definitions
│   ├── models/            # API, domain, and persistence models
│   ├── repositories/      # Data access
│   └── services/          # Model, report, and supporting services
├── cerebro/web/           # React workbench scaffold
├── tests/                 # Unit, integration, E2E, and evaluation tests
├── docs/                  # Public technical documentation
├── docker/                # Container configuration
└── k8s/                   # Kubernetes manifests
```

## Development

Run targeted tests while iterating:

```bash
pytest tests/test_direct_execution_service.py -q
```

Run the standard checks:

```bash
pytest
ruff format --check src tests
ruff check src tests
mypy src
```

Before opening a pull request, check each documentation claim you changed
against the code it describes.

## Scope

Cerebro is a developer-focused open-source project. It is not:

- an investment-advice or trading system;
- an institutional financial-data product;
- a general autonomous-agent framework for arbitrary computer use;
- a production SaaS with billing and enterprise administration;
- evidence that additional agents automatically improve answer quality.

## Legacy Names

Several concrete identifiers still use the original `research-platform` naming,
including package metadata, database and deployment resources, the
`research-cli` executable, and portions of the API.

## Support

Use [GitHub Issues](https://github.com/jsogarro/cerebro/issues) for bugs and
feature proposals. Include the workflow, provider configuration, execution ID,
and relevant trace details when reporting runtime failures.
