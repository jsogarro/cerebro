# Testing

This guide covers the Python test suite under `tests/`, the live-provider evaluations under `evals/live/`, the web Playwright specs under `cerebro/web/tests/e2e/` and the CI workflows that run them. For installing the tools see the [development setup guide](development-setup-guide.md).

## Layout

| Path | Contents |
|---|---|
| `tests/test_*.py` | Flat module-level tests for the API, agents, MASR (Multi-Agent System Router) routing, supervisors, reports, authentication, WebSocket, CLI and the durable-run layers |
| `tests/unit/` | Tests grouped by package: `agents` (with `integrations`), `ai_brain` (with `experimentation`, `integration`, `router`), `api` (with `services`), `core` (with `acquisition`, `claims`, `contracts`, `kernel`, `tools`), `models/db`, `qa`, `repositories`, `services` |
| `tests/agents/` | Supervisor revision and TalkHier (supervisor messaging) provenance tests |
| `tests/architecture/` | Static ratchets: `test_module_reachability.py` and `test_settings_read_sites.py` |
| `tests/characterization/` | Baselines that pin the public query, agent, routing, MCP and CLI surfaces, including `test_public_route_manifest.py` |
| `tests/docker/` | Contract tests for `docker-compose.yml`, the Dockerfiles, the entrypoint script, `scripts/compose.sh` and `k8s/` |
| `tests/e2e/` | Python API tests against a running stack on `http://localhost:8000` |
| `tests/integration/` | Tests that need PostgreSQL and Redis containers |
| `tests/load/` | Locust file |
| `tests/regression/` | Golden-dataset regression tests |
| `tests/security/` | Authentication boundary, tenant isolation, rate limit, audit and the adversarial corpus in `security/adversarial/` |
| `tests/factories/`, `tests/fixtures/`, `tests/utils/` | Shared test data and helpers ([Factories and fixtures](#factories-and-fixtures)) |
| `evals/live/` | Live-provider evaluation suite ([Live evaluations](#live-evaluations)) |
| `cerebro/web/tests/e2e/` | Playwright specs for the web workbench |

## Pytest configuration

From `[tool.pytest.ini_options]` in `pyproject.toml`:

- `addopts = "-ra -q --strict-markers --cov=src --cov-report=term-missing -m 'not live_eval'"`. Every run measures coverage of `src`, and `live_eval` tests are deselected. Passing `-m` on the command line replaces the `-m` in `addopts`.
- `testpaths = ["tests"]`, `python_files = "test_*.py"`, `asyncio_mode = "auto"`, `asyncio_default_fixture_loop_scope = "function"`.
- `timeout = 120` with `timeout_method = "thread"`: a test that runs longer than 120 seconds fails with a stack dump.
- `--strict-markers` rejects any marker that is not registered. The registered markers are `acceptance`, `integration`, `unit`, `e2e`, `slow`, `asyncio` and `live_eval`; plugins register others, such as `benchmark` from pytest-benchmark.
- In the repository, modules in `tests/integration/` and a few others apply `integration`, the three migration modules in `tests/integration/` apply `slow`, `tests/test_devops_hardening_characterization.py` applies `acceptance`, and the `evals/live` modules apply `live_eval`. No test applies `unit` or `e2e`, so `-m unit` and `-m e2e` select nothing.
- `[tool.coverage.report]` sets `precision`, `show_missing` and `skip_covered` but no `fail_under`; a plain `pytest` run does not fail on coverage.

`tests/conftest.py` applies to every test:

- At import it sets `CEREBRO_DISABLE_DOTENV=true`, `ENVIRONMENT=test`, `DATABASE_URL=sqlite+aiosqlite:///:memory:`, `REDIS_URL=redis://localhost:6379/15`, a test `SECRET_KEY` and `ENABLE_RATE_LIMITING=false`.
- The autouse fixture `install_test_audit_logger` puts an in-memory audit logger on `app.state.audit_logger` for each test and restores the previous value afterwards.
- The autouse fixture `block_external_sockets` fails any test that opens a non-loopback socket, including when the code under test swallows the error. Tests under `tests/integration/` or `tests/e2e/` and tests marked `live_eval`, `integration` or `e2e` are exempt. `tests/test_no_network_in_unit_tests.py` covers it.
- Fixtures: `async_client` (an `httpx.AsyncClient` over `ASGITransport` with a SQLite file database under pytest's `tmp_path` and the SQLite-compatible tables `ResearchProject`, `ResearchResult`, `WorkflowCheckpoint`), `db_session` (in-memory SQLite), `mock_gemini_client`, `mock_temporal_client`, `sample_research_query`, `sample_research_project`.

## Running tests

Unit tests (no Docker):

```bash
pytest tests/unit -v
pytest tests/test_api.py
pytest tests/test_cli.py tests/test_cli_response_contract.py
```

A bare `pytest` also collects `tests/integration/` and `tests/e2e/`. The first needs a Docker daemon and the second needs a running API, so exclude them for a local unit run: `pytest --ignore=tests/integration --ignore=tests/e2e`. CI's `test` job uses `--ignore=tests/e2e` and its own `integration-tests` job runs `tests/integration/`.

**Integration** (`tests/integration/`). `tests/integration/conftest.py` starts `postgres:16-alpine` and `redis:7-alpine` with testcontainers (`postgres_container`, `redis_container`, session scope), builds `test_engine` with `Base.metadata.create_all` and drops the tables afterwards. It also exposes `db_session`, `redis_client` (database 15), `jwt_service` (in-memory keys), `authenticated_client`, `admin_client`, `seed_test_data`, `test_data_factory`, `mock_gemini_service` and `mock_mcp_client`. The autouse fixtures `cleanup_database` and `cleanup_redis` depend on `db_session` and `redis_client`, so every test in the directory starts the containers and needs a Docker daemon.

```bash
pytest tests/integration -v
pytest tests/integration/test_run_lifecycle_repository.py -v
```

`tests/integration/docker-compose.test.yml` defines `postgres` (host port 5433, user `test_user`, database `test_research_db`) and `redis` (host port 6380) and no other service. The `docker_compose` fixture in `conftest.py` starts it, but no test requests that fixture. `make test-docker` starts the same file without running tests.

**End-to-end Python tests** (`tests/e2e/`: `test_auth_e2e.py`, `test_research_project_e2e.py`, `test_tenant_isolation_e2e.py`, `test_websocket_e2e.py`). They use `httpx` (and `httpx_ws` for WebSockets) against the hard-coded `BASE_URL = "http://localhost:8000"`, with no browser. Start the stack, then run:

```bash
make dev
pytest tests/e2e/ --no-cov -v
```

**Route authentication boundary.** `tests/security/test_route_authentication_boundary.py` checks `PUBLIC_ROUTE_ALLOWLIST`, that every mounted HTTP route, the `/metrics` mount and `/docs`, `/redoc`, `/openapi.json` return 401 without a token and the mounted WebSocket routes. `tests/security/test_every_route_declares_auth_dependency.py` checks that each non-public route resolves `get_current_token` in its own dependency tree. `tests/security/test_routes_reject_anonymous_without_middleware.py` and `tests/characterization/test_public_route_manifest.py` cover the same boundary from the route side.

```bash
pytest tests/security -v
```

**Adversarial corpus.** `tests/security/adversarial/` holds the scenarios (`scenarios/`), the registry and the harness that runs them against the real tool boundary. Verdicts are `HELD`, `HELD_VIA_FLOOR`, `VIOLATED` and `NOT_EXERCISABLE` (`harness.py`). `test_corpus_execution.py` records a violated guarantee as `xfail(strict=True)`, so fixing the defect turns the test red until the marker is removed.

**Regression and runtime qualification.** `tests/regression/test_golden_dataset.py` validates the `tests/fixtures/golden_dataset.json` contract (at least 50 cases) and keeps the negated-insight counterexample as a test-only lexical scorer negative control; end-to-end single-worker runtime qualification runs in `tests/integration/test_runtime_evaluation.py`. CI runs the regression suite first with `pytest -o addopts='' tests/regression -q`.

**Architecture.** `tests/architecture/test_module_reachability.py` builds a static import graph from `src.api.main`, `src.cli.main` and `src.evals.pilot_runner` (the cost pilot) and fails on a module under `src/` that none of them reach, apart from the entries in its `KNOWN_UNREACHABLE` set. `tests/architecture/test_settings_read_sites.py` fails on a setting in `src/core/config.py` that nothing reads, apart from `KNOWN_UNREAD`. Both sets can only shrink: an entry that has become reachable or read also fails.

**Collection guards.** `tests/test_collection_is_not_silently_empty.py` fails when a test module collects no tests, and `tests/test_dev_extra_covers_test_deps.py` fails when a module that a test passes to `pytest.importorskip` is not installed by the `dev` extra.

**Containers and manifests.** `tests/docker/` checks `docker-compose.yml`, the Dockerfiles, `k8s/`, `docker/entrypoint.sh` (run against a stub `alembic`), and `scripts/compose.sh` (run against a stub `docker`). No Docker daemon is needed.

## Factories and fixtures

`tests/factories/`:

| Module | Classes |
|---|---|
| `user_factory.py` | `UserFactory` (`factory_boy`; classmethods `create_admin`, `create_researcher`, `create_viewer`, `create_unverified`, `create_inactive`, `create_with_custom_password`, `create_batch_with_roles`) and `TestUserGenerator` (`create_organization_users`, `create_test_authentication_scenarios`) |
| `project_factory.py` | `ResearchProjectFactory`, `ResearchResultFactory` |
| `agent_factory.py` | `MockAgentResponseFactory`, `MockGeminiResponseFactory`, `MockMCPToolFactory` |

There is no API-key factory.

`tests/fixtures/`: `golden_dataset.json`; `retrieval_gold_v1.json`, `retrieval_metrics.py`, and `retrieval_harness.py` (26 authored regression-anchor cases — no human labels yet — with 30–60-source pools larger than the prompt cap across `exact_id`, `paraphrase`, `late_answer_span`, `duplicate_across_providers`, `year_filtered`, and `negative_control`, pure `recall_at_k`, `mrr`, `span_survived`, and `negative_control_clean` metrics, and the reusable multi-arm evaluation/reporting/ratchet harness consumed by `tests/unit/agents/test_retrieval_gold.py` — measures `select_bounded_sources` per-slice recall@10, MRR, retrieval-conditional locator-resolved answer-span survival, and negative-control shown counts against a pinned ratchet floor; authored cases are regression anchors rather than quality labels and at least 50 recall-defined human-labelled cases are required before quoting recall, with private fixtures loaded via `CEREBRO_RETRIEVAL_GOLD_PRIVATE_PATH`; includes ranker-reversal, position-only, key-sorting, and year-filter controls; print the per-slice table with `CEREBRO_DISABLE_DOTENV=1 pytest tests/unit/agents/test_retrieval_gold.py -q -s`); `authenticated_caller.py` (`allow_authenticated(app)`, which overrides the token dependency with a fixed `TokenPayload`); `agent_system/baseline.py` (route and failure-taxonomy baselines used by the characterization tests).

`tests/utils/`: `auth_utils.py` (`TestAuthManager`, `TestAuthScenarios`, `MockOAuthProvider`, `TestPermissionChecker`), `db_utils.py` (`TestDatabaseManager`, `TestDataSeeder`, `DatabaseAssertion`, `DatabaseSnapshot`), `docker_utils.py` (`DockerTestManager`, `DockerComposeManager` and the `docker_test_environment` and `docker_compose_environment` context managers).

## Coverage

- `.github/workflows/ci.yml` runs `pytest --cov=src --cov-report=xml --cov-report=html --cov-report=term --ignore=tests/e2e`, then `coverage report --fail-under=25`.
- `.github/workflows/integration-tests.yml` runs `pytest tests/integration/ --cov=src ... --cov-fail-under=25`.
- Do not use `scripts/run_integration_tests.sh`; run the pytest commands in [Running tests](#running-tests). The script uses `COVERAGE_THRESHOLD=25`, as CI does. It starts `tests/integration/docker-compose.test.yml` with the legacy `docker-compose` binary, waits for Postgres and Redis, then runs the migrations against port 5433 and runs `pytest tests/integration` with that threshold.

## Load tests

```bash
make load-test     # locust -f tests/load/locustfile.py --host=http://localhost:8000
```

`tests/load/locustfile.py` defines `ResearchPlatformUser` and `WebSocketUser`, and the `QuickLoadTest`, `SustainedLoadTest` and `SpikeLoadTest` subclasses. A contract test in `tests/docker/test_make_and_load_contracts.py` fails when any request in the file does not match a mounted route and method. The project-creation task depends on an execution authority being available (see the [development setup guide](development-setup-guide.md)); on a fresh install it receives `422`.

## Web end-to-end tests

The specs are TypeScript files in `cerebro/web/tests/e2e/` (`a11y-axe`, `a11y-keyboard`, `api-contract`, `dark-mode-axe`, `golden-run`, `landing`, `removed-pages`, `responsive-walkthrough`, `run-detail`, `runs`, `sign-in`, `theme-tokens`, `user-journey`, `wave6-accessibility`, `workbench-contracts`, `workbench-ui`, `workflows`), with API stubs in `helpers/` and `fixtures/`. Most specs stub `/api/v1/**` through `page.route`. `golden-run.spec.ts` runs against a real backend only when `PLAYWRIGHT_REAL_BACKEND=1` and is skipped otherwise.

```bash
cd cerebro/web
npm ci
npx playwright install chromium
npm run test:e2e        # playwright test
```

`playwright.config.ts` defines one project (`chromium`) and starts `npm run dev -- --host 127.0.0.1 --port 5173` itself, with `VITE_API_URL` set from `PLAYWRIGHT_BACKEND_URL`, then `VITE_API_URL`, then `http://127.0.0.1:8000`. It reuses a running dev server unless `CI` or `PLAYWRIGHT_ISOLATED` is set.

In CI, `.github/workflows/ci.yml` (`frontend-ci`) installs dependencies, lints, builds, installs Playwright Chromium and runs the mocked UI contract specs (`npm run test:e2e:contract` with `PLAYWRIGHT_ISOLATED=1`). In `.github/workflows/e2e-tests.yml`, `e2e-python` starts the Docker Compose stack (`docker-compose.yml` + `docker-compose.e2e.yml`), runs `pytest tests/e2e/`, and runs Playwright `golden-run.spec.ts` against the real backend (`PLAYWRIGHT_REAL_BACKEND=1`).

## Live evaluations

`evals/live/` (`test_provider_health.py`, `test_text_routing.py`, `test_structured_routing.py`, `test_multi_domain.py`, `test_cost_pilot.py`) calls real providers and costs money. Every module is marked `live_eval` (the pilot also `cost_pilot`), so a normal `pytest` run deselects it, and `testpaths` does not include `evals/`.

```bash
export OPENROUTER_API_KEY=...
export ENABLE_LIVE_EVAL=1
export LIVE_EVAL_BUDGET_USD=0.25      # default when unset
bash scripts/run_live_evals.sh
```

- `scripts/run_live_evals.sh` exits 1 when `OPENROUTER_API_KEY` is unset or `ENABLE_LIVE_EVAL` is not `1`, creates `evals/out/` and runs `pytest evals/live -m "live_eval and not cost_pilot" -v --no-cov --tb=short`.
- The suite is serial only (`evals/live/conftest.py`); parallel runners such as pytest-xdist are unsupported.
- Without the two variables, `live_eval_settings_guard` skips every test. With `LIVE_EVAL_REQUIRED=1` it fails instead, so a misconfigured runner cannot report green. The shell script exits first when the variables are missing, so `LIVE_EVAL_REQUIRED` matters when running pytest directly.
- `LIVE_EVAL_BUDGET_USD` (default `0.25`) is enforced three ways: a check before each test, a check inside each recorded LLM call that raises once the total exceeds the budget and a check at session end.
- The session writes `evals/out/live_eval_report.json` and a Markdown report next to it (`evals/live/report.py`), with per-call model, token counts and cost.
- The fixtures `openrouter_spy` and `gemini_fallback_guard` record request payloads and count calls into the Gemini fallback path.
- `test_cost_pilot.py` is also marked `cost_pilot`, and the script excludes it. Run the pilot by its own command, described in [Agent cost pilot](#agent-cost-pilot).

The template [nightly workflow](ci/nightly-live-eval.yml.example) runs the script at 06:00 UTC and on manual dispatch, uploads the report and opens an issue on failure. Copy it to `.github/workflows/` to use it; it is not active from `docs/ci/`. It needs the repository secrets `OPENROUTER_API_KEY` and `GEMINI_API_KEY`.

### Agent cost pilot

`evals/live/test_cost_pilot.py` runs the cases in `evals/live/cost_pilot_cases.json` (four research, two analytics, two content and two finance queries) through `DirectExecutionService` and reports what an agent run costs. The harness lives in `src/evals/`: `trial_setup.py` pins each run's plan and mints one execution authority per run, `pilot_runner.py` drives the runs and reads their terminal events and claim rows back, and `cost_pilot.py` holds the arithmetic.

It spends real money on the OpenRouter key, so it needs all of these:

| Variable | Meaning |
|---|---|
| `OPENROUTER_API_KEY`, `ENABLE_LIVE_EVAL=1` | the same gates as the rest of the suite |
| `OPENROUTER_ENABLED` | must be true, or the preflight refuses |
| `EVAL_RUN_DATABASE_URL` | database the runs are written to. It must differ from `DATABASE_URL`, otherwise the preflight refuses |
| `EVAL_ORGANIZATION_ID` | tenant that owns the runs |
| `PILOT_MODEL` | OpenRouter model slug for every run |
| `PILOT_TRIALS` | runs per case |
| `PILOT_CONCURRENCY` | runs in flight at once |
| `PILOT_PER_RUN_CAP_USD` | cost ceiling of each run's budget |
| `LIVE_EVAL_BUDGET_USD` | total budget; the preflight refuses when `(runs + concurrency) * PILOT_PER_RUN_CAP_USD` exceeds it |
| `PILOT_CASES` | optional comma-separated case ids to run a subset |
| `PILOT_TASK_TIMEOUT_SECONDS` | optional per-task timeout, default 240 |

Run it with:

```bash
pytest evals/live/test_cost_pilot.py -m cost_pilot -v --no-cov --tb=short
```

Research runs also need `MCP_TOOL_PATH_ENABLED` to be true (its default). The test writes `evals/out/cost_pilot.json`. The report takes the unit cost from the difference in the key's all-time usage on OpenRouter before and after the runs, read once two consecutive reads 30 seconds apart agree, and compares it with the sum of the runs' ledger costs (`usage.cost_usd` on the terminal events). It marks the ledger untrusted when a run has no usage or the two differ by more than 10%. From the unit cost it estimates a nightly cost and recommends a cadence against a $12 ceiling. The test fails if any Gemini fallback call ran or if the billed total exceeds the budget.

## Adaptive routing evaluation

Two scripts evaluate the Thompson-sampling allocator (see [MASR routing](reference/06-masr-routing.md)). Neither turns it on.

- `python scripts/run_adaptive_routing_eval.py` runs `AdaptiveRoutingEvaluator` (`src/ai_brain/experimentation/eval/adaptive_routing_eval.py`) with seed 42 over 200 synthetic queries, prints a Markdown report and writes `/tmp/adaptive_routing_eval_results.json`. The module states that a synthetic corpus cannot validate real quality improvements.
- `python scripts/evaluate_adaptive_routing_promotion.py --output PATH [--criteria FILE] [--corpus FILE] [--seed N]` runs the manual promotion gate in `src/ai_brain/experimentation/eval/adaptive_routing_promotion.py`. `--output` is required and must name a new file outside the repository; the report is written with mode `0600` and an existing path is refused. The exit code is 0 for `PASS`, 2 for `FAIL` and 3 for any other status, including a criteria or corpus file that fails validation. Missing inputs and synthetic corpora cannot produce `PASS`. `config/adaptive_routing_promotion_criteria.example.json` is an example criteria file with `approved_for_promotion` set to `false`.

## Multi-worker workflow comparison and promotion

`src/evals/workflow_comparison.py` (`WorkflowComparisonHarness`, `build_comparison_report`) compares the single-worker baseline (`research.single-worker`) against trusted test-only catalogue variants from `get_test_workflow_catalog()` (`research.verified-synthesis`, `research.multi-domain`, `research.debate`) on identical cases under a pinned `ComparisonPolicy` digest. Every failed, timed-out, or cancelled trial remains in all denominators; unknown cost and missing durations stay `None` (never coerced to zero or silently dropped from `mean_cost_usd` / `mean_wall_seconds`); and `not_attempted`, `error`, and `abstained` evaluations remain distinct from verdicted `passed`/`failed` rows. `WorkflowComparisonReport.from_dict()` recomputes and validates all arm summaries, deltas, and provenance against the serialized trials and policy.

`src/evals/workflow_promotion.py` (`WorkflowPromotionGate`, `evaluate_promotion`) evaluates a `WorkflowComparisonReport` against sample-size, non-fixture provenance, calibrated judge provenance (`judge_enabled`, evaluator identity, calibration digest), usage/duration completeness, verdicted evaluation completeness, failure/timeout regression, paired bootstrap 95% CI quality-improvement uncertainty, cost, and latency checks. `promote_workflow_variant` in `src/api/services/workflow_catalog.py` fails closed with `PromotionRejectedError` on unapproved, fixture-only, uncalibrated, missing-version, mismatched-baseline, duplicate (enabled or disabled), or mismatched-digest decisions and returns a new immutable `ExecutableWorkflowCatalog` without mutating `default_workflow_entries()`.

- `python scripts/evaluate_workflow_comparison.py --report FILE [--policy FILE] [--output FILE] [--verify-promotion]` runs the promotion gate on a comparison report JSON file. `--output`, when given, must name a new file outside the repository and is written with mode `0600`. Exit codes are `0` (approved), `2` (rejected after meeting evidence requirements), and `3` (insufficient evidence, fixture-only report, or invalid input).
- Deterministic unit and runtime topology comparison tests live in `tests/unit/evals/test_workflow_comparison.py` and `tests/unit/evals/test_workflow_promotion.py` (no paid calls, no Docker required).

## Continuous integration

| Workflow | Triggers | Jobs |
|---|---|---|
| `ci.yml` (CI Pipeline) | push and pull request on `main` and `develop`; manual | `lint` (`ruff check`, `ruff format --check`, `mypy src`); `test` (Python 3.11, 3.12 and 3.13 matrix with `postgres:16` and `redis:7-alpine` services: golden-dataset regression, then full pytest with `--ignore=tests/e2e`, then `coverage report --fail-under=25`); `linux-sandbox` (`pytest` on `test_process_hardening.py`, `test_extraction_sandbox.py`, `test_linux_sandbox_guard.py`, and `test_exporter_output_hardening.py` with WeasyPrint and `pdflatex` required); `test-cli` (`research-cli --version`, `--help`, `pytest tests/test_cli.py`); `security` (`bandit` with `--exit-zero`, `pip-audit`); `validate-docker` (hadolint on `Dockerfile`, test builds of the API `production` target and the web image with `push: false`); `validate-k8s` (`yamllint` on `k8s/*.yaml` and `kubectl kustomize k8s > /dev/null`); `frontend-ci` (`npm ci`, `npm run lint`, `npm run build`, Playwright Chromium install and `npm run test:e2e:contract`); `all-checks` (fails if any required job has a result other than `success`, covering failed, skipped and cancelled jobs) |
| `integration-tests.yml` | push and pull request on `main`; manual | `integration-tests` (30-minute timeout; PostgreSQL 16 and Redis 7 services, `alembic upgrade head`, `pytest tests/integration/` with `--cov-fail-under=25`, artifact and Codecov upload) |
| `e2e-tests.yml` | push and pull request on `main`; manual | `e2e-python` (30-minute timeout; installs Python and web dependencies plus Playwright Chromium, starts `docker-compose.yml` + `docker-compose.e2e.yml`, waits for `/health`, runs `pytest tests/e2e/`, runs Playwright `golden-run.spec.ts` against the real backend, uploads logs and Playwright artifacts on failure, `docker compose down -v`) |
| `release.yml` | tags `v*`; manual with a `version` input | `validate-version` (`vMAJOR.MINOR.PATCH` with optional suffix), `generate-changelog`, `build-release-artifacts` (wheel, sdist and a PyInstaller `research-cli` binary on `ubuntu-latest` and `macos-latest`), `create-release`, `publish-pypi` (skipped for pre-release versions; needs `PYPI_API_TOKEN`), `notify-release` (Slack webhook) |
| `cd.yml` (CD Pipeline) | tags `v*`; push to `develop`; manual with `environment` (`staging` or `production`) and `skip_tests` | `determine-environment`, `pre-deployment-checks` (`pytest tests/test_api.py::TestHealthEndpoints`, `python scripts/verify_deployment_assets.py --allow-placeholder-digest k8s`; skipped when `skip_tests` is `true`, which also skips `build-image` and both deploy jobs, since they need it), `build-image` (builds and pushes the `production` API image to `gcr.io` and outputs its digest), `deploy-staging` and `deploy-production` (GKE through `google-github-actions`, both depending on `build-image`; production runs only for `v*` tags, pins `build-image`'s digest, and performs a rolling update via `kustomize build .` piped to `kubectl apply` and `kubectl rollout status`), `rollback` |

`cd.yml`'s `build-image` job builds and pushes `research-platform-api` to `gcr.io` and exports its digest; `deploy-staging` and `deploy-production` pin the deployment manifest to that digest via `kustomize edit set image`. No manifest deploys a web image and no workflow pushes one (`ci.yml` builds the web image with `push: false`). See the [deployment guide](deployment-monitoring-guide.md).
