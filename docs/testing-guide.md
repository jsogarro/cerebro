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
| `tests/e2e/` | Python API tests, stack isolation tests (`test_stack_isolation.py`) and the J1–J15 journey suite (`tests/e2e/journeys/`) against the Docker Compose e2e stack |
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
- In the repository, modules in `tests/integration/` and a few others apply `integration`, the three migration modules in `tests/integration/` apply `slow`, `tests/test_devops_hardening_characterization.py` applies `acceptance`, `tests/e2e/test_stack_isolation.py` and `tests/e2e/journeys/test_j1_*.py` through `test_j15_*.py` apply `e2e`, and the `evals/live` modules apply `live_eval`. No test applies `unit`, so `-m unit` selects nothing.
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

**Integration** (`tests/integration/`). `tests/integration/conftest.py` starts `pgvector/pgvector:pg16` and `redis:7-alpine` with testcontainers (`postgres_container`, `redis_container`, session scope), builds `test_engine` with `Base.metadata.create_all` and drops the tables afterwards. It also exposes `db_session`, `redis_client` (database 15), `jwt_service` (in-memory keys), `authenticated_client`, `admin_client`, `seed_test_data`, `test_data_factory`, `mock_gemini_service` and `mock_mcp_client`. The autouse fixtures `cleanup_database` and `cleanup_redis` depend on `db_session` and `redis_client`, so every test in the directory starts the containers and needs a Docker daemon.

```bash
pytest tests/integration -v
pytest tests/integration/test_run_lifecycle_repository.py -v
```

`tests/integration/docker-compose.test.yml` defines `postgres` (host port 5433, user `test_user`, database `test_research_db`) and `redis` (host port 6380) and no other service.

**End-to-end Python tests** (`tests/e2e/`). Top-level API specs (`test_auth_e2e.py`, `test_research_project_e2e.py`, `test_tenant_isolation_e2e.py`, `test_websocket_e2e.py`) use `httpx` (and `httpx_ws` for WebSockets) against `BASE_URL` (default `http://localhost:8000`; WebSockets also read `WS_BASE_URL`). `test_stack_isolation.py` checks API egress denial and in-stack reachability via `/__e2e__/egress-probe`, the control-plane HTTP matrix on `/__e2e__/stack-id`, `/_e2e/fixture-status`, and that the active `E2E_CONTROL_TOKEN` does not appear in the repository.

### Journey suite (`tests/e2e/journeys/`)

The journey suite runs against the e2e Compose stack (`docker-compose.yml` + `docker-compose.e2e.yml`), where the API serves `tests.e2e.stack_app:app` with deterministic fixture providers, a LanguageTool sidecar (`languagetool-e2e`), an OTLP sink (`otlp-sink`), and an egress-isolated `api` container reached through `api-edge`. `tests/e2e/journeys/conftest.py` verifies at session start that `GET /__e2e__/stack-id` matches `E2E_STACK_ID` and opens database connections via `E2E_DATABASE_URL` (superuser) and `E2E_APP_DATABASE_URL` (`cerebro_app`).

| File | Coverage |
|---|---|
| `test_j1_golden_run.py` | Project roundtrip, report refusal without results, tenant-owned report row creation, workflow catalogue, live fixture-backed run start and detail routes (`tasks`, `evidence`, `event-history`), `research.verified-synthesis` verifier rounds with planted issue text omitted across all read surfaces, `fixture.claim_support` claim verdicts, and run-bound report generation/download with digest-verified citation excerpts and unavailable/mismatch controls |
| `test_j2_tenant_isolation.py` | Cross-organization isolation across projects, reports, run read routes (`runs`, `detail`, `tasks`, `evidence`, `evidence-excerpt`, `artifacts`, `evaluations`, `event-history`), event streams, documents, memory, and global admin alerts/audit events; PostgreSQL RLS enforcement, runtime `cerebro_app` pool verification via `/__e2e__/db-identity` and `pg_stat_activity`, empty reads without a tenant, and separate `cerebro_migrator`/`cerebro_maint` roles |
| `test_j3_crash_restart.py` | Cancelled project status persistence and restarting an interrupted run as a linked new run |
| `test_j4_degraded_dependencies.py` | `/ready` checks for database, Redis, Qdrant, the LanguageTool grammar checker, and observed provider state |
| `test_j5_uploads_grammar_critique.py` | Manuscript upload storage and SHA-256 digest, LanguageTool grammar findings matching exact raw-text slices, fixture-model critique offsets, and attaching then purging an upload as `user_supplied` run evidence (`source_purged`) |
| `test_j6_security_audit.py` | Failed-login auditing and account lockout, burst alert creation, rate-limit hit auditing, superuser-only admin reads, and superuser alert acknowledgement |
| `test_j7_cli.py` | `research-cli` against the stack: `health`, project creation/status matching the database, CSV `results` export, and `refine` scope updates |
| `test_j8_spend_cap.py` | Daily spend cap refusal counting both settled and unknown spend, and `/api/v1/costs` ledger reconciliation |
| `test_j9_memory_recall_erasure.py` | Semantic memory recall and tenant scoping, Qdrant `cerebro_semantic` points keyed by `organization_id` (payload `content` stored in plaintext), GDPR erasure removing only the user's points in their organization, token revocation in Redis independent of the user row, and 403 refusal when erasing another user |
| `test_j10_revision_deletion_fence.py` | Revision consent validation and accepted-edit application (`/revised`, `/tracked` with `no-store` and `nosniff`), deleting a document mid-revision, pre-call provider fence and commit-time deletion-generation checks coordinated via `/__e2e__/revision-barrier/*`, and cross-organization isolation |
| `test_j11_tabular_correlation.py` | Tabular correlation method switching (Spearman vs. Pearson), closed-form Spearman agreement, step-down Holm adjustment across pairs, 422 refusals (insufficient sample size, constant series, non-tabular text), 415 Excel upload refusal (`unsupported_type`), and cross-organization isolation |
| `test_j12_online_ab.py` | Sticky per-subject experiment variant assignment, idempotent `run_outcome` recording in `experiment_results` across forced `agent_run_event_outbox` redelivery, no assignment without an active experiment, and zero-traffic experiment behaviour |
| `test_j13_model_catalog_reload.py` | In-process model-catalogue reload via `/__e2e__/model-catalog*` moving manager and MASR router hashes together, updated `/api/v1/query/routing/recommend` rate and `price_digest` (with workflow `catalog_hash` unchanged), rejected reload keeping the last good catalogue, file restore, and control-token refusal on mutation routes |
| `test_j14_otel_spans.py` | OTLP span export to `otlp-sink` for workflow and agent spans (`cerebro-api-e2e`), positive-control HTTP client span to `languagetool-e2e` `/v2/check`, HTTP client host allowlist (`languagetool-e2e`, `qdrant`, `otlp-sink`), separation of database `CLIENT` spans from HTTP spans, and credential scrubbing |
| `test_j15_mcp.py` | Streamable HTTP `/mcp` authentication, foreign `Origin` 403 refusal, PAT 401 refusal outside `/mcp`, tool listing (`start_research`, `get_research_status`, `get_research_results`, `get_research_evidence`), `mcp:start` scope gating, idempotent replay and `RUN_PARAMS_CONFLICT` refusal, and owner-only status/results/evidence reads |

### Isolated local stack (`scripts/e2e_stack.sh`)

`scripts/e2e_stack.sh` manages a serialized, non-default-port local e2e stack (`docker-compose.yml` + `docker-compose.e2e.yml`) using `${E2E_COMPOSE:-docker compose}` and `scripts/e2e_deadline.py` for wall-clock deadlines.

Subcommands:

- `scripts/e2e_stack.sh gate`: renders `config --format json` for the worktree's two Compose files without printing it and exits `78` unless `api.networks` is `{"e2e-internal"}` with `e2e-internal.internal == true` and `api.ports` is empty (confirming Compose honours `!override`). Touches no lock or file.
- `scripts/e2e_stack.sh up [--owner-file PATH] [--wait-seconds N] [--no-wait]`: runs `gate`, acquires the machine-wide lock, starts `api-edge` and `otlp-sink` (and dependencies) under project `cerebro-e2e-$$` on host ports `18000` (API), `15432` (Postgres), `16379` (Redis), `16333` (Qdrant), `14319` (OTLP sink), and `15173` (Vite/Playwright), waits for `/ready` (default 180 s), verifies `/__e2e__/stack-id` and `/__e2e__/egress-probe`, writes the owner file, marks the lock `ready`, and prints the owner file path to stdout. Rolls back containers and lock state on failure or signal.
- `scripts/e2e_stack.sh env --owner-file PATH`: prints an existing owner file.
- `scripts/e2e_stack.sh down --owner-file PATH`: tears down the stack (`down -v`) using the compose command, project, and files recorded in the owner file only when the owner file's `E2E_STACK_NONCE` and `COMPOSE_PROJECT_NAME` match the active lock; removes the lock and owner file.
- `scripts/e2e_stack.sh recover --nonce NONCE`: tears down an interrupted `starting` or `stopping` stack whose owner PID is no longer running and clears the lock.

The machine-wide lock lives at `${E2E_STACK_LOCK_DIR:-${TMPDIR:-/tmp}/cerebro-e2e-stack.lock}` guarded by `fcntl.flock` on `${E2E_STACK_MUTEX:-${TMPDIR:-/tmp}/cerebro-e2e-stack.mutex}`. Lock states are `starting`, `ready`, and `stopping`; stale locks with no running containers are recovered automatically on `up`. Wait contention exits `75` on `--no-wait` or after `--wait-seconds` (default 1800 s); an interrupted start with remaining containers exits `76` and prints the `recover --nonce` command.

The owner file (default `<worktree>/test-results/e2e-stack/<nonce>.env`, mode `0600`) is written only after startup and gates pass and holds shell-quoted assignments for `COMPOSE_PROJECT_NAME`, `E2E_COMPOSE`, `E2E_COMPOSE_FILES`, `E2E_COMPOSE_FILE_BASE`, `E2E_COMPOSE_FILE_E2E`, `E2E_STACK_NONCE`, `BASE_URL`, `E2E_DATABASE_URL`, `E2E_APP_DATABASE_URL`, `E2E_REDIS_URL`, `E2E_QDRANT_URL`, `E2E_OTLP_SINK_URL`, `E2E_CONTROL_TOKEN`, `E2E_STACK_ID`, `PLAYWRIGHT_BACKEND_URL`, `VITE_API_URL`, `PLAYWRIGHT_PORT`, and `PLAYWRIGHT_ISOLATED=1`.

```bash
owner="$(scripts/e2e_stack.sh up)"
set -a; source "$owner"; set +a
pytest tests/e2e/ --no-cov -v
scripts/e2e_stack.sh down --owner-file "$owner"
```

### Proof runner and bundle (`scripts/run_e2e_proof.sh` and `scripts/proof_bundle.py`)

`scripts/run_e2e_proof.sh [--skip-restore-drill] [--keep-stack] [--wait-seconds N]` runs the full offline Tier 1 verification flow into `${E2E_PROOF_ROOT:-proof-artifacts}/<UTC YYYYMMDDTHHMMSSZ>-<sha7>` and prints the selected publishable directory to stdout.

It prepares `publish/diagnostic/`, acquires an isolated stack through `scripts/e2e_stack.sh up --owner-file <staging>/stack-owner.env`, registers `E2E_CONTROL_TOKEN` in `staging/needles/control.txt` (mode `0600`), and runs five producer phases under `scripts/e2e_deadline.py -k 15 <timeout>` (each recording its exit code to `staging/exit/<phase>.code`, `124` on timeout; a phase failure does not skip later phases):

| Phase | Default timeout (override env) | Action |
|---|---|---|
| `python_e2e` | `345` s (`E2E_PHASE_TIMEOUT_PYTHON`) | `pytest tests/e2e/ --no-cov --junit-xml=<staging>/junit/python-e2e.xml -v` |
| `playwright` | `165` s (`E2E_PHASE_TIMEOUT_PLAYWRIGHT`) | Runs `golden-run.spec.ts` and `tests/e2e/real` with `--retries=0 --trace=on --reporter=list,json,junit` and copies screenshots into staging |
| `collect` | `120` s (`E2E_PHASE_TIMEOUT_COLLECT`) | Runs `scripts/proof_bundle.py collect` for `/ready`, `/__e2e__/egress-probe`, `/api/v1/costs`, DB/RLS/Alembic receipts, a fixture run and Research Brief with citation digest verification, and OTel spans |
| `restore_drill` | `165` s (`E2E_PHASE_TIMEOUT_RESTORE`) | Runs `scripts/verify_restore.sh` (via `docker-gate` if installed) and writes `backup/restore-receipt.json`; omitted when `--skip-restore-drill` is passed (which makes the offline verdict fail) |
| `compose_logs` | `45` s (`E2E_PHASE_TIMEOUT_LOGS`) | Captures `logs --no-color` using the owner file's compose command, project, and files |

After the phases (and on `EXIT`/`INT`/`TERM` traps when an owner file exists), `run_e2e_proof.sh` runs `proof_bundle.py finalize`, tears down the stack unless `--keep-stack` is set, and runs `proof_bundle.py select`. Exit codes: `0` pass, `1` finalized bundle with verdict `fail`, `4` sanitization/scan/packaging refusal (no bundle promoted), `64` invalid CLI argument, propagated stack/prepare failure codes (such as `75`, `76`, `78`), and `130`/`143` on `SIGINT`/`SIGTERM`.

`scripts/proof_bundle.py` provides four subcommands:

- `prepare --publish DIR --tier offline|live`: atomically writes `publish/diagnostic/diagnostic-manifest.json` (`verdict: "fail"`, `status: "incomplete"`, `reason: "finalization did not complete"`) before any producer runs. Never creates `publish/bundle/`.
- `collect --base-url ... --database-url ... --app-database-url ... --sink-url ... --control-token ... --staging DIR`: gathers stack receipts, snapshots, DB/RLS/Alembic checks, a Research Brief and citation excerpt verification, and OTel spans into `staging/`, appending its control token, generated account password, and tokens to `staging/needles/collect.txt`.
- `finalize --staging DIR --publish DIR --tier offline|live [--expect-clean-tree]`: builds a sanitized copy in `staging/sanitized.tmp/`, scans it, writes `verification-manifest.json` and `SUMMARY.md`, scans those two metadata files, and promotes `staging/sanitized.tmp/` to `publish/bundle/` with a single atomic rename. `publish/diagnostic/` is never renamed, replaced, or removed. On any precondition failure, secret-scan hit, or packaging error, `staging/sanitized.tmp/` is deleted, `publish/bundle/` is not created, `publish/diagnostic/finalize-failure.json` (itself scanned for secrets) is written, and `finalize` exits `4`. Otherwise it exits `0` for verdict `pass` and `1` for verdict `fail`.
- `select --publish DIR`: prints `publish/bundle` if `publish/bundle/verification-manifest.json` exists, else `publish/diagnostic` (exits `2` if neither exists).

**Staging versus publish:** `staging/` holds raw producer outputs, `exit/*.code`, and `needles/*.txt` and is never uploaded. Only the directory chosen by `select` under `publish/` (`publish/bundle/` after promotion, or `publish/diagnostic/` otherwise) is uploadable.

**Sanitization rules:**

- **Needles:** loads all `staging/needles/*.txt` files (plus `GEMINI_API_KEY` from the environment on the `live` tier) and refuses with exit `4` (`missing_control_needle`) if `control.txt` is missing or empty. Each needle is expanded to raw, URL-encoded, standard base64, and URL-safe base64 forms; matches are replaced with `[redacted]`.
- **Header stripping:** strips values of `authorization`, `cookie`, `set-cookie`, `proxy-authorization`, `x-csrf-token`, `x-e2e-control-token`, and `x-live-control-token` by field name in structured trace records (including `cookies` lists/maps) and in plain-text `.log`/`.txt` files (JSON, colon, and `=` forms).
- **Allowlist and screenshots:** copies only allowlisted text files (`.json`, `.jsonl`, `.xml`, `.md`, `.html`, `.log`, `.txt`), allowlisted screenshots, and allowlisted traces. The 11 expected PNGs in `playwright/screenshots/` must belong to a passing owning Playwright spec whose attachment matches the file's SHA-256 digest and are re-encoded cleanly without PNG metadata chunks (`tEXt`, `zTXt`, `iTXt`, `eXIf`).
- **Traces:** inspects Playwright `.zip` traces recursively (up to depth 5). Any trace whose `.trace`/`.network` records contain a non-`GET` request to `/api/v1/auth/` or any sensitive auth field (`password`, `confirm_password`, `totp_code`, `refresh_token`, `recovery_code`) is withheld (`auth_sequence`); non-allowlisted traces (such as `golden-run-page.zip`, `golden-run-priced-provider.zip`, and sign-in traces) are withheld. For the 5 must-publish traces (`workflows-runs-launched.zip`, `workflows-runs-other-tenant.zip`, `costs-seeded-row.zip`, `memory-listed-filtered.zip`, `memory-other-tenant.zip`), image members (`.png`, `.jpeg`, `.jpg`, `.webp`, or image magic bytes) and non-text binary members (anything outside `.trace`, `.network`, `.stacks`, `.json`, `.html`, `.js`, `.css`, `.txt`, `.xml`, `.svg`, `.map`) are dropped, headers and needles are stripped from text members, and each trace is verified to open in Playwright via `cerebro/web/scripts/trace_opens.mjs`.
- **Post-sanitization scan:** walks every file and nested zip under `sanitized.tmp/`, rejecting any remaining needle, generic secret pattern (`crb_pat_`, JWT `eyJ...`, `Bearer ...`, `-----BEGIN`, `otpauth://`), unclean PNG, unexpected image, zip over depth 5, corrupt zip, or unsupported binary member.

**Verdict (`decide`):**

- `offline` tier passes only when all 5 phases (`python_e2e`, `playwright`, `collect`, `restore_drill`, `compose_logs`) exit `0` without timing out (`124`), Python JUnit is valid with zero failures, errors, journey skips, journey xfails, or journey xpasses, Playwright JSON is valid with zero failures, skips, or flaky results, all 27 offline subsystems pass all expected identities, all 12 offline receipts pass (`citations`, `browser_runtime`, `browser_artifacts`, `ready`, `costs`, `run`, `otel`, `egress`, `rls`, `alembic`, `backup_restore`, `secret_scan`), and the git working tree is clean when `--expect-clean-tree` is passed.
- `live` tier passes only when phase `live_smoke` exits `0`, Python JUnit is valid with zero failures, errors, or journey skips/xfails/xpasses, and all 6 live receipts pass (`live_research`, `live_critique`, `live_spend`, `ready`, `otel`, `secret_scan`).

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

- `.github/workflows/ci.yml` runs `pytest --cov=src --cov-report=xml --cov-report=html --cov-report=term --ignore=tests/e2e`, then `coverage report --fail-under=84`.
- `.github/workflows/integration-tests.yml` runs `pytest tests/integration/ --cov=src ... --cov-fail-under=50`.
- Do not use `scripts/run_integration_tests.sh`; run the pytest commands in [Running tests](#running-tests). The script uses `COVERAGE_THRESHOLD=50`, as the integration workflow does. It starts `tests/integration/docker-compose.test.yml` with the legacy `docker-compose` binary, waits for Postgres and Redis, then runs the migrations against port 5433 and runs `pytest tests/integration` with that threshold.

## Load tests

```bash
make load-test     # locust -f tests/load/locustfile.py --host=http://localhost:8000
```

`tests/load/locustfile.py` defines `ResearchPlatformUser` and `WebSocketUser`, and the `QuickLoadTest`, `SustainedLoadTest` and `SpikeLoadTest` subclasses. A contract test in `tests/docker/test_make_and_load_contracts.py` fails when any request in the file does not match a mounted route and method. The project-creation task depends on an execution authority being available (see the [development setup guide](development-setup-guide.md)); on a fresh install it receives `422`.

## Web end-to-end tests

The specs are TypeScript files in `cerebro/web/tests/e2e/` (`a11y-axe`, `a11y-keyboard`, `api-contract`, `dark-mode-axe`, `golden-run`, `landing`, `removed-pages`, `responsive-walkthrough`, `run-detail`, `runs`, `sign-in`, `theme-tokens`, `user-journey`, `wave6-accessibility`, `workbench-contracts`, `workbench-ui`, `workflows`), with API stubs in `helpers/` and `fixtures/`, plus the real-backend set under `cerebro/web/tests/e2e/real/`. Most top-level specs stub `/api/v1/**` through `page.route`.

The real-backend Playwright set comprises `cerebro/web/tests/e2e/real/` and `golden-run.spec.ts`:

- `real/sign-in.real.spec.ts` covers password sign-in redirect to `/login` and landing on `/app/workflows`, wrong-password rejection with no stored token, and TOTP enrolment, challenge, sign-in, and code-replay refusal. The proof run records sign-in traces in staging and withholds them during finalization.
- `real/workflows-runs.real.spec.ts`: launching a fixture run, inspecting it in `/app/runs` and `/app/runs/:id` (Research artifact, Evaluation ledger, Provider and cost ledger), and verifying another tenant sees no runs and cannot open the run.
- `real/costs.real.spec.ts`: seeding a spend row via `/__e2e__/seed-cost`, verifying `/app/costs` displays the run, `$1.37`, and daily budget limit, refreshing, and verifying cross-tenant invisibility.
- `real/memory.real.spec.ts`: storing, listing, and filtering a memory entry on `/app/memory`, and verifying cross-tenant invisibility.
- `real/no-stubs.spec.ts`, `real/helpers.spec.ts`, and `real/runtime-observer.spec.ts`: always-on guard and contract specs (they run in `npm run test:e2e:contract` as well). `no-stubs.spec.ts` asserts that the four `*.real.spec.ts` files and `real/helpers.ts` contain no `page.route(`, `context.route(`, `routeFromHAR`, or `mock-api` calls and invoke Playwright screenshot APIs only through `shot()` in `real/helpers.ts` (which masks password and TOTP inputs).
- `golden-run.spec.ts`: `real-backend Golden Run` (skipped unless `PLAYWRIGHT_REAL_BACKEND=1`) runs `backend is reachable` (API-only `GET /health` attaching `http-receipt`) and the fixture-backed workbench journey (UI sign-in, OpenAPI verification, live-mode fixture run, `fixture.claim_support` and evidence excerpt/digest/locator checks, durable reload with optional `PLAYWRIGHT_RESTART_CMD`, and held-run cancellation). `real-backend Golden Run: form to priced provider` spawns `tests.e2e.priced_provider_stack` and forwards `/api/v1/**` via `page.route` without stubbing responses to verify browser fractional-cent ceiling submission (`npm run test:e2e:contract` excludes both blocks via `--grep-invert "real-backend Golden Run"`).

All four `*.real.spec.ts` files start signed out (`SIGNED_OUT`) and self-skip unless `PLAYWRIGHT_REAL_BACKEND=1`. Non-sign-in specs establish sessions outside Playwright traces via `sessionOutsideTrace` in `real/helpers.ts` (Node `fetch` to `/api/v1/auth/register` and `/api/v1/auth/login`, seeding `localStorage['cerebro.access_token']` via `context.addInitScript`). Every page-driven compose test uses `observeRuntime` and `finishRuntime` (`helpers/runtime-observer.ts`) to attach `runtime-evidence` JSON and assert zero unexpected console, page, request, or HTTP failures and exact equality on declared expected HTTP failures.

```bash
cd cerebro/web
npm ci
npx playwright install chromium
npm run test:e2e        # mocked suite + real/ guard specs (real-backend specs self-skip)
```

To run the real-backend set locally against an isolated compose stack:

```bash
owner="$(scripts/e2e_stack.sh up)"
set -a; source "$owner"; set +a
(cd cerebro/web && PLAYWRIGHT_REAL_BACKEND=1 npx playwright test golden-run.spec.ts tests/e2e/real --retries=0 --trace=on --reporter=list,json,junit)
scripts/e2e_stack.sh down --owner-file "$owner"
```

`playwright.config.ts` defines one project (`chromium`) and starts `npm run dev -- --host 127.0.0.1 --port 5173` itself (overridable via `PLAYWRIGHT_HOST` and `PLAYWRIGHT_PORT`), with `VITE_API_URL` set from `PLAYWRIGHT_BACKEND_URL`, then `VITE_API_URL`, then `http://127.0.0.1:8000`. It reuses a running dev server unless `CI` or `PLAYWRIGHT_ISOLATED` is set.

In CI, `.github/workflows/ci.yml` (`frontend-ci`) installs dependencies, lints, builds, installs Playwright Chromium and runs `npm run test:e2e:contract` with `PLAYWRIGHT_ISOLATED=1`. `.github/workflows/e2e-tests.yml` runs `golden-run.spec.ts` and `tests/e2e/real` against the e2e Compose stack as part of the proof bundle flow.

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
| `ci.yml` (CI Pipeline) | push and pull request on `main` and `develop`; manual | `lint` (`ruff check`, `ruff format --check`, `mypy src`); `test` (Python 3.11, 3.12 and 3.13 matrix with `pgvector/pgvector:pg16` and `redis:7-alpine` services: golden-dataset regression, then full pytest with `--ignore=tests/e2e`, then `coverage report --fail-under=84`); `linux-sandbox` (`pytest` on `test_process_hardening.py`, `test_extraction_sandbox.py`, `test_linux_sandbox_guard.py`, and `test_exporter_output_hardening.py` with WeasyPrint and `pdflatex` required); `test-cli` (`research-cli --version`, `--help`, `pytest tests/test_cli.py`); `security` (`bandit` with `--exit-zero`, `pip-audit`); `validate-docker` (hadolint on `Dockerfile`, test builds of the API `production` target and the web image with `push: false`); `validate-k8s` (`yamllint` on `k8s/*.yaml` and `kubectl kustomize k8s > /dev/null`); `frontend-ci` (`npm ci`, `npm run lint`, `npm run build`, Playwright Chromium install and `npm run test:e2e:contract`); `all-checks` (fails if any required job has a result other than `success`, covering failed, skipped and cancelled jobs) |
| `integration-tests.yml` | push and pull request on `main`; manual | `integration-tests` (30-minute timeout; PostgreSQL 16 and Redis 7 services, `alembic upgrade head`, `pytest tests/integration/` with `--cov-fail-under=50`, artifact and Codecov upload) |
| `e2e-tests.yml` | push and pull request on `main`; manual | `e2e-python` (30-minute timeout on `ubuntu-24.04`; prepares `$RUNNER_TEMP/proof/{staging,publish/diagnostic}` via `proof_bundle.py prepare --tier offline` with a generated, masked `E2E_CONTROL_TOKEN` written to `staging/needles/control.txt` and default `PROOF_UPLOAD` set to `publish/diagnostic`; installs Python `--extra dev`, web dependencies, and Playwright Chromium; runs `scripts/e2e_stack.sh gate` before starting `docker-compose.yml` + `docker-compose.e2e.yml` with a 6-minute step timeout and nginx ports `18080`/`18443` and waiting up to 90 s for `/health`; runs five `if: always()` producers wrapped in `scripts/e2e_deadline.py -k 15` that write exit codes to `staging/exit/*.code` without aborting the job — `python_e2e` (345 s / 7 min), `playwright` (`run_e2e_proof.sh --internal-phase playwright`, 165 s / 4 min), `collect` (60 s) + `compose_logs` (30 s) in a 3-minute step, and `restore_drill` (`scripts/verify_restore.sh`, 165 s / 4 min); runs `proof_bundle.py finalize --tier offline --expect-clean-tree` (`if: always()`, 105 s / 3 min); selects `publish/bundle` if `verification-manifest.json` exists or falls back to `publish/diagnostic`; appends `SUMMARY.md` to `$GITHUB_STEP_SUMMARY`; always uploads `${{ env.PROOF_UPLOAD }}` as `proof-bundle-<sha>` via `actions/upload-artifact@v7` with 14-day retention; enforces the proof gate failing unless `exit/finalize.code` is `0` and `PROOF_UPLOAD` ends in `/bundle`; tears down with `docker compose down -v`) |
| `release.yml` | tags `v*`; manual with a `version` input | `validate-version` (`vMAJOR.MINOR.PATCH` with optional suffix), `generate-changelog`, `build-release-artifacts` (wheel, sdist and a PyInstaller `research-cli` binary on `ubuntu-latest` and `macos-latest`), `create-release`, `publish-pypi` (skipped for pre-release versions; needs `PYPI_API_TOKEN`), `notify-release` (Slack webhook) |
| `cd.yml` (CD Pipeline) | tags `v*`; push to `develop`; manual with `environment` (`staging` or `production`) and `skip_tests` | `determine-environment`, `pre-deployment-checks` (`pytest tests/test_api.py::TestHealthEndpoints`, `python scripts/verify_deployment_assets.py --allow-placeholder-digest k8s`; skipped when `skip_tests` is `true`, which also skips `build-image` and both deploy jobs, since they need it), `build-image` (builds and pushes the `production` API image to `gcr.io` and outputs its digest), `deploy-staging` and `deploy-production` (GKE through `google-github-actions`, both depending on `build-image`; production runs only for `v*` tags, pins `build-image`'s digest, and performs a rolling update via `kustomize build .` piped to `kubectl apply` and `kubectl rollout status`), `rollback` |

`tests/unit/test_e2e_journeys_have_no_xfail.py` runs in `ci.yml`'s `test` job and guards the journey and proof-bundle contracts without requiring Docker: it collects `tests/e2e/journeys` via `pytest.main(["--collect-only", ...])` and fails if any item carries an effective `xfail`, `skip`, or `skipif` mark (including helper-applied marks) or any collector is skipped; AST-scans `tests/e2e/journeys/*.py` for runtime `pytest.skip()`, `pytest.xfail()`, or `pytest.importorskip()` calls; and verifies that every pytest identity in `scripts/proof_bundle.py`'s `OFFLINE_SUBSYSTEM_SPECS` matches a collected test under `tests/e2e/` and every expected Playwright title exists in `golden-run.spec.ts` or `cerebro/web/tests/e2e/real/*.spec.ts`.

`cd.yml`'s `build-image` job builds and pushes `research-platform-api` to `gcr.io` and exports its digest; `deploy-staging` and `deploy-production` pin the deployment manifest to that digest via `kustomize edit set image`. No manifest deploys a web image and no workflow pushes one (`ci.yml` builds the web image with `push: false`). See the [deployment guide](deployment-monitoring-guide.md).
