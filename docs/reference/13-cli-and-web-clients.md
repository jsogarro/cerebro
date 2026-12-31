# CLI and web clients

Two clients talk to the HTTP API: the `research-cli` command-line tool in `src/cli/` and the React workbench in `cerebro/web/`. Both authenticate with a bearer token. The CLI takes it from `RESEARCH_AUTH_TOKEN`; the workbench has a `/login` page (linked from the landing page) and a sign-out button in the header. The login page posts credentials and an optional authenticator or recovery code (`totp_code`) to `POST /api/v1/auth/login` and stores the access token, and every `/app` route redirects to `/login` without one. Signing out calls `POST /api/v1/auth/logout`, clears the stored token and query cache, and returns to `/login`. The access token is not refreshed: a `401` on any authenticated API call clears it and returns the browser to `/login`. The run launch and cancel buttons call the mounted `POST /api/v1/runs` and `POST /api/v1/runs/{run_id}/cancel` routes.

## Summary

| Feature | Status | Entry point | Source |
|---|---|---|---|
| `research-cli` commands (`agents`, `authority`, `evals`, `library`, `projects`, `runs`, `tokens`, `config`, `health`, `completion`) | Active | `research-cli` | `src/cli/main.py` (`cli`) |
| Progress streaming over WebSocket | Active | `research-cli projects progress ID --stream` | `src/cli/websocket_client.py` (`CLIWebSocketClient`) |
| Web workbench: sign-in and sign-out | Active | `/login`, header sign-out | `cerebro/web/src/pages/Login.tsx`, `cerebro/web/src/api/session.ts` |
| Web workbench: research projects, agents list, memory | Active | `/app/research`, `/app/agents`, `/app/memory` | `cerebro/web/src/api/research.ts`, `cerebro/web/src/api/agents.ts`, `cerebro/web/src/api/memory.ts` |
| Web workbench: workflows, runs, run detail, costs | Active | `/app/workflows`, `/app/runs`, `/app/runs/:id`, `/app/costs` | `cerebro/web/src/api/workflows.ts`, `cerebro/web/src/api/runs.ts`, `cerebro/web/src/api/costs.ts` |
| Playwright end-to-end suite | Active | `npm run test:e2e` | `cerebro/web/tests/e2e/` |

## research-cli

### Install and run

`pyproject.toml` declares the script `research-cli = "src.cli.main:cli"`, so installing the package from a repository checkout (`pip install -e .` or `uv pip install -e .`) puts `research-cli` on the path. The `development` image target used by the compose `api` service installs the package with `uv pip install -e ".[dev,mcp]"`. The `api` service has no fixed container name, so run the CLI inside it with:

```bash
docker compose exec api research-cli health
```

The `api` service publishes host port `${API_HOST_PORT:-8000}`, so a CLI installed on the host reaches it at the default `http://localhost:8000`. The Makefile wraps three calls: `make cli-health` (`research-cli health`), `make cli-projects` (`research-cli projects list`) and `make cli-test` (creates a project titled "Test Project").

### Configuration

`CLIConfig.from_env` loads `~/.research-cli.env` when it exists and the `.env.cli` file in the current directory otherwise, then reads these variables. `.env.cli.example` in the repository root lists them.

| Variable | Default | Meaning |
|---|---|---|
| `RESEARCH_API_URL` | `http://localhost:8000` | API base URL. Must start with `http://` or `https://`; a trailing slash is removed. |
| `RESEARCH_API_TIMEOUT` | `30` | Request timeout in seconds. |
| `RESEARCH_OUTPUT_FORMAT` | `table` | One of `table`, `json`, `yaml`, `csv`. |
| `RESEARCH_VERBOSE` | `false` | `true`, `1` or `yes` enables verbose output. |
| `RESEARCH_COLOR` | `true` | `true`, `1` or `yes` keeps colored output. |
| `RESEARCH_MAX_RETRIES` | `3` | Retry attempts after the initial try for a request that fails at the transport level (`>= 0`). |
| `RESEARCH_AUTH_TOKEN` | none | Sent as `Authorization: Bearer <token>`. |

`--format` defaults to unset, so `RESEARCH_OUTPUT_FORMAT` and a saved `~/.research-cli.env` value apply unless `--format` is passed. Precedence is `--format`, then `RESEARCH_OUTPUT_FORMAT`, then the saved `~/.research-cli.env` (or `.env.cli`) file, then `table`. Passing `--format` overrides output formatting for that invocation only without altering the loaded configuration, `config set`, or what `config save` writes.

`research-cli config` takes an action:

- `show [KEY]` prints the whole configuration or one key.
- `set KEY VALUE` changes a value for the current process only. `verbose` and `color` accept `true`, `1`, `yes`; `api_timeout` and `max_retries` (`>= 0`) are integers and take effect on subsequent requests. Setting `api_key` is rejected with a deprecation message.
- `save` writes the configuration to `~/.research-cli.env`, where saved values such as `RESEARCH_OUTPUT_FORMAT` apply on later runs unless overridden by an environment variable or `--format`.

Because `set` does not persist, use `--api-url`, an exported `RESEARCH_*` variable or `config save` after exporting the variable to keep a setting.

The client retries only `httpx.TransportError` and `httpx.TimeoutException` up to `max_retries` times after the initial attempt, with exponential backoff between 4 and 10 seconds. HTTP error responses are raised at once and not retried.

### Authentication

`RESEARCH_AUTH_TOKEN` is sent as `Authorization: Bearer`. The API reads only the bearer header. Configuring `RESEARCH_API_KEY` without `RESEARCH_AUTH_TOKEN` fails locally before any network request with a deprecation error; an API key is never sent as `X-API-Key` or reinterpreted as a bearer token.

The offline `evals dataset` commands run locally. Protected API routes require a token. `/health` and `/ready` are public. Obtain a token from the login route (see [authentication and tenancy](04-authentication-and-tenancy.md)) and export it as `RESEARCH_AUTH_TOKEN`.

`projects create` sends a `user_id`, and the API returns `403` when it differs from the authenticated user. `--user-id` is optional: the client takes the `sub` claim of `RESEARCH_AUTH_TOKEN` (decoded without verification) when the option is absent, and fails with `user id unknown: pass --user-id or authenticate with a JWT token` when there is neither.

### Global options

| Option | Default | Meaning |
|---|---|---|
| `--api-url TEXT` | `RESEARCH_API_URL` | API base URL |
| `--format`, `-f` `[table\|json\|yaml\|csv]` | `RESEARCH_OUTPUT_FORMAT` (fallback `table`) | Output format |
| `--verbose`, `-v` | off | Enable verbose output |
| `--no-color` | off | Disable colored output |
| `--version` | | Print `research-cli, version 0.1.0` |

### Commands

`research-cli evals dataset verify datasets/golden/manifest.json` checks the file bytes, case digests, split membership and dataset identity. It scans the manifest's checkout for the canary under `src/` and rejects source symlinks with `I8`. For a detached manifest it scans the loader's checkout. A verification failure prints its invariant code and exits with status 1. `research-cli --format json evals dataset show datasets/golden/manifest.json` prints the verified manifest. Both commands work offline and read only the public files.

For a sealed split, `src.evals.datasets.load_split` requires a committed `datasets/<name>/manifest.json` and `holdout_access.log` in the manifest's checkout. It reads `<name>-<split>.jsonl` from `CEREBRO_EVAL_HOLDOUT_DIR` (default `~/.cerebro/holdout`). The directory must resolve outside both the loader's and the manifest's checkouts. The file must have mode `0600`. A local sign-off passes `allow_sealed=True` and either `calibration_certification` or `release_candidate` as its purpose. Scheduled events and CI runs cannot read the holdout. Each successful read appends its timestamp, purpose, dataset label and caller to the dataset's ledger. Commit that line with the sign-off that used the read.

A failed API call in an `agents` or `projects` command prints an error and exits with status `1`, with two exceptions: `projects create --file` catches each project's failure and exits `0` even when every project fails, and `projects progress --watch` (and the `--stream` fallback) prints an `APIError` and keeps polling instead of exiting.

**`research-cli health`** calls `GET /health` and `GET /ready`. With `--verbose` it also lists each readiness check.

**`research-cli completion [bash|zsh|fish]`** prints the shell line that enables completion.

**`research-cli agents`**

| Command | Arguments and options | Calls |
|---|---|---|
| `query` | `QUERY_TEXT`; `--domains`/`-d` (repeatable); `--type`/`-t` `research\|analyze\|synthesize` (default `research`); `--authority-id`; `--authority-version` | `POST /api/v1/query/{type}` |
| `route` | `QUERY_TEXT`; `--strategy`/`-s` `cost_efficient\|quality_focused\|balanced` (default `balanced`) | `POST /api/v1/masr/route` |
| `estimate` | `QUERY_TEXT`; `--domains`/`-d` (repeatable) | `POST /api/v1/masr/estimate-cost` |
| `execute` | `AGENT_TYPE QUERY_TEXT`; `--max-sources` (integer, for literature review); `--authority-id`; `--authority-version` | `POST /api/v1/agents/{AGENT_TYPE}/execute` |
| `chain` | `QUERY_TEXT`; `--agents`/`-a` (repeatable, required, in order); `--authority-id`; `--authority-version` | `POST /api/v1/agents/chain` |
| `status` | none | `GET /api/v1/masr/status` |

`--authority-id` and `--authority-version` must be given together; either one alone is a usage error. Together they are sent as `authority_reference` with `authority_id` and `authority_version`. `query`, `execute` and `chain` print the `results` field of the response or the whole response when it has none. `route` and `estimate` print `n/a` when `estimated_cost` is `null`, and `route` treats a `null` `supervisor_allocations` value as empty.

**`research-cli projects`**

| Command | Arguments and options | Calls |
|---|---|---|
| `create` | `--title`/`-t`; `--query`/`-q`; `--domains`/`-d` (comma-separated); `--user-id`/`-u`; `--depth` `survey\|comprehensive\|exhaustive` (default `comprehensive`); `--scope`/`-s` `key=value` (repeatable); `--interactive`/`-i`; `--file`/`-f` PATH | `POST /api/v1/research/projects` |
| `get` | `PROJECT_ID` | `GET /api/v1/research/projects/{id}` |
| `list` | `--user-id`/`-u`; `--status`/`-s`; `--limit`/`-l` (default `10`); `--offset`/`-o` (default `0`) | `GET /api/v1/research/projects` |
| `progress` | `PROJECT_ID`; `--watch`/`-w`; `--stream`/`-s`; `--interval`/`-i` seconds (default `5`) | `GET /api/v1/research/projects/{id}/progress`; WebSocket `/ws/cli/{id}` |
| `cancel` | `PROJECT_ID`; `--force`/`-f` skips the confirmation prompt | `POST /api/v1/research/projects/{id}/cancel` |
| `results` | `PROJECT_ID`; `--output`/`-o` PATH | `GET /api/v1/research/projects/{id}/results` |
| `refine` | `PROJECT_ID`; `--scope`/`-s` `key=value` (repeatable); `--max-sources` (integer); `--languages` (comma-separated) | `POST /api/v1/research/projects/{id}/refine` |

Notes on individual commands:

- **`create`** works in three modes. With `--file`, a `.yaml`, `.yml` or `.json` file holds one project or a list of projects, each with `title`, `query_text` and `domains` (`depth_level` defaults to `comprehensive`), and the command prints a created/failed summary. With `--interactive`, it prompts for each value. Otherwise `--title`, `--query` and `--domains` are all required. `--scope` values are parsed to booleans, integers, floats or bracketed lists when they look like them.
- **`progress`** prints the current progress once. `--watch` polls every `--interval` seconds until `progress_percentage` reaches 100. `--stream` probes `/ws/health` over HTTP when verbose, opens a WebSocket to `/ws/cli/{project_id}` with the token in a `token` query parameter, prints an accurate stopped message when retries are exhausted or disabled, and falls back to polling when streaming fails. `--watch` and `--stream` cannot be combined.
- **`results`** prints results in the selected `--format` (JSON by default, YAML for `yaml`, RFC-4180 CSV for `csv`). With `--output` it writes the formatted results to disk in the chosen format.
- **`refine`** sends an unwrapped `ResearchScope` payload (placing custom `-s key=value` pairs in `parameters`), persists the scope on the project, and exits with an error when no scope parameter is given or when a run is active (`409`).

**`research-cli runs`**

| Command | Arguments and options | Calls |
|---|---|---|
| `list` | `--limit`/`-l`; `--cursor`; `--workflow-id`; `--status`/`-s` | `GET /api/v1/runs` |
| `get` | `RUN_ID` | `GET /api/v1/runs/{id}` |
| `detail` | `RUN_ID`; `--limit`/`-l` | `GET /api/v1/runs/{id}`, `/tasks`, `/artifacts`, `/evaluations` |
| `history` | `RUN_ID`; `--limit`/`-l`; `--cursor`; `--follow`/`-F`; `--max-reconnects` | `GET /api/v1/runs/{id}/event-history` (or SSE `/api/v1/runs/{id}/events` with `--follow`) |
| `follow` | `RUN_ID`; `--cursor`; `--max-reconnects` | `GET /api/v1/runs/{id}/events` (SSE) |
| `evaluations` | `RUN_ID`; `--limit`/`-l` | `GET /api/v1/runs/{id}/evaluations` |
| `cancel` | `RUN_ID`; `--force`/`-f` | `POST /api/v1/runs/{id}/cancel` |

`runs detail` and `runs evaluations` report unevaluated dimensions explicitly as `not_attempted`. `runs history --follow` and `runs follow` send the bearer token in the `Authorization` header (never the URL), deduplicate replayed frames by `idempotency_key`, resume using `Last-Event-ID` across bounded reconnects, stop on terminal run events, and exit non-zero with the last cursor when reconnects are exhausted. `runs cancel` prints the server's returned status (`cancelling`, `cancelled`, or terminal state) without claiming a vendor refund.

**`research-cli library`** (operator commands, direct database access via `DATABASE_URL`; `pull-model` alone reaches the network)

| Command | Arguments and options | Purpose |
|---|---|---|
| `backfill-works` | `--organization-id` (required UUID) | Walks existing `source_snapshot` artifacts carrying a `bibliography` and resolves works idempotently; prints counts including `identity_conflict`. |
| `unlink-snapshot` | `CONTENT_SHA256`; `--organization-id` (required UUID) | Removes the snapshot's `work_snapshots` rows and every `work_identifiers` row asserted by that digest, and records the unlink so `backfill-works` skips the digest. |
| `pull-model` | `--model` (default `sentence-transformers/all-MiniLM-L6-v2`); `--revision` (default pinned commit hash) | One-time network download of the pinned embedding model into the local cache (`trust_remote_code=False`) |
| `ingest` | exactly one of `--run ID`, `--pending`, or `--uploads`; optional `--organization-id` | Ingest public evidence for one run, backfill succeeded runs whose evidence has no passages in the active embedding space, or backfill live unexpired uploads with no passages; runs with no deadline |

### Output formats

`--format` selects `table`, `json`, `yaml` or `csv` for the `projects` commands that print projects or progress. Project lists and single projects support all four formats, with `csv` rendered by `tabulate`. Progress is rendered as `table` text for both `table` and `csv`. The `agents` commands print with Rich and ignore `--format`.

### Errors

A failed request prints `<operation> failed: <detail>` (for example `Failed to fetch project: ...`) and exits with status `1`. `<detail>` is the `detail` field of the JSON error body when the body has one, and the raw response text otherwise. The API's error envelope is `{"error": {"code", "message", "details"}}` with no `detail` key, so the CLI prints that JSON text. A `404` from `projects get`, `progress` or `cancel` prints `Project not found: <id>`, and from `projects results` prints `Results not found for project: <id>`. No command treats `401`, `403` or `422` differently from other statuses. `health` prints `Failed to connect to API: ...` when the connection fails.

## Web workbench

### Stack and commands

`cerebro/web` is a Vite single-page app: React 19, TypeScript, React Router 7, TanStack Query 5, axios, zustand, Tailwind CSS 3 and Radix UI components. `package.json` declares no Node engine.

| Command | What it runs |
|---|---|
| `npm run dev` | `vite` dev server; proxies `/api` and `/ws` to `VITE_API_URL` (default `http://localhost:8000`) |
| `npm run build` | `tsc -b && vite build` |
| `npm run lint` | `eslint .` |
| `npm run preview` | `vite preview` |
| `npm run test:e2e` | `playwright test` |

### Serving

The compose `web` service builds `cerebro/web/Dockerfile` (a Node 20 build stage, then an nginx image that runs as the `nginx` user and listens on 8080) and publishes it on host port `${WEB_HOST_PORT:-3000}`. Its nginx serves the built files with a fallback to `index.html` for client-side routes and does not proxy the API. The compose `nginx` service publishes `${NGINX_HTTP_HOST_PORT:-80}` and `${NGINX_HTTPS_HOST_PORT:-443}` and uses `docker/nginx/nginx.conf`: `/api/` and `/ws` go to `api:8000`, `/health` and `/ready` are proxied to `api:8000`, `/docs` is served from nginx's own static root (and returns 404 there), and every other path goes to `web:8080`. `/live` is not proxied and reaches the web container.

### Authentication

`cerebro/web/src/api/auth.ts` reads and writes the access token in `localStorage` under `cerebro.access_token`. `src/pages/Login.tsx` and `src/api/session.ts` post `email`, `password`, and (when entered) `totp_code` to `POST /api/v1/auth/login` and store `tokens.access_token` via `setAccessToken`. Users with two-factor authentication enabled can enter a 6-digit TOTP or recovery code before submitting, or after a `401` MFA challenge while keeping their entered credentials intact. `src/components/common/RequireAuth.tsx` wraps `/app/*` and redirects unauthenticated visitors to `/login`, preserving path, query and hash. The header sign-out control (`src/components/layout/Header.tsx`) calls `signOut()` (`POST /api/v1/auth/logout` followed by `setAccessToken(null)`), clears the TanStack Query cache and navigates to `/login`. The axios client in `src/api/client.ts` uses base URL `/api/v1`, adds `Authorization: Bearer <token>` when a token exists, extracts messages from the API's `{"error": {"code", "message", "details"}}` envelope, and clears the token and redirects to `/login` on any `401` response outside `/auth/login` and `/auth/logout` (including requests with `handleErrorLocally: true`). The WebSocket manager in `src/api/websocket.ts` sends the token as a `token` query parameter. `tokenSubject` decodes the token's `sub` claim, and creating a research project refuses to proceed without a token.

### Pages

> **Partly wired.** The API mounts the workflow catalogue routes (`GET /api/v1/workflows`, `GET /api/v1/workflows/{id}`), run launch and cancellation (`POST /api/v1/runs`, `POST /api/v1/runs/{id}/cancel`), the read-only run routes (`GET /api/v1/runs`, `/runs/{id}` and its `/tasks`, `/evidence`, `/artifacts`, `/evaluations`, `/event-history`), and the organization spend overview (`GET /api/v1/costs`). The run detail page reads history from `/event-history`; `GET /api/v1/runs/{run_id}/events` streams server-sent events and the client does not call it. The agents page has no log panel.

| Route | Page | Backend calls | Backed |
|---|---|---|---|
| `/` | `Landing` | none | static |
| `/app`, `/app/*` | redirect to `/app/workflows` | none | static |
| `/app/workflows` | `Workflows` | `GET /api/v1/workflows`; `POST /api/v1/runs` from the run form | Yes. `GET /api/v1/workflows` and `POST /api/v1/runs` (with `Idempotency-Key`) are mounted. |
| `/app/runs` | `Runs` | `GET /api/v1/runs`; `POST /api/v1/runs/{id}/cancel` | Yes. Both list and cancel routes are mounted. |
| `/app/runs/:id` | `RunDetail` | `GET /api/v1/runs/{id}`, `/tasks`, `/event-history`, `/evidence`, `/evidence/{evidence_id}/excerpt`, `/artifacts`, `/evaluations`, `POST /api/v1/runs/{id}/cancel` | Reads and cancellation are mounted. The client pages `event-history` and `evidence` with `next_cursor` (up to 50 pages of 200 rows), resolves digest-verified evidence excerpts via `/evidence/{evidence_id}/excerpt`, renders `research_report` artifacts with latest bound `ClaimSupportView` verdicts, polls post-terminal evaluations while any registered evaluator reports `not_attempted`, and reads the remaining sub-resources (`tasks`, `artifacts`, `evaluations`) as one page of up to 200 rows. |
| `/login` | `Login` | `POST /api/v1/auth/login` | Yes |
| `/app/research`, `/app/research/:id` | `Research` | `GET` and `POST /api/v1/research/projects`; `GET /api/v1/research/projects/{id}`; WebSocket `/ws` | Yes |
| `/app/agents` | `Agents` | `GET /api/v1/agents` | Yes |
| `/app/memory` | `Memory` | `GET /api/v1/memory`, `GET /api/v1/memory/{id}`, `DELETE /api/v1/memory/{id}` | Yes (linked from primary sidebar) |
| `/app/costs` | `Costs` | `GET /api/v1/costs` | Yes. Displays tenant-scoped daily journal spend (settled, unsettled/unknown, cap utilization, alert state, and per-run breakdown). |

### End-to-end tests

`cerebro/web/tests/e2e/` holds Playwright specs written in TypeScript: accessibility (`a11y-axe`, `a11y-keyboard`, `dark-mode-axe`, `wave6-accessibility`), layout and theme (`responsive-walkthrough`, `theme-tokens`, `landing`), sign-in and the route guard (`sign-in`), workbench behaviour (`runs`, `run-detail`, `workflows`, `removed-pages`, `workbench-ui`, `workbench-contracts`, `user-journey`, `api-contract`, `golden-run`), and the real-backend suite in `cerebro/web/tests/e2e/real/`. Run the suite from `cerebro/web` with `npm run test:e2e`. `playwright.config.ts` runs one Chromium project, starts `npm run dev` on `127.0.0.1:5173` (override with `PLAYWRIGHT_HOST` and `PLAYWRIGHT_PORT`), points the dev server at `PLAYWRIGHT_BACKEND_URL` (then `VITE_API_URL`, then `http://127.0.0.1:8000`), and retries twice when `CI` is set. The `user-journey`, `api-contract`, `wave6-accessibility` and `workbench-ui` specs intercept API calls with `page.route`. A global setup writes a signed-in browser state used by the suite; the sign-in and route-guard block in `sign-in.spec.ts`, the `real-backend Golden Run` block in `golden-run.spec.ts`, and all four `real/*.real.spec.ts` files override it to start signed out.

`cerebro/web/tests/e2e/real/` contains four real-backend specs (`sign-in.real.spec.ts`, `workflows-runs.real.spec.ts`, `costs.real.spec.ts`, `memory.real.spec.ts`), shared helpers (`helpers.ts`), and three always-on guard/contract specs (`no-stubs.spec.ts`, `helpers.spec.ts`, `runtime-observer.spec.ts`). Each `*.real.spec.ts` self-skips unless `PLAYWRIGHT_REAL_BACKEND=1`. `no-stubs.spec.ts` enforces that none of the four `*.real.spec.ts` files or `helpers.ts` uses `page.route(`, `context.route(`, `routeFromHAR`, or `mock-api`, and that Playwright screenshot calls go only through `shot()` in `helpers.ts` (which masks password and TOTP inputs). `sign-in.real.spec.ts` exercises password sign-in, wrong-password rejection, and TOTP sign-in/replay through `/login`. The proof run records sign-in traces in staging and withholds them during finalization. The other three specs register and sign in outside Playwright traces via `sessionOutsideTrace` (Node `fetch` plus `context.addInitScript` seeding `localStorage['cerebro.access_token']`), and `costs.real.spec.ts` seeds a cost row via `POST /__e2e__/seed-cost` with `X-E2E-Control-Token`. Every page-driven compose test calls `observeRuntime` and `finishRuntime` (`helpers/runtime-observer.ts`) to attach `runtime-evidence` JSON and assert zero unexpected console, page, request, or HTTP failures.

In `golden-run.spec.ts`, the `real-backend Golden Run` block self-skips unless `PLAYWRIGHT_REAL_BACKEND=1`; with it set, `backend is reachable` checks `GET /health` and attaches `http-receipt`, and the page test registers and signs in via `/api/v1/auth` and `/login`, verifies OpenAPI route and schema completeness, submits a live-mode workflow run to the fixture-backed test stack, inspects the stored `fixture.claim_support` evaluation pass and bound evidence digest/locator, verifies durable reload (including an API restart when `PLAYWRIGHT_RESTART_CMD` is provided), cancels a held run without workbench route stubs, and finishes with `finishRuntime`. The separate `real-backend Golden Run: form to priced provider` block spawns `tests.e2e.priced_provider_stack` and forwards `/api/v1/**` to it via `page.route` without stubbing responses (`npm run test:e2e:contract` excludes both blocks with `--grep-invert "real-backend Golden Run"`).

To run `golden-run.spec.ts` and `real/` against the Compose e2e stack (`docker-compose.yml` + `docker-compose.e2e.yml`) locally, start an isolated stack with `owner="$(scripts/e2e_stack.sh up)"`, run `set -a; source "$owner"; set +a` to export `PLAYWRIGHT_BACKEND_URL`, `VITE_API_URL`, `PLAYWRIGHT_PORT=15173`, `PLAYWRIGHT_ISOLATED=1`, and `E2E_CONTROL_TOKEN`, run `PLAYWRIGHT_REAL_BACKEND=1 npx playwright test golden-run.spec.ts tests/e2e/real --grep-invert '@n6-reopen' --retries=0 --trace=on --reporter=list,json,junit` from `cerebro/web`, and tear down with `scripts/e2e_stack.sh down --owner-file "$owner"`. `scripts/run_e2e_proof.sh` and `.github/workflows/e2e-tests.yml` run the same Playwright command against the compose stack as the `playwright` phase of proof-bundle generation. `scripts/run_fixture_workbench.sh` provisions a disposable Postgres/Redis stack, runs migrations, starts `tests.e2e.stack_app:app` with external provider keys unset and the pinned synthetic fixture manifest configured, and runs `golden-run.spec.ts` with `PLAYWRIGHT_RESTART_CMD`. The standard Compose run includes `@n6-legacy-late`, while the three `@n6-reopen` journeys run separately after Compose teardown via `FIXTURE_PROFILE=no-manifest bash scripts/run_fixture_workbench.sh` with a disposable V2 backend, no fixture manifest, and restart control.

## Source map

- `pyproject.toml`: `[project.scripts]` entry `research-cli`
- `src/cli/main.py`: root group, `config`, `health`, `completion`
- `src/cli/commands/agents.py`, `src/cli/commands/authority.py`, `src/cli/commands/library.py`, `src/cli/commands/projects.py`, `src/cli/commands/runs.py`, `src/cli/commands/tokens.py`: command groups
- `src/cli/client.py`: `ResearchAPIClient`, `APIError`, retry policy, token subject decoding
- `src/cli/config.py`: `CLIConfig` and the `RESEARCH_*` variables
- `src/cli/formatters.py`: `OutputFormatter` for table, JSON, YAML and CSV
- `src/cli/websocket_client.py`: `CLIWebSocketClient` used by `progress --stream`
- `src/cli/utils.py`: file loading, `key=value` parsing, interactive prompts
- `.env.cli.example`: example CLI environment file
- `cerebro/web/src/router/index.tsx`: route table
- `cerebro/web/src/api/`: API clients (`client.ts`, `auth.ts`, `websocket.ts`, `research.ts`, `agents.ts`, `runs.ts`, `costs.ts`, `workflows.ts`, `workbench.ts` (run and workflow contract types), `session.ts` (login and logout))
- `cerebro/web/src/pages/`: page components
- `cerebro/web/tests/e2e/`, `cerebro/web/tests/e2e/real/`, `cerebro/web/scripts/trace_opens.mjs`, `cerebro/web/playwright.config.ts`: end-to-end suite and trace verification helper
- `cerebro/web/Dockerfile`, `cerebro/web/nginx.conf`: web image
- `docker-compose.yml`, `docker/nginx/nginx.conf`: `web` and `nginx` services and the reverse proxy
