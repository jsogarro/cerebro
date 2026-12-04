# Deployment and monitoring

This guide covers the deployment artifacts that exist in this repository: one Dockerfile, two Docker Compose files, a Kustomize set under `k8s/`, a CD workflow and the health and metrics endpoints the application exposes. For settings, see [configuration](reference/02-configuration.md).

## Deployment artifacts in this repository

| Artifact | Path | Purpose |
|---|---|---|
| Image definition | `Dockerfile` | Four stages: `base`, `development`, `builder`, `production` |
| Container entrypoint | `docker/entrypoint.sh` | Runs the roles script and `alembic upgrade head` unless `SKIP_MIGRATIONS=1`, then starts the command |
| Database init script | `docker/init.sql` | Extensions, schemas and types for a fresh Postgres container |
| Reverse proxy config | `docker/nginx/nginx.conf` | Routes `/api/`, `/ws`, `/health` and `/ready` to the API and `/` to the web container |
| Development stack | `docker-compose.yml` | API, Postgres, Redis, nginx, web, optional tools |
| Production stack | `docker-compose.production.yml` | The same services with limits, secrets, Prometheus and Grafana |
| Kubernetes manifests | `k8s/` | Namespace, service account, config map, external secrets, deployment, services, ingress, autoscaler, network policy, Kustomize file |
| CD workflow | `.github/workflows/cd.yml` | Deploys to GKE with Kustomize (see [Kubernetes](#kubernetes)) |
| Local runner | `start.sh` | Starts Uvicorn and the Vite dev server without containers |

`Makefile` wraps these: `make prod-build`, `make prod-up`, `make prod-down` and `make prod-logs` run `docker-compose.production.yml` through `scripts/compose.sh`, which calls `docker compose` with `.env` and `~/.env` as env files when they exist. `make k8s-deploy` runs `kubectl apply -k k8s/` (see [Kubernetes](#kubernetes)).

## Container image

`Dockerfile` pins the Python 3.13 slim base image by digest and defines these stages:

| Stage | Contents | Command |
|---|---|---|
| `base` | `gcc`, `g++`, `curl`, `git`, `uv` | none |
| `development` | `pip install -e ".[dev,mcp]"`, `src/`, `tests/`, `alembic/`, entrypoint | `uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload` |
| `builder` | `scripts/install-locked.sh --extra stats` and `src/` | none |
| `production` | Site-packages, `alembic`, `uvicorn`, `src/`, `alembic/` copied from `builder`; runs as the non-root user `app` | `uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --workers 1` |

The `production` stage declares a healthcheck that runs `curl -f http://localhost:8000/health` every 30 seconds (timeout 3 seconds, start period 40 seconds, 3 retries).

Both runnable stages use `docker/entrypoint.sh` as the entrypoint. Unless `SKIP_MIGRATIONS=1` (set on `api` in both compose files, where the `db-roles` and `migrate` one-shot services do this work), it runs `alembic upgrade head` and, if that fails, prints the exit status and exits with it, so the container never starts the application against an unmigrated schema. It exits with status 64 when no command is supplied. Otherwise it `exec`s the command.

Build locally with `docker compose build` (development stage, `docker-compose.yml`) or `make prod-build` (production stage). The `build-image` job of `cd.yml` pushes the API image to `gcr.io`.

## Docker Compose (production file)

`docker-compose.production.yml` defines these services:

| Service | Image or build | Host port | Notes |
|---|---|---|---|
| `api` | `Dockerfile`, target `production` | 8000 | Memory limit 2G, `read_only: true`, `tmpfs` for `/tmp` and `/var/cache/nginx` |
| `postgres` | `postgres:16-alpine` | 5432 | Volume `postgres_data_prod`, user `research`, database `research_db` |
| `redis` | `redis:7-alpine` | 6379 | Started with `--requirepass ${REDIS_PASSWORD}`, volume `redis_data_prod` |
| `web` | `cerebro/web/Dockerfile` | none | Built with `VITE_API_URL=/api/v1` |
| `nginx` | `nginx:alpine` | 80, 443 | Mounts `docker/nginx/nginx.conf` |
| `prometheus` | `prom/prometheus:latest` | 9090 | 90-day retention |
| `grafana` | `grafana/grafana:latest` | 3000 | Admin password from `GRAFANA_PASSWORD` |
| `languagetool` | `erikvl87/languagetool:6.8@sha256:...` | none | Opt-in `grammar` profile; `grammar-net` (`internal: true`), `Java_Xms=256m`/`Java_Xmx=1g`, 1536M/1.0 CPU limits, healthcheck on port 8010 `/v2/languages` |

The file reads these variables from the environment or an env file: `DB_PASSWORD`, `REDIS_PASSWORD`, `SECRET_KEY`, `CORS_ORIGINS` (a JSON array, for example `["https://app.example"]`), `GRAFANA_PASSWORD` and (optional, empty by default) `GEMINI_API_KEY`. Compose interpolates an unset variable among these to an empty string with a warning, so they are required in effect: an empty `SECRET_KEY` fails the application's 32-character check, and an empty `DB_PASSWORD` makes the Postgres container refuse to start.

`JWT_PRIVATE_KEY_FILE` and `JWT_PUBLIC_KEY_FILE` are the only two variables Compose enforces: it refuses to start without them. They point at the RSA PEM files, which Compose mounts into the `api` container as `/run/secrets/jwt_private.pem` and `/run/secrets/jwt_public.pem`; the service sets `JWT_PRIVATE_KEY_PATH` and `JWT_PUBLIC_KEY_PATH` to those paths.

The production compose file binds two repository files: `./docker/init.sql` into `postgres` (`/docker-entrypoint-initdb.d/01-init.sql`) and `./docker/nginx/nginx.conf` into `nginx` (`/etc/nginx/nginx.conf:ro`).

`docker/nginx/nginx.conf` rate-limits `/api/` (10 requests per second per client address, burst 20) and `/ws` (5 per second, burst 10), proxies `/api/`, `/ws`, `/health` and `/ready` to `api:8000`, serves `/docs` from its own static root (404 there, so FastAPI's `/docs` is not reachable through the proxy even with `DEBUG=true`) and sends everything else to `web:8080`. The `/ws` location keeps connections open for up to 86400 seconds.

The `api` service mounts the named volume `source_snapshots_prod` at `/var/lib/cerebro/source_snapshots` and sets `SOURCE_SNAPSHOT_DIR=/var/lib/cerebro/source_snapshots`. The production image creates that path owned by the `app` user, so the volume is writable under `read_only: true` and snapshots survive container replacement. Startup and `/ready` verify that `SOURCE_SNAPSHOT_DIR` exists, is writable, and does not point to temporary storage (`/tmp` or `/var/tmp`) when `ENVIRONMENT=production`.

Run a disposable backup and restore drill without modifying live volumes with `./scripts/verify_restore.sh` (or `./scripts/verify_restore.sh --backup-dir <dir>` to verify an existing backup created by `python scripts/backup_restore.py backup`).

## Kubernetes

`k8s/kustomization.yaml` lists these manifests; namespaced resources target `research-platform`, and the build also creates the cluster-scoped `Namespace` object. The kustomization builds cleanly with `kubectl kustomize k8s` and `kustomize build k8s` (rendering 21 objects), and `ci.yml` runs `kubectl kustomize k8s` in `validate-k8s`. The manifests are:

| Manifest | Defines |
|---|---|
| `namespace.yaml` | The `research-platform` namespace |
| `serviceaccount.yaml` | Service account `research-platform-sa` (with a GKE workload-identity annotation) and a read-only `Role` and `RoleBinding` |
| `configmap.yaml` | `research-platform-config`: `ENVIRONMENT`, `LOG_LEVEL`, `MAX_REQUESTS_PER_MINUTE`, `ENABLE_RATE_LIMITING` and related values the API container loads with `envFrom` |
| `external-secrets.yaml` | Three `ExternalSecret` resources (including `research-platform-metrics-token`, a bearer token for the `/metrics` scraper) that build `research-platform-secrets` (`GEMINI_API_KEY`, `SECRET_KEY`, `DATABASE_URL`, `REDIS_URL`, `MEMORY_ENCRYPTION_KEY`, `TOOL_BOUNDARY_REPLAY_HMAC_KEY`, `TOOL_BOUNDARY_REPLAY_HMAC_PREVIOUS_KEYS`) and `research-platform-jwt-keys` (`jwt_private.pem`, `jwt_public.pem`) from a `ClusterSecretStore` named `research-platform-secret-store` |
| `pvc-source-snapshots.yaml` | ReadWriteMany `PersistentVolumeClaim` `research-platform-source-snapshots` (`10Gi`) mounted across API replicas at `/var/lib/cerebro/source_snapshots` |
| `pvc-qdrant.yaml` | ReadWriteOnce `PersistentVolumeClaim` `research-platform-qdrant-data` (`10Gi`) for Qdrant semantic-memory storage |
| `deployment-api.yaml` | Deployment `research-api`: 3 replicas, `strategy.type: Recreate` (non-overlapping pod replacement), non-root user 1000, read-only root filesystem, `/tmp` as an `emptyDir`, JWT keys mounted read-only at `/secrets`, resource requests 512Mi/250m and limits 2Gi/1000m |
| `deployment-languagetool.yaml` | Deployment `languagetool`: 1 replica, non-root user 783, read-only root filesystem with `/tmp` `emptyDir`, resource requests 768Mi/250m and limits 1536Mi/1 CPU, 60s liveness and readiness probes on `/v2/languages:8010`, pinned by immutable digest in `kustomization.yaml` |
| `statefulset-qdrant.yaml` | StatefulSet `qdrant`: 1 replica, non-root user 1000, read-only root filesystem, port 6333, pinned by immutable digest in `kustomization.yaml` |
| `service.yaml` | `ClusterIP` services `research-api-service` (port 80 to 8000) and `languagetool` (port 8010 to 8010) |
| `service-qdrant.yaml` | `ClusterIP` service `qdrant` (port 6333) |
| `ingress.yaml` | A GCE ingress for `api.research-platform.example.com` and a managed certificate |
| `hpa.yaml` | `research-api-hpa`: 3 to 20 replicas on 70% CPU and 80% memory |
| `networkpolicy.yaml` | Ingress to the API pods on 8000 and egress to Postgres (5432), Redis (6379), Temporal (7233), LanguageTool (8010), DNS and HTTPS outside the metadata address; `languagetool-netpol` permits ingress only from `research-api` on 8010 with empty egress |

No `secrets.yaml` exists in `k8s/`; secrets come from `external-secrets.yaml`, so the External Secrets Operator and the `ClusterSecretStore` must exist in the cluster first. `k8s/` has no Deployment for Postgres or Redis; `DATABASE_URL` and `REDIS_URL` come from the secret store. The deployment mounts `/tmp`, the JWT keys and the ReadWriteMany claim `research-platform-source-snapshots` (`pvc-source-snapshots.yaml`) at `/var/lib/cerebro/source_snapshots`; set `storageClassName` in that file to a class that supports ReadWriteMany.

The image reference in `deployment-api.yaml` is `gcr.io/PROJECT_ID/research-platform-api`, and the Kustomize `images` entry pins it to a placeholder all-zero digest. `PROJECT_ID` and the digest stay placeholders until `cd.yml` replaces both with `kustomize edit set image`; no tag is ever deployed. The deployment's probes call `/health` (liveness) and `/ready` (readiness) on port 8000.

Make targets `k8s-namespace`, `k8s-config`, `k8s-deploy` and `k8s-clean` apply or delete files that exist, and `k8s-status` and `k8s-logs` use the namespace `research-platform` and `deployment/research-api`. `kubectl kustomize k8s` builds; CI runs it.

### Pre-rollout ExternalSecret provisioning and reconciliation

Before applying `k8s/external-secrets.yaml` or deploying `research-api`, provision both replay HMAC secret paths in the cloud secret store backing `ClusterSecretStore/research-platform-secret-store`:

| Secret key | Cloud `remoteRef.key` path | Initial / steady-state value |
|---|---|---|
| `TOOL_BOUNDARY_REPLAY_HMAC_KEY` | `research-platform/tool-boundary-replay-hmac-key` | Pinned `>= 32`-character key (set to exact current `SECRET_KEY` UTF-8 bytes before rotating `SECRET_KEY`), or empty string `""` to default to `SECRET_KEY` |
| `TOOL_BOUNDARY_REPLAY_HMAC_PREVIOUS_KEYS` | `research-platform/tool-boundary-replay-hmac-previous-keys` | JSON array of retained prior `>= 32`-character keys ordered newest-to-oldest, or `[]` / `""` when no prior generation is retained |

If either remote path is missing, `ExternalSecret/research-platform-secrets` fails to reconcile. Both `deploy-staging` and `deploy-production` in `.github/workflows/cd.yml` apply the `ExternalSecret` manifests first and fail closed unless reconciliation succeeds before `deployment/research-api` is applied:

```bash
kubectl wait --for=condition=Ready externalsecret/research-platform-secrets -n <namespace> --timeout=2m
kubectl get secret research-platform-secrets -n <namespace> \
  -o jsonpath='{.data.TOOL_BOUNDARY_REPLAY_HMAC_KEY}{"\n"}{.data.TOOL_BOUNDARY_REPLAY_HMAC_PREVIOUS_KEYS}{"\n"}'
```

## Continuous deployment

`.github/workflows/cd.yml` runs on tags matching `v*`, pushes to `develop` and manual dispatch (inputs `environment`, `skip_tests`, `confirm_drained_cutover`). The `determine-environment` job maps a manual dispatch to its input, `develop` to `staging` and a `v*` tag to `production`.

1. `pre-deployment-checks` (skipped when `skip_tests` is `true`) installs the project, runs `pytest tests/test_api.py::TestHealthEndpoints` and runs `python scripts/verify_deployment_assets.py --allow-placeholder-digest k8s`, which renders `k8s/` and checks that Services, the Ingress, the HPA, volumes and Secrets reference rendered objects that every image is pinned by a well-formed `@sha256:<64 hex>` digest (the flag admits only the base's all-zero placeholder) and that no Ingress path or default backend reaches `/metrics` or a subpath.
2. `build-image` builds the `production` target of the `Dockerfile` and pushes it to `gcr.io/<GCP_PROJECT_ID>/research-platform-api`, tagged with the Git tag (or the commit SHA outside a tag), and exports the pushed image digest. The deploy jobs fail unless that digest is `sha256:<64 hex>` (an empty digest would make `kustomize edit set image` drop it and deploy `:latest`), then re-run the validator without the flag on the edited overlay before applying it.
3. `deploy-staging` authenticates to Google Cloud with `GCP_SA_KEY`, fetches GKE credentials, runs `kustomize edit set image` for `research-platform-api`, applies the `ExternalSecret` objects and gates `externalsecret/research-platform-secrets` (`Ready=True` and both replay HMAC keys present in `Secret/research-platform-secrets`), then applies the full manifests, waits for `deployment/research-api`, and requests `/health` and `/ready` through the ingress address.
4. `deploy-production` runs only for a `refs/tags/v*` ref and enforces a **fail-closed operator cutover gate** before touching the cluster: it refuses to deploy unless triggered via `workflow_dispatch` with `confirm_drained_cutover=true`, `deployment/research-api` is already scaled to `0`, zero `app=research-api` pods exist, the rendered Deployment specifies `strategy.type: Recreate`, and all `ExternalSecret` resources reconcile (`Ready=True` with both replay HMAC keys present in `Secret/research-platform-secrets`). Only then does it apply the full manifests, wait for readiness, check `/health` and `/ready`, and create a GitHub release.
5. `rollback` runs when `deploy-production` fails. It **never** executes automatic `kubectl rollout undo`: instead it removes `hpa/research-api-hpa`, scales `deployment/research-api` to `0`, waits until zero `app=research-api` pods remain, and opens an incident issue requiring manual drained rollback.

### Non-overlapping upgrade and rollback procedure (`origin/main` ↔ N13)

A rolling upgrade or automatic `kubectl rollout undo` is **not safe** across the `origin/main` ↔ N13 tool-boundary transition (or when retiring a replay HMAC key). There is no automated attempt drain/fence mechanism: an `origin/main` worker computes legacy derived idempotency keys without `replay_scope_tag` or raw-input tags, so if an `origin/main` worker and an N13 worker both serve the same attempt (during rolling overlap or after rolling back an unfenced attempt), the legacy worker misses N13's redacted derived key and can double-dispatch the redacted tool call.

#### Initial `origin/main` → N13 production upgrade

1. Provision `research-platform/tool-boundary-replay-hmac-key` and `research-platform/tool-boundary-replay-hmac-previous-keys` in the cloud secret store (see [Pre-rollout ExternalSecret provisioning and reconciliation](#pre-rollout-externalsecret-provisioning-and-reconciliation)).
2. Stop autoscaling and halt legacy pods to prove non-overlap:

   ```bash
   kubectl delete hpa/research-api-hpa -n production --ignore-not-found
   kubectl scale deployment/research-api -n production --replicas=0
   kubectl wait --for=delete pod -l app=research-api -n production --timeout=5m
   kubectl get pods -n production -l app=research-api
   ```

3. Verify in PostgreSQL that zero non-terminal runs, attempts, or pending tool invocations remain (or cancel/terminalize and fence affected attempts before proceeding):

   ```sql
   SELECT count(*) FROM agent_runs
   WHERE status IN ('created', 'queued', 'running', 'cancelling');

   SELECT count(*) FROM agent_task_attempts
   WHERE status IN ('created', 'running', 'cancelling');

   SELECT count(*) FROM agent_tool_invocations
   WHERE status IN ('requested', 'running');
   ```

   Every count must be `0` before starting N13 workers.
4. Dispatch `.github/workflows/cd.yml` via `workflow_dispatch` on the `v*` release tag with `environment=production` and `confirm_drained_cutover=true`. Automatic tag pushes fail closed at the cutover gate.

#### Production rollback (N13 → `origin/main`)

1. Confirm `deployment/research-api` is halted at `0` replicas, `hpa/research-api-hpa` is absent, and zero `app=research-api` pods exist (`kubectl get pods -n production -l app=research-api`).
2. Verify in PostgreSQL that zero non-terminal attempts exist and that no non-terminal attempt holds N13-tagged invocations (`replay_scope_tag IS NOT NULL`); fence/terminalize any affected attempt before starting `origin/main` pods so a legacy worker cannot retry an attempt that already wrote under N13:

   ```sql
   SELECT a.attempt_id, a.status, count(i.tool_invocation_id) AS n13_invocations
   FROM agent_task_attempts a
   LEFT JOIN agent_tool_invocations i
     ON i.attempt_id = a.attempt_id AND i.replay_scope_tag IS NOT NULL
   WHERE a.status IN ('created', 'running', 'cancelling')
   GROUP BY a.attempt_id, a.status;
   ```

   This query must return `0` rows (and pending `agent_tool_invocations` count must be `0`).
3. Only after confirming zero live pods and zero unfenced attempts, manually restore the prior release manifest/image (keeping non-overlapping `strategy.type: Recreate` until pods are down) and restore replicas/HPA.

No manifest in `k8s/` deploys a web image, so the workflow builds none. The verification steps do not request `/metrics`, which needs the metrics credential (see [monitoring](#monitoring)).

## Health and readiness

The probes `GET /health`, `GET /live`, `GET /ready` and `GET /ws/health` are unauthenticated; their bodies and the public-route allowlist are in [HTTP API](reference/03-http-api.md#health-and-metrics), and what `/ready` checks is in [security, audit and observability](reference/12-security-audit-observability.md#health-probes). The Dockerfile healthcheck calls `/health`; the `api` service healthcheck in both compose files calls `/ready`, and the `nginx` service healthchecks call nginx's proxied `/health`; the Kubernetes deployment uses `/health` for liveness and `/ready` for readiness. `/health` checks no dependency, so use `/ready` to confirm Postgres, Redis, the audit logger, the JWT keys and `snapshot_store` (`SOURCE_SNAPSHOT_DIR` readability/writability and non-ephemeral production mount). The rate limiter skips these paths.

## Monitoring

`src/api/main.py` mounts the Prometheus ASGI app from `prometheus_client` at `/metrics`. `ENABLE_METRICS=false` leaves it unmounted. `AuthMiddleware` admits only an access token whose `aud` claim is `cerebro-metrics` and whose permissions include `metrics:read`: anonymous requests and tenant tokens (which carry no audience) get `401`, a token with another audience gets `401`, and the right audience without the permission gets `403`. The metrics token is rejected on every other route. Mint it with `python scripts/mint_metrics_token.py` where `JWT_PRIVATE_KEY_PATH` names an existing readable key (`JWTService.generate_metrics_token`). The script exits nonzero if the key is missing and never generates or writes one. The token carries its own `exp`, `METRICS_TOKEN_EXPIRE_DAYS` (default 90) after minting, independent of the 15-minute access-token lifetime. Store it under the remote key `research-platform/metrics-token`; the `research-platform-metrics-token` Secret then holds it in `token` within the `refreshInterval` of 1 hour.

Rotate before expiry: mint a new token, write it to the remote key, wait for the Secret to refresh, confirm the scrape still returns 200, and let the old token expire (a token is also revoked by `revoke_all_user_tokens("metrics-scraper")`). Rotating the JWT key pair invalidates every minted token, so mint a new one in the same change.

The Ingress lists explicit path prefixes (`/api`, `/ws`, `/health`, `/ready`, `/live`, `/openapi.json`) and never `/`, so `/metrics` is not routed publicly; Prometheus scrapes the Service inside the cluster. `scripts/verify_deployment_assets.py` fails if an Ingress path or default backend would expose `/metrics`.

The series exported are the `llm_*` metrics defined in `src/core/observability.py`; the table of series and labels is in [security, audit and observability](reference/12-security-audit-observability.md). Interactive API documentation at `/docs` and `/redoc` is served only when `DEBUG=true`, and those routes also require a token.

The production compose file runs Prometheus and Grafana containers with named data volumes only (`prometheus_data` and `grafana_data`); it binds no scrape config or provisioning directory from the repository, so configure scrape targets, dashboards and data sources separately.

Logs go to standard output through structlog; `LOG_LEVEL` sets the minimum level ([configuration](reference/02-configuration.md)). Read them with `docker compose logs -f api` (or `make logs-api` for the development stack) and `kubectl -n research-platform logs -f deployment/research-api`.
