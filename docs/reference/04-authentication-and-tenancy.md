# Authentication and tenancy

Callers authenticate with RS256-signed JWTs issued by the `/api/v1/auth` routes and checked on every request by `AuthMiddleware`. The token's `organization_id` claim is the tenant boundary: tenant-scoped routes read it, set it on the database session and filter every repository query by it. Routes are listed in [HTTP API](03-http-api.md).

## Summary

| Feature | Status | Entry point | Source |
|---|---|---|---|
| Default-deny request authentication | Active | every request | `src/middleware/auth_middleware.py` (`AuthMiddleware`, `PUBLIC_ROUTE_ALLOWLIST`) |
| Route-level token dependency | Active | `Depends(get_current_token)` | `src/middleware/auth_middleware.py` (`get_current_token`) |
| WebSocket token authentication | Active | `?token=` query parameter | `src/api/websocket/auth.py` (`require_authenticated_websocket`) |
| RS256 access and refresh tokens | Active | `/api/v1/auth/login`, `/register`, `/refresh` | `src/auth/jwt_service.py` (`JWTService`) |
| Token and session revocation | Active | `/api/v1/auth/logout`, `/revoke-all`, `/sessions/{device_id}` | `src/auth/jwt_service.py` (`revoke_token`, `revoke_all_user_tokens`) |
| Personal access tokens (`/mcp` only) | Active | `/api/v1/auth/tokens`, `research-cli tokens` | `src/auth/pat_service.py`, `src/api/auth/tokens_router.py`, `src/models/db/personal_access_token.py` |
| Password policy and history | Active | register, reset, change | `src/auth/password_service.py` (`PasswordService`) |
| Failed-login lockout | Active | `POST /api/v1/auth/login` | `src/security/login_throttle.py` (`LoginThrottle`) |
| Tenant context and RLS setting | Active | `get_tenant_context` | `src/middleware/tenant_context.py` |
| Repository tenant scoping | Active | repositories | `src/repositories/base.py` (`apply_organization_scope`), `src/repositories/tenant_scope.py` (`scope_to_organization`) |
| Postgres row-level security policies | Active | `tenant_isolation_<table>` policies, created on Postgres only | `alembic/versions/` (see [Tenancy](#tenancy)) |
| User data erasure | Active | `DELETE /api/v1/users/{user_id}/gdpr` | `src/api/routes/users.py` (`delete_user_gdpr`) |
| Memory-tier purge during erasure | Active | `DELETE /api/v1/users/{user_id}/gdpr` (`app.state.memory_system`) | `src/api/routes/users.py` (`delete_user_gdpr`, `get_memory_system`), `src/api/main.py` (`lifespan`) |
| Superuser dependency | Active | `require_superuser()` on the `/admin` router | `src/middleware/auth_middleware.py`, `src/api/routes/admin_security.py` |
| TOTP MFA | Active | `/api/v1/auth/mfa/*`, `POST /api/v1/auth/login` (`totp_code`) | `src/auth/mfa.py`, `src/api/auth/auth_router.py` |
| Token lifetime and breach-check settings | Active (no session-age or session-count setting) | `JWTService`, `get_password_service` | `src/auth/jwt_service.py`, `src/api/auth/auth_router.py`, `src/core/config.py` (`Settings`) |

## Request authentication

`AuthMiddleware` (`src/middleware/auth_middleware.py`) runs on every HTTP request.

1. It clears `request.state.user`, `user_id`, `token_payload` and `organization_id`.
2. If the request's exact `(method, path)` pair is a key of `PUBLIC_ROUTE_ALLOWLIST`, it passes the request on. The allowlist is listed in [HTTP API](03-http-api.md#authentication-requirement). `/metrics` is not in it.
3. Otherwise it reads the `Authorization` header. A header that is missing, is not the `Bearer` scheme or has no token returns `401` with code `AUTHENTICATION_REQUIRED` and a `WWW-Authenticate: Bearer` header.
4. It resolves the shared `JWTService` and calls `validate_token`. A `JWTError` returns `401` ("Invalid authentication token"). An unavailable service, key store or revocation store (`AuthenticationServiceUnavailableError`, `JWTServiceUnavailableError` or any other exception) returns `503` with code `AUTHENTICATION_SERVICE_UNAVAILABLE`.
5. On success it stores the identity on the request (`user_id` is the token `sub`) and calls the next layer.

The constructor argument `exclude_paths` is accepted and ignored: access is defined only by the exact allowlist, so a newly mounted route is protected by default.

`get_current_token` is a FastAPI dependency that reuses the payload set by the middleware and otherwise validates the bearer credential itself (`401` for a missing or invalid token, `503` when the service is unavailable). Domain routers attach it at router or route level; see [HTTP API](03-http-api.md#routers).

### WebSocket authentication

Mounted WebSocket routes depend on `require_authenticated_websocket` (`src/api/websocket/auth.py`). It reads only the `token` query parameter (a leading `Bearer ` is stripped) and validates it through the same `JWTService` as HTTP, so the key pair and revocation checks are shared. An `Authorization` header alone does not authenticate a WebSocket. It calls `authenticate_websocket_principal`: a missing token closes the connection with code 1008 and a failed or unavailable service closes with 1008 or 1011 (`WebSocketException`). The validated principal (`user_id`, `organization_id`, client type) is stored on `websocket.state.websocket_principal`.

The run event stream (`/ws/runs/{run_id}`) additionally requires an `organization_id` claim (`resolve_run_stream_entitlement`).

`verify_project_access` allows a project subscription only when the caller has a user id, an organization claim and a database session and the project belongs to the caller within the caller's organization (`ResearchRepository.get_for_user`). The code states that the application-level organization filter is the enforcement here, because the policies are not forced for the table owner (see [Tenancy](#tenancy)).

## Tokens

- **Algorithm.** `JWTService.algorithm` is the literal `RS256`.
- **Keys.** `get_jwt_service` passes `JWT_PRIVATE_KEY_PATH` and `JWT_PUBLIC_KEY_PATH` (defaults `/secrets/jwt_private.pem` and `/secrets/jwt_public.pem`). If the private key file exists it is loaded. If it does not and `ENVIRONMENT` is not `production`, the service generates an RSA-2048 pair, tries to write it to the configured path and falls back to an in-memory key with a warning when the path is not writable. When `ENVIRONMENT` is `production`, a missing, unreadable, invalid or mismatched key file raises `RuntimeError`. The public key must match the private key in every environment.
- **Lifetimes.** `JWT_ACCESS_TOKEN_EXPIRE_MINUTES` (default 15) and `JWT_REFRESH_TOKEN_EXPIRE_DAYS` (default 7).
- **Access token claims.** `sub`, `email`, `roles`, `permissions`, `organization_id`, `jti`, `iat`, `iat_ns`, `device_id`, `mfa`, `exp`, `token_type` (`access`).
- **Refresh token claims.** `sub`, `jti` (`refresh_<access jti>`), `iat`, `iat_ns`, `exp`, `token_type` (`refresh`), `device_id`, `organization_id`, `mfa`. It carries no `email`, `roles` or `permissions`: refresh reads all of them, and the organization, from the account when it refreshes.
- **Token pair.** `access_token`, `refresh_token`, `token_type` (`Bearer`) and `expires_in` in seconds.
- **Redis keys.** `refresh:token:<refresh jti>` (session record: `user_id`, `device_id`, `organization_id`, `created_at`; expires with the refresh token), `blacklist:token:<jti>` (revoked access token, expires with the token), `blacklist:user:<user id>` (user-wide revocation marker), `password:history:<user id>`, `password:reset:<token>` and `email:verification:<token>`.
- **Validation.** `validate_token` checks the signature and expiry, that `token_type` is `access`, that `jti` exists, that the `jti` is not blacklisted and that the token was issued after the user-wide revocation marker (compared by `iat_ns`). If Redis cannot be reached, validation raises `JWTServiceUnavailableError`, which surfaces as `503`; it never admits a token it could not check.
- **Refresh.** `POST /api/v1/auth/refresh` validates the refresh token, requires the user to exist, be active and belong to an organization (`401` otherwise; `503` if the account store fails), mints the new pair from the account's current email, roles, permissions and organization, rejects a `device_id` that differs from the token's, rejects (`401`) a token without `mfa: true` once the account has MFA enabled, keeps the `mfa` claim on the new pair and consumes the `refresh:token:<jti>` record with `GETDEL`, so each refresh token works once. A missing record returns `401`.
- **Sessions.** Revoking the refresh record (`logout`, `DELETE /sessions/{device_id}`, `revoke-all`) ends the session: its refresh token cannot be exchanged.
- **One service per process.** `get_jwt_service` builds one `JWTService` (one Redis client and parsed key pair) and caches it; the application lifespan closes it through `close_jwt_service`.
- **Personal access tokens.** `crb_pat_`-prefixed 256-bit tokens stored as SHA-256 hashes in `personal_access_tokens` (forced RLS plus `cerebro_maint` lookup and `last_used_at` update policies). Accepted by `AuthMiddleware` on `/mcp` only and rejected on every other route (including PAT management and password change). Each request checks the Postgres row (not revoked, not expired, active user, non-null matching `organization_id`), checks the user-wide Redis revocation marker (`_is_user_token_revoked`, so `/revoke-all` and password changes invalidate PATs), resolves roles from the user record, updates `last_used_at`, and records `pat_id` in HTTP and MCP tool audit metadata. `/.well-known/oauth-protected-resource` is not served.

## Auth endpoints

All routes are in `src/api/auth/auth_router.py`, mounted at `/api/v1/auth`.

| Method | Path | Request model | Response model | Behaviour |
|---|---|---|---|---|
| `POST` | `/register` | `RegisterRequest` | `AuthResponse` (201) | Rejects an existing email or username (`409`; the unique indexes `uq_users_email_lower` and `uq_users_username_lower` from migration `b5d7e9f1a3c2` make the match case-insensitive), checks password strength and the breach list (`400`), creates the user with a new organization id, stores an email verification token, records the password in history, commits and returns the user and a token pair with `roles` `[user.role]` (or `["user"]`) and no `device_id`. |
| `POST` | `/login` | `LoginRequest` | `AuthResponse` | Counts the attempt against the lockout (`429` with `Retry-After` when locked), checks email and password (`401`), requires an active account (`403`), requires a valid `totp_code` when the account has MFA enabled (`401` otherwise; a failure keeps the attempt counted and is audited as a failed login), clears the lockout counter, records the login, assigns an organization id if the user has none and returns a token pair. Superusers receive the extra role `admin` and permissions `["*"]`. |
| `POST` | `/refresh` | `RefreshRequest` | `TokenPair` | See [Tokens](#tokens). |
| `POST` | `/mfa/enroll` | `MfaEnrollRequest` | `MfaEnrollResponse` | Authenticated and re-proves `current_password` (`401` if wrong, counted by the MFA throttle). `403` when `ENABLE_MFA` is false. Stores a new Fernet-encrypted TOTP secret as pending and returns it with an `otpauth://` URI. `409` if MFA is already enabled. |
| `POST` | `/mfa/verify` | `MfaCodeRequest` | `MfaActivateResponse` | Authenticated. `403` when `ENABLE_MFA` is false. Activates MFA when `code` is valid for the pending secret, ends every session of the user (the caller signs in again with a code) and returns ten recovery codes, once (`409` if nothing is pending, `401` for a wrong code, `429` when locked). |
| `POST` | `/mfa/disable` | `MfaCodeRequest` | 204 | Authenticated. Clears the secret and recovery codes and ends every session of the user; needs a valid TOTP or recovery code (`401`, `429`; `409` if MFA is off). |
| `POST` | `/logout` | none | 204 | Blacklists the presented access token for its remaining lifetime and deletes the paired refresh record (`503` if revocation fails). |
| `POST` | `/forgot-password` | `PasswordResetRequest` | `{"message": ...}` (202) | Persists a one-hour reset token for an active account. The response is identical for unknown and inactive accounts. No email is sent: the application has no email provider. `503` when the token store is unavailable. |
| `POST` | `/reset-password` | `PasswordResetConfirm` | `{"message": ...}` | Consumes the reset token (`400` invalid or expired), checks strength, history and the breach list, sets the password, then revokes every token of the user. |
| `POST` | `/change-password` | `ChangePasswordRequest` | `{"message": ...}` | Requires the current password (`401` if wrong), applies the same checks, sets the password and revokes every token of the user, including the one presented. |
| `GET` | `/verify-email` | query `token` | `{"message": ...}` | Consumes a 24-hour verification token and marks the user verified (`400` invalid or expired). Login does not require a verified email. |
| `GET` | `/sessions` | none | `list[SessionInfo]` | Lists the caller's refresh records. |
| `DELETE` | `/sessions/{device_id}` | none | 204 | Deletes the refresh record of the caller's session for that `device_id` (`404` if there is none). An access token already issued stays valid until it expires. |
| `POST` | `/revoke-all` | none | 204 | Writes the user-wide revocation marker and deletes the user's refresh records (`503` if the store is unavailable). |
| `GET` | `/me` | none | `UserResponse` | Returns the caller's user record (`404` if the user does not exist). |
| `POST` | `/tokens` | `PersonalAccessTokenCreateRequest` | `PersonalAccessTokenCreateResponse` (201) | JWT-only. Mints a `crb_pat_`-prefixed personal access token bound to the caller's user and organization (expiry required, 1–90 days; scopes `mcp:read` default, `mcp:start` opt-in). Returns the plaintext secret once and stores only its SHA-256 hash. |
| `GET` | `/tokens` | none | `list[PersonalAccessTokenResponse]` | JWT-only. Lists metadata (`id`, `name`, `token_prefix`, `scopes`, `expires_at`, `revoked_at`, `last_used_at`, `created_at`) for the caller's tokens in the caller's organization. |
| `DELETE` | `/tokens/{pat_id}` | none | 204 | JWT-only. Revokes a token within the caller's organization (caller's own token, or any token in the same organization for an `admin`). Foreign-organization IDs return `404`. |

**`RegisterRequest`.** `email`, `username` (3 to 50 characters; letters, digits, `_` and `-`; stored lower-case), `password`, `confirm_password` (must equal `password`), `full_name` (optional, up to 255), `organization` (optional free text, up to 255), `accept_terms` (must be `true`). `organization` is stored on the user as profile text and has no tenancy effect; `accept_terms` is validated and not stored.

**`LoginRequest`.** `email`, `password`, `device_id` (optional; the route generates `web_<8 hex characters>` when absent). The password field applies the full complexity rules, so a login password that breaks them is rejected with `422` before any lookup. `totp_code` (optional, at most 32 characters) is a TOTP or recovery code. `remember_me` is deprecated: omitted or `false` is accepted, `true` is rejected with `422` because extended sessions are not supported.

**Other models.** `RefreshRequest` (`refresh_token`, optional `device_id`), `PasswordResetRequest` (`email`), `PasswordResetConfirm` (`token`, `new_password`, `confirm_password`), `ChangePasswordRequest` (`current_password`, `new_password`, `confirm_password`; the new password must differ from the current one).

**`SessionInfo`.** `device_id`, `created_at`, `last_activity`, `ip_address`, `user_agent`. A refresh record stores only the user, device, organization and creation time, so `last_activity`, `ip_address` and `user_agent` are always `null`.

## MFA

`src/auth/mfa.py` implements TOTP (RFC 6238, `pyotp`, 30-second steps, one step of drift). The secret is stored in `users.totp_secret_enc` encrypted by `document_cipher()` (`DOCUMENT_ENCRYPTION_KEY`). `users.totp_enabled` turns the second factor on once `/mfa/verify` accepts a code. A code is accepted once: `users.totp_last_step` is advanced by a conditional `UPDATE`, so a replay in the same step loses in the database. Recovery codes are ten random 80-bit codes shown as `xxxxx-xxxxx-xxxxx-xxxxx`; `mfa_recovery_codes` holds only an HMAC-SHA256 keyed with `SECRET_KEY` and a `used_at` stamp that a conditional `UPDATE` sets once. A TOTP code is exactly six ASCII digits; anything else is tried as a recovery code. If the stored secret cannot be decrypted (`DOCUMENT_ENCRYPTION_KEY` missing, or the key it was encrypted with was dropped from the list) login and the MFA routes return `503` `MFA verification unavailable`, audited against the account; rotate by keeping the old key in the comma-separated list. Failed codes at login count against the account's lockout; on `/mfa/*` they count against a separate per-user counter (`mfa:<user id>`) in the same `LoginThrottle`. A wrong login code sets the audit subject, so the request is audited as `LOGIN_FAILED` for that account.

Every call to `JWTService.generate_token_pair` is in `register` (a new account has no MFA), `login` (which checks the factor and sets `mfa_verified`) or `JWTService.refresh_tokens` (which copies the refresh token's `mfa` claim); a test pins that set. `ENABLE_MFA` (default `false`) gates only new enrolment (`/mfa/enroll`, `/mfa/verify`); login enforcement and `/mfa/disable` work for enrolled accounts whatever its value.

## Passwords and login protection

- **Account hash.** The account password is hashed with the module-level bcrypt context in `src/models/db/user.py`, created without a rounds argument. `BCRYPT_ROUNDS` (default 12) applies only to `PasswordService.hash_password`, which produces the password-history entry written at registration.
- **Length and complexity.** The request models require at least 12 characters with an upper-case letter, a lower-case letter, a digit and one of `!@#$%^&*()_+-=[]{}|;:,.<>?`. `PasswordService.validate_password_strength` then runs for register, reset and change. It rejects, with the listed issues returned in a `400` detail: fewer than `PASSWORD_MIN_LENGTH` characters (default 12), a missing character class (special characters are `string.punctuation`), a common pattern (`123456`, `password`, `qwerty`, `abc123`, `111111`, `123123`, `admin`, `letmein`), a username or email local part contained in the password, three sequential or three repeated characters and entropy below 40.
- **Breach check.** `PasswordService.check_password_breach` sends the first five characters of the password's SHA-1 to `api.pwnedpasswords.com` and rejects a match (`400`). `get_password_service` passes the `CHECK_PASSWORD_BREACHES` setting (default `true`). An error from the service is treated as "not breached".
- **History.** Each user has a Redis list `password:history:<user id>` trimmed to `password_history_limit` entries (`PASSWORD_HISTORY_LIMIT`, default 5) with a one-year expiry. Reset and change reject a password that matches an entry (`400`). Register, reset and change append the new hash. Without a Redis client the history operations raise instead of reporting an unchecked password as unused.
- **Lockout.** `LoginThrottle` counts every login attempt for a SHA-256 of the normalized email (`strip().casefold()`), whether or not the account exists, in a fixed window that starts at the first attempt. After `LOGIN_MAX_FAILED_ATTEMPTS` (default 5), further attempts in the window return `429` with `Retry-After` set to the seconds left in the window (`LOGIN_LOCKOUT_SECONDS`, default 900). The window is never extended by further attempts. A successful login clears the counter. Counters are in Redis under the `login_fail` prefix with an in-process fallback.

## Roles and permissions

Four live role, permission and superuser checks enforce access: `require_superuser()` in `src/middleware/auth_middleware.py` guards the `/admin` router in `src/api/routes/admin_security.py` (returning `403` unless the user record has `is_superuser`); `delete_user_gdpr` in `src/api/routes/users.py` returns `403` unless the caller is the target user or has `is_superuser`; `TokenPayload.has_role("admin")` in `src/api/auth/tokens_router.py` allows an organization admin to revoke another member's personal access token (the `admin` role is granted to superusers at login and via `user_claims` in `src/auth/pat_service.py`); and `TokenPayload.has_permission(METRICS_PERMISSION)` (`"metrics:read"`) in `src/middleware/auth_middleware.py` guards `/metrics` (returning `403` when absent).

Tokens carry `roles` and `permissions` lists (see [Auth endpoints](#auth-endpoints) for what login and register put in them). Most routes require authentication only. The checks that read the user record are:

- `get_current_user` loads the user named by the token subject (`404` if missing). `/change-password`, `/sessions`, `/sessions/{device_id}`, `/revoke-all` and `/me` use it.
- `get_current_active_user` adds `403` ("Account is disabled") for an inactive user. The erasure route uses it.
- The superuser flag (`User.is_superuser`) is read by the erasure route and by `login`, which adds the role `admin` and the permission `*` for a superuser.

## Tenancy

**Claim.** `organization_id` is a claim in the access token. Every account gets one: `register` creates the user with a new UUID organization id, and `login` assigns a new UUID to a user that has none (`provisioned_organization_id`). The id is never derived from the free-text `organization` field. Nothing in the application adds a user to an existing organization.

**Context.** `src/middleware/tenant_context.py` provides:

- `require_organization_id`: returns the claim or raises `403` ("Tenant organization claim is required").
- `get_tenant_identity`: resolves `TenantContext(user_id, organization_id)` from the token without opening a database session.
- `get_tenant_context`: the same, and also takes a database session and calls `set_postgres_tenant_context`, which runs `SELECT set_config('app.current_org_id', :organization_id, true)` so the setting lasts for the current transaction. On a non-Postgres dialect it does nothing.

**Row-level security.** Migrations enable row-level security and create a policy `tenant_isolation_<table>` on 23 tenant tables, `f1c8a4d7e2b6` adds one on `generated_reports` (24 in all), and gives every one the form `organization_id = NULLIF(current_setting('app.current_org_id', true), '')::uuid` and `FORCE ROW LEVEL SECURITY`. The `NULLIF` makes an unset or emptied setting match no rows instead of raising on a pooled connection. Three roles (`docker/roles.sql`, applied by `docker/apply_roles.py` before migrations when `ROLES_ADMIN_DATABASE_URL` is set): `cerebro_migrator` bypasses row security and owns the public-schema objects (`roles.sql` hands existing ones over on each run; migrate as this role through `MIGRATION_DATABASE_URL` to create new ones under it), `cerebro_app` owns nothing and holds DML grants only, `cerebro_maint` has no bypass and sees only what a `TO cerebro_maint` policy admits: reads of runs, config snapshots and execution authorities, read and update of the outbox, and delete of expired uploads and old egress rows. The outbox update is limited to the relay's columns, so a row cannot change tenant. `cerebro_app` has no access to `alembic_version`, and the GUC-gated purge policies are gone: only `cerebro_maint` can purge. Migrations run as `MIGRATION_DATABASE_URL` when set.

**Tenant sessions.** `tenant_session(factory, organization_id)` (`src/models/db/session.py`) sets `app.current_org_id` after every `BEGIN` of the session, transaction-locally, so nothing carries over on the pooled connection. The execution service, the model-call journal, the durable tool audit store, run event stream reader, search evidence recorder, pilot run reader and the websocket project check use it; the document jobs call `set_postgres_tenant_context`. `get_maintenance_session_factory()` connects with `MAINTENANCE_DATABASE_URL` and serves the outbox relay, authority warm-up and fallback, the upload purge and the execution service's two recovery scans. Startup against PostgreSQL refuses to proceed without that URL; SQLite uses the application factory.

**Enforcement status.** The default and production compose stacks connect the API as `cerebro_app`; migrations and the roles script run in the one-shot `migrate` and `db-roles` services, so `api` holds neither the owner nor the admin credential. Forced row-level security therefore binds the request paths and the execution service. Request handlers resolve the tenant through `get_tenant_context`, which also re-applies it after a mid-request commit. The exceptions touch only tables without a row policy: login, refresh, registration, email verification and the current-user dependency (`users`), and the admin audit and alert reads (`audit_logs`, `security_alerts`, `users`). `delete_user_gdpr` sets the target user's organization itself, because a superuser may erase a user of another organization. `DirectExecutionService` opens each session through `tenant_session` for the run's organization; only its two cross-tenant scans, `restore_active_executions` and `reconcile_expired_runs`, use the maintenance factory, and only to list run rows. Each run found is then rebuilt and written under its own tenant, and a run with no organization is skipped, logged and counted in `cerebro_run_recovery_skipped_total`. `tests/architecture/test_request_sessions_are_tenant_scoped.py` and `tests/architecture/test_execution_service_sessions.py` check this statically; `tests/integration/test_des_tenant_rls.py` and `test_gdpr_erasure_rls.py` run it as `cerebro_app`.

**Repository scoping.** `BaseRepository.apply_organization_scope` filters a query on a tenant-scoped model to one organization. It fails closed: a tenant-scoped model queried without an organization raises `ValueError` (unless the repository declares `allows_unscoped_access`), and a model with no organization column raises `ValueError` when an organization is supplied. `scope_to_organization` in `src/repositories/tenant_scope.py` is the shared read filter of the tool-boundary repositories (artifacts, evidence, claim supports, tool invocations, capability grants and approvals); it leaves the query unscoped when given `None` (boot-time scans), while the write path (`normalize_organization_id`) raises `MissingOrganizationContextError` without an organization.

**Cross-tenant reads.** A project, execution, run or report in another organization is reported as `404`, the same as one that does not exist.

## GDPR erasure

`DELETE /api/v1/users/{user_id}/gdpr` (`delete_user_gdpr`) requires an active account. The caller must be the user named in the path or a superuser; otherwise `403`. The sequence is:

1. Revoke every token of the user (`revoke_all_user_tokens`). If the token store is unavailable the route returns `503` and deletes nothing.
2. Delete, in order, the user's `generated_reports` (rows owned by the user or attached to the user's projects; `report_formats` follow through the database cascade), `research_results` and `workflow_checkpoints` of the user's projects, the user's `research_projects` and the `users` row.
3. Commit, then emit an `ACCOUNT_DELETED` audit event (feeds the `account_deletions` count of the GDPR compliance report) when `app.state.audit_logger` is attached.
4. Return `{"user_id", "deleted": {...counts, memory}, "not_erased": {...}, "audit_recorded"}`. `audit_recorded` is false when no audit logger is attached or the event could not be persisted; the erasure is already committed, so that failure is logged rather than returned as an error. `not_erased` names every store the route does not erase: `audit_logs` and `agent_runs` are retained (the audit trail keeps denormalized username/email and the subject id), and `memory` is reported `not_configured` when no memory backend is attached.

The API lifespan attaches `app.state.memory_system` via `create_memory_system(settings)`. After committing the PostgreSQL deletes, `delete_user_gdpr` calls `MultiTierMemorySystem.purge_user_data(user_id, organization_id=...)`, which erases working (Redis), episodic (`episodic_events` and `episodic_sessions`), semantic (Qdrant), and procedural entries and reports per-tier counts under `deleted.memory`. If any configured store is unavailable or fails, the route returns HTTP `503` with `erasure_status: "incomplete"`, `memory_purged: false`, and sanitized error codes in `failed_stores` (`store_unavailable` or `erasure_failed`).

## Notes on authentication configuration

MFA is opt-in per account. There are no OAuth login routes, no session-count limit and no session lifetime other than the token lifetimes.

`SECRET_KEY` is validated at startup (at least 32 characters; the placeholder value is rejected when `ENVIRONMENT` is `production`) and keys the HMAC-SHA256 of MFA recovery codes; token signing uses the RSA key pair.

The `oauth_accounts` table (migration `5bf6a31d1957`) and its `OAuthAccount` model exist, and no route or service reads or writes them. The tables `mfa_settings` (replaced by the `users.totp_*` columns and `mfa_recovery_codes`, migration `c9d4a7e2b6f1`), `user_sessions`, `password_history` and `api_keys` are dropped by migration `f8c9d0e1a2b3`; password history lives in Redis and sessions are refresh records in Redis. See [configuration](02-configuration.md) for the full settings reference.

## Source map

- `src/middleware/auth_middleware.py`: `PUBLIC_ROUTE_ALLOWLIST`, `AuthMiddleware`, `get_jwt_service`, `get_current_token`, `get_current_user`, `get_current_active_user`, `require_superuser`.
- `src/middleware/tenant_context.py`: `TenantContext`, `get_tenant_context`, `get_tenant_identity`, `require_organization_id`, `set_postgres_tenant_context`.
- `src/api/auth/auth_router.py`: `/api/v1/auth` routes, `provisioned_organization_id`, `get_login_throttle`.
- `src/auth/jwt_service.py`: token issue, validation, refresh, revocation, key loading.
- `src/auth/pat_service.py`, `src/api/auth/tokens_router.py`, `src/models/db/personal_access_token.py`, `src/repositories/personal_access_token_repository.py`: personal access token generation, validation, persistence, and `/api/v1/auth/tokens` routes.
- `src/auth/password_service.py`: password policy, history, breach check, reset and verification tokens.
- `src/auth/models.py`: request, response and `TokenPayload` models.
- `src/security/login_throttle.py`: failed-login lockout.
- `src/api/websocket/auth.py`: WebSocket authentication and project access.
- `src/api/routes/users.py`: GDPR erasure.
- `src/repositories/base.py`: `apply_organization_scope`.
- `src/repositories/tenant_scope.py`: `scope_to_organization`, `normalize_organization_id`.
- `src/models/db/user.py`: `User`, password hashing context, `organization_id` column.
- `alembic/versions/`: tenant columns, policies and the authentication-table removal (`9d8c7b6a5e4f`, `b7a9c2d4e8f1`, `c3f5a1d7b209`, `5d04cec6c232`, `f8c9d0e1a2b3`, `b5d7e9f1a3c2`).
- `src/core/config.py`: JWT, password, login lockout and WebSocket development settings.
