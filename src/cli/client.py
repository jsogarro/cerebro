"""
API client wrapper for Research Platform CLI.
"""

import asyncio
import base64
import json
import os
from collections.abc import AsyncIterator
from typing import Any
from uuid import UUID

import httpx
from rich.console import Console
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from src.cli.config import config
from src.models.research_project import (
    ResearchProgress,
    ResearchProject,
)

console = Console()


class APIError(Exception):
    """API error exception."""

    def __init__(self, status_code: int, detail: str):
        self.status_code = status_code
        self.detail = detail
        super().__init__(f"API Error ({status_code}): {detail}")


class SSEStreamExhaustedError(Exception):
    """Raised when bounded SSE reconnect attempts are exhausted."""

    def __init__(
        self,
        run_id: str,
        *,
        attempts: int,
        last_cursor: str | None,
        last_error: Exception,
    ):
        self.run_id = run_id
        self.attempts = attempts
        self.last_cursor = last_cursor
        self.last_error = last_error
        cursor_note = f" (last cursor: {last_cursor})" if last_cursor else ""
        super().__init__(
            f"Stream disconnected for run {run_id} after {attempts} attempt(s)"
            f"{cursor_note}: {last_error}"
        )


_TERMINAL_RUN_EVENTS = frozenset({"run.succeeded", "run.failed", "run.cancelled"})


_RESEARCH_SCOPE_LIST_FIELDS = frozenset({"domains", "languages", "geographic_scope"})
_RESEARCH_SCOPE_FIELDS = frozenset(
    {
        "depth_level",
        "domains",
        "time_period_start",
        "time_period_end",
        "languages",
        "geographic_scope",
        "max_sources",
        "parameters",
    }
)


def _normalize_scope_payload(scope: dict[str, Any]) -> dict[str, Any]:
    """Map CLI ``key=value`` pairs onto ``ResearchScope`` fields plus ``parameters``."""
    payload: dict[str, Any] = {}
    extra_params: dict[str, Any] = {}
    for key, value in scope.items():
        if key == "parameters" and isinstance(value, dict):
            extra_params.update(value)
        elif key in _RESEARCH_SCOPE_LIST_FIELDS:
            payload[key] = value if isinstance(value, list) else [str(value)]
        elif key in _RESEARCH_SCOPE_FIELDS:
            payload[key] = value
        else:
            extra_params[key] = value
    if extra_params:
        payload["parameters"] = extra_params
    return payload


def _token_subject(token: str | None) -> str | None:
    """Return the ``sub`` claim of a JWT without verifying it (the API does)."""
    if not token:
        return None
    try:
        payload = token.split(".")[1]
        claims = json.loads(
            base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4))
        )
    except (IndexError, ValueError):
        return None
    sub = claims.get("sub") if isinstance(claims, dict) else None
    return sub if isinstance(sub, str) else None


def _retry_wait() -> Any:
    return wait_exponential(multiplier=1, min=4, max=10)


class ResearchAPIClient:
    """Client for interacting with Research Platform API."""

    def __init__(
        self,
        base_url: str | None = None,
        timeout: int | None = None,
        verbose: bool = False,
        max_retries: int | None = None,
    ):
        """Initialize API client."""
        self.base_url = (base_url or config.api_url).rstrip("/")
        self.timeout = timeout or config.api_timeout
        self.verbose = verbose or config.verbose
        self.max_retries = max_retries
        self._auth_token = config.auth_token or None

        # Configure HTTP client
        self.client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=self.timeout,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
        )

        if self._auth_token:
            self.client.headers["Authorization"] = f"Bearer {self._auth_token}"

    async def __aenter__(self) -> "ResearchAPIClient":
        """Async context manager entry."""
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Async context manager exit."""
        await self.close()

    async def close(self) -> None:
        """Close HTTP client."""
        await self.client.aclose()

    def _log(self, message: str) -> None:
        """Log message if verbose mode is enabled."""
        if self.verbose:
            console.print(f"[dim]{message}[/dim]")

    def _ensure_supported_credentials(self) -> None:
        """Reject legacy API-key-only config locally without making a network call."""
        has_bearer = bool(
            self._auth_token or self.client.headers.get("Authorization")
        )
        api_key_present = bool(
            config.api_key_configured or os.getenv("RESEARCH_API_KEY")
        )
        if not has_bearer and api_key_present:
            raise APIError(
                0,
                "RESEARCH_API_KEY is no longer supported; the API accepts bearer "
                "tokens only. Set RESEARCH_AUTH_TOKEN instead.",
            )

    def _effective_max_retries(self) -> int:
        configured = (
            self.max_retries if self.max_retries is not None else config.max_retries
        )
        return max(0, int(configured))

    async def _request(
        self,
        method: str,
        path: str,
        json_data: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
        *,
        requires_auth: bool = True,
    ) -> httpx.Response:
        """Make HTTP request with dynamic retry logic."""
        if requires_auth:
            self._ensure_supported_credentials()

        url = f"{self.base_url}{path}"
        self._log(f"{method} {url}")

        if json_data and self.verbose:
            self._log(f"Request body: {json.dumps(json_data, indent=2)}")

        attempts = self._effective_max_retries() + 1
        response: httpx.Response | None = None
        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(attempts),
            wait=_retry_wait(),
            # Only retry transport-level failures; client/server HTTP error responses
            # (raised as APIError) are surfaced to the caller without retry.
            retry=retry_if_exception_type(
                (httpx.TransportError, httpx.TimeoutException)
            ),
            reraise=True,
        ):
            with attempt:
                response = await self.client.request(
                    method=method,
                    url=path,
                    json=json_data,
                    params=params,
                )

        assert response is not None
        self._log(f"Response status: {response.status_code}")

        if response.status_code >= 400:
            try:
                error_detail = response.json().get("detail", response.text)
            except (ValueError, AttributeError):
                error_detail = response.text

            raise APIError(response.status_code, error_detail)

        return response

    # Health endpoints

    async def health_check(self) -> dict[str, Any]:
        """Check API health."""
        response = await self._request("GET", "/health", requires_auth=False)
        result: dict[str, Any] = response.json()
        return result

    async def readiness_check(self) -> dict[str, Any]:
        """Check API readiness."""
        response = await self._request("GET", "/ready", requires_auth=False)
        result: dict[str, Any] = response.json()
        return result

    # Research project endpoints

    async def create_project(
        self,
        title: str,
        query_text: str,
        domains: list[str],
        user_id: str | None,
        depth_level: str = "comprehensive",
        scope: dict[str, Any] | None = None,
    ) -> ResearchProject:
        """Create a new research project.

        The API only accepts the authenticated subject as ``user_id``, so it
        defaults to the token's ``sub`` claim.
        """
        user_id = user_id or _token_subject(config.auth_token)
        if not user_id:
            raise APIError(
                0, "user id unknown: pass --user-id or authenticate with a JWT token"
            )
        request_data = {
            "title": title,
            "query": {
                "text": query_text,
                "domains": domains,
                "depth_level": depth_level,
            },
            "user_id": user_id,
        }

        if scope:
            request_data["scope"] = _normalize_scope_payload(scope)

        response = await self._request(
            "POST",
            "/api/v1/research/projects",
            json_data=request_data,
        )

        return ResearchProject(**response.json())

    async def get_project(self, project_id: UUID) -> ResearchProject:
        """Get project details."""
        response = await self._request(
            "GET",
            f"/api/v1/research/projects/{project_id}",
        )
        return ResearchProject(**response.json())

    async def list_projects(
        self,
        user_id: str | None = None,
        status: str | None = None,
        limit: int = 10,
        offset: int = 0,
    ) -> list[ResearchProject]:
        """List research projects."""
        params: dict[str, Any] = {
            "limit": limit,
            "offset": offset,
        }

        if user_id:
            params["user_id"] = user_id

        if status:
            params["status"] = status

        response = await self._request(
            "GET",
            "/api/v1/research/projects",
            params=params,
        )

        projects_data = response.json()
        return [ResearchProject(**p) for p in projects_data]

    async def get_project_progress(self, project_id: UUID) -> ResearchProgress:
        response = await self._request(
            "GET",
            f"/api/v1/research/projects/{project_id}/progress",
        )
        return ResearchProgress(**response.json())

    async def cancel_project(self, project_id: UUID) -> None:
        """Cancel a research project."""
        await self._request(
            "POST",
            f"/api/v1/research/projects/{project_id}/cancel",
        )

    async def refine_project_scope(
        self,
        project_id: UUID,
        scope: dict[str, Any],
    ) -> ResearchProject:
        response = await self._request(
            "POST",
            f"/api/v1/research/projects/{project_id}/refine",
            json_data=_normalize_scope_payload(scope),
        )
        return ResearchProject(**response.json())

    async def get_project_results(self, project_id: UUID) -> dict[str, Any]:
        response = await self._request(
            "GET",
            f"/api/v1/research/projects/{project_id}/results",
        )
        result: dict[str, Any] = response.json()
        return result

    # Generic HTTP methods for agent framework

    async def get(
        self, path: str, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Generic GET request."""
        response = await self._request("GET", path, params=params)
        result: dict[str, Any] = response.json()
        return result

    async def post(self, path: str, json_data: dict[str, Any]) -> dict[str, Any]:
        """Generic POST request."""
        response = await self._request("POST", path, json_data=json_data)
        result: dict[str, Any] = response.json()
        return result

    async def create_personal_access_token(
        self,
        *,
        name: str,
        expires_in_days: int,
        scopes: list[str],
    ) -> dict[str, Any]:
        response = await self._request(
            "POST",
            "/api/v1/auth/tokens",
            json_data={
                "name": name,
                "expires_in_days": expires_in_days,
                "scopes": scopes,
            },
        )
        result: dict[str, Any] = response.json()
        return result

    async def list_personal_access_tokens(self) -> list[dict[str, Any]]:
        response = await self._request("GET", "/api/v1/auth/tokens")
        result: list[dict[str, Any]] = response.json()
        return result

    async def revoke_personal_access_token(self, pat_id: str) -> None:
        await self._request("DELETE", f"/api/v1/auth/tokens/{pat_id}")

    # Durable run endpoints

    async def list_runs(
        self,
        *,
        limit: int | None = None,
        cursor: str | None = None,
        workflow_id: str | None = None,
        status: str | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {}
        if limit is not None:
            params["limit"] = limit
        if cursor:
            params["cursor"] = cursor
        if workflow_id:
            params["workflow_id"] = workflow_id
        if status:
            params["status"] = status
        response = await self._request("GET", "/api/v1/runs", params=params or None)
        result: dict[str, Any] = response.json()
        return result

    async def get_run(self, run_id: str) -> dict[str, Any]:
        response = await self._request("GET", f"/api/v1/runs/{run_id}")
        result: dict[str, Any] = response.json()
        return result

    async def get_run_tasks(
        self, run_id: str, *, limit: int | None = None
    ) -> dict[str, Any]:
        params = {"limit": limit} if limit is not None else None
        response = await self._request(
            "GET", f"/api/v1/runs/{run_id}/tasks", params=params
        )
        result: dict[str, Any] = response.json()
        return result

    async def get_run_artifacts(
        self, run_id: str, *, limit: int | None = None
    ) -> dict[str, Any]:
        params = {"limit": limit} if limit is not None else None
        response = await self._request(
            "GET", f"/api/v1/runs/{run_id}/artifacts", params=params
        )
        result: dict[str, Any] = response.json()
        return result

    async def get_run_evaluations(
        self, run_id: str, *, limit: int | None = None
    ) -> dict[str, Any]:
        params = {"limit": limit} if limit is not None else None
        response = await self._request(
            "GET", f"/api/v1/runs/{run_id}/evaluations", params=params
        )
        result: dict[str, Any] = response.json()
        return result

    async def get_run_event_history(
        self,
        run_id: str,
        *,
        limit: int | None = None,
        cursor: str | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {}
        if limit is not None:
            params["limit"] = limit
        if cursor:
            params["cursor"] = cursor
        response = await self._request(
            "GET", f"/api/v1/runs/{run_id}/event-history", params=params or None
        )
        result: dict[str, Any] = response.json()
        return result

    async def cancel_run(self, run_id: str) -> dict[str, Any]:
        response = await self._request("POST", f"/api/v1/runs/{run_id}/cancel")
        result: dict[str, Any] = response.json()
        return result

    async def stream_run_events(
        self,
        run_id: str,
        *,
        cursor: str | None = None,
        max_reconnects: int | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Follow durable SSE events for ``run_id`` with bounded cursor reconnect."""
        self._ensure_supported_credentials()

        retries_allowed = (
            max(0, max_reconnects)
            if max_reconnects is not None
            else self._effective_max_retries()
        )
        current_cursor = cursor
        seen_keys: set[str] = set()
        attempt = 0

        while True:
            attempt += 1
            headers = {"Accept": "text/event-stream"}
            if current_cursor:
                headers["Last-Event-ID"] = current_cursor

            try:
                async with self.client.stream(
                    "GET",
                    f"/api/v1/runs/{run_id}/events",
                    headers=headers,
                ) as response:
                    if response.status_code >= 400:
                        body = await response.aread()
                        try:
                            detail = json.loads(body).get("detail", body.decode())
                        except (ValueError, AttributeError):
                            detail = body.decode(errors="replace")
                        raise APIError(response.status_code, str(detail))

                    event_id: str | None = None
                    event_name: str | None = None
                    data_lines: list[str] = []

                    async for raw_line in response.aiter_lines():
                        if raw_line == "":
                            if not data_lines:
                                event_id = None
                                event_name = None
                                continue
                            raw_data = "\n".join(data_lines)
                            data_lines = []
                            try:
                                parsed: dict[str, Any] = json.loads(raw_data)
                            except ValueError:
                                parsed = {
                                    "event_type": event_name or "message",
                                    "data": raw_data,
                                }
                            if event_id and not parsed.get("cursor"):
                                parsed["cursor"] = event_id
                            if event_name and not parsed.get("event_type"):
                                parsed["event_type"] = event_name

                            frame_cursor = parsed.get("cursor") or event_id
                            if isinstance(frame_cursor, str) and frame_cursor:
                                current_cursor = frame_cursor

                            dedupe_key = (
                                parsed.get("idempotency_key")
                                or parsed.get("event_id")
                                or (
                                    f"seq:{parsed['sequence']}"
                                    if "sequence" in parsed
                                    else None
                                )
                            )
                            event_id = None
                            event_name = None

                            if isinstance(dedupe_key, str):
                                if dedupe_key in seen_keys:
                                    continue
                                seen_keys.add(dedupe_key)

                            yield parsed
                            if parsed.get("event_type") in _TERMINAL_RUN_EVENTS:
                                return
                            continue

                        if raw_line.startswith(":"):
                            continue
                        field, _, value = raw_line.partition(":")
                        if value.startswith(" "):
                            value = value[1:]
                        if field == "id":
                            event_id = value
                        elif field == "event":
                            event_name = value
                        elif field == "data":
                            data_lines.append(value)

                    # Server closed stream cleanly.
                    return

            except (httpx.TransportError, httpx.TimeoutException) as exc:
                if attempt > retries_allowed:
                    raise SSEStreamExhaustedError(
                        run_id,
                        attempts=attempt,
                        last_cursor=current_cursor,
                        last_error=exc,
                    ) from exc
                await asyncio.sleep(min(2 ** (attempt - 1), 10))
