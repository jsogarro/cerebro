"""Control application for the e2e stack, mounted only when E2E_CONTROL=1."""

from __future__ import annotations

import asyncio
import hmac
import os
import secrets
import socket
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from fastapi import (
    APIRouter,
    Depends,
    FastAPI,
    Header,
    HTTPException,
    Request,
    Response,
)
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from src.models.db.session import SessionDep

ASGIApp = Callable[
    [
        dict[str, Any],
        Callable[[], Awaitable[dict[str, Any]]],
        Callable[[dict[str, Any]], Awaitable[None]],
    ],
    Awaitable[None],
]

DEFAULT_TOKEN_FILE = Path("/run/e2e-control/token")
_BIND_MOUNT_OWNER_PROBE = Path("/app/tests")
_PROBE_TIMEOUT_SECONDS = 3.0

_EGRESS_TARGETS: tuple[tuple[str, str, int], ...] = (
    ("cloudflare-dns", "1.1.1.1", 443),
    ("example-com", "example.com", 443),
    ("gemini-api", "generativelanguage.googleapis.com", 443),
    ("languagetool", "languagetool-e2e", 8010),
    ("otlp-sink", "otlp-sink", 4318),
)


def write_private_token_file(
    path: Path,
    token: str,
    *,
    owner_uid: int | None = None,
    owner_gid: int | None = None,
) -> None:
    """Create or truncate ``path`` with mode 0600 and assign ownership when given."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.fchmod(fd, 0o600)
        os.write(fd, (token + "\n").encode("utf-8"))
    finally:
        os.close(fd)
    if owner_uid is not None and owner_gid is not None:
        os.chown(path, owner_uid, owner_gid)


def _resolve_server_token() -> str:
    env_token = os.environ.get("E2E_CONTROL_TOKEN", "").strip()
    if len(env_token) >= 32:
        return env_token

    token = secrets.token_hex(24)
    token_file = Path(os.environ.get("E2E_CONTROL_TOKEN_FILE", str(DEFAULT_TOKEN_FILE)))
    uid: int | None = None
    gid: int | None = None
    if os.geteuid() == 0 and _BIND_MOUNT_OWNER_PROBE.exists():
        st = _BIND_MOUNT_OWNER_PROBE.stat()
        uid, gid = st.st_uid, st.st_gid
    write_private_token_file(token_file, token, owner_uid=uid, owner_gid=gid)
    return token


def _make_token_verifier(expected_token: str) -> Callable[..., None]:
    def _verify(
        x_e2e_control_token: str | None = Header(
            default=None, alias="X-E2E-Control-Token"
        ),
    ) -> None:
        if not x_e2e_control_token or not hmac.compare_digest(
            x_e2e_control_token, expected_token
        ):
            raise HTTPException(status_code=404, detail="Not Found")

    return _verify


_TOKEN_STATE: dict[str, str | None] = {"token": None}


def control_router() -> APIRouter:
    """Return an APIRouter under /__e2e__ guarded by the active control token."""

    def _check_active_token(
        x_e2e_control_token: str | None = Header(
            default=None, alias="X-E2E-Control-Token"
        ),
    ) -> None:
        active = _TOKEN_STATE["token"]
        if (
            active is None
            or not x_e2e_control_token
            or not hmac.compare_digest(x_e2e_control_token, active)
        ):
            raise HTTPException(status_code=404, detail="Not Found")

    return APIRouter(prefix="/__e2e__", dependencies=[Depends(_check_active_token)])


def _tcp_connect_sync(host: str, port: int, timeout: float) -> None:
    infos = socket.getaddrinfo(host, port, socket.AF_INET, socket.SOCK_STREAM)
    last_err: OSError | None = None
    for family, socktype, proto, _, sockaddr in infos:
        sock = socket.socket(family, socktype, proto)
        sock.settimeout(timeout)
        try:
            sock.connect(sockaddr)
        except OSError as exc:
            last_err = exc
        else:
            return
        finally:
            sock.close()
    if last_err is not None:
        raise last_err
    raise OSError(f"no IPv4 address resolved for {host}")


async def _probe_target(name: str, host: str, port: int) -> dict[str, Any]:
    try:
        await asyncio.wait_for(
            asyncio.to_thread(_tcp_connect_sync, host, port, _PROBE_TIMEOUT_SECONDS),
            timeout=_PROBE_TIMEOUT_SECONDS,
        )
    except (TimeoutError, OSError) as exc:
        return {
            "name": name,
            "host": host,
            "port": port,
            "reachable": False,
            "error": str(exc) or exc.__class__.__name__,
        }
    return {
        "name": name,
        "host": host,
        "port": port,
        "reachable": True,
        "error": None,
    }


def maybe_build_control_app(product: FastAPI) -> FastAPI | None:
    """Build the isolated control FastAPI app when E2E_CONTROL=1, else None."""
    if os.environ.get("E2E_CONTROL") != "1":
        _TOKEN_STATE["token"] = None
        return None

    token = _resolve_server_token()
    _TOKEN_STATE["token"] = token
    control = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    control.state.product_app = product
    control.state.control_token = token

    @control.middleware("http")
    async def _require_control_token(
        request: Request, call_next: Callable[[Request], Any]
    ) -> Response:
        provided = request.headers.get("X-E2E-Control-Token")
        if not provided or not hmac.compare_digest(provided, token):
            return JSONResponse({"detail": "Not Found"}, status_code=404)
        response: Response = await call_next(request)
        return response

    router = APIRouter(
        prefix="/__e2e__", dependencies=[Depends(_make_token_verifier(token))]
    )

    @router.get("/stack-id")
    async def stack_id() -> dict[str, str]:
        return {"stack_id": os.environ.get("E2E_STACK_ID", "default")}

    @router.get("/db-identity")
    async def db_identity(
        session: AsyncSession = SessionDep,
    ) -> dict[str, Any]:
        result = await session.execute(
            text(
                "SELECT current_user AS current_user, "
                "r.rolsuper AS rolsuper, "
                "r.rolbypassrls AS rolbypassrls, "
                "pg_backend_pid() AS backend_pid, "
                "inet_client_addr()::text AS client_addr "
                "FROM pg_roles r WHERE r.rolname = current_user"
            )
        )
        row = result.mappings().one()
        return {
            "runtime": {
                "current_user": row["current_user"],
                "rolsuper": bool(row["rolsuper"]),
                "rolbypassrls": bool(row["rolbypassrls"]),
                "backend_pid": int(row["backend_pid"]),
                "client_addr": row["client_addr"],
            }
        }

    @router.get("/egress-probe")
    async def egress_probe() -> dict[str, Any]:
        results = await asyncio.gather(
            *(_probe_target(name, host, port) for name, host, port in _EGRESS_TARGETS)
        )
        return {"targets": list(results)}

    control.include_router(router)
    return control


def build_dispatcher(product: ASGIApp, control: ASGIApp | None) -> ASGIApp:
    """Route /__e2e__/ HTTP requests to the control app when enabled; everything else to product."""

    async def _dispatch(
        scope: dict[str, Any],
        receive: Callable[[], Awaitable[dict[str, Any]]],
        send: Callable[[dict[str, Any]], Awaitable[None]],
    ) -> None:
        if (
            control is not None
            and scope.get("type") == "http"
            and str(scope.get("path", "")).startswith("/__e2e__/")
        ):
            await control(scope, receive, send)
            return
        await product(scope, receive, send)

    return _dispatch
