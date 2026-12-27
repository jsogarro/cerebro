from collections.abc import AsyncIterator, Awaitable, Callable

import asyncpg
import httpx
import pytest

from tests.e2e.journeys.harness import (
    BASE_URL,
    DATABASE_DSN,
    STACK_ID,
    Account,
    control_headers,
    register,
)


@pytest.fixture(scope="session", autouse=True)
def _verify_stack_identity() -> None:
    response = httpx.get(
        f"{BASE_URL}/__e2e__/stack-id",
        headers=control_headers(),
        timeout=10.0,
    )
    if response.status_code != 200:
        raise AssertionError(
            f"stack identity probe failed ({response.status_code}): {response.text}"
        )
    actual = response.json().get("stack_id")
    if actual != STACK_ID:
        raise AssertionError(
            f"connected to wrong e2e stack: expected {STACK_ID!r}, got {actual!r}"
        )


@pytest.fixture
async def client() -> AsyncIterator[httpx.AsyncClient]:
    async with httpx.AsyncClient(base_url=BASE_URL, timeout=30.0) as http:
        yield http


@pytest.fixture
async def db() -> AsyncIterator[asyncpg.Connection]:
    connection = await asyncpg.connect(DATABASE_DSN)
    try:
        yield connection
    finally:
        await connection.close()


@pytest.fixture
def new_account(client: httpx.AsyncClient) -> Callable[[str], Awaitable[Account]]:
    async def make(prefix: str) -> Account:
        return await register(client, prefix)

    return make
