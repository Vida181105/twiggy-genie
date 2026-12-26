"""Fixtures: a fresh database per test, the real app, and no network access."""

import asyncio
import os
import shutil
from collections.abc import AsyncIterator, Awaitable, Callable

os.environ["JWT_SECRET"] = "test-secret-that-is-long-enough-for-hs256"
os.environ["GROQ_API_KEY"] = ""  # tests must never spend real quota
os.environ["GEMINI_API_KEY"] = ""

import bcrypt
import httpx
import pytest

from backend import config, ratelimit
from backend.database import init_db
from backend.main import app, lifespan

Client = httpx.AsyncClient
MakeUser = Callable[..., Awaitable[Client]]


@pytest.fixture(scope="session")
def seeded_db(tmp_path_factory) -> str:
    """One seeded database that every test copies."""
    path = str(tmp_path_factory.mktemp("seed") / "seed.db")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(config, "DATABASE_PATH", path)
        asyncio.run(init_db())
    return path


@pytest.fixture
async def anon(seeded_db, tmp_path, monkeypatch) -> AsyncIterator[Client]:
    """An unauthenticated client for the app with its own database."""
    path = shutil.copy(seeded_db, tmp_path / "test.db")
    monkeypatch.setattr(config, "DATABASE_PATH", str(path))
    gensalt = bcrypt.gensalt
    monkeypatch.setattr(bcrypt, "gensalt", lambda _rounds=12: gensalt(4))  # fast, tests only
    ratelimit._hits.clear()
    # The session manager can run only once per instance, so each test gets a new one.
    from backend.mcp_server import mcp

    mcp._session_manager = None
    mcp.streamable_http_app()
    started, stop = asyncio.Event(), asyncio.Event()

    async def serve() -> None:
        # One task must both enter and leave the lifespan; pytest may use two for a fixture.
        async with lifespan(app):
            started.set()
            await stop.wait()

    server = asyncio.create_task(serve())
    waiter = asyncio.create_task(started.wait())
    await asyncio.wait({server, waiter}, return_when=asyncio.FIRST_COMPLETED)
    if server.done():
        server.result()  # raise the startup error
    async with Client(transport=httpx.ASGITransport(app), base_url="http://test") as client:
        yield client
    stop.set()
    await server


@pytest.fixture
async def user(anon) -> AsyncIterator[MakeUser]:
    """Factory for clients signed in with a given profile."""
    clients = []

    async def make(diet="nonveg", allergens=(), city="Bengaluru", budget=500) -> Client:
        body = {"diet": diet, "allergens": list(allergens), "city": city, "budget": budget}
        token = (await anon.post("/api/eval/token", json=body)).json()["token"]
        client = Client(
            transport=httpx.ASGITransport(app), base_url="http://test",
            headers={"Authorization": f"Bearer {token}"},
        )
        clients.append(client)
        return client

    yield make
    for client in clients:
        await client.aclose()
