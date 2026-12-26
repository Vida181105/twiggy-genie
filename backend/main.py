"""FastAPI application: REST API, chat stream, MCP endpoint and the web app."""

import asyncio
import contextlib
import json
import logging
from collections.abc import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from sse_starlette.sse import EventSourceResponse
from starlette.routing import Route

from agent.genie import Genie
from backend import config
from backend.auth import CurrentUser
from backend.database import init_db
from backend.mcp_server import AuthenticatedMCP, mcp
from backend.models import ChatRequest
from backend.order_simulator import run_simulator
from backend.ratelimit import check_rate
from backend.routes import auth_routes, commerce_routes, eval_routes, group_routes
from backend.services import ServiceError

logging.basicConfig(level=logging.INFO)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("mcp").setLevel(logging.WARNING)


@contextlib.asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    await init_db()
    stop = asyncio.Event()
    simulator = asyncio.create_task(run_simulator(stop))
    try:
        async with mcp.session_manager.run():
            yield
    finally:
        stop.set()
        await simulator


app = FastAPI(title="Twiggy Genie", version="1.0.0", lifespan=lifespan)
# Browser-based MCP clients call /mcp from their own origin. Auth is a bearer header, never a
# cookie, so allowing any origin does not let another site act for a user.
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
    expose_headers=["Mcp-Session-Id"],
)
for module in (auth_routes, commerce_routes, eval_routes, group_routes):
    app.include_router(module.router)

_mcp_app = AuthenticatedMCP()
app.router.routes.append(Route("/mcp", endpoint=_mcp_app, methods=["GET", "POST", "DELETE"]))
app.router.routes.append(Route("/mcp/", endpoint=_mcp_app, methods=["GET", "POST", "DELETE"]))
genie = Genie(app)


@app.exception_handler(ServiceError)
async def service_error(_: Request, error: ServiceError) -> JSONResponse:
    return JSONResponse({"detail": error.message, "code": error.code}, status_code=error.status)


@app.exception_handler(RequestValidationError)
async def validation_error(_: Request, error: RequestValidationError) -> JSONResponse:
    """One readable message, without echoing the input (which may hold a password)."""
    problems = [
        f"{'.'.join(str(p) for p in e['loc'][1:]) or 'body'}: {e['msg']}" for e in error.errors()
    ]
    return JSONResponse({"detail": "; ".join(problems)}, status_code=422)


@app.post("/api/chat", tags=["chat"])
async def chat(body: ChatRequest, request: Request, user: CurrentUser) -> EventSourceResponse:
    """Talk to Genie. Streams `text`, `tool_call`, `tool_result` and finally `done` events."""
    check_rate(f"chat:{user.id}", limit=20)
    token = request.headers["authorization"].partition(" ")[2].strip()

    async def events() -> AsyncIterator[dict[str, str]]:
        history = [m.model_dump() for m in body.history]
        async for event in genie.stream(user, token, body.message, history, body.weather):
            yield {"data": json.dumps(event, ensure_ascii=False)}

    return EventSourceResponse(events(), headers={"X-Accel-Buffering": "no"})


@app.api_route("/health", methods=["GET", "HEAD"], tags=["ops"])
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(config.STATIC_DIR / "index.html", headers={"Cache-Control": "no-cache"})
