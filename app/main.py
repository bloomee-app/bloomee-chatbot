"""FastAPI application factory and lifespan wiring."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response

from app.api import routes_chat, routes_health, routes_threads
from app.config import Settings, get_settings
from app.errors import ApiErrorCode, BloomeeError
from app.observability import configure_logging, get_logger

log = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: Settings = get_settings()
    configure_logging(settings.log_level)
    settings.validate_runtime()

    from app.graph.build import build_graph
    from app.rag.retriever import Retriever
    from app.rag.store import VectorStore
    from app.state_store import open_checkpointer
    from app.tools.ndvi_client import NdviClient
    from app.tools.regions import RegionCache

    ndvi_client = NdviClient(settings)
    app.state.ndvi_client = ndvi_client
    app.state.region_cache = RegionCache(ndvi_client, settings.regions_cache_ttl_seconds)

    vector_store = VectorStore(settings)
    app.state.vector_store = vector_store
    await vector_store.ensure_ready()
    app.state.retriever = Retriever(settings, vector_store)

    async with open_checkpointer(settings) as (checkpointer, pool):
        app.state.pg_pool = pool
        app.state.checkpointer = checkpointer
        app.state.graph = build_graph(
            settings=settings,
            retriever=app.state.retriever,
            region_cache=app.state.region_cache,
            ndvi_client=ndvi_client,
            checkpointer=checkpointer,
        )
        log.info(
            "startup complete",
            extra={
                "event": "startup",
                "app_env": settings.app_env,
                "model": settings.llm_model,
                "durable_state": pool is not None,
            },
        )
        try:
            yield
        finally:
            await ndvi_client.aclose()
            await vector_store.aclose()


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    app = FastAPI(
        title="Bloomee Chatbot",
        version=settings.version,
        lifespan=lifespan,
        docs_url="/docs" if settings.app_env != "production" else None,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "X-API-Key", "X-Request-ID"],
        allow_credentials=False,
    )

    @app.middleware("http")
    async def request_context(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        request.state.request_id = request_id
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Bloomee-Version"] = settings.version
        return response

    @app.exception_handler(BloomeeError)
    async def bloomee_error_handler(request: Request, exc: BloomeeError) -> JSONResponse:
        request_id = getattr(request.state, "request_id", "unknown")
        headers: dict[str, str] = {}
        retry_after = getattr(exc, "retry_after", None)
        if retry_after is not None:
            headers["Retry-After"] = str(retry_after)
        log.warning(
            "request rejected",
            extra={"event": "error", "code": str(exc.code), "request_id": request_id},
        )
        return JSONResponse(
            status_code=exc.status_code, content=exc.envelope(request_id), headers=headers
        )

    @app.exception_handler(Exception)
    async def unhandled_handler(request: Request, exc: Exception) -> JSONResponse:
        request_id = getattr(request.state, "request_id", "unknown")
        log.exception("unhandled error", extra={"event": "error", "request_id": request_id})
        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "code": str(ApiErrorCode.INTERNAL_ERROR),
                    "message": "An internal error occurred.",
                    "request_id": request_id,
                }
            },
        )

    app.include_router(routes_health.router)
    app.include_router(routes_chat.router, prefix="/v1")
    app.include_router(routes_threads.router, prefix="/v1")
    return app


app = create_app()
