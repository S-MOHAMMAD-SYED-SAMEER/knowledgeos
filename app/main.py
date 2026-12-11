"""Application entrypoint: `uvicorn app.main:app --reload`.

The JSON API is `POST /query` and `GET /queries/{id}` (both in
`app/api/query.py`), `POST /answers/{id}/feedback` (`app/api/feedback.py`), the
two probes, `POST /documents`, `POST /documents/{id}/versions`, `POST
/documents/{id}/reindex`, `GET /documents`, `GET /documents/{id}` and `GET
/ingestion/{job_id}`. `tests/test_health.py` asserts exactly that list, so a
route cannot arrive here quietly. The server-rendered UI (`app/ui/routes.py`) is
mounted under `/ui` with `include_in_schema=False` on every route, so it never
appears in `/openapi.json`.

The lifespan starts the ingestion runner, which polls for queued jobs and
parses and chunks them. The runner is held on the application rather than in a
module-level variable, so nothing is shared between two applications built in
one process.

`create_app()` takes its settings as an argument so a test can build an
application on a configuration of its own without reaching into a cache. The
module-level `app` is what Uvicorn imports.

Migrations are not run from here. `alembic upgrade head` is a deployment step
that runs once, before the new version starts — not something every process
races the others to do. `/ready` is what notices when it has not happened.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exception_handlers import (
    http_exception_handler,
    request_validation_exception_handler,
)
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from app import __version__
from app.api import documents, feedback, health, ingestion, query, ready
from app.config import Settings, get_settings
from app.db.session import get_sessionmaker
from app.demo import ensure_demo_corpus_seeded
from app.ingestion.runner import IngestionRunner
from app.ui import demo_routes
from app.ui import routes as ui_routes


def create_app(settings: Settings | None = None) -> FastAPI:
    resolved = settings or get_settings()

    app = FastAPI(
        title=resolved.app_name,
        version=__version__,
        debug=resolved.debug,
        lifespan=_lifespan,
    )
    # Kept on the application so the lifespan can reach it without a global,
    # and so two applications in one process each get their own.
    app.state.settings = resolved
    app.state.runner = None

    app.include_router(health.router)
    app.include_router(ready.router)
    app.include_router(documents.router)
    app.include_router(ingestion.router)
    app.include_router(query.router)
    app.include_router(feedback.router)
    app.include_router(ui_routes.router)
    # M3: the visitor-facing demo UI. Registered unconditionally, the same
    # as every other router here -- `demo_routes.py` itself checks
    # `Settings.demo_mode` per request and answers 404 when it is off, so a
    # non-demo deployment gains no new reachable behaviour from this line.
    app.include_router(demo_routes.router)

    # The UI is HTML, so its errors are HTML. FastAPI's own handlers answer with JSON, which is right
    # for the API and wrong for a person who mistyped a URL or pressed a button a demo refuses.
    # The visitor-facing demo (`/demo`) is HTML too, and gets its own page with a link back to the
    # demo; its 429 keeps `Retry-After`. Anything outside `/ui` and `/demo` keeps FastAPI's behaviour
    # exactly.
    @app.exception_handler(StarletteHTTPException)
    async def _http_error(request: Request, exc: StarletteHTTPException):
        path = request.url.path
        if path.startswith("/ui"):
            return ui_routes.error_page(request, status_code=exc.status_code, detail=str(exc.detail))
        if path == "/demo" or path.startswith("/demo/"):
            return demo_routes.error_page(request, exc)
        return await http_exception_handler(request, exc)

    @app.exception_handler(RequestValidationError)
    async def _validation_error(request: Request, exc: RequestValidationError):
        if request.url.path.startswith("/ui"):
            # A malformed id in the path is "no such page"; anything else is a bad request.
            # Never the parser's own message, which echoes the input.
            in_path = any(error.get("loc", ("",))[0] == "path" for error in exc.errors())
            return ui_routes.error_page(
                request,
                status_code=404 if in_path else 422,
                detail="No such page." if in_path else "That request was not valid.",
            )
        return await request_validation_exception_handler(request, exc)

    return app


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Start the ingestion runner on the way up; stop it on the way down.

    Shutdown waits for a job in flight. A job holds a row lock and an open
    transaction, and stopping it mid-write is how a version ends up with half
    its chunks.
    """
    settings = getattr(app.state, "settings", None) or get_settings()

    # M2: demo mode seeds its own fixed, committed fixture corpus on the way
    # up — through the real ingestion pipeline (`app.demo.
    # ensure_demo_corpus_seeded`), never a second copy of it — so a demo
    # deployment has something to retrieve from without exposing an upload
    # endpoint. Idempotent, so this runs on every demo-mode startup rather
    # than needing a separate "already seeded" flag. Off (a no-op) unless
    # `Settings.demo_mode` is true — normal application startup is
    # unchanged.
    if settings.demo_mode:
        with get_sessionmaker()() as session:
            ensure_demo_corpus_seeded(session)

    runner = IngestionRunner(settings=getattr(app.state, "settings", None))
    app.state.runner = runner
    runner.start()
    try:
        yield
    finally:
        runner.stop()
        app.state.runner = None


app = create_app()


__all__ = ["app", "create_app"]
