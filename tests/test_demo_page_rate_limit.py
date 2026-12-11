"""The per-visitor rate limit on the integrated demo's `POST /demo/query`.

`POST /query` and `POST /ui/query` carried `rate_limit_demo_query` from the
start, but the page a public visitor actually uses, `POST /demo/query`, did
not: measured on 2026-12-10 against `docker-compose.yml` in demo mode, 13
questions in about a minute were all answered with the limit switched on.
These tests pin the fix.

Same seams as `tests/test_demo_ui.py` (the `fake_demo_client` fixture: real
`Settings.demo_mode` dispatch, test embeddings, passthrough reranking) and
`tests/test_demo_rate_limit.py` (an injected limiter on a fake clock, so no
test sleeps).
"""

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine
from sqlalchemy.orm import Session

from app.api.rate_limit import InMemoryRateLimiter, get_rate_limiter, reset_rate_limiter
from app.config import get_settings
from app.generation.demo_scenarios import DEMO_SCENARIOS

from .demo_fixtures import seed_demo_document

DA001 = next(s for s in DEMO_SCENARIOS if s.question_id == "da001")


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture(autouse=True)
def _clean_limiter() -> Iterator[None]:
    reset_rate_limiter()
    yield
    reset_rate_limiter()


def _enable(monkeypatch: pytest.MonkeyPatch, per_minute: int) -> None:
    monkeypatch.setenv("KNOWLEDGEOS_DEMO_RATE_LIMIT_ENABLED", "true")
    monkeypatch.setenv("KNOWLEDGEOS_DEMO_RATE_LIMIT_PER_MINUTE", str(per_minute))
    get_settings.cache_clear()


def _limited_client(client: TestClient) -> TestClient:
    limiter = InMemoryRateLimiter(clock=FakeClock())
    client.app.dependency_overrides[get_rate_limiter] = lambda: limiter
    return client


def _ask(client: TestClient):
    return client.post("/demo/query", data={"query": DA001.question_text})


def test_demo_query_is_refused_after_the_configured_limit(
    fake_demo_client: TestClient, migrated_engine: Engine, storage, embeddings, monkeypatch
) -> None:
    with Session(migrated_engine) as session:
        seed_demo_document(session, storage, embeddings, "remote-work")
    _enable(monkeypatch, per_minute=2)
    client = _limited_client(fake_demo_client)

    assert _ask(client).status_code == 200
    assert _ask(client).status_code == 200
    refused = _ask(client)

    assert refused.status_code == 429
    assert int(refused.headers["Retry-After"]) > 0


def test_the_refusal_is_the_demo_error_page_not_json(
    fake_demo_client: TestClient, migrated_engine: Engine, storage, embeddings, monkeypatch
) -> None:
    with Session(migrated_engine) as session:
        seed_demo_document(session, storage, embeddings, "remote-work")
    _enable(monkeypatch, per_minute=1)
    client = _limited_client(fake_demo_client)

    _ask(client)
    refused = _ask(client)

    assert refused.status_code == 429
    assert refused.headers["content-type"].startswith("text/html")
    assert "queries per minute per visitor" in refused.text
    assert 'href="/demo"' in refused.text


def test_the_landing_page_is_never_rate_limited(
    fake_demo_client: TestClient, migrated_engine: Engine, storage, embeddings, monkeypatch
) -> None:
    with Session(migrated_engine) as session:
        seed_demo_document(session, storage, embeddings, "remote-work")
    _enable(monkeypatch, per_minute=1)
    client = _limited_client(fake_demo_client)

    _ask(client)
    assert _ask(client).status_code == 429
    assert client.get("/demo").status_code == 200


def test_demo_query_is_not_limited_when_the_setting_is_off(
    fake_demo_client: TestClient, migrated_engine: Engine, storage, embeddings, monkeypatch
) -> None:
    with Session(migrated_engine) as session:
        seed_demo_document(session, storage, embeddings, "remote-work")
    monkeypatch.delenv("KNOWLEDGEOS_DEMO_RATE_LIMIT_ENABLED", raising=False)
    get_settings.cache_clear()

    for _ in range(12):
        assert _ask(fake_demo_client).status_code == 200


def test_other_demo_errors_still_render_the_demo_page(
    fake_demo_client: TestClient, migrated_engine: Engine
) -> None:
    """The exception handler now sends every `/demo` error to the demo's own page; an unknown
    `/demo` path is a styled 404, not FastAPI's JSON."""
    response = fake_demo_client.get("/demo/no-such-page")
    assert response.status_code == 404
    assert response.headers["content-type"].startswith("text/html")
