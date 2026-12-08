"""Startup of the API: what a cold start on Cloud Run pays for before the first answer.

No network and no database: the connection pool is replaced with a fake, and the API keys are
dummies that are never sent anywhere.
"""

import logging
import subprocess
import sys
from types import TracebackType

import pytest
from pydantic import SecretStr

from docs_copilot.api import main
from docs_copilot.config import Settings


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def test_the_api_does_not_import_the_anthropic_sdk() -> None:
    # A fresh interpreter, because other tests in this process may already have imported it.
    # The SDK is only the fallback judge client, and importing it took about 0.9 s of the
    # API's 1.1 s of imports, paid on every cold start.
    check = "import sys, docs_copilot.api.main; print('anthropic' in sys.modules)"
    result = subprocess.run(
        [sys.executable, "-c", check], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "False"


class FakePool:
    """Stands in for AsyncConnectionPool: opens and waits without a database."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        pass

    @staticmethod
    async def check_connection(connection: object) -> None:
        return None

    async def __aenter__(self) -> "FakePool":
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        return None

    async def wait(self, timeout: float) -> None:
        return None


def startup_settings() -> Settings:
    return Settings(  # type: ignore[call-arg]
        _env_file=None,
        database_url="postgresql://x/y",
        voyage_api_key=SecretStr("dummy"),
        openrouter_api_key=SecretStr("dummy"),
    )


@pytest.fixture
def quiet_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(main, "AsyncConnectionPool", FakePool)
    monkeypatch.setattr(main, "get_settings", startup_settings)
    # configure_logging would replace pytest's log capture; tracing is off without its keys.
    monkeypatch.setattr(main, "configure_logging", lambda console: None)


@pytest.mark.anyio
@pytest.mark.usefixtures("quiet_startup")
async def test_startup_logs_how_long_the_imports_and_the_startup_took(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.INFO, logger=main.__name__):
        async with main.lifespan(main.app):
            pass

    fields = {r.event: r.fields for r in caplog.records if hasattr(r, "event")}  # type: ignore[attr-defined]
    assert fields["service.start"]["import_ms"] > 0
    assert fields["service.ready"]["startup_ms"] >= 0
