"""Request-context logging and LangSmith observability setup."""

import logging
import os
from contextvars import ContextVar

from app.config import settings

_request_id: ContextVar[str | None] = ContextVar("request_id", default=None)


class _RequestIdFilter(logging.Filter):
    """Attach the active request_id to log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = _request_id.get() or "-"
        return True


def _configure_root_logging() -> None:
    root = logging.getLogger("app")
    if root.handlers:
        return
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s [%(request_id)s] %(name)s: %(message)s")
    )
    handler.addFilter(_RequestIdFilter())
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    root.propagate = False


def get_logger(name: str) -> logging.Logger:
    """Return a configured logger namespaced under 'app'."""
    _configure_root_logging()
    return logging.getLogger(name if name.startswith("app") else f"app.{name}")


def configure_langsmith() -> bool:
    """Enable LangSmith tracing environment variables when LANGSMITH_API_KEY is set."""
    if not settings.LANGSMITH_API_KEY:
        return False
    os.environ.setdefault("LANGSMITH_TRACING", settings.LANGSMITH_TRACING or "true")
    os.environ.setdefault("LANGSMITH_API_KEY", settings.LANGSMITH_API_KEY)
    os.environ.setdefault("LANGSMITH_ENDPOINT", settings.LANGSMITH_ENDPOINT)
    os.environ.setdefault("LANGSMITH_PROJECT", settings.LANGSMITH_PROJECT)
    return True


def set_request_id(request_id: str | None) -> None:
    """Set the current request id for logging/tracing correlation."""
    _request_id.set(request_id)

