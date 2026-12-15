"""Standalone and startup-time connection health checks for all external services.

Run from the command line:
    source .venv/bin/activate
    python -m app.services.health.connection_checker
"""

from __future__ import annotations

import sys
from typing import Callable

import requests
from psycopg_pool import ConnectionPool
from redis import Redis
from supabase import create_client

from app.config import settings
from app.gateway.client import chat_completion_with_fallback
from app.logging import get_logger

logger = get_logger(__name__)


class ConnectionResult:
    """Result of a single connectivity check."""

    def __init__(self, name: str, healthy: bool, message: str = ""):
        self.name = name
        self.healthy = healthy
        self.message = message

    def to_dict(self) -> dict[str, object]:
        status = "ok" if self.healthy else "unavailable"
        if self.message:
            status = f"{status}: {self.message}"
        return {"status": status, "healthy": self.healthy, "message": self.message}


def _check_neon_postgres() -> ConnectionResult:
    """Verify Neon Postgres is reachable and accepts queries."""
    if not settings.postgres_uri:
        return ConnectionResult("postgres", False, "POSTGRES_URI not set")
    pool = None
    conn = None
    try:
        pool = ConnectionPool(
            conninfo=settings.postgres_uri,
            min_size=1,
            max_size=2,
            open=True,
            timeout=5,
            check=ConnectionPool.check_connection,
        )
        conn = pool.getconn(timeout=5)
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
        return ConnectionResult("postgres", True, "Neon Postgres reachable")
    except Exception as e:
        logger.warning(f"Postgres health check failed: {e}")
        return ConnectionResult("postgres", False, str(e))
    finally:
        if conn is not None and pool is not None:
            try:
                pool.putconn(conn)
            except Exception:
                pass
        if pool is not None:
            try:
                pool.close(timeout=5)
            except Exception:
                pass


def _check_upstash_redis() -> ConnectionResult:
    """Verify Upstash Redis is reachable."""
    try:
        r = Redis.from_url(
            settings.redis_url,
            socket_connect_timeout=5,
            socket_timeout=5,
        )
        r.ping()
        return ConnectionResult("redis", True, "Upstash Redis reachable")
    except Exception as e:
        logger.warning(f"Redis health check failed: {e}")
        return ConnectionResult("redis", False, str(e))


def _check_supabase() -> ConnectionResult:
    """Verify Supabase vector store is reachable."""
    if not settings.SUPABASE_URL or not settings.SUPABASE_SERVICE_KEY:
        return ConnectionResult("supabase", False, "SUPABASE_URL or SUPABASE_SERVICE_KEY not set")
    try:
        client = create_client(settings.SUPABASE_URL, settings.SUPABASE_SERVICE_KEY)
        table = settings.SUPABASE_VECTOR_TABLE
        client.table(table).select("id").limit(1).execute()
        return ConnectionResult("supabase", True, f"Supabase reachable (table: {table})")
    except Exception as e:
        logger.warning(f"Supabase health check failed: {e}")
        return ConnectionResult("supabase", False, str(e))


def _check_groq_llm() -> ConnectionResult:
    """Verify Groq LLM API responds to a minimal completion."""
    try:
        resp = chat_completion_with_fallback(
            messages=[{"role": "user", "content": "Say hello in one word."}],
            max_tokens=100,
            timeout=10,
        )
        if resp.choices and resp.choices[0].message.content is not None:
            via = "Cloudflare BYOK" if settings.CLOUDFLARE_BYOK_ENABLED else "Groq"
            return ConnectionResult("llm_gateway", True, f"{via} reachable ({settings.GROQ_MODEL})")
        raise RuntimeError("empty response")
    except Exception as e:
        logger.warning(f"Groq LLM health check failed: {e}")
        return ConnectionResult("llm_gateway", False, str(e))


def _check_gemini_embeddings() -> ConnectionResult:
    """Verify Gemini Embeddings API accepts a probe request."""
    if not settings.GEMINI_API_KEY:
        return ConnectionResult("embeddings", False, "GEMINI_API_KEY not set")
    try:
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        model = GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-2-preview",
            google_api_key=settings.GEMINI_API_KEY,
        )
        vec = model.embed_query("probe")
        if not vec:
            raise RuntimeError("empty embedding vector")
        return ConnectionResult("embeddings", True, "Gemini Embeddings API reachable")
    except Exception as e:
        logger.warning(f"Gemini Embeddings health check failed: {e}")
        return ConnectionResult("embeddings", False, str(e))


def _check_reranker() -> ConnectionResult:
    """Verify Jina Reranker v3.5 API accepts a probe request."""
    if not settings.JINA_API_KEY:
        return ConnectionResult("jina_reranker", False, "JINA_API_KEY not set")
    try:
        response = requests.post(
            "https://api.jina.ai/v1/rerank",
            headers={
                "Authorization": f"Bearer {settings.JINA_API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "model": settings.JINA_RERANK_MODEL,
                "query": "health check",
                "documents": ["document one", "document two"],
                "top_n": 2,
                "return_documents": True,
            },
            timeout=15,
        )
        response.raise_for_status()
        if "results" not in response.json():
            raise RuntimeError("missing results key")
        return ConnectionResult("jina_reranker", True, f"Jina Reranker ready ({settings.JINA_RERANK_MODEL})")
    except Exception as e:
        logger.warning(f"Jina Reranker health check failed: {e}")
        return ConnectionResult("jina_reranker", False, str(e))


def _check_langsmith() -> ConnectionResult:
    """Verify LangSmith API key is valid and the endpoint is reachable."""
    if not settings.LANGSMITH_API_KEY:
        return ConnectionResult("langsmith", False, "LANGSMITH_API_KEY not set — tracing disabled")
    try:
        response = requests.get(
            f"{settings.LANGSMITH_ENDPOINT}/ok",
            headers={"x-api-key": settings.LANGSMITH_API_KEY},
            timeout=5,
        )
        response.raise_for_status()
        return ConnectionResult("langsmith", True, f"LangSmith reachable (project: {settings.LANGSMITH_PROJECT})")
    except Exception as e:
        logger.warning(f"LangSmith health check failed: {e}")
        return ConnectionResult("langsmith", False, str(e))


# Ordered list of all checks to run during startup and /ready.
_CHECKERS: list[Callable[[], ConnectionResult]] = [
    _check_neon_postgres,
    _check_upstash_redis,
    _check_supabase,
    _check_groq_llm,
    _check_gemini_embeddings,
    _check_reranker,
    _check_langsmith,
]


def check_all_connections() -> dict[str, ConnectionResult]:
    """Run all connection checks and return a map of service name to result."""
    results: dict[str, ConnectionResult] = {}
    for checker in _CHECKERS:
        result = checker()
        results[result.name] = result
    return results


def log_connection_summary(results: dict[str, ConnectionResult]) -> bool:
    """Log a human-readable summary. Returns True if all checks passed."""
    healthy = all(r.healthy for r in results.values())
    for name, result in results.items():
        icon = "✅" if result.healthy else "❌"
        logger.info(f"{icon} {name}: {result.message or result.to_dict()['status']}")
    if healthy:
        logger.info("🟢 All external connections healthy.")
    else:
        logger.warning("🟠 Some external connections are unavailable.")
    return healthy


def _print_cli_report(results: dict[str, ConnectionResult]) -> int:
    """Print a CLI report and return an exit code."""
    healthy = True
    print("\nExternal Connection Health Report")
    print("=" * 50)
    for name, result in results.items():
        status = "OK" if result.healthy else "FAIL"
        print(f"{status:4} {name:20} {result.message}")
        if not result.healthy:
            healthy = False
    print("=" * 50)
    if healthy:
        print("All connections healthy.")
        return 0
    print("One or more connections failed.")
    return 1


if __name__ == "__main__":
    sys.exit(_print_cli_report(check_all_connections()))
