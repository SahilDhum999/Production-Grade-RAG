"""Redis-backed exact/normalized response cache for technical RAG queries."""

import hashlib
import json
import re

from redis import Redis

from app.config import settings
from app.logging import get_logger

logger = get_logger(__name__)

_CACHE_PREFIX = "rag:query_cache:v1:"
_redis_client: Redis | None = None
_redis_unavailable = False


def _get_redis() -> Redis | None:
    """Return a lazy Redis client if REDIS_URL is configured and reachable."""
    global _redis_client, _redis_unavailable
    if _redis_unavailable or not settings.redis_url:
        return None
    if _redis_client is None:
        try:
            client = Redis.from_url(
                settings.redis_url,
                decode_responses=True,
                socket_connect_timeout=3,
                socket_timeout=3,
            )
            client.ping()
            _redis_client = client
        except Exception as exc:
            logger.warning(f"Redis query cache unavailable ({exc}); caching disabled.")
            _redis_unavailable = True
            return None
    return _redis_client


def _make_cache_key(query: str) -> str:
    """Normalize whitespace and casing so trivial formatting differences still hit cache."""
    normalized = re.sub(r"\s+", " ", query.strip().lower())
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    return f"{_CACHE_PREFIX}{digest}"


def get_cached_response(query: str) -> dict | None:
    """Fetch a cached technical RAG response from Redis, or return None on miss/error."""
    client = _get_redis()
    if client is None:
        return None
    try:
        raw = client.get(_make_cache_key(query))
        if not raw:
            return None
        return json.loads(raw)
    except Exception as exc:
        logger.warning(f"Redis cache read failed ({exc}).")
        return None


def set_cached_response(query: str, payload: dict) -> None:
    """Store a technical RAG response in Redis (permanent when CACHE_TTL_SECONDS <= 0)."""
    client = _get_redis()
    if client is None:
        return
    # Only cache technical RAG answers that retrieved documentation sources;
    # conversational/memory replies depend on session state and must not be shared.
    if not payload.get("sources") or not payload.get("answer"):
        return
    try:
        key = _make_cache_key(query)
        serialized = json.dumps(
            {
                "answer": payload["answer"],
                "thought_process": payload.get("thought_process", []),
                "sources": payload["sources"],
            }
        )
        if settings.CACHE_TTL_SECONDS > 0:
            client.setex(key, settings.CACHE_TTL_SECONDS, serialized)
        else:
            client.set(key, serialized)
    except Exception as exc:
        logger.warning(f"Redis cache write failed ({exc}).")


def clear_query_cache() -> int:
    """Delete all cached RAG query responses from Redis (leaves rate-limit keys untouched)."""
    client = _get_redis()
    if client is None:
        return 0
    try:
        keys = list(client.scan_iter(match=f"{_CACHE_PREFIX}*"))
        if not keys:
            return 0
        deleted = client.delete(*keys)
        logger.info(f"Cleared {deleted} cached RAG query entries from Redis.")
        return int(deleted)
    except Exception as exc:
        logger.warning(f"Failed to clear Redis query cache ({exc}).")
        return 0
