import time

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langsmith import traceable

from app.config import settings
from app.logging import get_logger

logger = get_logger(__name__)

BATCH_SIZE = 100
_GEMINI_MODEL = "models/gemini-embedding-2-preview"
_GEMINI_DIM = 3072
_RATE_LIMIT_TOKENS = ("429", "rate", "quota", "resource_exhausted")

_clients: dict[str, GoogleGenerativeAIEmbeddings] = {}


def _gemini_keys() -> list[str]:
    """Return configured Gemini API keys in priority order (primary -> fallback)."""
    keys: list[str] = []
    if settings.GEMINI_API_KEY:
        keys.append(settings.GEMINI_API_KEY)
    if settings.GEMINI_FALLBACK_API_KEY and settings.GEMINI_FALLBACK_API_KEY not in keys:
        keys.append(settings.GEMINI_FALLBACK_API_KEY)
    if not keys:
        raise ValueError("GEMINI_API_KEY is not configured in .env.")
    return keys


def _get_client(api_key: str) -> GoogleGenerativeAIEmbeddings:
    """Return a cached Gemini embeddings client for the given API key."""
    if api_key not in _clients:
        _clients[api_key] = GoogleGenerativeAIEmbeddings(
            model=_GEMINI_MODEL,
            google_api_key=api_key,
        )
    return _clients[api_key]


def get_embedding_dim() -> int:
    """Return the vector dimension (3072) expected by Supabase pgvector."""
    return _GEMINI_DIM


def _is_rate_limit(exc: Exception) -> bool:
    err = str(exc).lower()
    return any(tok in err for tok in _RATE_LIMIT_TOKENS)


def _call_with_key_failover(fn):
    """
    Execute a Gemini embedding call across all configured keys (primary -> fallback).
    If all keys hit rate limits, wait for the per-minute cooldown and retry once more.
    """
    keys = _gemini_keys()
    last_error: Exception | None = None

    for cycle in range(2):
        for idx, key in enumerate(keys):
            client = _get_client(key)
            try:
                return fn(client)
            except Exception as exc:
                last_error = exc
                if _is_rate_limit(exc):
                    label = "primary" if idx == 0 else "fallback"
                    if idx < len(keys) - 1:
                        logger.warning(f"Gemini {label} key hit rate limit ({exc}); switching to fallback key.")
                        continue
                    if cycle == 0:
                        wait = 30
                        logger.warning(f"All Gemini keys hit rate limit; cooling down {wait}s before retry.")
                        time.sleep(wait)
                        break
                else:
                    if idx < len(keys) - 1:
                        logger.warning(f"Gemini primary key failed ({exc}); retrying with fallback key.")
                        continue
                raise

    assert last_error is not None
    raise last_error


def _embed_batch(batch: list[str]) -> list[list[float]]:
    return _call_with_key_failover(lambda client: client.embed_documents(batch))


def embed_query(query: str) -> list[float]:
    """Generate a 3072-dim embedding vector for a single search query with key failover."""
    return _call_with_key_failover(lambda client: client.embed_query(query))


@traceable(name="Embed Texts")
def embed_texts(texts: list[str]) -> list[list[float]]:
    """Generate 3072-dim embedding vectors for a list of document chunks."""
    all_embeddings: list[list[float]] = []
    total = len(texts)
    for idx, i in enumerate(range(0, total, BATCH_SIZE)):
        if idx > 0:
            time.sleep(1.0)
        batch = texts[i : i + BATCH_SIZE]
        all_embeddings.extend(_embed_batch(batch))
    return all_embeddings
