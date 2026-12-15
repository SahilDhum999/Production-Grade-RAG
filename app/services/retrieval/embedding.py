import time

import requests
from langsmith import traceable

from app.config import settings
from app.logging import get_logger

logger = get_logger(__name__)

BATCH_SIZE = 100
_GEMINI_MODEL = "models/gemini-embedding-2-preview"
_GEMINI_DIM = 3072
_RATE_LIMIT_TOKENS = ("429", "rate", "quota", "resource_exhausted")
_COOLDOWN_SECONDS = 60.0
_DIRECT_EMBED_URL = (
    f"https://generativelanguage.googleapis.com/v1beta/{_GEMINI_MODEL}:batchEmbedContents"
)
_cooldown_until: dict[str, float] = {}


def _cloudflare_embed_url() -> str:
    return (
        f"https://gateway.ai.cloudflare.com/v1/{settings.CLOUDFLARE_ACCOUNT_ID}"
        f"/{settings.CLOUDFLARE_GATEWAY_ID}/google-ai-studio/v1beta/{_GEMINI_MODEL}:batchEmbedContents"
    )


def get_embedding_dim() -> int:
    """Return the vector dimension (3072) expected by Supabase pgvector."""
    return _GEMINI_DIM


def _is_rate_limit(exc: Exception) -> bool:
    err = str(exc).lower()
    return any(tok in err for tok in _RATE_LIMIT_TOKENS)


def _post_batch_embed(url: str, headers: dict[str, str], texts: list[str]) -> list[list[float]]:
    payload = {
        "requests": [
            {
                "model": _GEMINI_MODEL,
                "content": {"parts": [{"text": text}]},
            }
            for text in texts
        ]
    }
    response = requests.post(url, headers=headers, json=payload, timeout=60)
    if not response.ok:
        raise RuntimeError(f"HTTP {response.status_code}: {response.text[:300]}")
    embeddings = response.json().get("embeddings") or []
    vectors = [item["values"] for item in embeddings if "values" in item]
    if len(vectors) != len(texts):
        raise RuntimeError(f"Expected {len(texts)} embeddings, got {len(vectors)}")
    return vectors


def _candidate_targets() -> list[tuple[str, str, dict[str, str]]]:
    """
    Build ordered embedding targets:
    1. Cloudflare AI Gateway BYOK ('default' -> 'fallback' alias for google-ai-studio)
    2. Direct Gemini API keys ('GEMINI_API_KEY' -> 'GEMINI_FALLBACK_API_KEY') if configured.
    """
    targets: list[tuple[str, str, dict[str, str]]] = []
    if settings.CLOUDFLARE_BYOK_ENABLED:
        url = _cloudflare_embed_url()
        base_headers = {
            "Content-Type": "application/json",
            "cf-aig-authorization": f"Bearer {settings.CLOUDFLARE_API_TOKEN}",
        }
        targets.append(("Cloudflare BYOK (default)", url, dict(base_headers)))
        targets.append(
            ("Cloudflare BYOK (fallback)", url, {**base_headers, "cf-aig-byok-alias": "fallback"})
        )

    direct_keys: list[str] = []
    if settings.GEMINI_API_KEY:
        direct_keys.append(settings.GEMINI_API_KEY)
    if settings.GEMINI_FALLBACK_API_KEY and settings.GEMINI_FALLBACK_API_KEY not in direct_keys:
        direct_keys.append(settings.GEMINI_FALLBACK_API_KEY)
    for idx, key in enumerate(direct_keys):
        label = "direct primary" if idx == 0 else "direct fallback"
        targets.append(
            (
                label,
                _DIRECT_EMBED_URL,
                {"Content-Type": "application/json", "x-goog-api-key": key},
            )
        )

    if not targets:
        raise ValueError("Neither Cloudflare BYOK nor GEMINI_API_KEY is configured in .env.")
    return targets


def _embed_batch(batch: list[str]) -> list[list[float]]:
    targets = _candidate_targets()
    last_error: Exception | None = None

    for cycle in range(2):
        saw_rate_limit = False
        now = time.monotonic()
        active_targets = [t for t in targets if _cooldown_until.get(t[0], 0.0) <= now] or targets

        for idx, (label, url, headers) in enumerate(active_targets):
            try:
                return _post_batch_embed(url, headers, batch)
            except Exception as exc:
                last_error = exc
                if _is_rate_limit(exc):
                    saw_rate_limit = True
                    _cooldown_until[label] = time.monotonic() + _COOLDOWN_SECONDS
                if idx < len(active_targets) - 1:
                    logger.warning(f"Gemini {label} failed ({exc}); switching to {active_targets[idx + 1][0]}.")
                    continue
        if saw_rate_limit and cycle == 0:
            wait = 30
            logger.warning(f"All Gemini targets hit rate limit; cooling down {wait}s before retry.")
            time.sleep(wait)
            _cooldown_until.clear()
            continue
        break

    assert last_error is not None
    raise last_error


def embed_query(query: str) -> list[float]:
    """Generate a 3072-dim embedding vector for a single search query with key failover."""
    return _embed_batch([query])[0]


@traceable(name="Embed Texts")
def embed_texts(texts: list[str]) -> list[list[float]]:
    """Generate 3072-dim embedding vectors for a list of document chunks."""
    all_embeddings: list[list[float]] = []
    for idx, i in enumerate(range(0, len(texts), BATCH_SIZE)):
        if idx > 0:
            time.sleep(1.0)
        batch = texts[i : i + BATCH_SIZE]
        all_embeddings.extend(_embed_batch(batch))
    return all_embeddings
