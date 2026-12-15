import time

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langsmith import traceable

from app.config import settings
from app.logging import get_logger

logger = get_logger(__name__)

BATCH_SIZE = 50
_GEMINI_MODEL = "models/gemini-embedding-2-preview"
_GEMINI_DIM = 3072

_active_model: GoogleGenerativeAIEmbeddings | None = None


def _init() -> GoogleGenerativeAIEmbeddings:
    """Lazily initialize the Gemini embeddings client (3072-dim)."""
    global _active_model
    if _active_model is not None:
        return _active_model

    if not settings.GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY is not configured in .env.")

    _active_model = GoogleGenerativeAIEmbeddings(
        model=_GEMINI_MODEL,
        google_api_key=settings.GEMINI_API_KEY,
    )
    logger.info(f"Gemini embeddings ready ({_GEMINI_MODEL}, {_GEMINI_DIM}-dim)")
    return _active_model


def get_embedding_dim() -> int:
    """Return the vector dimension (3072) expected by Supabase pgvector."""
    return _GEMINI_DIM


def _embed_batch(batch: list[str]) -> list[list[float]]:
    model = _init()
    for attempt in range(4):
        try:
            return model.embed_documents(batch)
        except Exception as e:
            err = str(e).lower()
            is_rate_limit = any(x in err for x in ("429", "rate", "quota", "resource_exhausted"))
            if is_rate_limit and attempt < 3:
                wait = 2 ** attempt
                logger.warning(
                    f"Gemini rate limit hit - retrying in {wait}s "
                    f"(attempt {attempt + 1}/4)."
                )
                time.sleep(wait)
            else:
                logger.error(f"Gemini embedding failed: {e}")
                raise
    raise RuntimeError("Gemini rate limit persisted after 4 attempts.")


def embed_query(query: str) -> list[float]:
    """Generate a 3072-dim embedding vector for a single search query."""
    return _init().embed_query(query)


@traceable(name="Embed Texts")
def embed_texts(texts: list[str]) -> list[list[float]]:
    """Generate 3072-dim embedding vectors for a list of document chunks."""
    all_embeddings: list[list[float]] = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        all_embeddings.extend(_embed_batch(batch))
    return all_embeddings
