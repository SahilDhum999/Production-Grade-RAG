import logging
import time

import requests
from langsmith import traceable
from tenacity import before_sleep_log, retry, stop_after_attempt, wait_exponential

from app.config import settings
from app.logging import get_logger

logger = get_logger(__name__)
_JINA_RERANK_URL = "https://api.jina.ai/v1/rerank"


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=5),
    reraise=True,
    before_sleep=before_sleep_log(logger, logging.WARNING),
)
def _rerank_with_jina(query: str, documents: list[str], top_n: int) -> list[str]:
    """Score and reorder documents via Jina Reranker API (jina-reranker-v3.5)."""
    response = requests.post(
        _JINA_RERANK_URL,
        headers={
            "Authorization": f"Bearer {settings.JINA_API_KEY}",
            "Content-Type": "application/json",
        },
        json={
            "model": settings.JINA_RERANK_MODEL,
            "query": query,
            "documents": documents,
            "top_n": top_n,
            "return_documents": True,
        },
        timeout=60,
    )
    response.raise_for_status()
    payload = response.json()

    reranked_docs: list[str] = []
    for res in payload.get("results", [])[:top_n]:
        doc_val = res.get("document")
        doc_text = doc_val.get("text") if isinstance(doc_val, dict) else doc_val
        if doc_text is None:
            index = res.get("index")
            if index is not None and 0 <= index < len(documents):
                doc_text = documents[index]
        if doc_text is not None:
            reranked_docs.append(doc_text)

    return reranked_docs


@traceable(name="Jina Reranker")
def rerank_documents(query: str, documents: list[str], top_n: int = 5) -> list[str]:
    """
    Rerank documents using Jina Reranker v3.5 API.
    Falls back to the original Supabase retrieval order if JINA_API_KEY is missing
    or if the API call fails after retries.
    """
    if not documents:
        return []

    if not settings.JINA_API_KEY:
        logger.warning("⚠️ JINA_API_KEY not set — skipping reranking.")
        return documents[:top_n]

    start_time = time.time()
    logger.info(
        f"📡 [Reranker] Scoring {len(documents)} docs via Jina API ({settings.JINA_RERANK_MODEL})..."
    )

    try:
        reranked_docs = _rerank_with_jina(query, documents, top_n)
        duration = time.time() - start_time
        logger.info(f"✅ [Reranker] Jina ({settings.JINA_RERANK_MODEL}) done in {duration:.2f}s.")
        return reranked_docs
    except Exception as e:
        logger.error(f"❌ [Reranker] Jina reranking failed after retries: {e}")
        return documents[:top_n]


