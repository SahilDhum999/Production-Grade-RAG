import logging

from langsmith import traceable
from supabase import Client, create_client
from tenacity import before_sleep_log, retry, stop_after_attempt, wait_exponential

from app.config import settings
from app.logging import get_logger
from app.services.retrieval.embedding import embed_query

logger = get_logger(__name__)

supabase: Client = create_client(
    settings.SUPABASE_URL,
    settings.SUPABASE_SERVICE_KEY,
)


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=5),
    reraise=True,
    before_sleep=before_sleep_log(logger, logging.WARNING),
)
def _search_enterprise_knowledge(query: str, limit: int = 8, source_type: str | None = None):
    """Internal search against Supabase pgvector via RPC with retry logic."""
    query_vector = embed_query(query)

    response = supabase.rpc(
        "match_document_chunks",
        {
            "query_embedding": query_vector,
            "match_count": limit,
            "filter_source_type": source_type,
        },
    ).execute()

    rows = response.data or []
    results = []
    for row in rows:
        metadata = row.get("metadata") or {}
        source = (
            metadata.get("source")
            or metadata.get("filename")
            or metadata.get("file_name")
            or "Unknown"
        )
        results.append(
            {
                "content": row.get("content", ""),
                "source": source,
                "score": float(row.get("similarity", 0.0)),
            }
        )

    return results


@traceable(name="Supabase Vector Search")
def search_enterprise_knowledge(query: str, limit: int = 8, source_type: str | None = None):
    """
    Performs semantic similarity search in Supabase pgvector.
    Retries transient failures and degrades to an empty list on persistent failure.
    """
    try:
        return _search_enterprise_knowledge(query, limit=limit, source_type=source_type)
    except Exception as e:
        logger.error(f"❌ Supabase Search Failed after retries: {e}")
        return []
