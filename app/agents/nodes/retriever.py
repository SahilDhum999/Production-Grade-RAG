from langsmith import traceable

from app.agents.state import AgentState
from app.logging import get_logger
from app.services.retrieval.ranking_service import rerank_documents
from app.services.retrieval.supabase_service import search_enterprise_knowledge

logger = get_logger(__name__)


@traceable(name="Knowledge Retrieval")
def retrieve_node(state: AgentState):
    """
    Performs vector search and semantic reranking for technical queries.
    """
    query = state["current_query"]

    logger.info(f"Searching Supabase for: {query}")
    raw_results = search_enterprise_knowledge(query, limit=15)
    logger.info(f"Retrieved {len(raw_results)} candidates from Vector DB")

    doc_contents = [doc["content"] for doc in raw_results]

    reranked_contents = rerank_documents(query, doc_contents, top_n=5)
    logger.info("Reranking complete. Kept top 5 most relevant chunks.")

    formatted_docs = [f"CONTENT: {doc}" for doc in reranked_contents]

    return {
        "documents": formatted_docs,
        "status": "Found technical context.",
        "plan": state["plan"] + ["Context Retrieved"],
    }
