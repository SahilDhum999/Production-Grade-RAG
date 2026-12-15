import logging

from langsmith import traceable
from tenacity import before_sleep_log, retry, stop_after_attempt, wait_exponential

from app.agents.state import AgentState
from app.gateway import chat_completion_with_fallback, extract_cache_status
from app.logging import get_logger

logger = get_logger(__name__)


@traceable(name="LLM Synthesis")
def generate_node(state: AgentState):
    """
    Synthesizes a response using both Documentation Context AND Conversation History.
    Calls Groq directly with automatic fallback across configured Groq API keys.
    """
    query = state["current_query"]

    recent_history = state["messages"][:-1][-6:]
    history_str = ""
    for msg in recent_history:
        role = "User" if msg["role"] == "user" else "Assistant"
        history_str += f"{role}: {msg['content']}\n"
    if len(history_str) > 2000:
        history_str = history_str[-2000:]

    user_msg = state["messages"][-1]["content"] if state["messages"] else ""

    if query == "CONVERSATIONAL":
        logger.info("Generating conversational response using memory.")
        prompt = f"""
        You are a friendly and helpful Enterprise AI Assistant.
        Answer the user's latest message using the CONVERSATION HISTORY below.

        CONVERSATION HISTORY:
        {history_str}

        LATEST MESSAGE:
        "{user_msg}"
        """
    else:
        logger.info("Generating technical RAG response.")
        max_context_chars = 8000
        full_context = ""

        for doc in state["documents"]:
            remaining = max_context_chars - len(full_context)
            if remaining <= 200:
                logger.warning("Context truncated to fit Groq TPM limits.")
                break
            if len(doc) + 2 <= remaining:
                full_context += doc + "\n\n"
            else:
                full_context += doc[:remaining] + "\n\n"
                logger.warning("Chunk truncated to fit Groq TPM limits.")
                break

        prompt = f"""
        You are an Enterprise Technical AI Assistant.
        Answer the USER QUESTION using ONLY the TECHNICAL CONTEXT provided (and CONVERSATION HISTORY for follow-up context).

        Rules:
        1. Stay strictly grounded in TECHNICAL CONTEXT. Do not add facts or sections that are not supported by the context. If the context does not contain enough information, say so clearly.
        2. Match the exact scope and depth of the USER QUESTION:
           - For a simple or broad question (e.g., "What is X?"), give a concise, focused answer (3-5 sentences) — do NOT dump full architecture diagrams, TL;DRs, or unrelated subtopics unless asked.
           - For a specific or deep question (e.g., "Explain the architecture" or "How does X work?"), give a structured, detailed answer focused strictly on what was asked.

        TECHNICAL CONTEXT:
        {full_context}

        CONVERSATION HISTORY:
        {history_str}

        USER QUESTION:
        "{user_msg}"
        """

    try:
        response = _generate_response(prompt)
        content = response.choices[0].message.content
        cache_status = extract_cache_status(response)
        is_cache_hit = cache_status == "HIT"

        if is_cache_hit:
            logger.info("⚡ Gateway Cache Hit — response served from cache.")
            plan_update = state["plan"] + ["Cache: Hit ⚡"]
            status = "Cache hit — instant response."
        else:
            logger.info("✅ Response synthesised via LLM.")
            plan_update = state["plan"]
            status = "Response generated."

        return {
            "final_answer": content,
            "status": status,
            "plan": plan_update,
            "messages": [{"role": "assistant", "content": content}],
        }

    except Exception as e:
        logger.error(f"LLM Generation failed after retries: {e}")
        raise


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=5),
    reraise=True,
    before_sleep=before_sleep_log(logger, logging.WARNING),
)
def _generate_response(prompt: str):
    """Call Groq with retry and key fallback logic for transient failures."""
    return chat_completion_with_fallback(
        messages=[{"role": "user", "content": prompt}],
    )
