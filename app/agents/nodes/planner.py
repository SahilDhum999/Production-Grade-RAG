from langsmith import traceable

from app.agents.state import AgentState
from app.config import settings
from app.gateway import invoke_langchain_with_fallback
from app.logging import get_logger

logger = get_logger(__name__)


@traceable(name="Planner Decision")
def planner_node(state: AgentState):
    """
    The Planner determines if a search is needed based on the ENTIRE conversation.
    """
    # Get the conversation history (excluding the latest message)
    history = ""
    for msg in state["messages"][:-1]:
        role = "User" if msg["role"] == "user" else "Assistant"
        history += f"{role}: {msg['content']}\n"

    user_message = state["messages"][-1]["content"] if state["messages"] else ""

    prompt = f"""
    You are an intelligent Assistant Planner.
    Analyze the conversation history and the latest user message.

    CONVERSATION HISTORY:
    {history}

    LATEST MESSAGE:
    "{user_message}"

    Task:
    1. Return 'CONVERSATIONAL' if the latest message is ANY non-technical conversational turn:
       - Greetings, farewells, thanks, or small talk (e.g., "hi", "how are you", "thanks", "ok")
       - User introductions or personal facts/statements (e.g., "my name is Sahil", "I work on Kubernetes")
       - Follow-up or memory questions answerable from CONVERSATION HISTORY above (e.g., "what is my name?")
    2. Return a refined technical search query ONLY if the message asks a technical question (e.g., about Kubernetes, Intel hardware, Networking, or system architecture) that requires retrieving documentation.

    Output ONLY 'CONVERSATIONAL' or the search query (no quotes, no explanation).
    """

    decision = invoke_langchain_with_fallback(
        prompt,
        feature="planner",
        model=settings.GROQ_PLANNER_MODEL,
    ).strip().strip("'\"")
    logger.info(f"Intent identified: {decision}")

    if not decision or decision.upper() == "CONVERSATIONAL":
        return {
            "current_query": "CONVERSATIONAL",
            "status": "Handling conversationally (using memory)...",
            "plan": ["Intent: Conversational/Memory", "Retrieval: Skipped"],
        }

    return {
        "current_query": decision,
        "status": f"Technical research needed. Searching for: {decision}",
        "plan": ["Intent: Technical", f"Search Term: {decision}"],
    }
