from langsmith import traceable
from nemoguardrails import LLMRails, RailsConfig

from app.config import settings
from app.gateway import get_langchain_llm
from app.guardrails.colang_rules import COLANG_CONTENT, RAIL_INDICATORS, YAML_CONTENT
from app.logging import get_logger

logger = get_logger(__name__)
_rails: LLMRails | None = None


def initialize_rails() -> None:
    """
    Build the NeMo LLMRails singleton at app startup.
    Uses Groq via OpenAI-compatible ChatOpenAI for intent classification at the gate.
    """
    global _rails

    if not settings.CLOUDFLARE_BYOK_ENABLED and not settings.GROQ_API_KEY and not settings.GROQ_FALLBACK_API_KEY:
        logger.warning("⚠️ No Cloudflare BYOK or GROQ_API_KEY set — NeMo Guardrails disabled.")
        _rails = None
        return

    guard_llm = get_langchain_llm(
        feature="guardrails",
        model=settings.GROQ_GUARDRAILS_MODEL,
        max_tokens=256,
    )

    config = RailsConfig.from_content(colang_content=COLANG_CONTENT, yaml_content=YAML_CONTENT)

    _rails = LLMRails(config, llm=guard_llm)
    try:
        # Preload NeMo Guardrails' internal fastembed ONNX model at startup so the
        # first live chat request doesn't spend ~16s downloading it from Hugging Face.
        from fastembed import TextEmbedding

        list(TextEmbedding("sentence-transformers/all-MiniLM-L6-v2").embed(["warmup"]))
    except Exception as exc:
        logger.warning(f"NeMo Guardrails embedding warmup skipped ({exc}).")
    mode = "Cloudflare BYOK" if settings.CLOUDFLARE_BYOK_ENABLED else "Groq"
    logger.info(f"🛡️ NeMo Guardrails initialised ({settings.GROQ_GUARDRAILS_MODEL} via {mode}).")


@traceable(name="Guardrails Check")
def guard(message: str) -> tuple[bool, str | None]:
    """
    Run a user message through the NeMo rails gate.

    Returns:
        (True,  rail_response) — a rail fired; return this response immediately,
                                skip the RAG pipeline entirely.
        (False, None)          — message is clean; proceed to LangGraph.
    """
    if _rails is None:
        logger.warning("⚠️ Guardrails not initialised — skipping gate.")
        return False, None

    try:
        result = _rails.generate(messages=[{"role": "user", "content": message}])
    except Exception as exc:
        if settings.CLOUDFLARE_BYOK_ENABLED or (
            settings.GROQ_FALLBACK_API_KEY and settings.GROQ_FALLBACK_API_KEY != settings.GROQ_API_KEY
        ):
            logger.warning(f"Primary guardrails call failed ({exc}); retrying with fallback.")
            fallback_llm = get_langchain_llm(
                feature="guardrails",
                model=settings.GROQ_GUARDRAILS_MODEL,
                use_fallback=True,
                max_tokens=256,
            )
            cfg = RailsConfig.from_content(colang_content=COLANG_CONTENT, yaml_content=YAML_CONTENT)
            result = LLMRails(cfg, llm=fallback_llm).generate(messages=[{"role": "user", "content": message}])
        else:
            raise

    # NeMo returns {'role': 'assistant', 'content': '...'} — extract text
    content = result.get("content", "") if isinstance(result, dict) else str(result)

    fired = any(indicator in content for indicator in RAIL_INDICATORS)

    if fired:
        logger.info(f"🛡️ Guardrails fired | query='{message[:80]}'")
        return True, content

    logger.info("✅ Guardrails passed.")
    return False, None
