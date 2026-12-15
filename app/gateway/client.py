from langchain_openai import ChatOpenAI
from openai import OpenAI

from app.config import settings
from app.logging import get_logger

logger = get_logger(__name__)


def _groq_keys() -> list[str]:
    """Return configured direct Groq API keys in priority order."""
    keys: list[str] = []
    if settings.GROQ_API_KEY:
        keys.append(settings.GROQ_API_KEY)
    if settings.GROQ_FALLBACK_API_KEY and settings.GROQ_FALLBACK_API_KEY not in keys:
        keys.append(settings.GROQ_FALLBACK_API_KEY)
    return keys


def _is_cloudflare_byok() -> bool:
    """Return True when Cloudflare AI Gateway BYOK credentials are configured."""
    return bool(
        settings.CLOUDFLARE_BYOK_ENABLED
        and settings.CLOUDFLARE_API_TOKEN
        and settings.CLOUDFLARE_ACCOUNT_ID
        and settings.CLOUDFLARE_GATEWAY_ID
    )


def _gateway_headers(byok_alias: str | None = None) -> dict[str, str]:
    """Return Cloudflare AI Gateway auth + optional BYOK alias headers."""
    if not _is_cloudflare_byok():
        return {}
    headers = {"cf-aig-authorization": f"Bearer {settings.CLOUDFLARE_API_TOKEN}"}
    if byok_alias and byok_alias != "default":
        headers["cf-aig-byok-alias"] = byok_alias
    return headers


def _resolve_model_name(model: str | None = None) -> str:
    """Prefix model with 'groq/' when routing through Cloudflare's /compat endpoint."""
    target = model or settings.GROQ_MODEL
    if _is_cloudflare_byok() and not target.startswith("groq/"):
        return f"groq/{target}"
    return target


def _resolve_auth(api_key: str | None = None, use_fallback: bool = False) -> tuple[str, dict[str, str] | None]:
    """Resolve API key and gateway headers for Cloudflare BYOK or direct Groq."""
    if _is_cloudflare_byok():
        alias = "fallback" if use_fallback else None
        return settings.CLOUDFLARE_API_TOKEN, _gateway_headers(alias)

    keys = _groq_keys()
    if api_key:
        key = api_key
    elif use_fallback and len(keys) > 1:
        key = keys[1]
    elif keys:
        key = keys[0]
    else:
        raise ValueError("Neither Cloudflare BYOK nor GROQ_API_KEY is configured in .env.")
    return key, None


def get_openai_client(api_key: str | None = None, use_fallback: bool = False) -> OpenAI:
    """Return a synchronous OpenAI-compatible client (Cloudflare BYOK or direct Groq)."""
    key, headers = _resolve_auth(api_key=api_key, use_fallback=use_fallback)
    return OpenAI(
        api_key=key,
        base_url=settings.GROQ_BASE_URL,
        default_headers=headers,
    )


def get_langchain_llm(
    feature: str = "rag",
    api_key: str | None = None,
    model: str | None = None,
    use_fallback: bool = False,
    max_tokens: int | None = None,
) -> ChatOpenAI:
    """Return a ChatOpenAI instance for LangChain/LangGraph/NeMo Guardrails."""
    key, headers = _resolve_auth(api_key=api_key, use_fallback=use_fallback)
    kwargs = {}
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    return ChatOpenAI(
        api_key=key,
        base_url=settings.GROQ_BASE_URL,
        model=_resolve_model_name(model),
        default_headers=headers,
        **kwargs,
    )


def chat_completion_with_fallback(
    messages: list[dict[str, str]],
    model: str | None = None,
    **kwargs,
):
    """
    Call Groq chat completions via Cloudflare BYOK (default -> fallback alias)
    or direct Groq keys (GROQ_API_KEY -> GROQ_FALLBACK_API_KEY).
    """
    target_model = _resolve_model_name(model)
    attempts = [False, True] if (_is_cloudflare_byok() or len(_groq_keys()) > 1) else [False]
    last_error: Exception | None = None

    for idx, use_fallback in enumerate(attempts):
        try:
            client = get_openai_client(use_fallback=use_fallback)
            return client.chat.completions.create(
                model=target_model,
                messages=messages,
                **kwargs,
            )
        except Exception as exc:
            last_error = exc
            if idx < len(attempts) - 1:
                logger.warning(f"Primary Groq call failed ({exc}); retrying with fallback.")

    assert last_error is not None
    raise last_error


def invoke_langchain_with_fallback(prompt: str, feature: str = "rag", model: str | None = None) -> str:
    """Invoke ChatOpenAI with automatic fallback to secondary alias/key."""
    attempts = [False, True] if (_is_cloudflare_byok() or len(_groq_keys()) > 1) else [False]
    last_error: Exception | None = None

    for idx, use_fallback in enumerate(attempts):
        try:
            llm = get_langchain_llm(feature=feature, model=model, use_fallback=use_fallback)
            return llm.invoke(prompt).content.strip()
        except Exception as exc:
            last_error = exc
            if idx < len(attempts) - 1:
                logger.warning(f"Primary Groq LangChain call failed ({exc}); retrying with fallback.")

    assert last_error is not None
    raise last_error


def extract_cache_status(response) -> str:
    """Extract Cloudflare AI Gateway cache header if present on raw HTTP response; defaults to 'MISS'."""
    for attr in ("_raw_response", "_response", "_http_response", "headers"):
        raw = getattr(response, attr, None)
        if raw is not None:
            headers = getattr(raw, "headers", None)
            if headers is not None:
                status = headers.get("cf-aig-cache-status", "")
                if status:
                    return status.upper()
    return "MISS"

