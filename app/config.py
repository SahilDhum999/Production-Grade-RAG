import os

from dotenv import load_dotenv

load_dotenv()


class Settings:
    """Application configuration loaded from environment variables."""

    # LLM Providers (Groq primary/fallback + Gemini) & Cloudflare AI Gateway (BYOK)
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
    GEMINI_FALLBACK_API_KEY = os.getenv("GEMINI_FALLBACK_API_KEY")
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    GROQ_FALLBACK_API_KEY = os.getenv("GROQ_FALLBACK_API_KEY")
    GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
    GROQ_PLANNER_MODEL = os.getenv("GROQ_PLANNER_MODEL", "openai/gpt-oss-20b")
    GROQ_GUARDRAILS_MODEL = os.getenv("GROQ_GUARDRAILS_MODEL", "qwen/qwen3.8-27b")
    CLOUDFLARE_ACCOUNT_ID = os.getenv("CLOUDFLARE_ACCOUNT_ID")
    CLOUDFLARE_GATEWAY_ID = os.getenv("CLOUDFLARE_GATEWAY_ID")
    CLOUDFLARE_API_TOKEN = os.getenv("CLOUDFLARE_API_TOKEN")
    CLOUDFLARE_BYOK_ENABLED = bool(
        CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_GATEWAY_ID and CLOUDFLARE_API_TOKEN
    )
    GROQ_BASE_URL = os.getenv("GROQ_BASE_URL") or (
        f"https://gateway.ai.cloudflare.com/v1/{CLOUDFLARE_ACCOUNT_ID}/{CLOUDFLARE_GATEWAY_ID}/compat"
        if CLOUDFLARE_BYOK_ENABLED
        else "https://api.groq.com/openai/v1"
    )

    # Vector DB (Supabase pgvector)
    SUPABASE_URL = os.getenv("SUPABASE_URL")
    SUPABASE_SERVICE_KEY = os.getenv("SUPABASE_SERVICE_KEY")
    SUPABASE_VECTOR_TABLE = os.getenv("SUPABASE_VECTOR_TABLE", "document_chunks")

    # Reranker (Jina Reranker v3.5 API)
    JINA_API_KEY = os.getenv("JINA_API_KEY")
    JINA_RERANK_MODEL = os.getenv("JINA_RERANK_MODEL", "jina-reranker-v3.5")

    # Observability (LangSmith)
    LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY")
    LANGSMITH_ENDPOINT = os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")
    LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT", "production-grade-rag")
    LANGSMITH_TRACING = os.getenv("LANGSMITH_TRACING", "true" if LANGSMITH_API_KEY else "false")

    # API Security, Rate Limiting & Persistence
    API_KEY = os.getenv("RAG_API_KEY") or os.getenv("API_KEY")
    RATE_LIMIT_PER_MINUTE = int(os.getenv("RATE_LIMIT_PER_MINUTE", "20"))
    CACHE_TTL_SECONDS = int(os.getenv("CACHE_TTL_SECONDS", "86400"))  # 24 hours default (0 = permanent)
    STRICT_STARTUP = os.getenv("STRICT_STARTUP", "false").lower() in ("1", "true", "yes")
    redis_url = os.getenv("REDIS_URL") or os.getenv("UPSTASH_REDIS_URL") or ""
    postgres_uri = os.getenv("POSTGRES_URI") or os.getenv("DATABASE_URL") or ""


settings = Settings()
