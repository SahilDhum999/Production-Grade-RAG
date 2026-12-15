from langsmith import traceable

from app.logging import get_logger

logger = get_logger(__name__)


@traceable(
    name="Text Parsing",
    process_outputs=lambda text: {"chars": len(text or "")},
)
def parse_text(file_path: str):
    """
    Parses plain text files.
    """
    try:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    except Exception as e:
        logger.error(f"❌ Text Parse Failed: {e}")
        raise
