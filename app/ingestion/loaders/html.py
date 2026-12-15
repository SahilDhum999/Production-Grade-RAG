from bs4 import BeautifulSoup
from langsmith import traceable

from app.logging import get_logger

logger = get_logger(__name__)


@traceable(
    name="HTML Parsing",
    process_outputs=lambda text: {"chars": len(text or "")},
)
def parse_html(file_path: str):
    """
    Parses HTML content using BeautifulSoup.
    Cleans scripts, styles, and extracts readable text for RAG.
    """
    try:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()

        soup = BeautifulSoup(content, "html.parser")

        # 1. Remove Junk (Scripts, Styles, Metadata)
        for script in soup(["script", "style", "meta", "noscript"]):
            script.decompose()

        # 2. Extract Text
        text = soup.get_text(separator="\n")

        # 3. Clean Whitespace (Collapse multiple newlines)
        lines = (line.strip() for line in text.splitlines())
        chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
        text_clean = "\n".join(chunk for chunk in chunks if chunk)

        return text_clean
    except Exception as e:
        logger.error(f"❌ HTML Parse Failed: {e}")
        raise
