from langsmith import traceable

from app.logging import get_logger

logger = get_logger(__name__)


def _split_long_paragraph(paragraph: str, chunk_size: int) -> list[str]:
    """Split a single paragraph exceeding chunk_size on whitespace boundaries."""
    pieces: list[str] = []
    start = 0
    length = len(paragraph)
    while start < length:
        end = min(start + chunk_size, length)
        if end < length:
            split_at = paragraph.rfind(" ", start, end)
            if split_at > start:
                end = split_at
        piece = paragraph[start:end].strip()
        if piece:
            pieces.append(piece)
        start = end + (1 if end < length and paragraph[end] == " " else 0)
    return pieces


@traceable(
    name="Text Chunking",
    process_inputs=lambda inputs: {"text_length": len(inputs.get("text", "")), "chunk_size": inputs.get("chunk_size")},
    process_outputs=lambda chunks: {"chunk_count": len(chunks)},
)
def chunk_text(text: str, chunk_size: int = 1500) -> list[str]:
    """
    Simple semantic-ish chunker that splits by paragraphs.
    Ensures chunks do not exceed the specified size.
    """
    if not text.strip():
        return []

    raw_paragraphs = text.split("\n\n")
    paragraphs: list[str] = []
    for p in raw_paragraphs:
        if len(p) > chunk_size:
            paragraphs.extend(_split_long_paragraph(p, chunk_size))
        elif p.strip():
            paragraphs.append(p)

    chunks = []
    current_chunk = ""

    for p in paragraphs:
        if len(current_chunk) + len(p) < chunk_size:
            current_chunk += p + "\n\n"
        else:
            if current_chunk.strip():
                chunks.append(current_chunk.strip())
            current_chunk = p + "\n\n"

    if current_chunk.strip():
        chunks.append(current_chunk.strip())

    valid_chunks = [c for c in chunks if c.strip()]
    logger.info(f"✅ Generated {len(valid_chunks)} chunks")
    return valid_chunks
