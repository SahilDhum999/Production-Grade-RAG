from pathlib import Path

from docx import Document
from langsmith import traceable
from pptx import Presentation

from app.logging import get_logger

logger = get_logger(__name__)


def _extract_docx(path: Path) -> str:
    doc = Document(str(path))
    parts: list[str] = [p.text.strip() for p in doc.paragraphs if p.text.strip()]

    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                parts.append(" | ".join(cells))

    return "\n".join(parts)


def _extract_pptx(path: Path) -> str:
    prs = Presentation(str(path))
    parts: list[str] = []

    for slide_idx, slide in enumerate(prs.slides, start=1):
        slide_lines: list[str] = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                text = shape.text_frame.text.strip()
                if text:
                    slide_lines.append(text)
            if shape.has_table:
                for row in shape.table.rows:
                    cells = [c.text.strip() for c in row.cells if c.text.strip()]
                    if cells:
                        slide_lines.append(" | ".join(cells))
        if slide_lines:
            parts.append(f"[Slide {slide_idx}]\n" + "\n".join(slide_lines))

    return "\n\n".join(parts)


@traceable(
    name="Office Document Parsing",
    process_outputs=lambda text: {"chars": len(text or "")},
)
def parse_office(file_path: str) -> str:
    """
    Parses Office documents (.docx, .pptx) locally using python-docx and python-pptx.
    """
    path = Path(file_path)
    try:
        suffix = path.suffix.lower()
        if suffix == ".docx":
            full_text = _extract_docx(path)
        elif suffix == ".pptx":
            full_text = _extract_pptx(path)
        else:
            raise ValueError(f"Unsupported office file extension: {path.suffix}")

        if not full_text.strip():
            logger.warning(f"⚠️ No text extracted from {file_path}")
        else:
            logger.info(f"✅ Successfully parsed {len(full_text)} characters")

        return full_text
    except Exception as e:
        logger.error(f"❌ Office Parse Failed: {e}")
        raise
