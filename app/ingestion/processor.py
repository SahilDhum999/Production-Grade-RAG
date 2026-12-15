import json
import os
import sys
import time
import uuid

from langsmith import traceable
from supabase import Client, create_client

from app.config import settings
from app.ingestion.chunking.splitter import chunk_text
from app.ingestion.loaders.html import parse_html
from app.ingestion.loaders.pdf import parse_pdf
from app.ingestion.loaders.text import parse_text
from app.logging import configure_langsmith, get_logger
from app.services.cache import clear_query_cache
from app.services.retrieval.embedding import BATCH_SIZE, embed_texts, get_embedding_dim

configure_langsmith()
logger = get_logger(__name__)

# Local folder where parsed + chunked JSON metadata is saved
PROCESSED_DATA_DIR = "processed_data"

# Initialize Supabase Client
supabase_client: Client = create_client(
    settings.SUPABASE_URL,
    settings.SUPABASE_SERVICE_KEY,
)
PGVECTOR_TABLE = getattr(settings, "SUPABASE_VECTOR_TABLE", "document_chunks")


def save_processed_locally(data: dict, source_type: str, filename: str) -> str:
    """Save parsed chunk metadata as JSON in processed_data/<source_type>/."""
    folder = os.path.join(PROCESSED_DATA_DIR, source_type)
    os.makedirs(folder, exist_ok=True)
    dest = os.path.join(folder, f"{filename}.json")
    with open(dest, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return dest


def _existing_chunk_ids(chunk_ids: list[str]) -> set[str]:
    """Look up already-indexed chunk IDs in Supabase (sliced to keep PostgREST URLs short)."""
    existing: set[str] = set()
    for i in range(0, len(chunk_ids), 100):
        resp = (
            supabase_client.table(PGVECTOR_TABLE)
            .select("id")
            .in_("id", chunk_ids[i : i + 100])
            .execute()
        )
        for row in resp.data or []:
            if "id" in row:
                existing.add(row["id"])
    return existing


@traceable(name="Processing File")
def process_file(file_path: str, filename: str, source_type: str):
    """Parse → chunk → save locally → embed → index in Supabase pgvector."""
    try:
        # 1. Extract text based on file extension
        ext = filename.lower().rsplit(".", 1)[-1]
        if ext == "pdf":
            full_text = parse_pdf(file_path)
        elif ext in ("html", "htm"):
            full_text = parse_html(file_path)
        elif ext == "txt":
            full_text = parse_text(file_path)
        elif ext in ("docx", "pptx"):
            from app.ingestion.loaders.office import parse_office

            full_text = parse_office(file_path)
        else:
            logger.warning(f"Skipping unsupported file type: {filename}")
            return

        if not full_text or not full_text.strip():
            logger.warning(f"No text extracted from {filename} — skipping.")
            return

        # 2. Chunk text
        chunks = chunk_text(full_text)
        if not chunks:
            return

        # 3. Save processed metadata locally
        processed_data = {
            "filename": filename,
            "source_type": source_type,
            "chunks": chunks,
        }
        local_path = save_processed_locally(processed_data, source_type, filename)
        logger.info(f"Saved processed data → {local_path}")

        # 4. Embed and index in Supabase pgvector incrementally per batch (resumable via deterministic IDs)
        chunk_ids = [
            str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_type}:{filename}:{idx}"))
            for idx in range(len(chunks))
        ]
        existing_ids = _existing_chunk_ids(chunk_ids)

        pending = [
            (cid, chunk)
            for cid, chunk in zip(chunk_ids, chunks)
            if cid not in existing_ids
        ]
        if not pending:
            logger.info(f"All {len(chunks)} chunks from {filename} already indexed — skipping.")
            return

        if existing_ids:
            logger.info(
                f"Resuming {filename}: skipping {len(existing_ids)} already-indexed chunks, "
                f"{len(pending)} remaining."
            )

        total_indexed = 0
        for i in range(0, len(pending), BATCH_SIZE):
            if i > 0:
                time.sleep(1.0)
            batch_pairs = pending[i : i + BATCH_SIZE]
            batch_ids = [cid for cid, _ in batch_pairs]
            chunk_batch = [chunk for _, chunk in batch_pairs]
            embeddings = embed_texts(chunk_batch)
            rows = [
                {
                    "id": cid,
                    "embedding": vector,
                    "content": chunk,
                    "metadata": {
                        "source": filename,
                        "source_type": source_type,
                    },
                }
                for cid, chunk, vector in zip(batch_ids, chunk_batch, embeddings)
            ]
            supabase_client.table(PGVECTOR_TABLE).upsert(rows).execute()
            total_indexed += len(rows)

        logger.info(f"Indexed {total_indexed} rows to Supabase pgvector from {filename}.")

    except Exception as e:
        logger.error(f"Failed to process {filename}: {e}")


@traceable(name="Scanning Directory")
def process_directory(dir_path: str, source_type: str):
    """Process every file in a directory."""
    files = [f for f in os.listdir(dir_path) if os.path.isfile(os.path.join(dir_path, f))]
    logger.info(f"Found {len(files)} files in {dir_path} (source_type={source_type}).")
    for filename in files:
        process_file(os.path.join(dir_path, filename), filename, source_type)


@traceable(name="Universal Ingestion")
def run_universal_ingestion(base_dir: str, explicit_source_type: str = None, wipe: bool = False):
    """
    Scan base_dir, map sub-folders to source types, and ingest all documents.
    Pass --wipe to clear existing rows in the Supabase pgvector table before ingestion.
    """
    # Wipe existing rows if requested
    if wipe:
        supabase_client.table(PGVECTOR_TABLE).delete().neq("id", "00000000-0000-0000-0000-000000000000").execute()
        logger.info(f"Cleared rows in Supabase table '{PGVECTOR_TABLE}'.")

    # Resolve embedding dimension at runtime after embedding model probe
    dim = get_embedding_dim()
    logger.info(f"Using Supabase pgvector table '{PGVECTOR_TABLE}' (expected {dim}-dim).")

    # Route to sub-folders or treat the whole dir as one source
    subdirs = [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]

    if not subdirs:
        if explicit_source_type:
            source_type = explicit_source_type
        else:
            base_name = os.path.basename(os.path.normpath(base_dir)).lower()
            source_type = "true" if "true" in base_name else "noisy" if "noisy" in base_name else "general"
        logger.info(f"No sub-folders found — processing '{base_dir}' as '{source_type}'.")
        process_directory(base_dir, source_type)
    else:
        for subdir in subdirs:
            source_type = "true" if "true" in subdir.lower() else "noisy" if "noisy" in subdir.lower() else subdir
            process_directory(os.path.join(base_dir, subdir), source_type)

    # Invalidate cached RAG answers so queries reflect newly ingested documents.
    clear_query_cache()


if __name__ == "__main__":
    # Usage:
    #   python -m app.ingestion.processor DATA --wipe
    #   python -m app.ingestion.processor DATA/true_data true
    wipe_requested = "--wipe" in sys.argv
    clean_args = [a for a in sys.argv if a != "--wipe"]

    target_dir = clean_args[1] if len(clean_args) > 1 else "DATA"
    explicit_type = clean_args[2] if len(clean_args) > 2 else None

    if not os.path.exists(target_dir):
        print(f"Error: path '{target_dir}' does not exist.")
        sys.exit(1)

    run_universal_ingestion(target_dir, explicit_source_type=explicit_type, wipe=wipe_requested)
    logger.info("Ingestion job completed.")
