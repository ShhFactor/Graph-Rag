
import hashlib

from graphrag.ingestion.models import DocumentData, TextChunk


def generate_chunk_id(
    document_id: str,
    page_number: int,
    chunk_index: int
) -> str:
    """Generate a deterministic ID for each chunk."""

    identifier = f"{document_id}:{page_number}:{chunk_index}"

    return hashlib.sha256(
        identifier.encode("utf-8")
    ).hexdigest()


def create_chunks(
    document: DocumentData,
    chunk_size: int = 400,
    overlap: int = 60
) -> list[TextChunk]:

    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "Overlap must be non-negative and smaller than chunk size."
        )

    chunks = []

    for page in document.pages:

        words = page.text.split()

        if not words:
            continue

        start = 0
        chunk_index = 0

        while start < len(words):

            end = min(start + chunk_size, len(words))

            chunk_text = " ".join(words[start:end])

            chunk = TextChunk(
                chunk_id=generate_chunk_id(
                    document.document_id,
                    page.page_number,
                    chunk_index
                ),
                document_id=document.document_id,
                page_number=page.page_number,
                chunk_index=chunk_index,
                text=chunk_text,
                word_count=end - start,
                start_word=start,
                end_word=end
            )

            chunks.append(chunk)

            if end == len(words):
                break

            start = end - overlap
            chunk_index += 1

    return chunks
