
import json
import os
import tempfile

from pathlib import Path

from graphrag.ingestion.models import (
    DocumentData,
    TextChunk
)


def save_processed_document(
    document: DocumentData,
    chunks: list[TextChunk],
    output_dir: str = "data/processed"
) -> Path:

    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)

    output_file = directory / (
        f"{document.document_id[:12]}.json"
    )

    result = {
        "document": document.model_dump(),
        "chunks": [
            chunk.model_dump() for chunk in chunks
        ]
    }

    # Write to a temporary file first, then replace the destination.
    # This prevents partially written JSON files.
    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=directory,
            suffix=".tmp",
            delete=False
        ) as temporary_file:

            json.dump(
                result,
                temporary_file,
                indent=2,
                ensure_ascii=False
            )

            temporary_path = Path(temporary_file.name)

        os.replace(temporary_path, output_file)

    finally:
        if temporary_path and temporary_path.exists():
            temporary_path.unlink()

    return output_file
