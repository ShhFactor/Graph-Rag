
import hashlib
import re
from pathlib import Path

import pymupdf

from graphrag.ingestion.models import DocumentData, PageData


def calculate_file_hash(file_path: Path) -> str:
    """Generate a stable SHA-256 identifier for a document."""

    sha256 = hashlib.sha256()

    with file_path.open("rb") as file:
        for block in iter(lambda: file.read(65536), b""):
            sha256.update(block)

    return sha256.hexdigest()


def clean_text(text: str) -> str:
    """Normalize extracted PDF text without removing paragraph boundaries."""

    text = text.replace("\x00", "")
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # Remove unnecessary spaces and tabs.
    text = re.sub(r"[ \t]+", " ", text)

    # Limit excessive blank lines.
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def load_pdf(file_path: str) -> DocumentData:
    """Extract text and metadata from a PDF."""

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")

    if not path.is_file():
        raise ValueError("The supplied path is not a file.")

    if path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF documents are supported.")

    document_id = calculate_file_hash(path)

    pages = []

    try:
        with pymupdf.open(path) as pdf:

            metadata = pdf.metadata or {}

            for page_number, page in enumerate(pdf, start=1):

                raw_text = page.get_text("text", sort=True)
                extracted_text = clean_text(raw_text)

                pages.append(
                    PageData(
                        page_number=page_number,
                        text=extracted_text
                    )
                )

            document = DocumentData(
                document_id=document_id,
                filename=path.name,
                title=metadata.get("title") or None,
                author=metadata.get("author") or None,
                total_pages=len(pdf),
                pages=pages
            )

    except Exception as error:
        raise RuntimeError(
            f"Could not extract PDF: {error}"
        ) from error

    return document
