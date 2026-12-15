
import pytest

from graphrag.ingestion.models import DocumentData, PageData
from graphrag.ingestion.chunker import create_chunks


def create_test_document(text):
    """Create a sample document for testing."""

    return DocumentData(
        document_id="test-document",
        filename="test.pdf",
        total_pages=1,
        pages=[
            PageData(
                page_number=1,
                text=text
            )
        ]
    )


def test_chunk_creation():

    document = create_test_document(
        "one two three four five six seven eight"
    )

    chunks = create_chunks(
        document,
        chunk_size=4,
        overlap=1
    )

    assert len(chunks) == 3
    assert chunks[0].text == "one two three four"
    assert chunks[1].text == "four five six seven"
    assert chunks[2].text == "seven eight"


def test_chunk_overlap():

    document = create_test_document(
        "one two three four five six"
    )

    chunks = create_chunks(
        document,
        chunk_size=4,
        overlap=2
    )

    assert chunks[0].text == "one two three four"
    assert chunks[1].text == "three four five six"


def test_empty_document():

    document = create_test_document("")

    chunks = create_chunks(document)

    assert len(chunks) == 0


def test_invalid_chunk_size():

    document = create_test_document("one two three")

    with pytest.raises(ValueError):
        create_chunks(document, chunk_size=0)


def test_invalid_overlap():

    document = create_test_document("one two three")

    with pytest.raises(ValueError):
        create_chunks(
            document,
            chunk_size=4,
            overlap=4
        )


def test_chunk_ids_are_unique():

    document = create_test_document(
        "one two three four five six seven eight"
    )

    chunks = create_chunks(
        document,
        chunk_size=4,
        overlap=1
    )

    chunk_ids = [chunk.chunk_id for chunk in chunks]

    assert len(chunk_ids) == len(set(chunk_ids))
