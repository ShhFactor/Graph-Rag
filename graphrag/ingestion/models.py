
from pydantic import BaseModel, Field
from typing import Optional


class PageData(BaseModel):
    page_number: int
    text: str


class DocumentData(BaseModel):
    document_id: str
    filename: str
    title: Optional[str] = None
    author: Optional[str] = None
    total_pages: int
    pages: list[PageData]


class TextChunk(BaseModel):
    chunk_id: str
    document_id: str
    page_number: int
    chunk_index: int
    text: str
    word_count: int
    start_word: int
    end_word: int
