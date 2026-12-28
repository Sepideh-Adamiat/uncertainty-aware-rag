"""Split page text into overlapping chunks that remember which pages they came from."""

from __future__ import annotations

from dataclasses import dataclass

from uarag.ingest.pdf import Page


@dataclass(frozen=True)
class Chunk:
    id: int
    text: str
    page_start: int
    page_end: int

    @property
    def pages_label(self) -> str:
        if self.page_start == self.page_end:
            return f"p. {self.page_start}"
        return f"pp. {self.page_start}-{self.page_end}"


def chunk_pages(pages: list[Page], chunk_words: int = 250, overlap_words: int = 50) -> list[Chunk]:
    """Slide a window of ``chunk_words`` words over the whole document.

    Chunks may cross page boundaries; each chunk records its first and last page.
    Consecutive chunks share ``overlap_words`` words so that a sentence cut at a
    boundary still appears whole in one of them.
    """
    if chunk_words <= 0:
        raise ValueError("chunk_words must be positive")
    if not 0 <= overlap_words < chunk_words:
        raise ValueError("overlap_words must be >= 0 and smaller than chunk_words")

    words: list[str] = []
    word_pages: list[int] = []
    for page in pages:
        page_words = page.text.split()
        words.extend(page_words)
        word_pages.extend([page.number] * len(page_words))

    chunks: list[Chunk] = []
    step = chunk_words - overlap_words
    start = 0
    while start < len(words):
        end = min(start + chunk_words, len(words))
        chunks.append(
            Chunk(
                id=len(chunks),
                text=" ".join(words[start:end]),
                page_start=word_pages[start],
                page_end=word_pages[end - 1],
            )
        )
        if end == len(words):
            break
        start += step
    return chunks
