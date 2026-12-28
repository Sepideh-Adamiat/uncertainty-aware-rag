"""Read a PDF into clean per-page text, keeping page numbers for citations."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pymupdf


@dataclass(frozen=True)
class Page:
    number: int  # 1-based, as printed in citations
    text: str


def load_pdf(path: str | Path) -> list[Page]:
    """Extract and clean the text of every page of a PDF."""
    with pymupdf.open(path) as doc:
        raw_pages = [page.get_text() for page in doc]
    return clean_pages(raw_pages)


_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")
_PAGE_NUMBER = re.compile(r"^\s*\d{1,4}\s*$")


def _repeated_lines(raw_pages: list[str], min_share: float = 0.25) -> set[str]:
    """Short lines that occur on many pages: running headers and footers."""
    if len(raw_pages) < 3:
        return set()
    counts: Counter[str] = Counter()
    for text in raw_pages:
        counts.update({line.strip() for line in text.splitlines() if 0 < len(line.strip()) < 80})
    threshold = max(3, min_share * len(raw_pages))
    return {line for line, n in counts.items() if n >= threshold}


_REFERENCES_HEADING = re.compile(r"^\s*(\d+\.?\s*)?(references|bibliography)\s*$", re.IGNORECASE)


def _references_start(raw_pages: list[str]) -> tuple[int, int] | None:
    """(page index, line index) of the last 'References' heading in the second half."""
    for page_idx in range(len(raw_pages) - 1, len(raw_pages) // 2 - 1, -1):
        lines = raw_pages[page_idx].splitlines()
        for line_idx in range(len(lines) - 1, -1, -1):
            if _REFERENCES_HEADING.match(lines[line_idx]):
                return page_idx, line_idx
    return None


def clean_pages(raw_pages: list[str], drop_references: bool = True) -> list[Page]:
    """Remove headers, footers and page numbers, rejoin hyphenated words, normalise spaces.

    With ``drop_references`` the reference list is removed: it is full of other authors'
    names and titles, which crowd out the paper's own text in retrieval.
    """
    refs = _references_start(raw_pages) if drop_references else None
    repeated = _repeated_lines(raw_pages)
    pages = []
    for idx, text in enumerate(raw_pages):
        if refs is not None:
            if idx > refs[0]:
                break
            if idx == refs[0]:
                text = "\n".join(text.splitlines()[: refs[1]])
        text = _HYPHEN_BREAK.sub(r"\1\2", text)
        lines = [
            line
            for line in text.splitlines()
            if line.strip() not in repeated and not _PAGE_NUMBER.match(line)
        ]
        cleaned = re.sub(r"\s+", " ", " ".join(lines)).strip()
        pages.append(Page(number=idx + 1, text=cleaned))
    return pages
