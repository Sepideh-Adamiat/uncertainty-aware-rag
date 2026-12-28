"""Build (or load from cache) the vector index of one PDF."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from uarag.index.store import VectorStore
from uarag.ingest import chunk_pages, load_pdf
from uarag.llm import OllamaClient

# nomic-embed-text is trained with task prefixes; using them improves retrieval.
_DOC_PREFIX = "search_document: "
_QUERY_PREFIX = "search_query: "


def _uses_prefixes(model: str) -> bool:
    return "nomic" in model


def embed_documents(client: OllamaClient, texts: list[str], batch_size: int = 32) -> np.ndarray:
    model = client.settings.embed_model
    prefix = _DOC_PREFIX if _uses_prefixes(model) else ""
    vectors: list[list[float]] = []
    for i in range(0, len(texts), batch_size):
        vectors.extend(client.embed([prefix + t for t in texts[i : i + batch_size]]))
    return np.asarray(vectors, dtype=np.float32)


def embed_query(client: OllamaClient, question: str) -> list[float]:
    prefix = _QUERY_PREFIX if _uses_prefixes(client.settings.embed_model) else ""
    return client.embed([prefix + question])[0]


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def build_index(
    pdf_path: str | Path, client: OllamaClient, *, rebuild: bool = False
) -> VectorStore:
    """Parse, chunk and embed a PDF; reuse the cached index if nothing changed.

    The cache key covers the file contents, the embedding model and the chunking
    settings, so changing any of them builds a fresh index.
    """
    pdf_path = Path(pdf_path)
    s = client.settings
    model = s.embed_model.replace(":", "_")
    key = f"{_file_hash(pdf_path)}-{model}-{s.chunk_words}-{s.overlap_words}"
    index_path = Path(s.cache_dir) / "indexes" / key

    if not rebuild and VectorStore.exists(index_path):
        return VectorStore.load(index_path)

    pages = load_pdf(pdf_path)
    chunks = chunk_pages(pages, s.chunk_words, s.overlap_words)
    if not chunks:
        raise ValueError(f"No text found in {pdf_path} (is it a scanned PDF?)")
    embeddings = embed_documents(client, [c.text for c in chunks])
    meta = {
        "source": pdf_path.name,
        "pages": len(pages),
        "embed_model": s.embed_model,
        "chunk_words": s.chunk_words,
        "overlap_words": s.overlap_words,
    }
    store = VectorStore(chunks, embeddings, meta)
    store.save(index_path)
    return store
