"""An in-memory vector store with cosine-similarity search.

One paper has tens of chunks, so exact search with numpy is instant and needs no
database server. The interface is small enough to swap in a vector database later
for multi-paper search.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from uarag.ingest.chunk import Chunk


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float  # cosine similarity in [-1, 1]


class VectorStore:
    def __init__(self, chunks: list[Chunk], embeddings: np.ndarray, meta: dict | None = None):
        embeddings = np.asarray(embeddings, dtype=np.float32)
        if embeddings.ndim != 2 or len(chunks) != embeddings.shape[0]:
            raise ValueError("need one embedding row per chunk")
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        self.chunks = chunks
        self.embeddings = embeddings / np.where(norms == 0, 1, norms)
        self.meta = meta or {}

    def __len__(self) -> int:
        return len(self.chunks)

    def search(self, query_embedding: list[float] | np.ndarray, k: int = 5) -> list[Hit]:
        """Return the ``k`` chunks most similar to the query, best first."""
        q = np.asarray(query_embedding, dtype=np.float32)
        q = q / (np.linalg.norm(q) or 1.0)
        scores = self.embeddings @ q
        top = np.argsort(-scores)[: min(k, len(self.chunks))]
        return [Hit(chunk=self.chunks[i], score=float(scores[i])) for i in top]

    def save(self, path: str | Path) -> None:
        """Save as ``<path>.npz`` (vectors) and ``<path>.json`` (chunks and metadata)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path.with_suffix(".npz"), embeddings=self.embeddings)
        doc = {"meta": self.meta, "chunks": [asdict(c) for c in self.chunks]}
        path.with_suffix(".json").write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> VectorStore:
        path = Path(path)
        embeddings = np.load(path.with_suffix(".npz"))["embeddings"]
        doc = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        chunks = [Chunk(**c) for c in doc["chunks"]]
        return cls(chunks, embeddings, doc["meta"])

    @staticmethod
    def exists(path: str | Path) -> bool:
        path = Path(path)
        return path.with_suffix(".npz").exists() and path.with_suffix(".json").exists()
