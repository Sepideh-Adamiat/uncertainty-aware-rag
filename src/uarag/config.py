"""Runtime settings, with defaults that can be overridden by environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    """Settings for the model server, retrieval and caching.

    Each field can be overridden with an environment variable, e.g. ``UARAG_MODEL=gemma3:4b``.
    """

    ollama_url: str = "http://localhost:11434"
    model: str = "qwen3:4b-instruct"
    embed_model: str = "nomic-embed-text"
    num_ctx: int = 4096
    timeout_s: float = 300.0
    chunk_words: int = 250
    overlap_words: int = 50
    top_k: int = 5
    cache_dir: str = "cache"

    @classmethod
    def from_env(cls) -> Settings:
        defaults = cls()
        env = os.environ.get
        return cls(
            ollama_url=env("UARAG_OLLAMA_URL", defaults.ollama_url),
            model=env("UARAG_MODEL", defaults.model),
            embed_model=env("UARAG_EMBED_MODEL", defaults.embed_model),
            num_ctx=int(env("UARAG_NUM_CTX", defaults.num_ctx)),
            timeout_s=float(env("UARAG_TIMEOUT_S", defaults.timeout_s)),
            chunk_words=int(env("UARAG_CHUNK_WORDS", defaults.chunk_words)),
            overlap_words=int(env("UARAG_OVERLAP_WORDS", defaults.overlap_words)),
            top_k=int(env("UARAG_TOP_K", defaults.top_k)),
            cache_dir=env("UARAG_CACHE_DIR", defaults.cache_dir),
        )
