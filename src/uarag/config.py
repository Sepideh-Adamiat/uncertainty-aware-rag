"""Runtime settings, with defaults that can be overridden by environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    """Settings for talking to the local model server.

    Each field can be overridden with an environment variable, e.g. ``UARAG_MODEL=gemma3:4b``.
    """

    ollama_url: str = "http://localhost:11434"
    model: str = "qwen3:4b-instruct"
    embed_model: str = "nomic-embed-text"
    num_ctx: int = 4096
    timeout_s: float = 300.0

    @classmethod
    def from_env(cls) -> Settings:
        defaults = cls()
        return cls(
            ollama_url=os.environ.get("UARAG_OLLAMA_URL", defaults.ollama_url),
            model=os.environ.get("UARAG_MODEL", defaults.model),
            embed_model=os.environ.get("UARAG_EMBED_MODEL", defaults.embed_model),
            num_ctx=int(os.environ.get("UARAG_NUM_CTX", defaults.num_ctx)),
            timeout_s=float(os.environ.get("UARAG_TIMEOUT_S", defaults.timeout_s)),
        )
