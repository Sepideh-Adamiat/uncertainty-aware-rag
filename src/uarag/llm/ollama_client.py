"""A small client for the Ollama REST API.

All model access goes through this one class, so the rest of the code never depends on
Ollama directly and tests can replace the network with a fake transport.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import httpx

from uarag.config import Settings
from uarag.llm.cache import ResponseCache


class OllamaError(RuntimeError):
    """Raised when the Ollama server is unreachable or returns an error."""


@dataclass(frozen=True)
class ChatResult:
    text: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    generation_s: float
    token_logprobs: list[float] | None = field(default=None, repr=False)
    cached: bool = False

    @property
    def tokens_per_s(self) -> float:
        return self.completion_tokens / self.generation_s if self.generation_s > 0 else 0.0


class OllamaClient:
    def __init__(
        self,
        settings: Settings | None = None,
        transport: httpx.BaseTransport | None = None,
        cache: ResponseCache | None = None,
    ) -> None:
        self.settings = settings or Settings.from_env()
        self.cache = cache
        self._http = httpx.Client(
            base_url=self.settings.ollama_url,
            timeout=self.settings.timeout_s,
            transport=transport,
        )

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> OllamaClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _unreachable(self, e: Exception) -> OllamaError:
        return OllamaError(
            f"Cannot reach Ollama at {self.settings.ollama_url}. Is the Ollama app running?"
        )

    def _post(self, path: str, payload: dict) -> dict:
        try:
            response = self._http.post(path, json=payload)
        except httpx.ConnectError as e:
            raise self._unreachable(e) from e
        if response.status_code != 200:
            raise OllamaError(f"Ollama returned {response.status_code}: {response.text[:200]}")
        return response.json()

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        seed: int | None = None,
        model: str | None = None,
        logprobs: bool = False,
    ) -> ChatResult:
        """Send a chat request and return the full (non-streamed) answer.

        Responses are cached when the request is reproducible: greedy decoding
        (temperature 0) or sampling with a fixed seed.
        """
        options: dict[str, float | int] = {
            "temperature": temperature,
            "num_ctx": self.settings.num_ctx,
        }
        if seed is not None:
            options["seed"] = seed
        payload: dict = {
            "model": model or self.settings.model,
            "messages": messages,
            "stream": False,
            "think": False,
            "options": options,
        }
        if logprobs:
            payload["logprobs"] = True

        cacheable = self.cache is not None and (temperature == 0 or seed is not None)
        key = ResponseCache.make_key(payload) if cacheable else ""
        data = self.cache.get(key) if cacheable else None
        cached = data is not None
        if data is None:
            data = self._post("/api/chat", payload)
            if cacheable:
                self.cache.set(key, data)

        raw_logprobs = data.get("logprobs")
        return ChatResult(
            text=data["message"]["content"].strip(),
            model=data.get("model", payload["model"]),
            prompt_tokens=data.get("prompt_eval_count", 0),
            completion_tokens=data.get("eval_count", 0),
            generation_s=data.get("eval_duration", 0) / 1e9,
            token_logprobs=[t["logprob"] for t in raw_logprobs] if raw_logprobs else None,
            cached=cached,
        )

    def embed(self, texts: list[str], *, model: str | None = None) -> list[list[float]]:
        """Return one embedding vector per input text."""
        data = self._post(
            "/api/embed", {"model": model or self.settings.embed_model, "input": texts}
        )
        return data["embeddings"]

    def list_models(self) -> list[str]:
        """Names of the models installed in the local Ollama server."""
        try:
            response = self._http.get("/api/tags")
        except httpx.ConnectError as e:
            raise self._unreachable(e) from e
        response.raise_for_status()
        return [m["name"] for m in response.json().get("models", [])]
