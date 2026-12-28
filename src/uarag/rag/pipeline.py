"""Retrieve passages, ask the model, and return the answer with its sources."""

from __future__ import annotations

from dataclasses import dataclass

from uarag.index.builder import embed_query
from uarag.index.store import Hit, VectorStore
from uarag.llm import ChatResult, OllamaClient
from uarag.rag.prompt import build_messages, is_abstention, parse_citations


@dataclass(frozen=True)
class RagAnswer:
    question: str
    text: str
    hits: list[Hit]  # all retrieved passages, best first (passage [1] is hits[0])
    cited: list[int]  # 1-based passage numbers cited in the answer
    abstained: bool
    llm: ChatResult

    @property
    def cited_hits(self) -> list[Hit]:
        return [self.hits[i - 1] for i in self.cited]


class RagPipeline:
    def __init__(self, store: VectorStore, client: OllamaClient, k: int | None = None) -> None:
        self.store = store
        self.client = client
        self.k = k or client.settings.top_k

    def retrieve(self, question: str) -> list[Hit]:
        return self.store.search(embed_query(self.client, question), self.k)

    def answer(
        self,
        question: str,
        *,
        temperature: float = 0.0,
        seed: int | None = None,
        logprobs: bool = False,
    ) -> RagAnswer:
        hits = self.retrieve(question)
        result = self.client.chat(
            build_messages(question, hits),
            temperature=temperature,
            seed=seed,
            logprobs=logprobs,
        )
        return RagAnswer(
            question=question,
            text=result.text,
            hits=hits,
            cited=parse_citations(result.text, len(hits)),
            abstained=is_abstention(result.text),
            llm=result,
        )
