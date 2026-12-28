"""End-to-end pipeline and cache tests with a fake Ollama server."""

import json

import httpx

from uarag.config import Settings
from uarag.index import VectorStore, build_index
from uarag.ingest import Chunk
from uarag.llm import OllamaClient, ResponseCache
from uarag.rag import RagPipeline

VOCAB = ["mountain", "car", "spike", "energy"]


def fake_embedding(text: str) -> list[float]:
    """Bag-of-words vector over a tiny vocabulary: enough to make retrieval meaningful."""
    words = text.lower().replace("?", "").split()
    return [float(words.count(w)) + 0.01 for w in VOCAB]


class FakeOllama:
    def __init__(self, answer: str):
        self.answer = answer
        self.chat_calls = 0
        self.last_chat: dict = {}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if request.url.path == "/api/embed":
            return httpx.Response(
                200, json={"embeddings": [fake_embedding(t) for t in body["input"]]}
            )
        self.chat_calls += 1
        self.last_chat = body
        return httpx.Response(
            200,
            json={
                "model": body["model"],
                "message": {"role": "assistant", "content": self.answer},
                "eval_count": 7,
                "eval_duration": 10**8,
            },
        )


def make_client(fake: FakeOllama, tmp_path, cache: ResponseCache | None = None) -> OllamaClient:
    settings = Settings(embed_model="test-embed", cache_dir=str(tmp_path), top_k=2)
    return OllamaClient(settings, transport=httpx.MockTransport(fake), cache=cache)


def toy_store() -> VectorStore:
    texts = ["the mountain car task", "spike trains encode beliefs", "unrelated text"]
    chunks = [Chunk(i, t, i + 1, i + 1) for i, t in enumerate(texts)]
    return VectorStore(chunks, [fake_embedding(t) for t in texts])


def test_pipeline_retrieves_relevant_passage_and_parses_answer(tmp_path):
    fake = FakeOllama("It is evaluated on Mountain Car [1].")
    answer = RagPipeline(toy_store(), make_client(fake, tmp_path)).answer("Which mountain car?")

    assert answer.hits[0].chunk.text == "the mountain car task"
    assert len(answer.hits) == 2  # top_k from settings
    assert answer.cited == [1]
    assert answer.cited_hits[0].chunk.page_start == 1
    assert not answer.abstained
    assert "the mountain car task" in fake.last_chat["messages"][1]["content"]


def test_pipeline_detects_abstention(tmp_path):
    fake = FakeOllama("I don't know based on the provided passages.")
    answer = RagPipeline(toy_store(), make_client(fake, tmp_path)).answer("Energy use?")
    assert answer.abstained
    assert answer.cited == []


def test_cache_avoids_repeated_model_calls(tmp_path):
    fake = FakeOllama("Cached answer [1].")
    cache = ResponseCache(tmp_path / "responses.sqlite")
    client = make_client(fake, tmp_path, cache)
    messages = [{"role": "user", "content": "hi"}]

    first = client.chat(messages)
    second = client.chat(messages)
    sampled = client.chat(messages, temperature=0.7)  # no seed: not reproducible, not cached

    assert fake.chat_calls == 2
    assert not first.cached and second.cached
    assert second.text == first.text
    assert not sampled.cached
    assert len(cache) == 1


def test_seeded_samples_are_cached_separately(tmp_path):
    fake = FakeOllama("x")
    client = make_client(fake, tmp_path, ResponseCache(tmp_path / "r.sqlite"))
    messages = [{"role": "user", "content": "hi"}]
    for seed in (1, 2, 1):
        client.chat(messages, temperature=0.7, seed=seed)
    assert fake.chat_calls == 2


def test_logprobs_are_requested_and_parsed(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content)["logprobs"] is True
        return httpx.Response(
            200,
            json={
                "message": {"content": "Paris"},
                "logprobs": [{"token": "Paris", "logprob": -0.01}],
            },
        )

    client = OllamaClient(Settings(), transport=httpx.MockTransport(handler))
    result = client.chat([{"role": "user", "content": "Capital?"}], logprobs=True)
    assert result.token_logprobs == [-0.01]


def test_build_index_caches_on_disk(tmp_path):
    import pymupdf

    pdf = tmp_path / "paper.pdf"
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "The mountain car task uses spike trains.")
    doc.save(pdf)
    doc.close()

    fake = FakeOllama("unused")
    client = make_client(fake, tmp_path)
    first = build_index(pdf, client)
    assert len(first) == 1
    assert first.meta["source"] == "paper.pdf"

    # Second call loads from disk: the embed endpoint must not be needed.
    offline = OllamaClient(
        client.settings,
        transport=httpx.MockTransport(lambda r: httpx.Response(500, text="should not be called")),
    )
    second = build_index(pdf, offline)
    assert second.chunks == first.chunks
