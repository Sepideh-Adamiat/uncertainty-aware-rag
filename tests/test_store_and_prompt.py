import numpy as np
import pytest

from uarag.index import Hit, VectorStore
from uarag.ingest import Chunk
from uarag.rag import ABSTAIN_TEXT, build_messages, is_abstention, parse_citations


def _store() -> VectorStore:
    chunks = [Chunk(i, f"text {i}", i + 1, i + 1) for i in range(3)]
    vectors = np.array([[1, 0], [0, 1], [1, 1]], dtype=float)
    return VectorStore(chunks, vectors, {"source": "toy.pdf"})


def test_search_ranks_by_cosine_similarity():
    hits = _store().search([1, 0.1], k=2)
    assert [h.chunk.id for h in hits] == [0, 2]
    assert hits[0].score == pytest.approx(1 / np.sqrt(1.01), rel=1e-5)


def test_search_k_larger_than_store():
    assert len(_store().search([1, 0], k=10)) == 3


def test_store_save_and_load_roundtrip(tmp_path):
    store = _store()
    store.save(tmp_path / "idx")
    assert VectorStore.exists(tmp_path / "idx")
    loaded = VectorStore.load(tmp_path / "idx")
    assert loaded.chunks == store.chunks
    assert loaded.meta == {"source": "toy.pdf"}
    np.testing.assert_allclose(loaded.embeddings, store.embeddings)


def test_store_rejects_mismatched_shapes():
    with pytest.raises(ValueError):
        VectorStore([Chunk(0, "a", 1, 1)], np.zeros((2, 3)))


def test_messages_number_passages_with_pages():
    hits = [Hit(Chunk(0, "alpha", 3, 3), 0.9), Hit(Chunk(1, "beta", 4, 5), 0.8)]
    messages = build_messages("What?", hits)
    assert messages[0]["role"] == "system"
    assert ABSTAIN_TEXT in messages[0]["content"]
    user = messages[1]["content"]
    assert "[1] (p. 3) alpha" in user
    assert "[2] (pp. 4-5) beta" in user
    assert user.endswith("Question: What?")


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Mountain Car [2].", [2]),
        ("Claim [1][3]. Another [3].", [1, 3]),
        ("Both [1, 2] and [2; 4].", [1, 2, 4]),
        ("Out of range [9] and year [2024].", []),
        ("No citations here.", []),
    ],
)
def test_parse_citations(text, expected):
    assert parse_citations(text, n_passages=5) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        (ABSTAIN_TEXT, True),
        ("I don’t know based on the provided passages.", True),  # curly apostrophe
        ("I do not know.", True),
        ("The car reaches the goal [1].", False),
    ],
)
def test_is_abstention(text, expected):
    assert is_abstention(text) is expected
