"""Prompt construction and parsing of the model's answer (citations, abstention)."""

from __future__ import annotations

import re

from uarag.index.store import Hit

ABSTAIN_TEXT = "I don't know based on the provided passages."

SYSTEM_PROMPT = (
    "You answer questions about a scientific paper using only the numbered passages below. "
    "After each claim, cite the passage numbers you used in square brackets, e.g. [2] or [1][3]. "
    f"If the passages do not contain the answer, reply exactly: {ABSTAIN_TEXT} "
    "Do not use outside knowledge. Answer in at most three sentences."
)


def format_passages(hits: list[Hit]) -> str:
    return "\n\n".join(
        f"[{i}] ({hit.chunk.pages_label}) {hit.chunk.text}" for i, hit in enumerate(hits, start=1)
    )


def build_messages(question: str, hits: list[Hit]) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Passages:\n{format_passages(hits)}\n\nQuestion: {question}",
        },
    ]


_CITATION_GROUP = re.compile(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]")


def parse_citations(text: str, n_passages: int) -> list[int]:
    """Passage numbers cited in the answer, in order of first appearance.

    Accepts ``[2]``, ``[1][3]`` and ``[1, 3]``; ignores numbers that do not refer to a passage.
    """
    cited: list[int] = []
    for group in _CITATION_GROUP.findall(text):
        for number in re.split(r"\s*[,;]\s*", group):
            n = int(number)
            if 1 <= n <= n_passages and n not in cited:
                cited.append(n)
    return cited


def is_abstention(text: str) -> bool:
    """True if the model declined to answer."""
    normalised = text.lower().replace("’", "'")
    return "i don't know" in normalised or "i do not know" in normalised
