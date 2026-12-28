import pymupdf
import pytest

from uarag.ingest import Page, chunk_pages, clean_pages, load_pdf


def test_clean_pages_removes_headers_page_numbers_and_hyphenation():
    raw = [
        f"S. Adamiat et al.\n{n}\nThe spiking neu-\nral network page {n}.\n" for n in range(1, 6)
    ]
    pages = clean_pages(raw)
    assert [p.number for p in pages] == [1, 2, 3, 4, 5]
    assert pages[2].text == "The spiking neural network page 3."


def test_clean_pages_keeps_short_documents_untouched_by_header_detection():
    pages = clean_pages(["Title\nBody one.", "Title\nBody two."])
    assert pages[0].text == "Title Body one."


def test_reference_list_is_dropped():
    raw = [
        "Intro text.",
        "Method text.",
        "Results text.\nReferences\n1. Smith, J.: Some paper (2020)",
        "2. Doe, A.: Another paper (2021)",
    ]
    pages = clean_pages(raw)
    assert len(pages) == 3
    assert pages[2].text == "Results text."
    assert all("Smith" not in p.text for p in pages)


def test_reference_list_kept_when_requested_or_heading_too_early():
    raw = ["References\nare discussed later.", "Body.", "More body."]
    assert len(clean_pages(raw)) == 3  # heading in first half: not a reference list
    with_refs = ["A.", "B.", "C.\nReferences\nSmith (2020)"]
    assert "Smith" in clean_pages(with_refs, drop_references=False)[2].text


def test_load_pdf_reads_real_pdf(tmp_path):
    path = tmp_path / "tiny.pdf"
    doc = pymupdf.open()
    for text in ("First page about belief propagation.", "Second page about spikes."):
        doc.new_page().insert_text((72, 72), text)
    doc.save(path)
    doc.close()

    pages = load_pdf(path)
    assert len(pages) == 2
    assert "belief propagation" in pages[0].text
    assert pages[1].number == 2


def _pages(words_per_page: list[int]) -> list[Page]:
    pages, counter = [], 0
    for number, n in enumerate(words_per_page, start=1):
        words = [f"w{counter + i}" for i in range(n)]
        counter += n
        pages.append(Page(number=number, text=" ".join(words)))
    return pages


def test_chunks_track_pages_and_overlap():
    chunks = chunk_pages(_pages([6, 6]), chunk_words=5, overlap_words=2)
    assert [c.id for c in chunks] == list(range(len(chunks)))
    assert chunks[0].text == "w0 w1 w2 w3 w4"
    assert chunks[1].text.split()[:2] == ["w3", "w4"]  # overlap of 2 words
    assert (chunks[0].page_start, chunks[0].page_end) == (1, 1)
    crossing = next(c for c in chunks if c.page_start != c.page_end)
    assert crossing.pages_label == "pp. 1-2"
    assert chunks[-1].text.split()[-1] == "w11"  # nothing lost at the end


def test_short_document_gives_one_chunk():
    chunks = chunk_pages(_pages([3]), chunk_words=10, overlap_words=2)
    assert len(chunks) == 1
    assert chunks[0].pages_label == "p. 1"


def test_empty_document_gives_no_chunks():
    assert chunk_pages([Page(1, "")]) == []


@pytest.mark.parametrize("size, overlap", [(0, 0), (5, 5), (5, -1)])
def test_invalid_chunk_settings(size, overlap):
    with pytest.raises(ValueError):
        chunk_pages(_pages([10]), chunk_words=size, overlap_words=overlap)
