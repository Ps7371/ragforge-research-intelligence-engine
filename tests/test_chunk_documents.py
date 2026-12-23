"""Tests for src/chunk_documents.py. They use tiny deterministic tokenizers (no model downloads)."""

import json
import re
from pathlib import Path

import pytest

from src import chunk_documents as cd


class WordTokenizer:
    """One token per whitespace-delimited word."""

    name = "test-words"

    def offsets(self, text):
        return [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]


class FourCharTokenizer:
    """One token per 4 characters of non-space text; lets us test splitting inside one 'word'."""

    name = "test-4chars"

    def offsets(self, text):
        out = []
        for m in re.finditer(r"\S+", text):
            for k in range(m.start(), m.end(), 4):
                out.append((k, min(k + 4, m.end())))
        return out


TOK = WordTokenizer()


def sentence(tag: str) -> str:
    return f"Sentence {tag} has exactly five tokens."[:-1] + "."  # "Sentence X has exactly five tokens."


def paragraph(label: str, sentences: int = 4) -> str:
    return " ".join(f"Alpha{label}{i} beta gamma delta epsilon." for i in range(sentences))  # 5 tokens each


def page(number: int, text: str) -> dict:
    return {"page": number, "text": text, "char_count": len(text), "empty": not text.strip(), "error": None}


def run(pages, target=50, overlap=10, tok=TOK):
    return cd.chunk_document_pages(pages, tok, target, overlap)


def reconstruct(text: str, chunks) -> str:
    """Re-assemble the document from chunk slices, dropping the overlap."""
    out, pos = [], 0
    for c in chunks:
        assert not text[pos:c.char_start].strip(), "text lost between chunks"  # only whitespace may fall in a gap
        assert c.char_end > pos, "chunk adds no new text"
        out.append(text[max(pos, c.char_start):c.char_end])
        pos = c.char_end
    return " ".join(out)


def words(s: str) -> list[str]:
    return s.split()


# --------------------------------------------------------------------------- #
def test_normal_paragraph_chunking_respects_size_and_paragraph_boundaries():
    paras = [paragraph(chr(65 + i)) for i in range(6)]  # 6 paragraphs x 20 tokens
    text, atoms, chunks = run([page(1, "\n\n".join(paras))])
    assert len(chunks) >= 3
    assert all(0 < c.token_count <= 50 for c in chunks)
    # The first chunk fills 2 paragraphs (40 tokens) and stops at the paragraph end, not mid-paragraph.
    assert chunks[0].text == paras[0] + "\n\n" + paras[1]
    assert sum(1 for a in atoms if a.para_start) == 6


def test_overlap_is_shared_text_within_the_limit():
    paras = [paragraph(chr(65 + i)) for i in range(6)]
    text, _, chunks = run([page(1, "\n\n".join(paras))], target=50, overlap=10)
    for prev, nxt in zip(chunks, chunks[1:]):
        shared = text[nxt.char_start:prev.char_end]
        assert shared, "consecutive chunks must overlap"
        assert 0 < len(TOK.offsets(shared)) <= 10
        assert nxt.text.startswith(shared) and prev.text.endswith(shared)
        assert nxt.overlap_tokens == len(TOK.offsets(shared))
    assert chunks[0].overlap_tokens == 0


def test_zero_overlap_chunks_do_not_share_text():
    paras = [paragraph(chr(65 + i)) for i in range(6)]
    text, _, chunks = run([page(1, "\n\n".join(paras))], target=50, overlap=0)
    assert all(nxt.char_start >= prev.char_end for prev, nxt in zip(chunks, chunks[1:]))
    assert words(reconstruct(text, chunks)) == words(text)


def test_oversized_paragraph_is_split_at_sentences():
    big = paragraph("Z", sentences=40)  # one 200-token paragraph, target 50
    text, atoms, chunks = run([page(1, big)])
    assert len(chunks) >= 4
    assert all(c.token_count <= 50 for c in chunks)
    assert all(re.search(r"[.]$", c.text) for c in chunks)  # cut on sentence ends
    assert words(reconstruct(text, chunks)) == words(big)


def test_oversized_sentence_without_punctuation_is_split_on_words():
    blob = " ".join(f"w{i}" for i in range(300))  # a 300-token "sentence"
    text, _, chunks = run([page(1, blob)])
    assert all(0 < c.token_count <= 50 for c in chunks)
    assert words(reconstruct(text, chunks)) == words(blob)


def test_oversized_unbroken_run_is_split_on_token_boundaries():
    blob = "x" * 400  # 100 four-char tokens, no whitespace at all
    text, _, chunks = run([page(1, blob)], target=50, overlap=0, tok=FourCharTokenizer())
    assert len(chunks) == 2 and all(c.token_count <= 50 for c in chunks)
    assert "".join(reconstruct(text, chunks).split()) == blob


def test_short_document_gives_single_chunk():
    text, atoms, chunks = run([page(3, "A very short document of eight tokens only.")])
    assert len(chunks) == 1
    assert chunks[0].text == "A very short document of eight tokens only."
    assert (chunks[0].page_start, chunks[0].page_end) == (3, 3)
    assert chunks[0].token_count == 8


def test_empty_input_yields_no_chunks():
    assert run([])[2] == []
    assert run([page(1, ""), page(2, "   \n  ")])[2] == []


def test_invalid_parameters_rejected():
    with pytest.raises(ValueError):
        run([page(1, "text")], target=50, overlap=50)
    with pytest.raises(ValueError):
        run([page(1, "text")], target=0, overlap=0)


def test_page_range_spans_pages_and_text_is_not_lost_across_pages():
    pages = [page(1, paragraph("A", 3)), page(2, ""), page(3, paragraph("B", 3)), page(4, paragraph("C", 3))]
    text, _, chunks = run(pages, target=40, overlap=5)
    assert (chunks[0].page_start, chunks[0].page_end) == (1, 3)  # empty page 2 is skipped
    assert chunks[-1].page_end == 4
    expected = words(" ".join(p["text"] for p in pages))
    assert words(reconstruct(text, chunks)) == expected


@pytest.mark.parametrize("target, overlap", [(30, 0), (30, 10), (50, 10), (80, 20), (500, 100)])
def test_no_text_loss_for_various_sizes(target, overlap):
    pages = [
        page(1, "\n\n".join(paragraph(f"P{i}") for i in range(5))),
        page(2, paragraph("Q", 30) + "\n\n" + " ".join(f"tok{i}" for i in range(120))),
        page(3, "Short tail."),
    ]
    text, _, chunks = run(pages, target=target, overlap=overlap)
    assert cd.uncovered_chars(text, chunks) == 0
    assert words(reconstruct(text, chunks)) == words(text)
    assert all(c.token_count <= target and c.text.strip() for c in chunks)
    assert all(c.text == text[c.char_start:c.char_end] for c in chunks)


def test_paragraph_detection_uses_line_structure():
    page_text = "\n".join([
        "1 Introduction",
        "This is a long line of body text that runs almost to the right margin of col.",
        "and continues here with another long line that also reaches the right margin.",
        "A short closing line.",
        "Next paragraph starts here with a capital letter and runs to the right margin.",
        "Table 2: A caption line for a table.",
        "More running text continues here and it also runs right up to the right margin.",
    ])
    spans = cd.paragraph_spans(page_text)
    paras = [page_text[s:e] for s, e in spans]
    assert paras[0] == "1 Introduction"
    assert paras[1].endswith("A short closing line.")
    assert paras[2].startswith("Next paragraph")
    assert any(p.startswith("Table 2:") for p in paras)
    assert "".join(paras).replace("\n", "") == page_text.replace("\n", "")  # nothing dropped


# --------------------------------------------------------------------------- #
def write_extracted(directory: Path, arxiv_id: str, pages_text: list[str], topic="rag") -> None:
    doc = {
        "schema_version": 1, "arxiv_id": arxiv_id,
        "metadata": {"arxiv_id": arxiv_id, "version": "v1", "title": f"Title of {arxiv_id}",
                     "topic": topic, "topic_label": "Retrieval-Augmented Generation" if topic == "rag" else "Machine Learning",
                     "primary_category": "cs.CL"},
        "extraction": {"status": "ok"},
        "pages": [page(i + 1, t) for i, t in enumerate(pages_text)],
    }
    (directory / f"{arxiv_id}v1.json").write_text(json.dumps(doc), encoding="utf-8")


@pytest.fixture
def corpus(tmp_path):
    src = tmp_path / "extracted"
    src.mkdir()
    write_extracted(src, "2401.00001", ["\n\n".join(paragraph(c) for c in "ABCDEF"), paragraph("G")])
    write_extracted(src, "2401.00002", ["Tiny doc with seven tokens only."], topic="ml")
    write_extracted(src, "2401.00003", ["", "   "])  # nothing to chunk
    return tmp_path, src


def run_pipeline(base: Path, src: Path):
    return cd.run_chunking(TOK, src, base / "chunks.jsonl", base / "report.json", target=50, overlap=10)


def read_chunks(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_metadata_is_preserved_on_every_chunk(corpus):
    base, src = corpus
    run_pipeline(base, src)
    rows = read_chunks(base / "chunks.jsonl")
    first = [r for r in rows if r["arxiv_id"] == "2401.00001"]
    assert first and all(r["title"] == "Title of 2401.00001" for r in first)
    assert all(r["category"] == "Retrieval-Augmented Generation" and r["category_key"] == "rag" for r in first)
    assert [r["chunk_index"] for r in first] == list(range(len(first)))
    required = {"chunk_id", "arxiv_id", "title", "category", "page_start", "page_end", "chunk_index",
                "chunk_text", "token_count"}
    assert all(required <= r.keys() for r in rows)
    assert all(r["token_count"] == len(TOK.offsets(r["chunk_text"])) for r in rows)
    assert any(r["page_start"] == 1 and r["page_end"] == 2 for r in first) or first[-1]["page_end"] == 2
    assert {r["category"] for r in rows if r["arxiv_id"] == "2401.00002"} == {"Machine Learning"}


def test_report_contents(corpus):
    base, src = corpus
    report = run_pipeline(base, src)
    s = report["summary"]
    assert s["source_documents"] == 3
    assert s["documents_with_zero_chunks"] == ["2401.00003"]
    assert s["empty_chunks"] == 0 and s["chunks_over_target"] == 0 and s["duplicate_chunk_ids"] == 0
    assert s["documents_with_uncovered_text"] == []
    assert s["total_chunks"] == sum(report["per_category_chunks"].values())
    assert set(report["per_category_chunks"]) == {"Retrieval-Augmented Generation", "Machine Learning"}
    assert s["min_chunk_tokens"] <= s["avg_chunk_tokens"] <= s["max_chunk_tokens"] <= 50
    assert report["tokenizer"]["name"] == "test-words"
    saved = json.loads((base / "report.json").read_text(encoding="utf-8"))
    assert saved["summary"] == s


def test_chunk_ids_are_deterministic_and_unique(corpus):
    base, src = corpus
    run_pipeline(base, src)
    first_bytes = (base / "chunks.jsonl").read_bytes()
    run_pipeline(base, src)
    assert (base / "chunks.jsonl").read_bytes() == first_bytes  # byte-identical rerun
    ids = [r["chunk_id"] for r in read_chunks(base / "chunks.jsonl")]
    assert len(ids) == len(set(ids)) and ids[0].startswith("2401.00001v1-c0000-")
    assert cd.make_chunk_id("2401.00001", "v1", 3, "x") == cd.make_chunk_id("2401.00001", "v1", 3, "x")
    assert cd.make_chunk_id("2401.00001", "v1", 3, "x") != cd.make_chunk_id("2401.00001", "v1", 3, "y")
    assert cd.make_chunk_id("quant-ph/0201082", "v1", 0, "x").startswith("quant-ph_0201082v1-c0000-")


def test_canonical_configuration_is_bge_450_50():
    assert (cd.DEFAULT_TARGET_TOKENS, cd.DEFAULT_OVERLAP_TOKENS) == (450, 50)
    assert cd.DEFAULT_TOKENIZER == "BAAI/bge-small-en-v1.5"


def test_report_checks_chunks_against_the_model_limit_including_special_tokens(corpus):
    base, src = corpus
    ok = cd.run_chunking(TOK, src, base / "c.jsonl", base / "r.json", 50, 10,
                         model_limits={"model": "m", "max_seq_length": 52, "special_tokens_per_sequence": 2})
    lim = ok["embedding_model_limit"]
    assert lim["max_content_tokens"] == 50 and lim["chunks_exceeding_limit_including_special_tokens"] == 0
    assert lim["max_chunk_tokens_including_special_tokens"] <= 52
    too_small = cd.run_chunking(TOK, src, base / "c.jsonl", base / "r.json", 50, 10,
                                model_limits={"model": "m", "max_seq_length": 51, "special_tokens_per_sequence": 2})
    assert too_small["embedding_model_limit"]["chunks_exceeding_limit_including_special_tokens"] > 0
    assert cd.run_chunking(TOK, src, base / "c.jsonl", base / "r.json", 50, 10)["embedding_model_limit"] is None


def test_empty_input_directory(tmp_path):
    src = tmp_path / "extracted"
    src.mkdir()
    (src / "broken.json").write_text("{not json", encoding="utf-8")
    report = cd.run_chunking(TOK, src, tmp_path / "chunks.jsonl", tmp_path / "report.json", 50, 10)
    assert report["summary"]["total_chunks"] == 0 and report["summary"]["source_documents"] == 0
    assert len(report["unreadable_inputs"]) == 1
    assert (tmp_path / "chunks.jsonl").read_text(encoding="utf-8") == ""


def test_extracted_inputs_are_not_modified(corpus):
    base, src = corpus
    before = {p.name: p.read_bytes() for p in src.glob("*.json")}
    run_pipeline(base, src)
    assert {p.name: p.read_bytes() for p in src.glob("*.json")} == before


def test_real_tokenizer_if_cached():
    try:
        tok = cd.HFTokenizer()
    except Exception:
        pytest.skip("default tokenizer is not cached locally")
    long_text = " ".join(["retrieval-augmented generation"] * 400)
    n = len(tok.offsets(long_text))
    assert n > 1000  # truncation must be disabled
    _, _, chunks = cd.chunk_document_pages([page(1, long_text)], tok, 500, 100)
    assert all(c.token_count <= 500 for c in chunks)
