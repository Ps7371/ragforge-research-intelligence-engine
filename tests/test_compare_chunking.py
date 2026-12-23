"""Tests for src/compare_chunking.py (offline: tiny fake tokenizers, no model downloads)."""

import json
import re
from pathlib import Path

import pytest

from src import chunk_documents as cd
from src import compare_chunking as cc


class WordTokenizer:
    name = "test-words"

    def offsets(self, text):
        return [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]

    def special_tokens_per_sequence(self):
        return 2


class FourCharTokenizer:
    """A *different* token unit from WordTokenizer, to prove counts are model-specific."""

    name = "test-4chars"

    def offsets(self, text):
        out = []
        for m in re.finditer(r"\S+", text):
            for k in range(m.start(), m.end(), 4):
                out.append((k, min(k + 4, m.end())))
        return out

    def special_tokens_per_sequence(self):
        return 2


TOK = WordTokenizer()
LIMITS = {"model": "fake/model", "max_seq_length": 60, "special_tokens_per_sequence": 2,
          "max_content_tokens": 58, "max_position_embeddings": 64}


def paragraph(label, sentences=4):
    return " ".join(f"Alpha{label}{i} beta gamma delta epsilon." for i in range(sentences))  # 5 tokens each


def write_doc(directory: Path, arxiv_id: str, pages_text: list[str], topic="rag"):
    doc = {
        "schema_version": 1, "arxiv_id": arxiv_id,
        "metadata": {"arxiv_id": arxiv_id, "version": "v1", "title": f"Title {arxiv_id}", "topic": topic,
                     "topic_label": "RAG" if topic == "rag" else "ML", "primary_category": "cs.CL"},
        "extraction": {"status": "ok"},
        "pages": [{"page": i + 1, "text": t, "char_count": len(t), "empty": not t.strip(), "error": None}
                  for i, t in enumerate(pages_text)],
    }
    (directory / f"{arxiv_id}v1.json").write_text(json.dumps(doc), encoding="utf-8")


@pytest.fixture
def corpus(tmp_path):
    src = tmp_path / "extracted"
    src.mkdir()
    write_doc(src, "2401.00001", ["\n\n".join(paragraph(c) for c in "ABCDEFGH"), paragraph("I")])
    write_doc(src, "2401.00002", ["Tiny doc with seven tokens only."], topic="ml")
    write_doc(src, "2401.00003", [""])
    return tmp_path, src


# --------------------------------------------------------------------------- #
def test_model_limits_are_read_from_model_files(tmp_path, monkeypatch):
    files = {
        "sentence_bert_config.json": {"max_seq_length": 512, "do_lower_case": True},
        "config.json": {"max_position_embeddings": 512, "hidden_size": 384},
        "tokenizer_config.json": {"model_max_length": 512, "tokenizer_class": "BertTokenizer", "do_lower_case": True},
    }

    def fake_download(model, name, local_files_only=False):
        if name not in files:
            raise FileNotFoundError(name)
        p = tmp_path / name
        p.write_text(json.dumps(files[name]), encoding="utf-8")
        return str(p)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_download)
    limits = cc.load_model_limits("fake/model", TOK)
    assert limits["max_seq_length"] == 512
    assert limits["special_tokens_per_sequence"] == 2
    assert limits["max_content_tokens"] == 510
    assert limits["embedding_dim"] == 384 and limits["tokenizer_class"] == "BertTokenizer"

    files.clear()
    with pytest.raises(RuntimeError):
        cc.load_model_limits("fake/model", TOK)  # never guess a limit


def fact(tokens, first=False, overlap=0, para=True, multi=False):
    return cc.ChunkFact("a", "C", tokens, overlap, first, para, multi)


def test_limit_check_counts_special_tokens():
    limits = {**LIMITS, "max_seq_length": 512, "max_content_tokens": 510}
    s = cc.summarize([fact(510, first=True), fact(511), fact(512), fact(400)], limits)
    # 510 + 2 = 512 fits exactly; 511 + 2 and 512 + 2 do not
    assert s["model_limit"]["chunks_exceeding_limit"] == 2
    assert s["model_limit"]["max_tokens_with_special_tokens"] == 514


def test_summary_statistics_and_small_chunks():
    facts = [fact(300, first=True), fact(99, overlap=50), fact(100, overlap=0), fact(20, overlap=30)]
    s = cc.summarize(facts, LIMITS, target=350, overlap=50)
    assert s["total_chunks"] == 4
    assert s["tokens"] == {"min": 20, "max": 300, "avg": 129.8, "median": 99.5, "p10": 20, "p90": 100}
    assert s["small_chunks"]["under_100_tokens"] == 2 and s["small_chunks"]["under_50_tokens"] == 1
    assert s["overlap"]["measured_overlap_tokens"] == 80
    assert s["overlap"]["later_chunks_with_zero_overlap"] == 1
    assert s["overlap"]["measured_pct_of_chunk_tokens"] == round(100 * 80 / 519, 2)
    assert s["overlap"]["nominal_pct_of_target"] == round(100 * 50 / 350, 2)
    assert s["compute"]["unique_source_tokens"] == 519 - 80


def test_hard_cuts_are_mid_paragraph_boundaries_without_overlap():
    facts = [
        fact(100, first=True, para=False),  # boundary 1: cuts inside a paragraph ...
        fact(100, overlap=0, para=False),   # ... next carries no overlap -> hard cut; boundary 2 inside paragraph ...
        fact(100, overlap=20, para=True),   # ... but this one carries overlap -> soft; boundary 3 at paragraph end
        fact(100, overlap=0, para=False),   # no overlap, but the cut was at a paragraph end -> not a hard cut
        fact(100, first=True, para=True),   # new document: no boundary with the previous chunk
        fact(100, overlap=0, para=True),    # paragraph-end cut -> counted as a boundary, not a hard cut
    ]
    st = cc.summarize(facts, LIMITS)["structure"]
    assert st["chunk_boundaries"] == 4
    assert st["boundaries_inside_a_paragraph"] == 2
    assert st["hard_cuts_mid_paragraph_without_overlap"] == 1
    assert st["pct_boundaries_that_are_hard_cuts"] == 25.0
    unknown = cc.summarize([fact(10, first=True, para=None), fact(10, para=None)], LIMITS)["structure"]
    assert unknown["chunk_boundaries"] == 0 and unknown["pct_boundaries_that_are_hard_cuts"] is None


def test_summary_of_nothing_does_not_crash():
    s = cc.summarize([], LIMITS, 50, 10)
    assert s["total_chunks"] == 0 and s["tokens"]["max"] == 0 and s["overlap"]["measured_pct_of_chunk_tokens"] == 0


def test_exact_overlap_is_read_from_character_offsets():
    text = "one two three four five six"
    # previous chunk covered chars 0..18 ("one two three four"), this one starts at "three"
    cur = text[8:]
    assert cc.exact_overlap_tokens(18, 8, cur, TOK) == 2  # "three four"
    assert cc.exact_overlap_tokens(8, 8, cur, TOK) == 0  # touching, no shared text
    assert cc.exact_overlap_tokens(5, 8, cur, TOK) == 0  # gap


def test_relative_costs():
    a = {"compute": {"total_tokens_with_special_tokens": 100, "attention_cost_proxy_sum_len_squared": 1000}}
    b = {"compute": {"total_tokens_with_special_tokens": 150, "attention_cost_proxy_sum_len_squared": 800}}
    cc.add_relative_costs([a, b], a)
    assert a["compute"]["relative_tokens_vs_baseline"] == 1.0
    assert b["compute"]["relative_tokens_vs_baseline"] == 1.5
    assert b["compute"]["relative_attention_vs_baseline"] == 0.8


# --------------------------------------------------------------------------- #
CONFIGS = [(50, 10), (40, 5), (30, 5)]


def run(tmp_path, src, **kw):
    return cc.run_comparison(TOK, LIMITS, CONFIGS, tmp_path / "exp", input_dir=src, canonical_chunks=None, **kw)


def test_each_configuration_is_chunked_with_exact_coverage_and_deterministic_ids(corpus):
    base, src = corpus
    report = run(base, src)
    assert [(r["target_tokens"], r["overlap_tokens"]) for r in report["configurations"]] == CONFIGS
    for r in report["configurations"]:
        i = r["integrity"]
        assert i["exact_source_coverage"] and i["coverage_failures"] == []
        assert i["chunk_ids_deterministic_across_two_runs"] is True
        assert i["duplicate_chunk_ids"] == 0 and i["empty_chunks"] == 0
        assert i["documents_with_zero_chunks"] == ["2401.00003"]
        assert r["tokens"]["max"] <= r["target_tokens"]
        assert r["model_limit"]["chunks_exceeding_limit"] == 0
    # smaller target -> more chunks
    counts = [r["total_chunks"] for r in report["configurations"]]
    assert counts == sorted(counts)


def test_chunk_files_match_a_direct_chunker_run_and_are_byte_stable(corpus):
    base, src = corpus
    run(base, src)
    first = {p: p.read_bytes() for p in (base / "exp").glob("t*_o*/chunks.jsonl")}
    assert len(first) == 3
    run(base, src)  # rerun
    assert {p: p.read_bytes() for p in (base / "exp").glob("t*_o*/chunks.jsonl")} == first

    cd.run_chunking(TOK, src, base / "direct.jsonl", base / "direct_report.json", 50, 10)
    assert (base / "exp" / "t50_o10" / "chunks.jsonl").read_bytes() == (base / "direct.jsonl").read_bytes()
    rows = [json.loads(line) for line in (base / "exp" / "t30_o5" / "chunks.jsonl").read_text("utf-8").splitlines()]
    assert all(r["token_count"] == len(TOK.offsets(r["chunk_text"])) for r in rows)
    assert all(r["title"].startswith("Title ") and r["category"] in {"RAG", "ML"} for r in rows)


def test_experiment_never_touches_the_canonical_files_or_inputs(corpus):
    base, src = corpus
    canonical = base / "canonical_chunks.jsonl"
    cd.run_chunking(TOK, src, canonical, base / "canonical_report.json", 50, 10)
    before = {"chunks": canonical.read_bytes(), "report": (base / "canonical_report.json").read_bytes(),
              "inputs": {p.name: p.read_bytes() for p in src.glob("*.json")}}
    cc.run_comparison(TOK, LIMITS, CONFIGS, base / "exp", input_dir=src, canonical_chunks=canonical,
                      report_path=base / "exp" / "comparison_report.json")
    assert canonical.read_bytes() == before["chunks"]
    assert (base / "canonical_report.json").read_bytes() == before["report"]
    assert {p.name: p.read_bytes() for p in src.glob("*.json")} == before["inputs"]
    assert (base / "exp" / "comparison_report.json").exists()


def test_output_into_the_canonical_directory_is_refused():
    with pytest.raises(ValueError):
        cc.check_out_dir(cd.CHUNKS_JSONL.parent)
    with pytest.raises(ValueError):
        cc.check_out_dir(cd.CHUNKS_JSONL.parent.parent)  # a parent of the canonical directory
    cc.check_out_dir(cc.EXPERIMENTS_DIR / "anything")  # a sub-directory dedicated to experiments is fine


def test_invalid_configurations_are_rejected(corpus):
    base, src = corpus
    for bad in ([(50, 50)], [(0, 0)], [(500, 10)]):  # overlap >= target, zero, above the model's capacity
        with pytest.raises(ValueError):
            cc.run_comparison(TOK, LIMITS, bad, None, input_dir=src, canonical_chunks=None)


def test_canonical_chunks_are_recounted_with_the_model_tokenizer(corpus):
    base, src = corpus
    canonical = base / "canonical_chunks.jsonl"
    cd.run_chunking(TOK, src, canonical, base / "canonical_report.json", 50, 10)  # chunked in "word" tokens
    rows = [json.loads(line) for line in canonical.read_text("utf-8").splitlines()]
    other = cc.remeasure_chunks_file(canonical, FourCharTokenizer(), LIMITS)
    word = cc.remeasure_chunks_file(canonical, TOK, LIMITS)
    assert word["tokens"]["max"] == max(r["token_count"] for r in rows)  # same tokenizer -> same counts
    assert other["tokens"]["avg"] != word["tokens"]["avg"]  # token units are tokenizer-specific, not interchangeable
    assert other["total_chunks"] == len(rows)
    assert other["model_limit"]["chunks_exceeding_limit"] > 0  # a chunk that fits in words can overflow in 4-char tokens


def test_parse_config():
    assert cc.parse_config("450:50") == (450, 50)
    with pytest.raises(Exception):
        cc.parse_config("450")
    assert cc.model_slug("BAAI/bge-small-en-v1.5") == "bge_small_en_v1_5"
