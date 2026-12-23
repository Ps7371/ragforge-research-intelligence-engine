"""Tests for src/bm25_retrieval.py. Small hand-made corpora; one optional test uses the real chunks (read-only)."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

from src import bm25_retrieval as br
from src.embed_chunks import ChunkFileError

TOK = br.Tokenizer()


def rec(i, text, doc="2401.00001", category="RAG", **kw):
    return {"chunk_id": f"{doc}v1-c{i:04d}-aaaa{i:04d}", "arxiv_id": doc, "chunk_text": text, "category": category,
            "title": f"Title {doc}", "chunk_index": i, "page_start": 1, "page_end": 2, **kw}


CORPUS = [
    rec(0, "Retrieval-augmented generation grounds language model answers in retrieved documents."),
    rec(1, "Transformers rely on self-attention to model long-range dependencies.", doc="2401.00002", category="DL"),
    rec(2, "LLM agents call external tools and APIs to complete multi-step tasks.", doc="2401.00003", category="Agents"),
    rec(3, "BM25 is a sparse lexical ranking function based on term frequency and inverse document frequency.",
        doc="2401.00004", category="IR"),
    rec(4, "Dense retrieval encodes queries and documents into vectors; retrieval quality depends on the encoder.",
        doc="2401.00004", category="IR"),
]


@pytest.fixture
def index():
    return br.BM25Index(CORPUS)


# --------------------------------------------------------------------------- #
# Tokenizer
# --------------------------------------------------------------------------- #
def test_tokenizer_basics():
    assert TOK("The Quick, BROWN fox!") == ["quick", "brown", "fox"]  # case-folded, punctuation split, stopwords gone
    assert TOK("") == [] and TOK("   \n\t ") == [] and TOK("?!.,;") == []
    assert TOK("the of and to") == []  # only function words


def test_hyphenated_and_spaced_forms_are_the_same_terms():
    assert TOK("retrieval-augmented generation") == TOK("retrieval augmented generation")
    assert TOK("self_attention / cross-attention") == ["self", "attention", "cross", "attention"]


def test_technical_tokens_are_kept_intact():
    assert TOK("BM25 and GPT-3.5, version 1.0.2") == ["bm25", "gpt", "3.5", "version", "1.0.2"]
    assert TOK("end of sentence 2024.") == ["end", "sentence", "2024"]  # a trailing dot is not a decimal point
    assert TOK("k-NN") == ["k", "nn"]


def test_unicode_is_normalised():
    assert TOK("Café Müller") == TOK("cafe muller")
    assert TOK("ﬁne-tuning") == ["fine", "tuning"]  # ligature
    assert TOK("model\u2019s authors\u2019 work") == ["model", "author", "work"]  # apostrophes, plural fold
    assert TOK("private \ue000 glyph") == ["private", "glyph"]  # private-use symbols are not tokens


@pytest.mark.parametrize("word, folded", [
    ("models", "model"), ("agents", "agent"), ("studies", "study"), ("queries", "query"),
    ("indexes", "index"), ("matches", "match"), ("classes", "class"), ("hashes", "hash"),
    ("class", "class"), ("analysis", "analysis"), ("bonus", "bonus"), ("process", "process"),
    ("data", "data"), ("gpt4s", "gpt4s"), ("ties", "tie"), ("gas", "gas"), ("retrieval", "retrieval"),
])
def test_plural_folding(word, folded):
    assert br.fold_plural(word) == folded


def test_tokenizer_options_and_errors():
    assert br.Tokenizer(remove_stopwords=False)("the model") == ["the", "model"]
    assert br.Tokenizer(fold_plurals=False)("models") == ["models"]
    with pytest.raises(TypeError):
        TOK(None)
    assert TOK("Agents use tools.") == TOK("Agents use tools.")  # deterministic


def test_queries_and_chunks_go_through_the_same_tokenizer():
    seen = []

    def spy(text):
        seen.append(text)
        return br.Tokenizer()(text)

    idx = br.BM25Index(CORPUS, tokenizer=spy)
    assert seen == [r["chunk_text"] for r in CORPUS]  # every chunk tokenised once at build time
    idx.search("Self-Attention!")
    assert seen[-1] == "Self-Attention!"  # the query uses the index's own tokenizer
    # different surface forms of the same words retrieve the same chunk with the same score
    a, b = br.BM25Index(CORPUS).search("self-attention"), br.BM25Index(CORPUS).search("SELF ATTENTION")
    assert [(r.chunk_id, r.score) for r in a] == [(r.chunk_id, r.score) for r in b] and a


# --------------------------------------------------------------------------- #
# Index construction and mapping
# --------------------------------------------------------------------------- #
def test_positions_map_to_canonical_chunk_ids(index):
    assert len(index) == 5 and index.chunk_ids == [r["chunk_id"] for r in CORPUS]
    for pos, row in enumerate(CORPUS):
        assert index.position_of(row["chunk_id"]) == pos
        assert index.record(row["chunk_id"]).text == row["chunk_text"]
    with pytest.raises(KeyError):
        index.position_of("nope")
    hit = index.search("self-attention")[0]
    assert hit.chunk_id == CORPUS[1]["chunk_id"] and hit.position == 1  # result position == canonical position


def test_index_details(index):
    d = index.describe()
    assert d["documents"] == 5 and d["k1"] == 1.5 and d["b"] == 0.75
    lengths = [len(TOK(r["chunk_text"])) for r in CORPUS]
    assert d["total_tokens"] == sum(lengths) and d["min_doc_tokens"] == min(lengths) and d["max_doc_tokens"] == max(lengths)
    assert d["avg_doc_tokens"] == round(sum(lengths) / 5, 1)
    assert d["vocabulary_size"] == len({t for r in CORPUS for t in TOK(r["chunk_text"])})
    assert d["documents_without_terms"] == 0 and "ties by lowest canonical position" in d["tie_rule"]
    assert d["rank_bm25_version"]


@pytest.mark.parametrize("kwargs", [{"k1": -1}, {"k1": float("nan")}, {"b": -0.1}, {"b": 1.5}])
def test_invalid_parameters_are_rejected(kwargs):
    with pytest.raises(ValueError):
        br.BM25Index(CORPUS, **kwargs)


def test_invalid_records_are_rejected():
    with pytest.raises(ValueError, match="duplicated"):
        br.BM25Index([rec(0, "a b"), rec(0, "c d")])
    with pytest.raises(ValueError, match="chunk_id"):
        br.BM25Index([{"chunk_text": "x"}])
    with pytest.raises(ValueError, match="chunk_text"):
        br.BM25Index([{"chunk_id": "x", "chunk_text": None}])


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #
def test_score_matches_the_bm25_formula_with_lucene_idf():
    docs = [rec(0, "alpha beta beta"), rec(1, "alpha gamma gamma gamma gamma"), rec(2, "delta delta")]
    idx = br.BM25Index(docs, k1=1.5, b=0.75)
    n, df = 3, 2  # "alpha" occurs in 2 of 3 chunks
    idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
    avgdl = (3 + 5 + 2) / 3
    expected = [idf * (1 * 2.5) / (1 + 1.5 * (0.25 + 0.75 * L / avgdl)) for L in (3, 5)]
    got = idx.scores("alpha")
    assert got[0] == pytest.approx(expected[0]) and got[1] == pytest.approx(expected[1]) and got[2] == 0
    assert got[0] > got[1]  # same tf, shorter chunk scores higher (length normalisation)


def test_idf_is_positive_even_for_terms_in_every_chunk():
    idx = br.BM25Index([rec(0, "common rare"), rec(1, "common other"), rec(2, "common thing")])
    assert all(v > 0 for v in idx._bm25.idf.values())
    assert idx.scores("common").min() > 0  # stock BM25Okapi would give <= 0 here


def test_idf_falls_monotonically_as_document_frequency_rises():
    # df: rare=1, mid=6, everywhere=10 of 10 chunks. The stock BM25Okapi floor breaks this ordering at scale.
    docs = [rec(i, "everywhere " + ("mid " if i < 6 else "") + ("rare" if i == 0 else "")) for i in range(10)]
    idf = br.BM25Index(docs)._bm25.idf
    assert idf["rare"] > idf["mid"] > idf["everywhere"] > 0


def test_term_frequency_increases_the_score_with_diminishing_returns():
    def doc(i, tf):  # equal length (30 tokens), so only tf differs
        return rec(i, " ".join(["alpha"] * tf + ["filler"] * (30 - tf)))

    idx = br.BM25Index([doc(0, 1), doc(1, 2), doc(2, 10), doc(3, 30), rec(4, "gamma delta")])
    s = idx.scores("alpha")
    assert s[0] < s[1] < s[2] < s[3]
    assert (s[3] - s[2]) < (s[1] - s[0])  # saturation: 20 extra occurrences add less than the second one


# --------------------------------------------------------------------------- #
# Retrieval
# --------------------------------------------------------------------------- #
def test_relevant_chunk_ranks_first_and_fields_are_complete(index):
    hits = index.search("language model retrieval augmented generation", top_k=3)
    top = hits[0]
    assert top.chunk_id == CORPUS[0]["chunk_id"] and top.doc_id == "2401.00001" and top.category == "RAG"
    assert top.chunk_text == CORPUS[0]["chunk_text"] and top.score > 0 and top.rank == 1
    assert top.title == "Title 2401.00001" and (top.page_start, top.page_end) == (1, 2)
    assert set(top.to_dict()) >= {"chunk_id", "doc_id", "chunk_text", "category", "score", "rank"}
    assert index.search("LLM agents tools")[0].category == "Agents"
    assert index.search("BM25")[0].doc_id == "2401.00004"


def test_results_are_ranked_by_descending_score_with_sequential_ranks(index):
    hits = index.search("retrieval documents", top_k=10)
    assert len(hits) >= 2
    assert [h.rank for h in hits] == list(range(1, len(hits) + 1))
    assert all(a.score >= b.score for a, b in zip(hits, hits[1:]))


def test_top_k_limits_results_and_never_pads_with_non_matches(index):
    assert len(index.search("retrieval", top_k=1)) == 1
    all_hits = index.search("retrieval", top_k=100)
    assert 1 < len(all_hits) < 5  # only chunks that contain the term, not the whole index
    assert all("retrieval" in h.chunk_text.lower() for h in all_hits)
    assert index.search("zzzzunknownterm") == []


def test_top_k_larger_than_index_is_fine(index):
    assert len(index.search("retrieval documents encoder", top_k=10**6)) <= 5


def test_search_ranks_are_a_prefix_of_a_larger_search(index):
    big = index.search("retrieval documents", top_k=10)
    assert index.search("retrieval documents", top_k=2) == big[:2]


# --------------------------------------------------------------------------- #
# Ties and determinism
# --------------------------------------------------------------------------- #
def test_rank_scores_orders_ties_by_lowest_position_and_ignores_float_noise():
    scores = np.array([0.0, 2.0, 5.0, 2.0 + 1e-13, 5.0, 1.0, 2.0 - 1e-13, 0.0])
    ranked = br.rank_scores(scores, 10)
    assert [p for p, _ in ranked] == [2, 4, 1, 3, 6, 5]  # 5.0 ties -> 2,4 ; ~2.0 ties -> 1,3,6 ; then 1.0
    assert [p for p, _ in br.rank_scores(scores, 3)] == [2, 4, 1]
    assert br.rank_scores(np.zeros(4), 5) == [] and br.rank_scores(np.array([]), 5) == []
    assert br.rank_scores(np.array([np.nan, 1.0, np.inf]), 5) == [(1, 1.0)]  # NaN / inf never rank


def test_equal_scores_are_resolved_by_canonical_position():
    docs = [rec(0, "alpha beta"), rec(1, "alpha beta"), rec(2, "alpha beta"), rec(3, "gamma")]
    hits = br.BM25Index(docs).search("alpha beta")
    assert len({h.score for h in hits}) == 1 and [h.position for h in hits] == [0, 1, 2]
    # tie order follows canonical POSITION, not the chunk_id text: reverse the ids against the positions
    renamed = [dict(d, chunk_id=f"z{9 - i}") for i, d in enumerate(docs)]  # ids sort in the opposite order
    assert [h.position for h in br.BM25Index(renamed).search("alpha beta")] == [0, 1, 2]
    assert [h.chunk_id for h in br.BM25Index(renamed).search("alpha beta")] == ["z9", "z8", "z7"]


def test_results_are_deterministic_across_builds_and_calls():
    queries = ["retrieval", "self-attention transformers", "documents vectors encoder", "term frequency"]
    first = [[r.to_dict() for r in br.BM25Index(CORPUS).search(q, 5)] for q in queries]
    again = [[r.to_dict() for r in br.BM25Index(CORPUS).search(q, 5)] for q in queries]
    assert first == again
    idx = br.BM25Index(CORPUS)
    assert [idx.search(q, 5) for q in queries] == [idx.search(q, 5) for q in queries]


def test_query_word_order_does_not_change_the_ranking(index):
    a = index.search("dense retrieval encoder documents", 5)
    b = index.search("documents encoder retrieval dense", 5)
    assert [(h.chunk_id, h.score) for h in a] == [(h.chunk_id, h.score) for h in b]


# --------------------------------------------------------------------------- #
# Edge cases
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("query", ["", "   ", "\n\t", "?!.,;", "the of and", "\ue000\ue001"])
def test_empty_or_unsearchable_queries_return_nothing(index, query):
    assert index.search(query) == []
    assert br.bm25_search(query, 3, index=index) == []


@pytest.mark.parametrize("query", [None, 5, ["retrieval"], b"retrieval"])
def test_non_string_queries_raise_type_error(index, query):
    with pytest.raises(TypeError):
        index.search(query)


@pytest.mark.parametrize("top_k", [0, -1, -100, 1.5, 2.0, "3", None, True, False, [3]])
def test_invalid_top_k_raises_value_error(index, top_k):
    with pytest.raises(ValueError, match="top_k"):
        index.search("retrieval", top_k)
    with pytest.raises(ValueError, match="top_k"):
        br.bm25_search("retrieval", top_k, index=index)


def test_numpy_integer_top_k_is_accepted(index):
    assert len(index.search("retrieval", np.int64(1))) == 1


def test_empty_index_is_safe():
    idx = br.BM25Index([])
    assert len(idx) == 0 and idx.search("anything") == [] and idx.scores("x").shape == (0,)
    assert idx.describe()["documents"] == 0 and idx.vocabulary_size == 0
    # regression: an empty index is falsy and must not be swapped for the default (canonical) index
    assert br.bm25_search("retrieval", 3, index=idx) == []


def test_index_where_no_chunk_has_searchable_terms_is_safe():
    idx = br.BM25Index([rec(0, "the of and"), rec(1, "?!?"), rec(2, "")])
    assert len(idx) == 3 and idx.search("the") == [] and idx.search("anything") == []
    assert idx.describe()["documents_without_terms"] == 3


def test_chunk_without_terms_among_normal_chunks():
    idx = br.BM25Index([rec(0, ""), rec(1, "alpha beta"), rec(2, "...")])
    assert [h.position for h in idx.search("alpha")] == [1]


# --------------------------------------------------------------------------- #
# Loading the canonical file; read-only behaviour
# --------------------------------------------------------------------------- #
def write_chunks(path: Path, rows=None):
    path.write_text("".join(json.dumps(r) + "\n" for r in (rows or CORPUS)), encoding="utf-8")


def test_load_index_from_file_and_canonical_file_is_untouched(tmp_path):
    p = tmp_path / "chunks.jsonl"
    write_chunks(p)
    before = p.read_bytes()
    idx = br.load_index(p)
    idx.search("retrieval")
    br.bm25_search("transformers", 2, index=idx)
    assert p.read_bytes() == before and not list(tmp_path.glob("*.tmp"))
    assert idx.source_sha256 == hashlib.sha256(before).hexdigest()
    assert idx.chunk_ids == [r["chunk_id"] for r in CORPUS]


def test_load_index_rejects_bad_files(tmp_path):
    with pytest.raises(ChunkFileError, match="not found"):
        br.load_index(tmp_path / "missing.jsonl")
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"chunk_id": "a", "chunk_text": "x"}\n{broken\n', encoding="utf-8")
    with pytest.raises(ChunkFileError, match="line 2"):
        br.load_index(bad)
    dup = tmp_path / "dup.jsonl"
    write_chunks(dup, [rec(0, "a b"), rec(0, "c d")])
    with pytest.raises(ChunkFileError, match="duplicated"):
        br.load_index(dup)
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    assert br.load_index(empty).search("anything") == []  # an empty chunk file gives a safe empty index


def test_default_index_is_cached_and_rebuilt_when_the_file_changes(tmp_path):
    p = tmp_path / "chunks.jsonl"
    write_chunks(p)
    br._INDEX_CACHE.clear()
    try:
        first = br.get_default_index(p)
        assert br.get_default_index(p) is first  # cached
        write_chunks(p, CORPUS[:3] + [rec(9, "brand new chunk about quantum")])
        second = br.get_default_index(p)
        assert second is not first and len(second) == 4 and second.search("quantum")
        assert br.get_default_index(p, k1=2.0) is not second  # different parameters, different index
    finally:
        br._INDEX_CACHE.clear()


def test_alignment_check_with_embedding_files(tmp_path):
    p = tmp_path / "chunks.jsonl"
    write_chunks(p)
    idx = br.load_index(p)
    emb = tmp_path / "emb"
    emb.mkdir()
    assert br.check_embedding_alignment(idx, emb) == {"checked": False, "reason": "no embedding manifest/mapping found"}
    (emb / "embedding_manifest.json").write_text(json.dumps({"chunks": {"sha256": idx.source_sha256}}), encoding="utf-8")
    ids = [r["chunk_id"] for r in CORPUS]
    (emb / "chunk_embedding_map.jsonl").write_text("".join(json.dumps({"chunk_id": c}) + "\n" for c in ids), encoding="utf-8")
    ok = br.check_embedding_alignment(idx, emb)
    assert ok["chunk_file_sha256_matches_embedding_manifest"] and ok["chunk_ids_and_order_match_embedding_map"]
    (emb / "chunk_embedding_map.jsonl").write_text("".join(json.dumps({"chunk_id": c}) + "\n" for c in ids[::-1]), encoding="utf-8")
    assert not br.check_embedding_alignment(idx, emb)["chunk_ids_and_order_match_embedding_map"]
    snapshot = {f.name: f.read_bytes() for f in emb.iterdir()}
    br.check_embedding_alignment(idx, emb)
    assert {f.name: f.read_bytes() for f in emb.iterdir()} == snapshot  # read-only


def test_cli(tmp_path, capsys):
    p = tmp_path / "chunks.jsonl"
    write_chunks(p)
    assert br.main(["self-attention", "--chunks", str(p), "--top-k", "2"]) == 0
    out = capsys.readouterr().out
    assert "self-attention" in out and "2401.00002" in out and '"documents": 5' in out
    assert br.main(["retrieval", "--chunks", str(p), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["retrieval"][0]["doc_id"] and data["retrieval"][0]["score"] > 0
    assert br.main(["x", "--chunks", str(p), "--top-k", "0"]) == 2
    assert br.main(["x", "--chunks", str(tmp_path / "nope.jsonl")]) == 2


# --------------------------------------------------------------------------- #
# The real canonical corpus (read-only; skipped if absent)
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def real_index():
    if not br.CHUNKS_JSONL.exists():
        pytest.skip("canonical chunks not present")
    return br.load_index()


def test_real_corpus_mapping_and_retrieval(real_index):
    canonical = [json.loads(line)["chunk_id"] for line in br.CHUNKS_JSONL.read_text(encoding="utf-8").splitlines()]
    assert real_index.chunk_ids == canonical and len(set(canonical)) == len(canonical)
    hits = real_index.search("retrieval-augmented generation", top_k=10)
    assert len(hits) == 10 and all(h.score > 0 for h in hits)
    assert sum(h.category == "Retrieval-Augmented Generation" for h in hits) >= 5
    assert real_index.search("retrieval-augmented generation", 10) == hits  # deterministic
    assert real_index.search("") == [] and real_index.search("zzzqqqxxx") == []
    for h in hits:  # every result's metadata comes from its own canonical chunk
        assert real_index.records[h.position].chunk_id == h.chunk_id
    aligned = br.check_embedding_alignment(real_index)
    if aligned["checked"]:
        assert aligned["chunk_ids_and_order_match_embedding_map"] and aligned["chunk_file_sha256_matches_embedding_manifest"]
