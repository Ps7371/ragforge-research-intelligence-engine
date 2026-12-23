"""Tests for src/context_quality.py: bibliography detection and context selection.

``tests/fixtures/bibliography_samples.json`` holds real chunks copied (read-only) from the canonical corpus, each labelled
by reading it: genuine reference lists, and the look-alikes that must NOT be removed (introductions full of in-text
citations, footnote URLs, maths, tables, a table of contents, mixed conclusion + reference chunks).
"""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src import context_quality as cq

FIXTURES = json.loads((Path(__file__).parent / "fixtures" / "bibliography_samples.json").read_text(encoding="utf-8"))
BY_ID = {f["chunk_id"]: f for f in FIXTURES}


def sample(prefix):
    (hit,) = [f for f in FIXTURES if f["chunk_id"].startswith(prefix)]
    return hit


def chunk(prefix_or_text, rank=1, chunk_id=None):
    f = next((x for x in FIXTURES if x["chunk_id"].startswith(prefix_or_text)), None)
    return SimpleNamespace(chunk_id=chunk_id or (f["chunk_id"] if f else f"x-{rank}"), rank=rank,
                           chunk_text=f["chunk_text"] if f else prefix_or_text)


# --------------------------------------------------------------------------- #
# Detection on real corpus examples
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("f", FIXTURES, ids=[f["chunk_id"][:19] for f in FIXTURES])
def test_labelled_real_chunks(f):
    a = cq.assess_text(f["chunk_text"])
    assert a.is_bibliography is f["is_bibliography"], f["note"]


def test_the_two_reference_chunks_that_polluted_the_rag_answer_are_detected_with_strong_evidence():
    for prefix in ("2610.29722v1-c0034", "2610.29722v1-c0036"):
        a = cq.assess_text(sample(prefix)["chunk_text"])
        assert a.is_bibliography and a.reason == "strong_text_evidence" and a.score >= cq.DEFAULT_THRESHOLD + cq.STRONG_MARGIN
        assert a.cite_evidence >= 0.7 and a.prose_evidence >= 0.8


def test_reference_styles_ieee_acl_bracket_label_and_physics_are_all_recognised():
    for prefix in ("2402.09269v2-c0022", "2107.02192v3-c0039", "2501.09223v4-c0547", "1908.00868v2-c0023", "2306.03314v1-c0025"):
        assert cq.assess_text(sample(prefix)["chunk_text"]).is_bibliography, prefix


@pytest.mark.parametrize("prefix, why", [
    ("2504.03524v2-c0005", "dense in-text (Author et al., year) citations"), ("2402.11035v3-c0002", "intro prose with citations"),
    ("2309.03409v3-c0002", "intro with arXiv id header and citations"), ("2103.00112v3-c0001", "numeric in-text citations"),
    ("2312.03815v2-c0008", "footnote URLs"), ("2409.02668v2-c0835", "maths"), ("2107.02192v3-c0025", "numeric table"),
    ("2309.03409v3-c0071", "score table"), ("2409.02668v2-c0009", "table of contents"), ("2412.15246v1-c0031", "figure text"),
    ("1908.04211v4-c0004", "equations")])
def test_legitimate_content_with_years_urls_or_few_words_is_never_removed(prefix, why):
    a = cq.assess_text(sample(prefix)["chunk_text"])
    assert not a.is_bibliography, why


def test_text_without_citation_strings_is_never_flagged_however_unlike_prose_it_looks():
    for prefix in ("2409.02668v2-c0835", "2107.02192v3-c0025", "2409.02668v2-c0009"):
        a = cq.assess_text(sample(prefix)["chunk_text"])
        assert a.reason == "no_citation_string_evidence" and a.prose_evidence >= 0.9  # reads badly, but cites nothing


def test_in_text_citations_lower_the_score_and_reference_entries_do_not_count_as_in_text():
    prose = cq.text_signals(sample("2504.03524v2-c0005")["chunk_text"])
    refs = cq.text_signals(sample("2610.29722v1-c0034")["chunk_text"])
    assert prose.intext_per_1k > 5 and refs.intext_per_1k < 1
    assert prose.years_per_1k > refs.years_per_1k  # more years in the prose than in the reference list


def test_mixed_chunks_are_kept_because_they_contain_real_content():
    for prefix in ("2402.09269v2-c0020", "2103.00112v3-c0024"):
        a = cq.assess_text(sample(prefix)["chunk_text"])
        assert not a.is_bibliography and a.reason == "mixed_prose_and_references"
        assert cq.has_prose_section(sample(prefix)["chunk_text"])
    assert not cq.has_prose_section(sample("2610.29722v1-c0034")["chunk_text"])


def test_known_limitation_reference_entries_without_venue_words_are_kept():
    f = sample("2311.09410v4-c0020")
    assert f["is_bibliography"] is False and "KNOWN LIMITATION" in f["note"]  # documented, conservative direction


def test_prose_that_mentions_venues_years_and_an_arxiv_id_in_passing_stays():
    text = ("Retrieval-augmented generation was introduced by Lewis et al. (2020) and extended in several directions. "
            "In particular, the approach of Guu et al. (2020), published at ICML 2020, pre-trains the retriever jointly with the "
            "language model, while the method described in arXiv:2005.11401 keeps the retriever fixed. We evaluate on the "
            "benchmarks used at EMNLP 2021 and NeurIPS 2022, and we find that the choice of retriever matters more than the "
            "size of the generator in most of the settings that we studied, which is consistent with earlier observations.")
    a = cq.assess_text(text)
    assert not a.is_bibliography and a.reason in ("below_threshold", "no_citation_string_evidence")


def test_short_text_and_non_strings():
    short = "Smith, J. 2020. A paper. In Proceedings of ACL."
    assert cq.assess_text(short).reason == "too_short_to_judge" and not cq.assess_text(short).is_bibliography
    assert not cq.assess_text("").is_bibliography
    with pytest.raises(TypeError):
        cq.assess_text(None)


def test_threshold_moves_the_decision_and_is_validated():
    c36 = sample("2610.29722v1-c0036")["chunk_text"]  # score about 0.86
    assert cq.assess_text(c36, threshold=0.55).is_bibliography
    assert not cq.assess_text(c36, threshold=0.80).is_bibliography  # borderline without neighbours: kept
    assert cq.assess_text(c36, threshold=0.80).reason == "borderline_needs_neighbour"
    for bad in (0, -0.1, 1.5, True, "0.5", None, float("nan")):
        with pytest.raises(ValueError):
            cq.BibliographyDetector([], threshold=bad)


def test_assessment_is_deterministic_and_serialisable():
    text = sample("2610.29722v1-c0034")["chunk_text"]
    assert cq.assess_text(text) == cq.assess_text(text)
    d = cq.assess_text(text).to_dict()
    assert json.loads(json.dumps(d))["is_bibliography"] is True and set(d) >= {"score", "reason", "cite_evidence"}


# --------------------------------------------------------------------------- #
# Neighbouring chunks
# --------------------------------------------------------------------------- #
def records(doc, *items):
    return [{"chunk_id": cid, "arxiv_id": doc, "chunk_index": i, "chunk_text": text} for i, (cid, text) in enumerate(items)]


C34, C36, C39 = (sample(p)["chunk_text"] for p in ("2610.29722v1-c0034", "2610.29722v1-c0036", "2107.02192v3-c0039"))
PROSE = sample("2305.06983v2-c0006")["chunk_text"]


def test_borderline_chunk_inside_a_reference_run_is_accepted_but_an_isolated_one_is_kept():
    det = cq.BibliographyDetector(records("D", ("a", C34), ("b", C36), ("c", C39)), threshold=0.80)
    assert [det.assess(SimpleNamespace(chunk_id=i, chunk_text=t)).is_bibliography for i, t in
            (("a", C34), ("b", C36), ("c", C39))] == [True, True, True]
    b = det.assess(SimpleNamespace(chunk_id="b", chunk_text=C36))
    assert b.reason == "text_and_neighbour_evidence" and b.neighbour_support is True
    alone = cq.BibliographyDetector(records("E", ("only", C36)), threshold=0.80)
    a = alone.assess(SimpleNamespace(chunk_id="only", chunk_text=C36))
    assert not a.is_bibliography and a.reason == "borderline_no_neighbour_support" and a.neighbour_support is False
    surrounded_by_prose = cq.BibliographyDetector(records("F", ("p1", PROSE), ("x", C36), ("p2", PROSE)), threshold=0.80)
    assert not surrounded_by_prose.assess(SimpleNamespace(chunk_id="x", chunk_text=C36)).is_bibliography


def test_a_chunk_between_two_reference_chunks_is_accepted_even_below_the_threshold():
    det = cq.BibliographyDetector(records("D", ("a", C34), ("b", C36), ("c", C34)), threshold=0.90)
    mid = det.assess(SimpleNamespace(chunk_id="b", chunk_text=C36))  # score 0.86 < 0.90
    assert mid.is_bibliography and mid.reason == "between_bibliography_chunks"
    one_side = cq.BibliographyDetector(records("D", ("a", C34), ("b", C36), ("c", PROSE)), threshold=0.90)
    assert not one_side.assess(SimpleNamespace(chunk_id="b", chunk_text=C36)).is_bibliography


def test_neighbours_never_turn_tables_or_prose_into_bibliography():
    table = sample("2107.02192v3-c0025")["chunk_text"]
    det = cq.BibliographyDetector(records("D", ("a", C34), ("t", table), ("b", C36)))
    a = det.assess(SimpleNamespace(chunk_id="t", chunk_text=table))
    assert not a.is_bibliography and a.reason == "no_citation_string_evidence"
    det2 = cq.BibliographyDetector(records("D", ("a", C34), ("p", PROSE), ("b", C36)))
    assert not det2.assess(SimpleNamespace(chunk_id="p", chunk_text=PROSE)).is_bibliography


def test_neighbour_information_is_used_only_when_the_chunk_matches_the_canonical_file_exactly():
    det = cq.BibliographyDetector(records("D", ("a", C34), ("b", C36), ("c", C39)), threshold=0.80)
    stale = SimpleNamespace(chunk_id="b", chunk_text=C36 + " edited")
    assert det.assess(stale).neighbour_support is None  # text-only
    unknown = SimpleNamespace(chunk_id="not-in-file", chunk_text=C36)
    assert det.assess(unknown).neighbour_support is None and not det.assess(unknown).is_bibliography


def test_detector_without_records_works_from_text_alone_and_ignores_bad_records():
    det = cq.BibliographyDetector([{"chunk_id": 5}, {}, {"chunk_id": "a", "arxiv_id": "D", "chunk_index": "1", "chunk_text": "x"}])
    assert len(det) == 0
    assert det.assess(SimpleNamespace(chunk_id="z", chunk_text=C34)).is_bibliography


def test_from_file_and_default_detector_cache(tmp_path, monkeypatch):
    path = tmp_path / "chunks.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records("D", ("a", C34), ("b", PROSE))), encoding="utf-8")
    assert len(cq.BibliographyDetector.from_file(path)) == 2
    monkeypatch.setattr(cq, "_DETECTORS", {})
    assert cq.get_default_detector(path) is cq.get_default_detector(path) and len(cq.get_default_detector(path)) == 2
    assert cq.get_default_detector(path, threshold=0.7) is not cq.get_default_detector(path)
    missing = cq.get_default_detector(tmp_path / "nope.jsonl")  # a missing file degrades to text-only evidence
    assert len(missing) == 0 and missing.assess(SimpleNamespace(chunk_id="q", chunk_text=C34)).is_bibliography
    bad = tmp_path / "bad.jsonl"
    bad.write_text("not json\n", encoding="utf-8")
    assert len(cq.get_default_detector(bad)) == 0


# --------------------------------------------------------------------------- #
# Selection
# --------------------------------------------------------------------------- #
def ranked(*texts):
    return [SimpleNamespace(chunk_id=f"c{i}", rank=i, chunk_text=t) for i, t in enumerate(texts, start=1)]


DET = cq.BibliographyDetector()


def test_selection_removes_bibliography_keeps_rank_order_and_backfills_from_the_pool():
    pool = ranked(PROSE, C34, C36, PROSE + " two", PROSE + " three", PROSE + " four", C39)
    sel = cq.select_context_chunks(pool, 4, detector=DET, query="What is RAG?")
    assert [c.chunk_id for c in sel.kept] == ["c1", "c4", "c5", "c6"]  # the references at ranks 2-3 made room for ranks 4-6
    assert [(d.chunk_id, d.rank, d.reason) for d in sel.removed] == [("c2", 2, "strong_text_evidence"), ("c3", 3, "strong_text_evidence")]
    assert sel.filter_applied and sel.filter_skipped_reason is None and sel.pool_size == 7
    assert [d.kept for d in sel.decisions] == [True, False, False, True, True, True]  # c7 was never examined
    assert all(not d.kept for d in sel.removed) and sel.removed[0].assessment.is_bibliography


def test_selection_with_nothing_to_remove_is_the_plain_top_n():
    pool = ranked(*[PROSE + f" {i}" for i in range(8)])
    sel = cq.select_context_chunks(pool, 5, detector=DET)
    assert [c.chunk_id for c in sel.kept] == [f"c{i}" for i in range(1, 6)] and sel.removed == ()


def test_selection_returns_fewer_chunks_when_the_pool_runs_out_of_real_content():
    sel = cq.select_context_chunks(ranked(PROSE, C34, C36), 5, detector=DET)
    assert [c.chunk_id for c in sel.kept] == ["c1"] and len(sel.removed) == 2  # never padded with references


def test_selection_of_only_bibliography_keeps_nothing():
    sel = cq.select_context_chunks(ranked(C34, C36), 5, detector=DET)
    assert sel.kept == () and len(sel.removed) == 2


def test_selection_can_be_disabled_or_skipped_for_questions_about_references():
    pool = ranked(C34, PROSE, C36)
    off = cq.select_context_chunks(pool, 2, detector=DET, enabled=False)
    assert [c.chunk_id for c in off.kept] == ["c1", "c2"] and not off.filter_applied and off.filter_skipped_reason == "disabled"
    ask = cq.select_context_chunks(pool, 2, detector=DET, query="Which papers does the survey cite? List the references.")
    assert [c.chunk_id for c in ask.kept] == ["c1", "c2"] and ask.filter_skipped_reason == "query_asks_for_references"
    assert ask.removed == ()


@pytest.mark.parametrize("query, expected", [
    ("What references does this paper list?", True), ("Show me the bibliography of the RAG survey", True),
    ("Which papers are cited by the Self-RAG paper?", True), ("who cites DPR", True), ("list the works cited", True),
    ("What is retrieval augmented generation?", False), ("How do models generate citations for their answers?", False),
    ("How do transformer models use self-attention?", False), ("", False), (None, False)])
def test_query_wants_references(query, expected):
    assert cq.query_wants_references(query) is expected


def test_selection_input_validation():
    for n in (0, -1, 2.5, True, None):
        with pytest.raises(ValueError):
            cq.select_context_chunks(ranked(PROSE), n, detector=DET)
    assert cq.select_context_chunks([], 3, detector=DET).kept == ()


def test_decisions_serialise():
    sel = cq.select_context_chunks(ranked(C34, PROSE), 1, detector=DET)
    assert json.loads(json.dumps([d.to_dict() for d in sel.decisions]))[0]["kept"] is False


# --------------------------------------------------------------------------- #
# The real corpus (read-only; skipped if absent)
# --------------------------------------------------------------------------- #
CHUNKS = Path(__file__).resolve().parents[1] / "data" / "processed" / "chunks.jsonl"


@pytest.mark.skipif(not CHUNKS.exists(), reason="canonical chunks not present")
def test_real_corpus_flags_contiguous_reference_runs_and_never_touches_the_file():
    before = hashlib.sha256(CHUNKS.read_bytes()).hexdigest()
    det = cq.BibliographyDetector.from_file(CHUNKS)
    rows = [json.loads(line) for line in CHUNKS.read_text(encoding="utf-8").splitlines() if line.strip()]
    flagged = {r["chunk_id"] for r in rows if det.assess(SimpleNamespace(chunk_id=r["chunk_id"], chunk_text=r["chunk_text"])).is_bibliography}
    assert 0.08 < len(flagged) / len(rows) < 0.20  # reference lists are a minority of every paper
    pos = {(r["arxiv_id"], r["chunk_index"]): r["chunk_id"] for r in rows}
    where = {r["chunk_id"]: (r["arxiv_id"], r["chunk_index"]) for r in rows}
    isolated = [c for c in flagged if not any(pos.get((where[c][0], where[c][1] + d)) in flagged for d in (-1, 1))]
    assert len(isolated) <= 0.02 * len(flagged)  # bibliographies run across consecutive chunks
    # the two chunks behind the Phase 10 RAG answer problem
    assert {"2610.29722v1-c0034-e28bd03c", "2610.29722v1-c0036-212dc904"} <= flagged
    # chunks the earlier year/venue regex wrongly suspected are real content
    assert not flagged & {"1908.04211v4-c0004-bcd8f644", "2103.00112v3-c0001-3ca91942", "2312.03815v2-c0047-a1fcc943",
                          "2305.06983v2-c0004-81acb72f", "2305.06983v2-c0006-3b07a7bc"}
    assert hashlib.sha256(CHUNKS.read_bytes()).hexdigest() == before
