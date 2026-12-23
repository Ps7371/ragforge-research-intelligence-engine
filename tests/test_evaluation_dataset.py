"""Tests for src/evaluation/dataset.py and for the integrity of the real evaluation dataset file (read-only)."""

import copy
import json

import pytest

from src.evaluation import dataset as ds


def judgment(chunk_id="2401.00001v1-c0001-aaaa1111", doc="2401.00001", grade=3, **kw):
    base = {"chunk_id": chunk_id, "document_id": doc, "chunk_index": 1, "grade": grade, "rationale": "r",
            "judgment_source": "pooled_review", "chunk_text_sha256": "0" * 64}
    base.update(kw)
    return base


def raw_query(**kw):
    j = judgment()
    base = {"dataset_version": "1.0.0", "query_id": "q1", "question": "What is RAG?", "category": "Retrieval-Augmented Generation",
            "question_type": "factual", "difficulty": "easy", "answerable": True, "unanswerable_reason": None,
            "reference_answer": "ref", "expected_key_points": ["a point"], "relevant_chunk_ids": [j["chunk_id"]],
            "relevant_document_ids": ["2401.00001"], "relevance_judgments": [j],
            "annotation": {"status": "ai_annotated_pending_human_review", "human_reviewed": False}}
    base.update(kw)
    return base


def unanswerable(**kw):
    base = raw_query(query_id="q2", question_type="unanswerable", answerable=False, unanswerable_reason="not in the corpus",
                     reference_answer=None, expected_key_points=[], relevant_chunk_ids=[], relevant_document_ids=[],
                     relevance_judgments=[judgment(grade=0)])
    base.update(kw)
    return base


def write(tmp_path, *rows):
    p = tmp_path / "d.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return p


# --------------------------------------------------------------------------- #
# parse_query
# --------------------------------------------------------------------------- #
def test_valid_answerable_and_unanswerable_queries_parse():
    q = ds.parse_query(raw_query())
    assert q.has_relevant and q.grades == {"2401.00001v1-c0001-aaaa1111": 3} and not q.human_reviewed
    u = ds.parse_query(unanswerable())
    assert not u.has_relevant and u.unanswerable_reason


@pytest.mark.parametrize("field", ["query_id", "question", "category", "relevance_judgments", "annotation", "reference_answer"])
def test_missing_fields_are_reported(field):
    r = raw_query()
    del r[field]
    with pytest.raises(ds.DatasetError, match="missing"):
        ds.parse_query(r)


@pytest.mark.parametrize("change, match", [
    ({"category": "Cooking"}, "category"),
    ({"question_type": "weird"}, "question_type"),
    ({"difficulty": "extreme"}, "difficulty"),
    ({"question": "  "}, "empty question"),
    ({"query_id": ""}, "empty query_id"),
    ({"answerable": "yes"}, "boolean"),
    ({"reference_answer": ""}, "reference_answer"),
    ({"expected_key_points": []}, "expected_key_points"),
    ({"question_type": "unanswerable"}, "unanswerable"),
    ({"relevant_chunk_ids": []}, "disagree"),
    ({"relevant_document_ids": ["9999.99999"]}, "disagree"),
])
def test_invalid_answerable_queries_are_rejected(change, match):
    with pytest.raises(ds.DatasetError, match=match):
        ds.parse_query(raw_query(**change))


@pytest.mark.parametrize("grade", [4, -1, 2.0, "3", None, True])
def test_invalid_grades_are_rejected(grade):
    r = raw_query()
    r["relevance_judgments"][0]["grade"] = grade
    with pytest.raises(ds.DatasetError, match="grade"):
        ds.parse_query(r)


def test_duplicate_judgments_are_rejected():
    r = raw_query()
    r["relevance_judgments"].append(judgment(grade=1))
    with pytest.raises(ds.DatasetError, match="more than once"):
        ds.parse_query(r)


def test_judgment_must_belong_to_its_document_and_have_a_known_source():
    with pytest.raises(ds.DatasetError, match="does not belong"):
        ds.parse_query(raw_query(relevance_judgments=[judgment(doc="1111.11111")], relevant_document_ids=["1111.11111"]))
    r = raw_query()
    r["relevance_judgments"][0]["judgment_source"] = "vibes"
    with pytest.raises(ds.DatasetError, match="judgment_source"):
        ds.parse_query(r)


def test_unanswerable_needs_a_reason_and_no_relevant_chunks():
    with pytest.raises(ds.DatasetError, match="unanswerable_reason"):
        ds.parse_query(unanswerable(unanswerable_reason=" "))
    with pytest.raises(ds.DatasetError, match="must not have relevant"):
        ds.parse_query(unanswerable(relevance_judgments=[judgment()], relevant_chunk_ids=["2401.00001v1-c0001-aaaa1111"],
                                    relevant_document_ids=["2401.00001"]))
    with pytest.raises(ds.DatasetError, match="question_type"):
        ds.parse_query(unanswerable(question_type="factual"))


def test_labels_are_never_silently_repaired():
    """A derived field that disagrees with the judgments is an error, not something the loader fixes up."""
    r = raw_query()
    r["relevant_chunk_ids"] = ["2401.00001v1-c0009-ffff0000"]
    with pytest.raises(ds.DatasetError):
        ds.parse_query(r)


# --------------------------------------------------------------------------- #
# load_dataset
# --------------------------------------------------------------------------- #
def test_load_dataset_hash_summary_and_select(tmp_path):
    p = write(tmp_path, raw_query(), unanswerable())
    d = ds.load_dataset(p)
    assert len(d) == 2 and d.sha256 == ds.sha256_file(p)
    s = d.summary()
    assert (s["queries"], s["answerable"], s["unanswerable"], s["judged_relevant_chunks"]) == (2, 1, 1, 1)
    assert [q.query_id for q in d.select(["q2"])] == ["q2"] and [q.query_id for q in d.select(limit=1)] == ["q1"]
    assert [q.query_id for q in d.select(["q2", "q1"])] == ["q1", "q2"]  # dataset order, deterministic
    with pytest.raises(ds.DatasetError, match="unknown query id"):
        d.select(["q9"])
    for bad in (0, -1, 1.5, True):
        with pytest.raises(ds.DatasetError, match="limit"):
            d.select(limit=bad)


def test_load_dataset_errors(tmp_path):
    with pytest.raises(ds.DatasetError, match="not found"):
        ds.load_dataset(tmp_path / "nope.jsonl")
    with pytest.raises(ds.DatasetError, match="empty"):
        ds.load_dataset(write(tmp_path))
    bad = tmp_path / "bad.jsonl"
    bad.write_text("{oops\n", encoding="utf-8")
    with pytest.raises(ds.DatasetError, match="line 1: invalid JSON"):
        ds.load_dataset(bad)
    with pytest.raises(ds.DatasetError, match="duplicate query_id"):
        ds.load_dataset(write(tmp_path, raw_query(), raw_query()))


def test_loading_never_modifies_the_file(tmp_path):
    p = write(tmp_path, raw_query())
    before = p.read_bytes()
    ds.load_dataset(p)
    assert p.read_bytes() == before


# --------------------------------------------------------------------------- #
# verify_against_chunks
# --------------------------------------------------------------------------- #
def test_verify_against_chunks_detects_missing_moved_and_changed_chunks(tmp_path):
    text = "chunk text"
    j = judgment(chunk_text_sha256=ds.sha256_text(text))
    d = ds.load_dataset(write(tmp_path, raw_query(relevance_judgments=[j])))
    chunks = tmp_path / "chunks.jsonl"

    def put(**kw):
        row = {"chunk_id": j["chunk_id"], "arxiv_id": "2401.00001", "chunk_text": text}
        row.update(kw)
        chunks.write_text(json.dumps(row) + "\n", encoding="utf-8")

    put()
    assert ds.verify_against_chunks(d, chunks) == []
    put(chunk_text="edited")
    assert "text changed" in ds.verify_against_chunks(d, chunks)[0]
    put(arxiv_id="9999.99999")
    assert "belongs to" in ds.verify_against_chunks(d, chunks)[0]
    put(chunk_id="2401.00001v1-c0002-bbbb2222")
    assert "not in the canonical chunk file" in ds.verify_against_chunks(d, chunks)[0]


# --------------------------------------------------------------------------- #
# The real dataset
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def real():
    if not ds.DATASET_PATH.is_file():
        pytest.skip("evaluation dataset not present")
    return ds.load_dataset()


def test_real_dataset_loads_and_has_the_documented_shape(real):
    s = real.summary()
    assert 30 <= s["queries"] <= 50
    assert s["answerable"] > 0 and s["unanswerable"] > 0
    assert set(s["by_category"]) == set(ds.CATEGORIES), "every one of the six categories must be covered"
    assert set(s["by_type"]) <= set(ds.QUESTION_TYPES)
    ids = [q.query_id for q in real.queries]
    assert len(set(ids)) == len(ids)


def test_real_dataset_is_honest_about_human_review(real):
    """The labels were written by an AI assistant; the dataset must say so until a human actually reviews them."""
    for q in real.queries:
        a = q.annotation
        if not a["human_reviewed"]:
            assert "pending_human_review" in a["status"], q.query_id
            assert not any(j.judgment_source == "human_review" for j in q.judgments), q.query_id


def test_real_dataset_unanswerable_queries_have_reasons_and_no_relevant_chunks(real):
    una = [q for q in real.queries if not q.answerable]
    assert una
    for q in una:
        assert q.unanswerable_reason and len(q.unanswerable_reason) > 20 and not q.relevant_set and q.reference_answer is None


def test_real_dataset_answerable_queries_have_graded_relevant_chunks_and_key_points(real):
    for q in real.queries:
        if q.answerable:
            assert q.relevant_set and q.expected_key_points and q.reference_answer
            assert set(q.relevant_chunk_ids) == set(q.relevant_set)
            assert all(j.rationale.strip() for j in q.judgments), q.query_id
            assert any(j.grade == 3 for j in q.judgments) or any(j.grade == 2 for j in q.judgments)


def test_real_dataset_has_graded_not_just_binary_labels(real):
    grades = {j.grade for q in real.queries for j in q.judgments}
    assert {0, 1, 2, 3} <= grades


def test_real_dataset_is_consistent_with_the_canonical_chunks(real):
    if not ds.CHUNKS_PATH.is_file():
        pytest.skip("canonical chunks not present")
    assert ds.verify_against_chunks(real) == []


def test_real_dataset_does_not_leak_secrets(real):
    text = ds.DATASET_PATH.read_text(encoding="utf-8")
    for needle in ("gsk_", "AIza", "api_key", "API_KEY", "@hcltech"):
        assert needle not in text


def test_parse_is_deterministic_and_does_not_share_state(real):
    again = ds.load_dataset()
    assert again.sha256 == real.sha256 and [q.query_id for q in again.queries] == [q.query_id for q in real.queries]
    assert copy.deepcopy(again.summary()) == real.summary()
