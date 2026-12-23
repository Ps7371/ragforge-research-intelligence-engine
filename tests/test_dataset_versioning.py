"""Dataset versions (v1 Phase 11, v2 Phase 12), hashes, manifest, baseline immutability and the v2 build.

Part of these tests read the real committed files read-only (v1, the archive, v2, the manifest); none writes to them.
"""

import copy
import json
import re
from pathlib import Path

import pytest

from src.evaluation import build_v2 as b2
from src.evaluation import dataset as ds
from src.evaluation import versioning as ver

V1_SHA = "02de8c3b776b6f94f9ca753b59aef3cfc2993617ccd8ae586556cd7ba6347dae"
ARCHIVE = ds.EVAL_DIR / "archive" / "phase_11_baseline"


def toks(s):
    return set(re.findall(r"[a-z0-9]+", s.lower()))


# --------------------------------------------------------------------------- #
# Baseline immutability
# --------------------------------------------------------------------------- #
def test_v1_dataset_is_byte_identical_to_the_phase_11_baseline():
    assert ds.sha256_file(ver.VERSION_FILES["v1"]) == V1_SHA
    assert ds.sha256_file(ARCHIVE / "evaluation_dataset_v1.jsonl") == V1_SHA
    assert ver.v1_is_unchanged()


def test_archive_manifest_hashes_match_every_archived_file():
    m = json.loads((ARCHIVE / "MANIFEST.json").read_text(encoding="utf-8-sig"))
    assert m["dataset_version"] == "v1" and len(m["files"]) >= 9
    assert "evaluation_dataset_v1.jsonl" in {f["path"] for f in m["files"]}
    for f in m["files"]:
        p = ARCHIVE / f["path"]
        assert ds.sha256_file(p) == f["sha256"] and p.stat().st_size == f["bytes"], f["path"]


def test_phase_11_result_files_are_unchanged_since_archiving():
    m = json.loads((ARCHIVE / "MANIFEST.json").read_text(encoding="utf-8-sig"))
    live = ds.EVAL_DIR / "results"
    for f in m["files"]:
        if f["path"].startswith("results/"):
            assert ds.sha256_file(live / Path(f["path"]).name) == f["sha256"], f["path"]

def test_v1_labels_are_unchanged_in_v2():
    v1 = ver.VERSION_FILES["v1"].read_bytes()
    v2 = ver.VERSION_FILES["v2"].read_bytes()
    assert v2.startswith(v1)  # Phase 11 lines are a byte-for-byte prefix: no label, rationale or hash was touched
    d1, d2 = ds.load_dataset(ver.VERSION_FILES["v1"]), ds.load_dataset(ver.VERSION_FILES["v2"])
    b2_by = d2.by_id()
    for q in d1.queries:
        assert b2_by[q.query_id].judgments == q.judgments and b2_by[q.query_id].relevant_chunk_ids == q.relevant_chunk_ids


def test_unknown_dataset_version_is_rejected():
    with pytest.raises(ver.VersionError, match="unknown dataset version"):
        ver.dataset_path("v9")  # v3 became a registered version in Phase 13


# --------------------------------------------------------------------------- #
# v2 content
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def v2():
    return ds.load_dataset(ver.VERSION_FILES["v2"])


def test_v2_size_and_balance(v2):
    s = v2.summary()
    assert s["queries"] >= 100 and s["unanswerable"] >= 15 and s["answerable"] >= 80
    assert set(s["by_category"]) == set(ds.CATEGORIES) and min(s["by_category"].values()) >= 15
    assert {"factual", "conceptual", "technical", "comparison", "multi_passage", "unanswerable"} <= set(s["by_type"])
    assert set(s["by_difficulty"]) == set(ds.DIFFICULTIES)


def test_v2_is_consistent_with_the_canonical_chunks(v2):
    assert ds.verify_against_chunks(v2) == []


def test_v2_new_queries_are_ai_labelled_never_human(v2):
    new = [q for q in v2.queries if q.annotation.get("proposal_id")]
    assert len(new) == len(v2) - 36 and new
    for q in new:
        assert not q.human_reviewed and q.annotation["status"] == "ai_annotated_pending_human_review"
        assert all(j.judgment_source != "human_review" for j in q.judgments)
        assert q.judgments and q.judgments[0].judgment_source == "seed_chunk_review" or not q.answerable
    assert not any(q.human_reviewed for q in v2.queries)


def test_v2_has_no_exact_or_near_duplicate_questions(v2):
    qs = [(q.query_id, toks(q.question)) for q in v2.queries]
    assert len({q.question.lower() for q in v2.queries}) == len(v2)
    for i, (a, ta) in enumerate(qs):
        for b, tb in qs[i + 1:]:
            assert len(ta & tb) / len(ta | tb) < 0.6, (a, b)


def test_v2_answerable_questions_are_traceable_and_not_over_labelled(v2):
    docs = {}
    for q in v2.queries:
        if not q.answerable:
            assert q.unanswerable_reason and not q.relevant_chunk_ids
            continue
        assert q.reference_answer and q.expected_key_points and q.relevant_chunk_ids
        docs.setdefault(q.category, set()).update(q.relevant_document_ids)
    for q in v2.queries:  # not "every chunk of the relevant document"
        if q.answerable and q.annotation.get("proposal_id"):
            assert len(q.relevant_chunk_ids) <= 6
    assert all(len(d) >= 5 for d in docs.values())  # papers vary within every category


def test_proposal_file_is_ai_generated_and_unvalidated():
    rows = b2.load_proposals()
    assert len(rows) == 68
    assert all(r["human_validated"] is False and r["status"] == "proposed_ai_unvalidated" for r in rows)
    ids = [r["proposed_query_id"] for r in rows]
    assert ids == sorted(ids) and ids[0] == "q037" and len(set(ids)) == len(ids)
    for r in rows:
        assert r["answerable"] == bool(r["seed_chunks"]) and bool(r["answerable"]) == (r["question_type"] != "unanswerable")


# --------------------------------------------------------------------------- #
# Manifest
# --------------------------------------------------------------------------- #
def test_manifest_matches_the_files_and_records_required_fields():
    m = ver.read_manifest()
    assert ver.verify_manifest(m) == []
    v1, v2e = m["versions"]["v1"], m["versions"]["v2"]
    assert v1["sha256"] == V1_SHA and v1["queries"] == 36 and v1["answerable"] == 32 and v1["unanswerable"] == 4
    assert v1["judgments"] == 367 and v1["dataset_semver"] == "1.0.0" and v2e["dataset_semver"] == "2.0.0"
    for e in (v1, v2e):
        for key in ("version", "sha256", "queries", "answerable", "unanswerable", "human_reviewed_judgments",
                    "pending_human_review_judgments", "annotation_scale", "created", "review_status"):
            assert key in e
        assert e["human_reviewed_judgments"] + e["pending_human_review_judgments"] == e["judgments"]
        assert e["annotation_scale"]["2"] == "relevant" and e["annotation_scale"]["binary_relevant_threshold"] == 2
    assert v2e["sha256"] == ds.sha256_file(ver.VERSION_FILES["v2"]) and v2e["sha256"] != v1["sha256"]


def test_manifest_detects_a_changed_dataset(tmp_path, monkeypatch):
    m = copy.deepcopy(ver.read_manifest())
    m["versions"]["v2"]["sha256"] = "0" * 64
    problems = ver.verify_manifest(m)
    assert len(problems) == 1 and problems[0].startswith("v2: sha256 differs")
    m2 = {"versions": {"v9": {"sha256": "x"}}}
    assert "unknown dataset version" in ver.verify_manifest(m2)[0]
    fake = tmp_path / "nope.jsonl"
    monkeypatch.setitem(ver.VERSION_FILES, "v2", fake)
    assert "dataset file missing" in ver.verify_manifest(ver.read_manifest())[0]


def test_version_stamp_names_version_and_hash(v2):
    st = ver.version_stamp("v2", v2)
    assert st["dataset_version"] == "v2" and st["dataset_sha256"] == v2.sha256 and st["queries"] == len(v2)


def test_describe_version_counts_judgments_by_source():
    e = ver.describe_version("v1", created="2026-12-20")
    assert sum(e["judgments_by_source"].values()) == 367 and set(e["judgments_by_source"]) <= set(ds.JUDGMENT_SOURCES)
    assert e["human_reviewed_judgments"] == 0 and e["review_status"] == "ai_annotated_pending_human_review"
    e2 = ver.describe_version("v1", review={"human_reviewed_judgments": 10})
    assert e2["pending_human_review_judgments"] == 357 and e2["review_status"] == "partially_human_reviewed"


# --------------------------------------------------------------------------- #
# Build logic on small inputs
# --------------------------------------------------------------------------- #
DOC = "2401.00001"
CH = {f"{DOC}v1-c{n:04d}-{n:08x}": {"arxiv_id": DOC, "chunk_index": n, "chunk_text": f"chunk text {n}"} for n in range(1, 9)}


def cid(n):
    return f"{DOC}v1-c{n:04d}-{n:08x}"


def proposal(qid, answerable=True, **kw):
    seeds = [{"chunk_id": cid(1), "document_id": DOC, "chunk_index": 1, "provisional_grade": 3, "rationale": "seed",
              "chunk_text_sha256": ds.sha256_text("chunk text 1")}] if answerable else []
    p = {"proposal_id": "p" + qid[1:], "proposed_query_id": qid, "category": "Machine Learning",
         "question_type": "factual" if answerable else "unanswerable", "difficulty": "easy", "question": f"question {qid}?",
         "answerable": answerable, "status": "proposed_ai_unvalidated", "human_validated": False, "seed_chunks": seeds,
         "reference_answer": "ref" if answerable else None, "expected_key_points": ["kp"] if answerable else [],
         "unanswerable_reason": None if answerable else "not in corpus"}
    p.update(kw)
    return p


@pytest.fixture()
def v1_file(tmp_path):
    p = tmp_path / "v1.jsonl"
    rec = {"dataset_version": "1.0.0", "query_id": "q001", "question": "old?", "category": "Machine Learning", "question_type": "factual",
           "difficulty": "easy", "answerable": True, "unanswerable_reason": None, "reference_answer": "a", "expected_key_points": ["k"],
           "relevant_chunk_ids": [cid(2)], "relevant_document_ids": [DOC],
           "relevance_judgments": [{"chunk_id": cid(2), "document_id": DOC, "chunk_index": 2, "grade": 3, "rationale": "r",
                                    "judgment_source": "pooled_review", "chunk_text_sha256": ds.sha256_text("chunk text 2")}],
           "annotation": {"status": "x", "human_reviewed": False}}
    p.write_bytes((json.dumps(rec) + "\n").encode())
    return p


def test_build_keeps_v1_bytes_and_appends_new_queries(v1_file, tmp_path):
    data = b2.build_v2_bytes(v1_file, [proposal("q002"), proposal("q003", answerable=False)], chunks=CH)
    assert data.startswith(v1_file.read_bytes())
    out = tmp_path / "v2.jsonl"
    out.write_bytes(data)
    d = ds.load_dataset(out)
    assert [q.query_id for q in d.queries] == ["q001", "q002", "q003"]
    new = json.loads(data.decode().splitlines()[1])
    assert new["dataset_version"] == "2.0.0" and new["introduced_in"] == "phase_12" and new["annotation"]["human_reviewed"] is False
    assert new["relevance_judgments"][0]["judgment_source"] == "seed_chunk_review"


def test_build_adds_pooled_grades_without_overriding_the_seed(v1_file):
    ai = {"q002": {cid(1): {"grade": 0, "rationale": "x"}, cid(3): {"grade": 2, "rationale": "also answers"},
                   cid(4): {"grade": 1, "rationale": "background"}}}
    rec = json.loads(b2.build_v2_bytes(v1_file, [proposal("q002")], ai, CH).decode().splitlines()[1])
    by = {j["chunk_id"]: j for j in rec["relevance_judgments"]}
    assert by[cid(1)]["grade"] == 3 and by[cid(1)]["judgment_source"] == "seed_chunk_review"
    assert by[cid(3)]["judgment_source"] == "pooled_review" and cid(3) in rec["relevant_chunk_ids"]
    assert by[cid(4)]["grade"] == 1 and cid(4) not in rec["relevant_chunk_ids"]


def test_build_refuses_to_flip_an_unanswerable_question_silently(v1_file):
    ai = {"q003": {cid(3): {"grade": 2, "rationale": "this chunk answers it"}}}
    with pytest.raises(b2.BuildError, match="unanswerable proposal"):
        b2.build_v2_bytes(v1_file, [proposal("q003", answerable=False)], ai, CH)


def test_build_rejects_id_collisions_and_claimed_human_validation(v1_file, tmp_path):
    with pytest.raises(b2.BuildError, match="collides"):
        b2.build_v2_bytes(v1_file, [proposal("q001")], chunks=CH)
    p = tmp_path / "props.jsonl"
    p.write_text(json.dumps(proposal("q002", human_validated=True)) + "\n", encoding="utf-8")
    with pytest.raises(b2.BuildError, match="human validation"):
        b2.load_proposals(p)
    p.write_text(json.dumps(proposal("q002")) + "\n" + json.dumps(proposal("q002")) + "\n", encoding="utf-8")
    with pytest.raises(b2.BuildError, match="duplicate"):
        b2.load_proposals(p)


def test_ai_grade_needs_a_valid_grade_and_rationale(tmp_path):
    p = tmp_path / "g.json"
    p.write_text(json.dumps({"q": {cid(1): {"grade": 2, "rationale": " "}}}), encoding="utf-8")
    with pytest.raises(b2.BuildError, match="rationale"):
        b2.load_ai_grades(p)
    p.write_text(json.dumps({"q": {cid(1): {"grade": 7, "rationale": "r"}}}), encoding="utf-8")
    with pytest.raises(ds.DatasetError):
        b2.load_ai_grades(p)
    assert b2.load_ai_grades(tmp_path / "absent.json") == {}


def test_write_v2_refuses_to_overwrite_v1_or_the_archive():
    for target in (ver.VERSION_FILES["v1"], ver.V1_ARCHIVE):
        with pytest.raises(b2.BuildError, match="refusing to overwrite the v1"):
            b2.write_v2(path=target)
    assert ds.sha256_file(ver.VERSION_FILES["v1"]) == V1_SHA

