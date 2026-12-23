"""Human review workflow: queue generation, status preservation, partial review/resume, invalid grades, duplicates, agreement.

No models, no network, no API. Files are written under tmp_path; the real review files are never touched.
"""

import csv

import pytest

from src.evaluation import review as rv
from src.evaluation.dataset import EvalQuery, Judgment

DOC = "2401.00001"


def cid(n):
    return f"{DOC}v1-c{n:04d}-{n:08x}"


def make_query(qid, grades, answerable=True, source="pooled_review"):
    js = tuple(Judgment(cid(n), DOC, g, f"ai says {g}", source, "0" * 64) for n, g in grades.items())
    rel = tuple(cid(n) for n, g in grades.items() if g >= 2)
    return EvalQuery(qid, f"question {qid}?", "Machine Learning", "factual" if answerable else "unanswerable", "easy", answerable,
                     None if answerable else "not in corpus", "ref" if answerable else None, ("kp",) if answerable else (), js,
                     rel, (DOC,) if rel else ())


Q1 = make_query("q1", {1: 3, 2: 2, 3: 1, 4: 0})
Q2 = make_query("q2", {5: 3, 6: 0})
CHUNKS = {cid(n): {"arxiv_id": DOC, "chunk_index": n, "chunk_text": f"text of chunk {n}, with a comma\nand a newline"} for n in range(1, 30)}


def make_pool():
    def cand(n, ranks):
        return {"chunk_id": cid(n), "document_id": DOC, "sources": ranks, "best_rank": min(ranks.values()),
                "ai_grade": None, "in_top5": min(ranks.values()) <= 5}
    return {"queries": {"q1": {"candidates": [cand(2, {"bm25": 1, "dense": 3}), cand(9, {"hybrid": 4}), cand(10, {"bm25": 8})]},
                        "q2": {"candidates": [cand(5, {"dense": 1}), cand(11, {"dense": 7})]}}}


def build():
    rows, orphans = rv.build_queue_rows((Q1, Q2), make_pool(), CHUNKS)
    return rows, orphans


def test_queue_has_every_judgment_and_pooled_candidate_once():
    rows, orphans = build()
    ids = [r["item_id"] for r in rows]
    assert len(ids) == len(set(ids)) and not orphans
    assert set(ids) == {f"q1|{cid(n)}" for n in (1, 2, 3, 4, 9, 10)} | {f"q2|{cid(n)}" for n in (5, 6, 11)}
    assert [r["query_id"] for r in rows] == ["q1"] * 6 + ["q2"] * 3  # grouped by query


def test_queue_row_fields_tiers_and_required():
    rows, _ = build()
    r = {x["item_id"]: x for x in rows}
    assert r[f"q1|{cid(2)}"]["tier"] == "T1" and r[f"q1|{cid(2)}"]["required"] == "yes"
    assert r[f"q1|{cid(10)}"]["tier"] == "T2" and r[f"q1|{cid(10)}"]["required"] == "yes"  # pooled rank 8
    assert r[f"q1|{cid(1)}"]["tier"] == "T3" and r[f"q1|{cid(1)}"]["required"] == "yes"  # AI grade 3, not pooled
    assert r[f"q1|{cid(4)}"]["tier"] == "T3" and r[f"q1|{cid(4)}"]["required"] == "no"  # AI grade 0, not pooled
    assert r[f"q1|{cid(9)}"]["ai_grade"] == "" and r[f"q1|{cid(9)}"]["required"] == "yes"  # pooled but never judged
    assert r[f"q1|{cid(2)}"]["ai_grade"] == 2 and r[f"q1|{cid(2)}"]["ai_rationale"] == "ai says 2"
    assert all(x["human_grade"] == "" and x["review_status"] == "pending" for x in rows)
    assert r[f"q1|{cid(1)}"]["chunk_text"].startswith("text of chunk 1") and r[f"q1|{cid(1)}"]["question_type"] == "factual"


def test_queue_does_not_reveal_which_configuration_retrieved_a_chunk():
    rows, _ = build()
    assert not {"sources", "config", "rank", "best_rank"} & set(rv.QUEUE_COLUMNS)
    assert all("bm25" not in str(v) and "dense" not in str(v) for r in rows for k, v in r.items() if k != "chunk_text")


def test_csv_round_trip_keeps_multiline_text(tmp_path):
    rows, _ = build()
    p = tmp_path / "queue.csv"
    rv.write_queue(rows, p)
    back = rv.read_queue(p)
    assert len(back) == len(rows)
    assert back[0]["chunk_text"] == rows[0]["chunk_text"] and "\n" in back[0]["chunk_text"]
    with open(p, encoding="utf-8-sig", newline="") as f:
        assert next(csv.reader(f)) == list(rv.QUEUE_COLUMNS)


def test_rebuilding_the_queue_preserves_human_entries(tmp_path):
    rows, _ = build()
    p = tmp_path / "queue.csv"
    rv.write_queue(rows, p)
    edited = rv.read_queue(p)
    edited[0].update(human_grade="1", review_status="reviewed", notes="checked twice")
    edited[1].update(review_status="unsure", notes="not sure")
    rv.write_queue(edited, p)
    rows2, orphans = rv.build_queue_rows((Q1, Q2), make_pool(), CHUNKS, rv.read_queue(p))
    by = {r["item_id"]: r for r in rows2}
    assert by[edited[0]["item_id"]]["human_grade"] == "1" and by[edited[0]["item_id"]]["review_status"] == "reviewed"
    assert by[edited[0]["item_id"]]["notes"] == "checked twice"
    assert by[edited[1]["item_id"]]["review_status"] == "unsure"
    # the original AI label is re-read from the dataset and is never replaced by the human grade
    assert str(by[edited[0]["item_id"]]["ai_grade"]) == edited[0]["ai_grade"] and not orphans


def test_rows_no_longer_in_the_queue_are_kept_as_orphans():
    rows, _ = build()
    rows[0].update(human_grade="2", review_status="reviewed")
    rows2, orphans = rv.build_queue_rows((Q2,), make_pool(), CHUNKS, rows)  # q1 dropped from the dataset
    q1_ids = {r["item_id"] for r in rows if r["query_id"] == "q1"}
    assert set(orphans) == q1_ids
    kept = {r["item_id"]: r for r in rows2}
    assert kept[rows[0]["item_id"]]["human_grade"] == "2" and kept[rows[0]["item_id"]]["tier"] == "orphan"


def test_unknown_chunk_is_an_error():
    pool = make_pool()
    pool["queries"]["q1"]["candidates"].append({"chunk_id": "2401.00001v1-c9999-deadbeef", "document_id": DOC, "sources": {"bm25": 2},
                                                "best_rank": 2, "ai_grade": None, "in_top5": True})
    with pytest.raises(rv.ReviewError, match="not in the canonical"):
        rv.build_queue_rows((Q1,), pool, CHUNKS)


@pytest.mark.parametrize("bad", ["4", "-1", "2.5", "high", "1e0", "True", "1 2"])
def test_invalid_human_grades_are_rejected(bad):
    with pytest.raises(rv.ReviewError):
        rv.parse_human_grade(bad)


def test_valid_human_grades_and_blank():
    assert [rv.parse_human_grade(v) for v in ("0", "1", "2", "3", " 3 ", 2, "", None, "  ")] == [0, 1, 2, 3, 3, 2, None, None, None]
    for bad in (True, False, 2.0, 7):
        with pytest.raises(rv.ReviewError):
            rv.parse_human_grade(bad)


def test_queue_check_rejects_duplicates_and_bad_status():
    rows, _ = build()
    with pytest.raises(rv.ReviewError, match="duplicate queue row"):
        rv.check_queue(rows + [rows[0]])
    rows[1]["review_status"] = "done"
    with pytest.raises(rv.ReviewError, match="review_status"):
        rv.check_queue(rows)


def graded(rows, spec, status="reviewed"):
    by = {r["item_id"]: r for r in rows}
    for iid, g in spec.items():
        by[iid].update(human_grade=str(g), review_status=status)
    return rows


def test_sync_records_only_reviewed_rows_with_a_reviewer():
    rows, _ = build()
    graded(rows, {f"q1|{cid(2)}": 3})
    rows[1].update(human_grade="1", review_status="pending")  # graded but not marked reviewed: not recorded
    led = rv.sync_from_queue(rows, reviewer="A. Reviewer", reviewed_at="2026-01-02")
    assert [r["item_id"] for r in led] == [f"q1|{cid(2)}"]
    assert led[0]["reviewer"] == "A. Reviewer" and led[0]["human_grade"] == "3" and str(led[0]["ai_grade"]) == "2"
    with pytest.raises(rv.ReviewError, match="reviewer name"):
        rv.sync_from_queue(rows, reviewer="  ")


def test_nothing_is_marked_reviewed_without_a_human_grade():
    rows, _ = build()
    assert rv.sync_from_queue(rows, reviewer="x") == []  # an untouched queue yields an empty ledger
    rows[0]["review_status"] = "reviewed"  # status without a grade is not a review
    assert rv.sync_from_queue(rows, reviewer="x") == []


def test_resume_keeps_earlier_ledger_rows_and_flags_conflicts():
    rows, _ = build()
    first = rv.sync_from_queue(graded(rows, {f"q1|{cid(2)}": 3}), reviewer="A", reviewed_at="d1")
    graded(rows, {f"q1|{cid(1)}": 2})
    second = rv.sync_from_queue(rows, first, reviewer="B", reviewed_at="d2")
    by = {r["item_id"]: r for r in second}
    assert len(second) == 2 and by[f"q1|{cid(2)}"]["reviewer"] == "A" and by[f"q1|{cid(1)}"]["reviewer"] == "B"
    rows_changed = graded(rows, {f"q1|{cid(2)}": 0})
    with pytest.raises(rv.ReviewError, match="conflicts"):
        rv.sync_from_queue(rows_changed, second, reviewer="B")


def test_ledger_load_validates(tmp_path):
    rows, _ = build()
    led = rv.sync_from_queue(graded(rows, {f"q1|{cid(2)}": 3, f"q2|{cid(5)}": 0}), reviewer="A", reviewed_at="d")
    p = tmp_path / "reviewed.csv"
    rv.write_ledger(led, p)
    loaded = rv.load_ledger(p, queue=rows)
    assert {k: v["human_grade"] for k, v in loaded.items()} == {f"q1|{cid(2)}": 3, f"q2|{cid(5)}": 0}
    # duplicate record
    rv.write_ledger(led + [led[0]], p)
    with pytest.raises(rv.ReviewError, match="duplicate review record"):
        rv.load_ledger(p)
    # unknown item
    rv.write_ledger([{**led[0], "item_id": "q9|nope"}], p)
    with pytest.raises(rv.ReviewError, match="not an item"):
        rv.load_ledger(p, queue=rows)
    # invalid grade, missing reviewer, invalid status
    rv.write_ledger([{**led[0], "human_grade": "5"}], p)
    with pytest.raises(rv.ReviewError, match="invalid human grade"):
        rv.load_ledger(p)
    rv.write_ledger([{**led[0], "reviewer": ""}], p)
    with pytest.raises(rv.ReviewError, match="needs a reviewer"):
        rv.load_ledger(p)
    rv.write_ledger([{**led[0], "review_status": "maybe"}], p)
    with pytest.raises(rv.ReviewError, match="review_status"):
        rv.load_ledger(p)


def test_empty_or_missing_ledger_means_no_human_labels(tmp_path):
    assert rv.load_ledger(tmp_path / "missing.csv") == {}
    rv.write_ledger([], tmp_path / "empty.csv")
    assert rv.load_ledger(tmp_path / "empty.csv") == {}


def test_skipped_and_unsure_rows_are_not_human_labels(tmp_path):
    p = tmp_path / "r.csv"
    rv.write_ledger([{"item_id": "q1|a", "query_id": "q1", "chunk_id": "a", "human_grade": "", "review_status": "skipped"}], p)
    assert rv.load_ledger(p) == {}


def test_progress_not_started():
    rows, _ = build()
    p = rv.progress(rows, {})
    assert p["status"] == "not_started" and p["human_reviewed_items"] == 0 and p["pending_items"] == len(rows)
    assert p["fully_human_reviewed_queries"] == [] and p["agreement_ai_vs_human"] == {"n": 0}
    assert p["queue_items"] == 9 and p["required_items"] == 7  # only the AI-0, non-pooled chunks 4 and 6 are not required
    assert "not ground truth" in p["note"]


def ledger_for(rows, spec):
    graded(rows, spec)
    return {r["item_id"]: {**r, "human_grade": int(r["human_grade"])} for r in rows if r["review_status"] == "reviewed"}


def test_progress_partial_then_full_review():
    rows, _ = build()
    q2_required = [f"q2|{cid(5)}", f"q2|{cid(11)}"]
    led = ledger_for(rows, {iid: 3 for iid in q2_required})
    p = rv.progress(rows, led)
    assert p["status"] == "in_progress" and p["human_reviewed_items"] == 2 and p["fully_human_reviewed_queries"] == ["q2"]
    assert p["partially_reviewed_queries"] == []
    led = ledger_for(rows, {f"q1|{cid(2)}": 2})
    p = rv.progress(rows, led)
    assert p["partially_reviewed_queries"] == ["q1"] and p["fully_human_reviewed_queries"] == ["q2"]  # q2 rows stay graded
    # unjudged pooled item has no AI grade, so it is reviewed but not part of the agreement sample
    led = ledger_for(rows, {f"q1|{cid(9)}": 1})
    p = rv.progress(rows, led)
    # q1|c9 and q2|c11 were pooled but never AI-judged
    assert p["items_without_ai_grade_reviewed"] == 2 and p["agreement_ai_vs_human"]["n"] == p["items_with_ai_grade_reviewed"]


def test_progress_grade_changes_and_agreement():
    rows, _ = build()
    led = ledger_for(rows, {f"q1|{cid(1)}": 3, f"q1|{cid(2)}": 0, f"q1|{cid(3)}": 1, f"q1|{cid(4)}": 1})
    p = rv.progress(rows, led)
    ag = p["agreement_ai_vs_human"]
    assert p["grade_changes_vs_ai"] == 2  # chunk 2: 2 -> 0 and chunk 4: 0 -> 1
    assert ag["n"] == 4 and ag["exact_agreement"] == 0.5 and ag["binary_agreement"] == 0.75 and ag["within_one_agreement"] == 0.75
    assert ag["mean_abs_diff"] == 0.75
    cm = ag["confusion_matrix_rows_ai_cols_human"]
    assert cm[3][3] == 1 and cm[2][0] == 1 and cm[1][1] == 1 and cm[0][1] == 1 and sum(map(sum, cm)) == 4


def test_agreement_edge_cases():
    assert rv.agreement([]) == {"n": 0}
    perfect = rv.agreement([(0, 0), (1, 1), (2, 2), (3, 3)])
    assert perfect["exact_agreement"] == 1.0 and perfect["cohen_kappa"] == 1.0 and perfect["cohen_kappa_binary"] == 1.0
    constant = rv.agreement([(2, 2), (2, 2)])
    assert constant["cohen_kappa"] is None  # chance agreement is 1: kappa is undefined, not 1 or 0
    opposite = rv.agreement([(3, 0), (0, 3), (3, 0), (0, 3)])
    assert opposite["exact_agreement"] == 0.0 and opposite["cohen_kappa_binary"] < 0


def test_human_grades_by_query_contain_only_reviewed_items():
    rows, _ = build()
    led = ledger_for(rows, {f"q1|{cid(2)}": 0})
    assert rv.human_grades_by_query(rows, led) == {"q1": {cid(2): 0}}  # the AI grade (2) is not used


def test_review_operations_never_modify_the_dataset_objects():
    before = (Q1.judgments, Q1.relevant_chunk_ids, Q1.annotation)
    rows, _ = build()
    rv.progress(rows, ledger_for(rows, {f"q1|{cid(2)}": 0}))
    assert (Q1.judgments, Q1.relevant_chunk_ids, Q1.annotation) == before
    assert Q1.grades[cid(2)] == 2 and not Q1.human_reviewed
