"""Phase 13 Stage 2: tags, v3 build, sealed test set, review workflow v2 (priority, HTML, import, adjudication).

No models, no network, no API. Synthetic data lives under tmp_path; tests that look at the real dataset files only read them.
"""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from src.evaluation import build_v2 as b2
from src.evaluation import build_v3 as b3
from src.evaluation import dataset as ds
from src.evaluation import review as rv
from src.evaluation import review_v2 as r2
from src.evaluation import sealed
from src.evaluation import versioning as ver
from tests.test_review import CHUNKS, Q1, Q2, cid, make_pool, make_query

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"


# --------------------------------------------------------------------------- #
# tags
# --------------------------------------------------------------------------- #
def _raw(qid="q1", **extra):
    base = {"query_id": qid, "question": "What is x?", "category": "Machine Learning", "question_type": "factual",
            "difficulty": "easy", "answerable": True, "unanswerable_reason": None, "reference_answer": "x", "expected_key_points": ["x"],
            "relevant_chunk_ids": [cid(1)], "relevant_document_ids": ["2401.00001"],
            "relevance_judgments": [{"chunk_id": cid(1), "document_id": "2401.00001", "grade": 3, "rationale": "r",
                                     "judgment_source": "seed_chunk_review", "chunk_text_sha256": "0" * 64}],
            "annotation": {"human_reviewed": False}}
    base.update(extra)
    return base


def test_tags_default_empty_and_valid_tags_parse():
    assert ds.parse_query(_raw()).tags == ()
    assert ds.parse_query(_raw(tags=["numerical", "formula"])).tags == ("numerical", "formula")


def test_unknown_tag_is_rejected():
    with pytest.raises(ds.DatasetError, match="unknown tag"):
        ds.parse_query(_raw(tags=["difficult"]))


# --------------------------------------------------------------------------- #
# v3 build
# --------------------------------------------------------------------------- #
def _proposal(pid, qid, answerable=True, tags=("numerical",), split="dev", grade=3):
    seed = {"chunk_id": cid(1), "document_id": "2401.00001", "chunk_index": 1, "provisional_grade": grade,
            "rationale": "seed", "chunk_text_sha256": ds.sha256_text(CHUNKS[cid(1)]["chunk_text"])}
    return {"proposal_id": pid, "proposed_query_id": qid, "split": split, "category": "Machine Learning",
            "question_type": "factual" if answerable else "unanswerable", "difficulty": "easy", "tags": list(tags),
            "question": f"Question {qid}?", "answerable": answerable, "human_validated": False,
            "seed_chunks": [seed] if answerable else [], "reference_answer": "a" if answerable else None,
            "expected_key_points": ["k"] if answerable else [], "unanswerable_reason": None if answerable else "not covered"}


def test_v3_bytes_start_with_v2_bytes_and_add_tags(tmp_path):
    v2 = tmp_path / "v2.jsonl"
    v2.write_bytes((json.dumps(_raw("q1")) + "\n").encode())
    out = b3.build_v3_bytes(v2, [_proposal("p1", "q2")], chunks=CHUNKS)
    assert out.startswith(v2.read_bytes())
    rec = json.loads(out.decode().splitlines()[-1])
    assert rec["dataset_version"] == ver.SEMVER["v3"] and rec["introduced_in"] == "phase_13"
    assert rec["tags"] == ["numerical"] and rec["annotation"]["human_reviewed"] is False and rec["annotation"]["split"] == "dev"


def test_v3_build_refuses_id_collision_and_unanswerable_flip(tmp_path):
    v2 = tmp_path / "v2.jsonl"
    v2.write_bytes((json.dumps(_raw("q1")) + "\n").encode())
    with pytest.raises(b2.BuildError, match="collides"):
        b3.build_v3_bytes(v2, [_proposal("p1", "q1")], chunks=CHUNKS)
    grades = {"q2": {cid(5): {"grade": 3, "rationale": "answers it"}}}
    with pytest.raises(b2.BuildError, match="unanswerable"):
        b3.build_v3_bytes(v2, [_proposal("p1", "q2", answerable=False)], grades, CHUNKS)


def test_v3_build_refuses_to_overwrite_earlier_versions():
    with pytest.raises(b2.BuildError, match="refusing"):
        b3.write_v3(path=ver.VERSION_FILES["v2"])
    with pytest.raises(b2.BuildError, match="refusing"):
        b3.write_v3(path=ver.V1_ARCHIVE)


def test_proposals_cannot_claim_human_validation(tmp_path):
    p = _proposal("p1", "q2")
    p["human_validated"] = True
    f = tmp_path / "p.jsonl"
    f.write_text(json.dumps(p) + "\n", encoding="utf-8")
    with pytest.raises(b2.BuildError, match="human validation"):
        b3.load_proposals(f)


@pytest.mark.skipif(not ver.VERSION_FILES["v3"].is_file(), reason="v3 not built")
def test_real_v3_extends_v2_and_v2_extends_v1_byte_for_byte():
    v1, v2, v3 = (ver.VERSION_FILES[k].read_bytes() for k in ("v1", "v2", "v3"))
    assert v2.startswith(v1) and v3.startswith(v2)
    d = ds.load_dataset(ver.VERSION_FILES["v3"])
    assert not any(q.human_reviewed for q in d.queries)
    assert all(j.judgment_source != "human_review" for q in d.queries for j in q.judgments)
    assert ds.verify_against_chunks(d) == []


# --------------------------------------------------------------------------- #
# sealed
# --------------------------------------------------------------------------- #
def _sealed_files(tmp_path, ids=("t001", "t002")):
    d = tmp_path / "sealed"
    d.mkdir()
    f = d / "final.jsonl"
    f.write_text("".join(json.dumps(_raw(i)) + "\n" for i in ids), encoding="utf-8")
    return f, d / "seal_manifest.json", d / "access.jsonl"


def test_seal_records_hashes_counts_and_makes_files_read_only(tmp_path):
    f, m, _ = _sealed_files(tmp_path)
    man = sealed.seal(f, m)
    assert man["sha256"] == ds.sha256_file(f) and man["queries"] == 2
    assert man["query_ids_sha256"] == sealed.ids_hash(["t002", "t001"])  # order independent
    assert sealed.verify_seal(f, m) == []
    with pytest.raises(PermissionError):
        f.write_text("tamper", encoding="utf-8")
    with pytest.raises(sealed.SealError, match="already"):
        sealed.seal(f, m)
    f.chmod(0o666)
    m.chmod(0o666)


def test_verify_seal_detects_modification(tmp_path):
    f, m, _ = _sealed_files(tmp_path)
    sealed.seal(f, m)
    f.chmod(0o666)
    f.write_text(f.read_text(encoding="utf-8") + json.dumps(_raw("t003")) + "\n", encoding="utf-8")
    assert any("modified" in p for p in sealed.verify_seal(f, m))
    with pytest.raises(sealed.SealError):
        sealed.load_sealed("verify the seal in a unit test", "seal_verification", f, m, tmp_path / "log.jsonl")
    f.chmod(0o666)
    m.chmod(0o666)


def test_load_sealed_requires_reason_and_appends_to_the_access_log(tmp_path):
    f, m, log = _sealed_files(tmp_path)
    with pytest.raises(sealed.SealError, match="reason"):
        sealed.load_sealed("", "label_creation", f, m, log)
    with pytest.raises(sealed.SealError, match="purpose"):
        sealed.load_sealed("a perfectly fine long reason", "tuning", f, m, log)
    assert not log.exists()
    d1 = sealed.load_sealed("grade pooled candidates for sealed queries", "label_creation", f, m, log)
    sealed.load_sealed("build the sealed review queue", "human_review_queue", f, m, log)
    entries = sealed.read_access_log(log)
    assert len(d1) == 2 and [e["purpose"] for e in entries] == ["label_creation", "human_review_queue"]
    assert all(e["time"] and e["reason"] for e in entries)


def test_check_disjoint_reports_ids_not_text(tmp_path):
    f, _, _ = _sealed_files(tmp_path, ("q1", "t2"))
    dev = tmp_path / "dev.jsonl"
    dev.write_text(json.dumps(_raw("q1")) + "\n", encoding="utf-8")
    probs = sealed.check_disjoint(ds.load_dataset(dev), ds.load_dataset(f))
    assert probs and any("q1" in p for p in probs) and all("What is x" not in p for p in probs)
    dev2 = tmp_path / "dev2.jsonl"
    dev2.write_text(json.dumps(_raw("q9", question="Completely different wording about gradient descent convergence rates")) + "\n",
                    encoding="utf-8")
    f2 = tmp_path / "s2.jsonl"
    f2.write_text(json.dumps(_raw("t1", question="How do bananas ripen in cold storage rooms")) + "\n", encoding="utf-8")
    assert sealed.check_disjoint(ds.load_dataset(dev2), ds.load_dataset(f2)) == []


def test_no_optimisation_or_analysis_module_references_the_sealed_directory():
    allowed = {"sealed.py", "run_phase13.py"}
    offenders = []
    for p in SRC.rglob("*.py"):
        text = p.read_text(encoding="utf-8")
        if p.name not in allowed and re.search(r"sealed_test|load_sealed|SEALED_DATASET", text):
            offenders.append(p.name)
        if p.name not in allowed and re.search(r"^\s*(from|import)\s+.*\bsealed\b", text, re.M):
            offenders.append(p.name + " (import)")
    assert offenders == []


def test_development_dataset_files_never_contain_sealed_ids():
    sealed_ids = set()
    if sealed.SEALED_DATASET.is_file():
        sealed_ids = {json.loads(l)["query_id"] for l in sealed.SEALED_DATASET.read_text(encoding="utf-8").splitlines() if l.strip()}
    for v, p in ver.VERSION_FILES.items():
        if p.is_file():
            ids = {json.loads(l)["query_id"] for l in p.read_text(encoding="utf-8").splitlines() if l.strip()}
            assert not ids & sealed_ids, v


@pytest.mark.skipif(not sealed.SEAL_MANIFEST.is_file(), reason="sealed set not created")
def test_real_sealed_set_is_intact_and_disjoint_from_development():
    assert sealed.verify_seal() == []
    man = json.loads(sealed.SEAL_MANIFEST.read_text(encoding="utf-8"))
    assert man["human_reviewed_queries"] == 0 and man["queries"] == 72
    sd = ds.load_dataset(sealed.SEALED_DATASET)
    manifest_text = json.dumps(man).lower()
    texts = [t.lower() for q in sd.queries for t in (q.question, q.reference_answer) if t]
    assert texts and not any(t in manifest_text for t in texts)
    dev = ds.load_dataset(ver.VERSION_FILES["v3"])
    assert sealed.check_disjoint(dev, sd) == []
    assert ds.verify_against_chunks(sd) == []
    assert all(q.annotation["human_reviewed"] is False for q in sd.queries)
    assert all(j.judgment_source != "human_review" for q in sd.queries for j in q.judgments)


# --------------------------------------------------------------------------- #
# review workflow v2
# --------------------------------------------------------------------------- #
def _pool():
    pool = make_pool()
    # q1: chunk 2 is top-5 for bm25 and dense (no disagreement), chunk 9 only hybrid top-5 (rerank change), chunk 10 only bm25 rank 8
    pool["queries"]["q1"]["candidates"][1]["sources"] = {"hybrid": 4}
    pool["queries"]["q1"]["candidates"][0]["sources"] = {"bm25": 1, "dense": 3, "hybrid": 2, "hybrid_rerank": 1}
    pool["queries"]["q2"]["candidates"][0]["sources"] = {"dense": 1}
    return pool


def _queue():
    chunks = {k: dict(v, title="A Paper") for k, v in CHUNKS.items()}
    chunks[cid(11)]["chunk_text"] = "x = a + b = c * d <= e >= f = g + h = i = j = k = m"  # formula heavy
    rows, orphans = r2.build_priority_queue((Q1, Q2), _pool(), chunks)
    return rows, orphans


def test_priority_reasons_and_scores():
    rows, orphans = _queue()
    r = {x["item_id"]: x for x in rows}
    assert not orphans
    top = r[f"q1|{cid(2)}"]
    assert "pooled_top5" in top["priority_reasons"] and "reranker_top5_change" not in top["priority_reasons"]
    chg = r[f"q1|{cid(9)}"]  # hybrid top-5, not reranked top-5
    assert "reranker_top5_change" in chg["priority_reasons"] and chg["priority_score"] == 5 + 4
    assert "system_disagreement" in r[f"q2|{cid(5)}"]["priority_reasons"]  # dense top-5, bm25 absent
    assert "formula_heavy_chunk" in r[f"q2|{cid(11)}"]["priority_reasons"]
    assert r[f"q1|{cid(1)}"]["priority_score"] == 0 and r[f"q1|{cid(1)}"]["best_rank"] == ""  # judged, never retrieved
    assert top["retrieved_by"] == "bm25:1;hybrid_rerank:1;hybrid:2;dense:3" and top["n_systems"] == 4
    assert top["paper_title"] == "A Paper"


def test_priority_includes_question_level_reasons():
    uq = make_query("q3", {7: 0}, answerable=False)
    mq = EvalQueryWithType("q4", "multi_passage")
    pool = {"queries": {"q3": {"candidates": [{"chunk_id": cid(7), "document_id": "2401.00001", "sources": {"dense": 2}, "best_rank": 2,
                                               "ai_grade": None, "in_top5": True}]},
                        "q4": {"candidates": [{"chunk_id": cid(8), "document_id": "2401.00001", "sources": {"dense": 2, "bm25": 2}, "best_rank": 2,
                                               "ai_grade": None, "in_top5": True}]}}}
    rows, _ = r2.build_priority_queue((uq, mq), pool, CHUNKS)
    r = {x["item_id"]: x for x in rows}
    assert "unanswerable_question" in r[f"q3|{cid(7)}"]["priority_reasons"]
    assert "multi_passage_question" in r[f"q4|{cid(8)}"]["priority_reasons"]


def EvalQueryWithType(qid, qtype):
    q = make_query(qid, {8: 2})
    from dataclasses import replace
    return replace(q, question_type=qtype)


def test_queue_is_ordered_most_important_query_first_and_rows_are_unique():
    rows, _ = _queue()
    ids = [r["item_id"] for r in rows]
    assert len(ids) == len(set(ids))
    qs = []
    for r in rows:
        if not qs or qs[-1] != r["query_id"]:
            qs.append(r["query_id"])
    assert len(qs) == len(set(qs))  # each query is one contiguous block
    best = {}
    for r in rows:
        best[r["query_id"]] = max(best.get(r["query_id"], 0), int(r["priority_score"]))
    assert [best[q] for q in qs] == sorted(best.values(), reverse=True)


def test_rebuild_preserves_human_fields():
    rows, _ = _queue()
    rows[0].update({"human_grade": "2", "review_status": "reviewed", "notes": "n", "reviewer": "Sam", "reviewed_at": "2026-12-20T10:00:00+00:00"})
    chunks = {k: dict(v, title="A Paper") for k, v in CHUNKS.items()}
    again, _ = r2.build_priority_queue((Q1, Q2), _pool(), chunks, existing=rows)
    r = {x["item_id"]: x for x in again}[rows[0]["item_id"]]
    assert (r["human_grade"], r["review_status"], r["notes"], r["reviewer"], r["reviewed_at"]) == ("2", "reviewed", "n", "Sam", "2026-12-20T10:00:00+00:00")


def test_queue_csv_round_trip_with_v2_columns(tmp_path):
    rows, _ = _queue()
    p = tmp_path / "q.csv"
    r2.write_queue_v2(rows, p)
    back = rv.read_queue(p)
    assert list(back[0]) == list(r2.QUEUE_COLUMNS_V2) and len(back) == len(rows)
    assert back[0]["chunk_text"] == rows[0]["chunk_text"]
    rv.check_queue(back)


def _export(rows):
    return [dict(zip(r2.EXPORT_COLUMNS, r)) for r in rows]


def test_import_validates_and_merges_into_ledger():
    rows, _ = _queue()
    queue = [dict(r, ai_grade=str(r["ai_grade"])) for r in rows]
    a, b, c = (queue[0]["item_id"], queue[1]["item_id"], queue[2]["item_id"])
    exp = _export([(a, "q", "c", "3", "reviewed", "Sam", "2026-12-20T10:00:00Z", "ok"), (b, "q", "c", "", "unsure", "Sam", "", "hmm"),
                   (c, "q", "c", "", "pending", "", "", "")])
    ledger, stats = r2.import_export(exp, queue)
    assert stats["imported"] == 1 and stats["unsure"] == 1 and stats["ignored_pending"] == 1
    by = {l["item_id"]: l for l in ledger}
    assert by[a]["human_grade"] == "3" and by[a]["reviewer"] == "Sam" and by[b]["review_status"] == "unsure"
    # only 'reviewed' rows count as human labels
    path_rows = {l["item_id"]: l for l in ledger}
    assert [k for k, v in path_rows.items() if v["review_status"] == "reviewed"] == [a]
    # resume: importing the same export again changes nothing
    ledger2, stats2 = r2.import_export(exp, queue, ledger)
    assert stats2["unchanged"] == 2 and ledger2 == ledger


@pytest.mark.parametrize("row,msg", [
    (("nope|x", "q", "c", "3", "reviewed", "Sam", "", ""), "not an item"),
    (("A", "q", "c", "4", "reviewed", "Sam", "", ""), "invalid human grade"),
    (("A", "q", "c", "2.5", "reviewed", "Sam", "", ""), "invalid human grade"),
    (("A", "q", "c", "", "reviewed", "Sam", "", ""), "needs a grade"),
    (("A", "q", "c", "2", "reviewed", "", "", ""), "reviewer"),
    (("A", "q", "c", "2", "done", "Sam", "", ""), "invalid review_status"),
    (("A", "q", "c", "2", "reviewed", "Sam", "yesterday", ""), "ISO timestamp"),
])
def test_import_rejects_invalid_rows(row, msg):
    rows, _ = _queue()
    queue = [dict(r, ai_grade=str(r["ai_grade"])) for r in rows]
    row = (queue[0]["item_id"] if row[0] == "A" else row[0],) + row[1:]
    with pytest.raises(r2.ReviewV2Error, match=msg):
        r2.import_export(_export([row]), queue)


def test_import_rejects_duplicates_and_conflicts_unless_revision_allowed():
    rows, _ = _queue()
    queue = [dict(r, ai_grade=str(r["ai_grade"])) for r in rows]
    a = queue[0]["item_id"]
    with pytest.raises(r2.ReviewV2Error, match="duplicate"):
        r2.import_export(_export([(a, "q", "c", "2", "reviewed", "S", "", ""), (a, "q", "c", "2", "reviewed", "S", "", "")]), queue)
    ledger, _ = r2.import_export(_export([(a, "q", "c", "2", "reviewed", "S", "", "")]), queue)
    new = _export([(a, "q", "c", "0", "reviewed", "S", "", "")])
    with pytest.raises(r2.ReviewV2Error, match="allow_revision"):
        r2.import_export(new, queue, ledger)
    ledger2, stats = r2.import_export(new, queue, ledger, allow_revision=True)
    assert ledger2[0]["human_grade"] == "0" and stats["revised"][0]["old_grade"] == "2"


def test_import_default_reviewer_and_ai_grade_never_copied_to_human_grade():
    rows, _ = _queue()
    queue = [dict(r, ai_grade=str(r["ai_grade"])) for r in rows]
    with_ai = next(r for r in queue if r["ai_grade"] != "")
    ledger, _ = r2.import_export(_export([(with_ai["item_id"], "q", "c", "1", "reviewed", "", "", "")]), queue, default_reviewer="Pat")
    assert ledger[0]["reviewer"] == "Pat" and ledger[0]["human_grade"] == "1" and ledger[0]["ai_grade"] == with_ai["ai_grade"]


def test_adjudication_flags_large_binary_and_unsure_items_only():
    queue = [{"item_id": f"q|{i}", "query_id": "q", "query_text": "t", "doc_id": "d", "chunk_id": str(i), "chunk_text": "x",
              "ai_grade": a} for i, a in enumerate(["3", "2", "1", "0", "", "2"])]
    led = [{"item_id": "q|0", "human_grade": "0", "review_status": "reviewed", "reviewer": "S"},      # 3 vs 0: large + binary
           {"item_id": "q|1", "human_grade": "1", "review_status": "reviewed", "reviewer": "S"},      # 2 vs 1: binary only
           {"item_id": "q|2", "human_grade": "2", "review_status": "reviewed", "reviewer": "S"},      # 1 vs 2: binary only
           {"item_id": "q|3", "human_grade": "1", "review_status": "reviewed", "reviewer": "S"},      # 0 vs 1: agree on binary
           {"item_id": "q|4", "human_grade": "3", "review_status": "reviewed", "reviewer": "S"},      # no AI grade
           {"item_id": "q|5", "human_grade": "", "review_status": "unsure", "reviewer": "S"}]
    out = {r["item_id"]: r["reasons"] for r in r2.adjudication_rows(queue, led)}
    assert out == {"q|0": "large_disagreement;binary_disagreement", "q|1": "binary_disagreement", "q|2": "binary_disagreement",
                   "q|5": "reviewer_unsure"}


def test_adjudication_file_preserves_entered_decisions_and_final_grades(tmp_path):
    rows = [{"item_id": "a", "query_id": "q", "query_text": "t", "doc_id": "d", "chunk_id": "c", "chunk_text": "x", "ai_grade": "3",
             "human_grade": "0", "reasons": "large_disagreement", "reviewer": "S"}]
    p = tmp_path / "adj.csv"
    r2.write_adjudication(rows, p)
    saved = rv._read_csv(p)
    saved[0].update({"adjudicated_grade": "2", "adjudicator": "Lee"})
    r2.write_adjudication(rows, p, saved)
    again = rv._read_csv(p)
    assert again[0]["adjudicated_grade"] == "2" and again[0]["adjudicator"] == "Lee"
    assert r2.final_human_grades({"a": {"human_grade": 0}, "b": {"human_grade": 1}}, again) == {"a": 2, "b": 1}
    again[0]["adjudicator"] = ""
    with pytest.raises(r2.ReviewV2Error, match="adjudicator"):
        r2.final_human_grades({"a": {"human_grade": 0}}, again)


def test_review_html_is_self_contained_and_escapes_embedded_data(tmp_path):
    rows, _ = _queue()
    rows[0]["chunk_text"] = "evil </script><script>alert(1)</script> text \u2028 end"
    html = r2.render_review_html(rows, "dev-test", "Review <b>title</b>")
    assert "<title>Review &lt;b&gt;title&lt;/b&gt;</title>" in html
    assert not re.search(r"(src|href)=[\"']https?://", html) and "fetch(" not in html and "XMLHttpRequest" not in html
    assert html.count("</script>") == 2  # the data block and the code block only
    m = re.search(r'<script id="payload" type="application/json">(.*?)</script>', html, re.S)
    data = json.loads(m.group(1))
    assert len(data["rows"]) == len(rows) and data["rows"][0]["chunk_text"].startswith("evil </script>")
    assert data["columns"] == list(r2.EXPORT_COLUMNS) and data["package"].startswith("dev-test-")


def test_review_html_script_has_valid_javascript_syntax(tmp_path):
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    rows, _ = _queue()
    html = r2.render_review_html(rows, "dev-test", "t")
    code = re.findall(r"<script>(.*?)</script>", html, re.S)[-1]
    f = tmp_path / "page.js"
    f.write_text(code, encoding="utf-8")
    res = subprocess.run([node, "--check", str(f)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_package_id_is_stable_and_depends_on_items():
    rows, _ = _queue()
    assert r2.package_id(rows, "x") == r2.package_id(list(reversed(rows)), "x")
    assert r2.package_id(rows, "x") != r2.package_id(rows[:-1], "x")


def test_priority_summary_counts():
    rows, _ = _queue()
    s = r2.priority_summary(rows)
    assert s["items"] == len(rows) and s["queries"] == 2 and s["estimated_minutes_all"] >= 0


def test_import_accepts_the_browser_export_format_with_bom_and_millisecond_utc_timestamps():
    rows, _ = _queue()
    queue = [dict(r, ai_grade=str(r["ai_grade"])) for r in rows]
    a = queue[0]["item_id"]
    text = "\ufeff" + ",".join(r2.EXPORT_COLUMNS) + "\r\n" + f'"{a}",q,c,2,reviewed,Sam Q,2026-12-19T21:17:29.508Z,"note, with comma"\r\n'
    ledger, stats = r2.import_export(r2.parse_export_text(text), queue)
    assert stats["imported"] == 1 and ledger[0]["notes"] == "note, with comma" and ledger[0]["reviewer"] == "Sam Q"
