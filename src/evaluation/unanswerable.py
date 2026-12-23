"""Unanswerable-question analysis: what does the retriever return when the corpus has no answer?

Descriptive only. NO rejection threshold is proposed and the cross-encoder scores are NOT claimed to be calibrated: they are raw
logits of one model, comparable only loosely across queries. For each unanswerable question the report gives the top-1 and
top-5 cross-encoder scores of the reranked list and, from the reviewed assessment, whether any retrieved chunk actually
answers the question, whether the corpus holds partial evidence, and whether the question is genuinely unanswerable.
The assessment fields (``answers_question``, ``partial_evidence``, ``genuinely_unanswerable``) are AI analysis from reading the
retrieved chunks; they are not human-validated.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from src.evaluation.dataset import RELEVANT_MIN_GRADE, EvalQuery

CONFIG = "hybrid_rerank"
ASSESSMENT_FIELDS = ("answers_question", "partial_evidence", "genuinely_unanswerable", "notes")


def _scores(raw: Mapping[str, Any], qid: str, config: str = CONFIG, n: int = 5) -> list[float | None]:
    rec = raw["runs"][config].get(qid)
    return list(rec["retrieved"].scores[:n]) if rec else []


def _stat(xs: Sequence[float]) -> dict[str, Any]:
    if not xs:
        return {"n": 0}
    s = sorted(xs)
    return {"n": len(s), "min": round(s[0], 4), "median": round(s[len(s) // 2], 4), "max": round(s[-1], 4)}


def report(raw: Mapping[str, Any], queries: Sequence[EvalQuery], assessments: Mapping[str, Mapping[str, Any]] | None = None,
           config: str = CONFIG) -> dict[str, Any]:
    """Per unanswerable query rows plus the answerable top-1 score distribution for context. Queries that have no assessment
    are listed as ``assessment: None`` rather than assumed to be genuinely unanswerable."""
    assessments = assessments or {}
    rows = []
    for q in queries:
        if q.answerable:
            continue
        sc = [s for s in _scores(raw, q.query_id, config) if s is not None]
        a = assessments.get(q.query_id)
        top = list(raw["runs"][config][q.query_id]["retrieved"].chunk_ids[:5]) if q.query_id in raw["runs"][config] else []
        g = q.grades
        rows.append({"query_id": q.query_id, "question": q.question, "category": q.category,
                     "top1_score": sc[0] if sc else None, "top5_scores": [round(s, 4) for s in sc[:5]],
                     "top5_chunk_ids": top, "top5_ai_grades": [g.get(c) for c in top],
                     "ai_judged_relevant_in_top5": sum(1 for c in top if g.get(c, 0) >= RELEVANT_MIN_GRADE),
                     "unanswerable_reason": q.unanswerable_reason, "assessment": a})
    ans_top1 = [s[0] for q in queries if q.answerable for s in [[x for x in _scores(raw, q.query_id, config) if x is not None]] if s]
    una_top1 = [r["top1_score"] for r in rows if r["top1_score"] is not None]
    overlap = bool(ans_top1 and una_top1 and max(una_top1) >= min(ans_top1))
    assessed = [r for r in rows if r["assessment"]]
    flagged = [r["query_id"] for r in assessed if r["assessment"].get("answers_question") or not r["assessment"].get("genuinely_unanswerable", True)]
    return {"config": config, "score": "raw cross-encoder relevance logit (uncalibrated)",
            "n_unanswerable": len(rows), "n_assessed": len(assessed), "unanswerable_top1": _stat(una_top1),
            "answerable_top1": _stat(ans_top1), "ranges_overlap": overlap, "rows": rows,
            "questions_needing_relabel": flagged, "partial_evidence": [r["query_id"] for r in assessed if r["assessment"].get("partial_evidence")],
            "caveats": ["No rejection threshold is proposed: the score ranges " + ("overlap" if overlap else "do not overlap here, but the sample is small")
                        + " and the scores are not calibrated probabilities.",
                        "Assessments are AI analysis of the retrieved chunks, not human-validated.",
                        "A question that is unanswerable for the corpus can still retrieve topically close chunks; a high score is not evidence of an answer."]}


def to_markdown(rep: Mapping[str, Any]) -> str:
    out = ["# Unanswerable-question analysis", "", f"Score: {rep['score']} ({rep['config']}). Descriptive only: no rejection threshold is proposed.", "",
           f"- unanswerable questions: {rep['n_unanswerable']} (assessed by reading retrieved chunks: {rep['n_assessed']})",
           f"- unanswerable top-1 score: {rep['unanswerable_top1']}", f"- answerable top-1 score: {rep['answerable_top1']}",
           f"- ranges overlap: {rep['ranges_overlap']}", f"- questions needing relabel after assessment: {rep['questions_needing_relabel'] or 'none'}",
           f"- questions with partial evidence in the corpus: {rep['partial_evidence'] or 'none'}", "",
           "| query | top-1 | top-5 scores | AI-relevant in top-5 | answers? | partial evidence? | genuinely unanswerable? |", "|---|---|---|---|---|---|---|"]
    for r in rep["rows"]:
        a = r["assessment"] or {}
        out.append(f"| {r['query_id']} | {r['top1_score']} | {r['top5_scores']} | {r['ai_judged_relevant_in_top5']} | "
                   f"{a.get('answers_question', 'n/a')} | {a.get('partial_evidence', 'n/a')} | {a.get('genuinely_unanswerable', 'n/a')} |")
    out += ["", "Notes per question:", ""]
    out += [f"- {r['query_id']}: {(r['assessment'] or {}).get('notes', 'not assessed')}" for r in rep["rows"]]
    out += ["", "Caveats:", ""] + [f"- {c}" for c in rep["caveats"]]
    return "\n".join(out) + "\n"
