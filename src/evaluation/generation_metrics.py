"""Answer-generation metrics: Answer Correctness, Answer Relevancy and Faithfulness.

Two clearly separated families, never blended into one number:

DETERMINISTIC (no API, ``kind = lexical_proxy`` unless noted). These are transparent baselines built on word overlap. They
are NOT semantic judgments and they are not substitutes for the LLM judge or a human reader:

* ``keypoint_coverage``       Correctness proxy: share of the expected key points whose content words (mostly) occur in the
                              answer. A key point's words can appear without the answer asserting it, and a paraphrase can
                              miss; it is not lexical similarity to the reference answer, which would reward copying.
* ``question_coverage``       Relevancy proxy: share of the question's content words that the answer mentions.
* ``lexical_support_rate``    Faithfulness proxy: share of the answer's checked sentences whose content words are mostly
                              found in the source(s) they cite (``rag_prompt.check_claims``). Citation PRESENCE is not
                              support, and an answer with no checkable sentence gets None, never 1.0.
* abstention behaviour        (deterministic, exact): did the system abstain on an unanswerable question (good) or on an
                              answerable one (a false abstention)?

LLM-JUDGED (optional, ``llm_judge.py``; explicitly enabled; reported under ``llm_judge`` and aggregated separately).

Unanswerable questions are scored only on abstention (and on faithfulness if the system answered anyway); they have no
reference answer, so correctness is undefined for them and they are excluded from correctness/relevancy aggregates.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

from src import rag_prompt as rp
from src.evaluation import lexical
from src.evaluation.dataset import EvalQuery

METRIC_KINDS = {"keypoint_coverage": "lexical_proxy", "question_coverage": "lexical_proxy",
                "lexical_support_rate": "lexical_proxy", "abstained": "deterministic", "correct_abstention": "deterministic",
                "false_abstention": "deterministic", "llm_correctness": "llm_judge", "llm_relevancy": "llm_judge",
                "llm_faithfulness": "llm_judge"}
KEYPOINT_THRESHOLD = 0.6
DECIMALS = 6
ABSTAIN_STATUSES = ("abstained", "no_context")


def sources_from_dicts(sources: Sequence[Mapping[str, Any]]) -> list[rp.Source]:
    """Rebuild ``rag_prompt.Source`` objects from the ``to_dict`` form saved in generation results."""
    fields = rp.Source.__dataclass_fields__
    return [rp.Source(**{k: s.get(k) for k in fields}) for s in sources]


def is_abstention(record: Mapping[str, Any]) -> bool:
    return record.get("status") in ABSTAIN_STATUSES or rp.detect_abstention(str(record.get("answer") or ""))


def keypoint_coverage(answer: str, key_points: Sequence[str]) -> dict[str, Any]:
    have = lexical.stems(answer)
    rows = []
    for kp in key_points:
        r = lexical.recall(kp, have)
        rows.append({"key_point": kp, "stem_recall": None if r is None else round(r, 3),
                     "covered": bool(r is not None and r >= KEYPOINT_THRESHOLD)})
    scored = [x for x in rows if x["stem_recall"] is not None]
    return {"coverage": round(sum(x["covered"] for x in scored) / len(scored), DECIMALS) if scored else None,
            "per_key_point": rows}


def question_coverage(answer: str, question: str) -> float | None:
    r = lexical.recall(question, lexical.stems(answer))
    return None if r is None else round(r, DECIMALS)


def lexical_support_rate(answer: str, sources: Sequence[rp.Source]) -> dict[str, Any]:
    checks = rp.check_claims(answer, sources)
    supported = sum(c.status == "supported" for c in checks)
    return {"rate": round(supported / len(checks), DECIMALS) if checks else None, "checked_sentences": len(checks),
            "supported": supported, "weak_support": sum(c.status == "weak_support" for c in checks),
            "uncited": sum(c.status == "uncited" for c in checks),
            "invalid_citation": sum(c.status == "invalid_citation" for c in checks)}


def evaluate_answer(query: EvalQuery, record: Mapping[str, Any], *, judge: Any | None = None) -> dict[str, Any]:
    """Deterministic metrics for one generated answer (``GenerationResult.to_dict()``), plus judge verdicts if a judge is given."""
    answer = str(record.get("answer") or "")
    abstained = is_abstention(record)
    sources = sources_from_dicts(record.get("sources") or [])
    out: dict[str, Any] = {"query_id": query.query_id, "answerable": query.answerable, "status": record.get("status"),
                           "abstained": abstained, "answer_chars": len(answer),
                           "correct_abstention": (abstained if not query.answerable else None),
                           "false_abstention": (abstained if query.answerable else None)}
    if query.answerable and not abstained:
        out["keypoint_coverage"] = keypoint_coverage(answer, query.expected_key_points)["coverage"]
        out["question_coverage"] = question_coverage(answer, query.question)
    if not abstained:
        sup = lexical_support_rate(answer, sources)
        out["lexical_support_rate"], out["lexical_checked_sentences"] = sup["rate"], sup["checked_sentences"]
    elif query.answerable:
        out["keypoint_coverage"] = 0.0  # a refusal covers no key point (counted, not skipped)
    if judge is not None:
        out["llm_judge"] = judge.judge_answer(
            question=query.question, answer=answer, sources=[s.to_dict(True) for s in sources],
            reference=query.reference_answer, key_points=query.expected_key_points, answerable=query.answerable,
            abstained=abstained, generator_model=record.get("model"))
    return out


def _mean(vals: Sequence[float]) -> float | None:
    return round(sum(vals) / len(vals), DECIMALS) if vals else None


def aggregate_generation(per_query: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Macro averages of the deterministic proxies and, separately, of the judge's verdicts."""
    rows = list(per_query.values())
    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]

    def col(rs: Sequence[Mapping[str, Any]], key: str) -> list[float]:
        return [r[key] for r in rs if isinstance(r.get(key), (int, float)) and not isinstance(r.get(key), bool)]

    judged = [r["llm_judge"] for r in rows if r.get("llm_judge")]

    def jcol(section: str, key: str) -> list[float]:
        return [j[section][key] for j in judged if j.get(section) and isinstance(j[section].get(key), (int, float))]

    det = {"queries": len(rows), "answerable": len(answerable), "unanswerable": len(unanswerable),
           "keypoint_coverage_proxy": _mean(col(answerable, "keypoint_coverage")),
           "question_coverage_proxy": _mean(col([r for r in answerable if not r["abstained"]], "question_coverage")),
           "lexical_support_rate_proxy": _mean(col(rows, "lexical_support_rate")),
           "false_abstentions": sum(1 for r in answerable if r["abstained"]),
           "correct_abstentions": sum(1 for r in unanswerable if r["abstained"]),
           "answered_unanswerable": sum(1 for r in unanswerable if not r["abstained"])}
    llm = None
    if judged:
        llm = {"questions_judged": len(judged),
               "correctness_key_point_coverage": _mean(jcol("correctness", "key_point_coverage")),
               "relevancy": _mean(jcol("relevancy", "score")), "faithfulness": _mean(jcol("faithfulness", "score")),
               "judge_errors": sum(len(j["errors"]) for j in judged),
               "contradictions": sum(len((j.get("correctness") or {}).get("contradictions", [])) for j in judged),
               "same_model_as_generator": any(j.get("same_model_as_generator") for j in judged)}
    return {"deterministic_proxies": det, "llm_judge": llm}


def generate_answers(queries: Sequence[EvalQuery], generate: Callable[[str], Any], *, limit: int | None = None) -> dict[str, dict[str, Any]]:
    """Call ``generate(question)`` (e.g. ``Generator.answer``) for each query. This makes API calls when ``generate`` does,
    so the CLI only ever reaches it behind the explicit ``--generate`` flag."""
    out: dict[str, dict[str, Any]] = {}
    for q in (queries if limit is None else queries[:limit]):
        result = generate(q.question)
        out[q.query_id] = result.to_dict() if hasattr(result, "to_dict") else dict(result)
    return out
