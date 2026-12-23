"""Claim-level citation grounding: Citation Precision and Citation Coverage, from REVIEWED support judgments.

A "claim" is a substantive sentence of the answer (one with at least five content words; abstentions and statements that
the sources lack information are not claims). Sentences are split and their markers parsed by ``rag_prompt``; a sentence
that carries no marker of its own but ends a paragraph's citation inherits it (``inherited``).

The lexical claim checker in ``rag_prompt`` is NOT consulted for support. Whether a cited source supports a claim is
decided only by a REVIEW: a human-review file (``citation_review.jsonl``) or an optional LLM-judge verdict loaded in the
same format. A (claim, label) pair with no verdict is ``unreviewed``, and unreviewed pairs are never assumed supported.

Definitions (counted over claims, pooled across answers):

* Citation Precision = cited claims supported by their cited sources / cited claims. A claim is "supported" when at least
  one of its cited sources is judged ``supported`` (``partially_supported`` counts only in the lenient variant).
* Citation Coverage  = substantive claims with a valid supporting citation / all substantive claims.

When some pairs are unreviewed the point estimates would be misleading, so each ratio is reported as a LOWER bound
(unreviewed counted as unsupported) and an UPPER bound (unreviewed counted as supported); a single ``strict`` value is given
only for the reviewed subset (precision) or when nothing is unreviewed (coverage).

Review file format, one JSON object per (claim, label), written by ``review_template``::

    {"query_id": "q001", "claim_id": "q001:c1", "claim_key": "3f9a1c...", "claim_text": "...", "citation_label": "S2",
     "source_chunk_id": "2501.09223v4-c0363-...", "verdict": null | "supported" | "partially_supported" | "unsupported",
     "reviewer": "", "notes": ""}

Rows are matched on (query_id, claim_key, citation_label); claim_key is a hash of the normalised claim text so a review
survives a re-run that numbers the claims differently, and a changed answer simply shows up as unreviewed.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from src import rag_prompt as rp

VERDICTS = ("supported", "partially_supported", "unsupported")
DECIMALS = 6


class ReviewError(ValueError):
    """The citation review file is malformed."""


def claim_key(text: str) -> str:
    return hashlib.sha256(" ".join(text.casefold().split()).encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class Claim:
    claim_id: str
    text: str
    key: str
    labels: tuple[str, ...]  # valid labels cited (or inherited)
    invalid_labels: tuple[str, ...]  # cited labels that are not in the context
    inherited: bool
    source_chunk_ids: tuple[str, ...]  # chunk id behind each valid label, same order


def extract_claims(query_id: str, answer: str, sources: Sequence[rp.Source]) -> list[Claim]:
    """Substantive claims of ``answer`` with their (valid, invalid, inherited) citations."""
    label_to_chunk = {s.label: s.chunk_id for s in sources}
    out = []
    for n, c in enumerate(rp.check_claims(answer, sources), start=1):
        own = rp.extract_citations(c.sentence, list(label_to_chunk))
        out.append(Claim(f"{query_id}:c{n}", c.sentence, claim_key(c.sentence), c.labels, own.invalid, c.inherited,
                         tuple(label_to_chunk[lab] for lab in c.labels)))
    return out


# --------------------------------------------------------------------------- #
# Review file
# --------------------------------------------------------------------------- #
def review_template(per_query_claims: Mapping[str, Sequence[Claim]]) -> list[dict[str, Any]]:
    """One blank review row per (claim, valid citation label). Uncited claims get one row with an empty label."""
    rows = []
    for qid, claims in per_query_claims.items():
        for c in claims:
            targets = list(zip(c.labels, c.source_chunk_ids)) or [("", "")]
            for lab, chunk in targets:
                rows.append({"query_id": qid, "claim_id": c.claim_id, "claim_key": c.key, "claim_text": c.text,
                             "citation_label": lab, "source_chunk_id": chunk, "verdict": None, "reviewer": "", "notes": ""})
    return rows


def load_reviews(path: str | Path) -> dict[tuple[str, str, str], dict[str, Any]]:
    """Reviewed rows keyed by (query_id, claim_key, citation_label). Rows with a null verdict are unreviewed (skipped)."""
    out: dict[tuple[str, str, str], dict[str, Any]] = {}
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ReviewError(f"line {n}: invalid JSON ({exc.msg})") from None
            for k in ("query_id", "claim_key", "citation_label", "verdict"):
                if k not in row:
                    raise ReviewError(f"line {n}: missing {k!r}")
            if row["verdict"] is None or row["verdict"] == "":
                continue
            if row["verdict"] not in VERDICTS:
                raise ReviewError(f"line {n}: verdict must be one of {VERDICTS} or null, got {row['verdict']!r}")
            key = (row["query_id"], row["claim_key"], row["citation_label"])
            if key in out:
                raise ReviewError(f"line {n}: duplicate review for {key}")
            out[key] = row
    return out


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def judge_claim(claim: Claim, query_id: str, reviews: Mapping[tuple[str, str, str], Mapping[str, Any]]) -> dict[str, Any]:
    """Per-claim status from the reviewed verdicts of its cited sources."""
    if not claim.labels:
        status = "invalid_citation" if claim.invalid_labels else "uncited"
        return {"status": status, "label_verdicts": {}}
    verdicts = {lab: (reviews.get((query_id, claim.key, lab)) or {}).get("verdict") for lab in claim.labels}
    vals = list(verdicts.values())
    if "supported" in vals:
        status = "supported"
    elif "partially_supported" in vals:
        status = "partially_supported"
    elif any(v is None for v in vals):
        status = "unreviewed"
    else:
        status = "unsupported"
    return {"status": status, "label_verdicts": {k: (v or "unreviewed") for k, v in verdicts.items()}}


def _ratio(num: int, den: int) -> float | None:
    return round(num / den, DECIMALS) if den else None


def evaluate_citations(query_id: str, answer: str, sources: Sequence[rp.Source],
                       reviews: Mapping[tuple[str, str, str], Mapping[str, Any]] | None = None,
                       grades: Mapping[str, int] | None = None) -> dict[str, Any]:
    """Claim-level citation analysis of one answer. ``grades`` (chunk_id -> relevance grade) enables the irrelevant-source count."""
    reviews = reviews or {}
    claims = extract_claims(query_id, answer, sources)
    rows = []
    irrelevant = unknown_rel = 0
    for c in claims:
        j = judge_claim(c, query_id, reviews)
        rel = {}
        if grades is not None:
            for lab, chunk in zip(c.labels, c.source_chunk_ids):
                g = grades.get(chunk)
                rel[lab] = "unjudged" if g is None else ("irrelevant" if g == 0 else "partial" if g == 1 else "relevant")
            irrelevant += sum(v == "irrelevant" for v in rel.values())
            unknown_rel += sum(v == "unjudged" for v in rel.values())
        rows.append({"claim_id": c.claim_id, "claim_key": c.key, "claim": c.text, "labels": list(c.labels),
                     "invalid_labels": list(c.invalid_labels), "inherited": c.inherited, "source_chunk_ids": list(c.source_chunk_ids),
                     "status": j["status"], "label_verdicts": j["label_verdicts"], "source_relevance": rel})
    counts = _counts(rows)
    counts["cited_to_irrelevant_source_pairs"] = irrelevant if grades is not None else None
    counts["cited_to_unjudged_source_pairs"] = unknown_rel if grades is not None else None
    cite = rp.extract_citations(answer, [s.label for s in sources])
    counts["invalid_labels_in_answer"] = list(cite.invalid)
    return {"query_id": query_id, "claims": rows, "counts": counts, **_ratios(counts)}


def _counts(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    st = [r["status"] for r in rows]
    return {"claims": len(rows), "uncited": st.count("uncited"), "invalid_citation_only": st.count("invalid_citation"),
            "cited": len(rows) - st.count("uncited") - st.count("invalid_citation"),
            "supported": st.count("supported"), "partially_supported": st.count("partially_supported"),
            "unsupported": st.count("unsupported"), "unreviewed": st.count("unreviewed"),
            "multi_source": sum(len(r["labels"]) >= 2 for r in rows),
            "multi_source_supported_by_2plus": sum(
                sum(v == "supported" for v in r["label_verdicts"].values()) >= 2 for r in rows),
            "inherited_citation": sum(bool(r["inherited"]) for r in rows),
            "claims_with_invalid_label": sum(bool(r["invalid_labels"]) for r in rows)}


def _ratios(c: Mapping[str, Any]) -> dict[str, Any]:
    cited, total = c["cited"], c["claims"]
    reviewed = cited - c["unreviewed"]
    sup, par, unrev = c["supported"], c["partially_supported"], c["unreviewed"]
    return {
        "citation_precision": {
            "strict_reviewed_only": _ratio(sup, reviewed), "lenient_reviewed_only": _ratio(sup + par, reviewed),
            "lower_bound": _ratio(sup, cited), "upper_bound": _ratio(sup + par + unrev, cited),
            "reviewed_cited_claims": reviewed, "cited_claims": cited},
        "citation_coverage": {
            "strict": _ratio(sup, total) if unrev == 0 else None, "lenient": _ratio(sup + par, total) if unrev == 0 else None,
            "lower_bound": _ratio(sup, total), "upper_bound": _ratio(sup + par + unrev, total), "claims": total},
        "review_complete": unrev == 0}


def aggregate_citations(per_query: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Pool the claim counts of every answer (claim-level micro aggregation) and recompute the ratios."""
    pooled: dict[str, Any] = {}
    invalid: list[str] = []
    n_pairs_irrel = n_pairs_unj = 0
    have_grades = False
    answers = 0
    for r in per_query:
        answers += 1
        for k, v in r["counts"].items():
            if isinstance(v, int) and not isinstance(v, bool):
                pooled[k] = pooled.get(k, 0) + v
        invalid += [f"{r['query_id']}:{lab}" for lab in r["counts"]["invalid_labels_in_answer"]]
        if r["counts"].get("cited_to_irrelevant_source_pairs") is not None:
            have_grades = True
    for k in ("cited_to_irrelevant_source_pairs", "cited_to_unjudged_source_pairs"):
        if not have_grades:
            pooled[k] = None
    pooled["invalid_labels_in_answers"] = invalid
    if answers == 0:
        return {"answers": 0, "counts": {}, "citation_precision": None, "citation_coverage": None, "review_complete": None}
    base = {k: pooled.get(k, 0) for k in ("claims", "uncited", "invalid_citation_only", "cited", "supported",
                                           "partially_supported", "unsupported", "unreviewed")}
    return {"answers": answers, "counts": pooled, **_ratios(base)}
