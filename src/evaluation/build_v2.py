"""Build ``evaluation_dataset_v2.jsonl`` from the immutable v1 file, the question proposals and (optionally) AI pooled grades.

v1's lines are copied BYTE-FOR-BYTE (a test pins this), so no Phase 11 label can change. New queries are appended with
``dataset_version "2.0.0"`` / ``introduced_in "phase_12"``. Their judgments come from

1. the SEED chunks the question was authored from (``seed_chunk_review``), and
2. optionally, AI grades of pooled candidates (``pooled_review``) read from ``pooling/ai_pooled_grades.json``.

All of it is AI-assigned and marked ``human_reviewed: false``. This module never writes a human grade. If an AI pooled grade
would make an UNANSWERABLE proposal answerable the build refuses (``BuildError``): the question must be reviewed and
re-proposed explicitly, not silently flipped.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.evaluation import dataset as ds
from src.evaluation import versioning as ver

PROPOSALS_PATH = ds.EVAL_DIR / "proposals" / "question_proposals.jsonl"
AI_GRADES_PATH = ds.EVAL_DIR / "pooling" / "ai_pooled_grades.json"
ANNOTATOR = "Claude (AI assistant)"
STATUS = "ai_annotated_pending_human_review"


class BuildError(ValueError):
    """The v2 dataset cannot be built consistently."""


def load_proposals(path: str | Path = PROPOSALS_PATH) -> list[dict[str, Any]]:
    rows = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    ids = [r["proposed_query_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise BuildError("duplicate proposed_query_id in the proposals file")
    for r in rows:
        if r.get("human_validated"):
            raise BuildError(f"{r['proposal_id']}: proposals must not claim human validation")
    return rows


def load_ai_grades(path: str | Path = AI_GRADES_PATH) -> dict[str, dict[str, dict[str, Any]]]:
    """``{query_id: {chunk_id: {"grade": int, "rationale": str}}}``; an absent file means no pooled grades yet."""
    p = Path(path)
    if not p.is_file():
        return {}
    raw = json.loads(p.read_text(encoding="utf-8"))
    for qid, per in raw.items():
        for cid, g in per.items():
            ds.check_grade(g["grade"])
            if not str(g.get("rationale", "")).strip():
                raise BuildError(f"{qid}/{cid}: an AI grade needs a rationale")
    return raw


def _record(p: Mapping[str, Any], pooled: Mapping[str, Mapping[str, Any]], chunks: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    qid = p["proposed_query_id"]
    judgments: list[dict[str, Any]] = []
    seen: set[str] = set()
    for s in p["seed_chunks"]:
        judgments.append({"chunk_id": s["chunk_id"], "document_id": s["document_id"], "chunk_index": s["chunk_index"],
                          "grade": s["provisional_grade"], "rationale": s["rationale"],
                          "judgment_source": "seed_chunk_review", "chunk_text_sha256": s["chunk_text_sha256"]})
        seen.add(s["chunk_id"])
    for cid, g in sorted(pooled.items(), key=lambda kv: (-kv[1]["grade"], kv[0])):
        if cid in seen:
            continue  # the seed judgment stands; a pooled grade never overrides it
        c = chunks[cid]
        judgments.append({"chunk_id": cid, "document_id": c["arxiv_id"], "chunk_index": c["chunk_index"], "grade": g["grade"],
                          "rationale": g["rationale"], "judgment_source": "pooled_review",
                          "chunk_text_sha256": ds.sha256_text(c["chunk_text"])})
    relevant = [j["chunk_id"] for j in judgments if j["grade"] >= ds.RELEVANT_MIN_GRADE]
    if not p["answerable"] and relevant:
        raise BuildError(f"{qid}: unanswerable proposal {p['proposal_id']} has chunk(s) graded >= {ds.RELEVANT_MIN_GRADE} "
                         f"({relevant}); review and re-propose it rather than flipping it silently")
    return {"dataset_version": ver.SEMVER["v2"], "introduced_in": ver.PHASE["v2"], "query_id": qid,
            "question": p["question"], "category": p["category"], "question_type": p["question_type"],
            "difficulty": p["difficulty"], "answerable": p["answerable"], "unanswerable_reason": p["unanswerable_reason"],
            "reference_answer": p["reference_answer"], "expected_key_points": list(p["expected_key_points"]),
            "relevant_chunk_ids": relevant,
            "relevant_document_ids": sorted({j["document_id"] for j in judgments if j["grade"] >= ds.RELEVANT_MIN_GRADE}),
            "relevance_judgments": judgments,
            "annotation": {"status": STATUS, "annotator": ANNOTATOR, "human_reviewed": False,
                           "judged_chunks": len(judgments), "proposal_id": p["proposal_id"]}}


def build_v2_bytes(v1_path: str | Path, proposals: Sequence[Mapping[str, Any]],
                   ai_grades: Mapping[str, Mapping[str, Mapping[str, Any]]] | None = None,
                   chunks: Mapping[str, Mapping[str, Any]] | None = None) -> bytes:
    """The v2 file content: v1's bytes unchanged, then one JSON line per proposal."""
    base = Path(v1_path).read_bytes()
    if base and not base.endswith(b"\n"):
        base += b"\n"
    ai_grades = ai_grades or {}
    chunks = chunks if chunks is not None else ds.load_chunk_store()
    v1_ids = {json.loads(l)["query_id"] for l in base.decode("utf-8").splitlines() if l.strip()}
    out = [base]
    for p in proposals:
        if p["proposed_query_id"] in v1_ids:
            raise BuildError(f"{p['proposed_query_id']} collides with a v1 query id")
        out.append((json.dumps(_record(p, ai_grades.get(p["proposed_query_id"], {}), chunks), ensure_ascii=False) + "\n").encode("utf-8"))
    return b"".join(out)


def write_v2(path: str | Path = ver.VERSION_FILES["v2"], v1_path: str | Path = ver.VERSION_FILES["v1"],
             proposals_path: str | Path = PROPOSALS_PATH, ai_grades_path: str | Path = AI_GRADES_PATH) -> ds.Dataset:
    """Write v2 and validate it. Refuses to touch v1 (the target must not be the v1 file or the archive)."""
    path = Path(path)
    if path.resolve() in {Path(v1_path).resolve(), ver.V1_ARCHIVE.resolve()}:
        raise BuildError("refusing to overwrite the v1 dataset")
    data = build_v2_bytes(v1_path, load_proposals(proposals_path), load_ai_grades(ai_grades_path))
    path.write_bytes(data)
    return ds.load_dataset(path)


def main() -> None:  # pragma: no cover - thin CLI
    d = write_v2()
    print(json.dumps(d.summary(), indent=2))
    print("sha256", d.sha256)


if __name__ == "__main__":  # pragma: no cover
    main()
