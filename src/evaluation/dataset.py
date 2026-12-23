"""The manually reviewed evaluation dataset: loading, validation and integrity checks.

The dataset (``data/evaluation/evaluation_dataset.jsonl``) is READ-ONLY for every evaluation module: nothing here
writes to it. A query's graded relevance judgments are the ground truth; the ``relevant_chunk_ids`` and
``relevant_document_ids`` fields are derived from them and are re-derived and compared on load, so a hand edit that makes
them disagree is reported instead of silently trusted.

Relevance grades: 0 not relevant, 1 partially relevant, 2 relevant, 3 highly relevant. For binary metrics a chunk is
relevant when its grade is >= ``RELEVANT_MIN_GRADE`` (2). A chunk with no judgment is UNJUDGED, which is not the same
as grade 0; metrics treat it as non-relevant (the usual convention) and report how often it occurs.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = PROJECT_ROOT / "data" / "evaluation"
DATASET_PATH = EVAL_DIR / "evaluation_dataset.jsonl"
CHUNKS_PATH = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"

GRADES = (0, 1, 2, 3)
RELEVANT_MIN_GRADE = 2
CATEGORIES = ("Large Language Models", "Retrieval-Augmented Generation", "Machine Learning",
              "Deep Learning and Transformers", "NLP and Information Retrieval", "AI Agents and Evaluation")
QUESTION_TYPES = ("factual", "conceptual", "technical", "comparison", "multi_passage", "unanswerable")
DIFFICULTIES = ("easy", "medium", "hard")
#: Optional per-question tags (Phase 13): orthogonal to ``question_type`` and absent (empty) in the v1/v2 datasets.
TAGS = ("formula", "numerical", "multi_hop", "terminology_confusion")
#: ``seed_chunk_review`` (Phase 12): the chunk a question was authored from, graded when the question was proposed.
#: Every source except ``human_review`` is an AI-assigned label; human grades live in the review files, not here.
JUDGMENT_SOURCES = ("keyword_scan_review", "pooled_review", "seed_chunk_review", "human_review")

_REQUIRED = ("query_id", "question", "category", "question_type", "difficulty", "answerable", "unanswerable_reason",
             "reference_answer", "expected_key_points", "relevant_chunk_ids", "relevant_document_ids",
             "relevance_judgments", "annotation")


class DatasetError(ValueError):
    """The evaluation dataset is malformed or internally inconsistent."""


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def check_grade(grade: Any) -> int:
    """A relevance grade must be one of 0, 1, 2, 3 (a bool or float is rejected, not coerced)."""
    if isinstance(grade, bool) or not isinstance(grade, int) or grade not in GRADES:
        raise DatasetError(f"invalid relevance grade {grade!r}; expected one of {GRADES}")
    return grade


@dataclass(frozen=True)
class Judgment:
    chunk_id: str
    document_id: str
    grade: int
    rationale: str
    judgment_source: str
    chunk_text_sha256: str
    chunk_index: int | None = None


@dataclass(frozen=True)
class EvalQuery:
    query_id: str
    question: str
    category: str
    question_type: str
    difficulty: str
    answerable: bool
    unanswerable_reason: str | None
    reference_answer: str | None
    expected_key_points: tuple[str, ...]
    judgments: tuple[Judgment, ...]
    relevant_chunk_ids: tuple[str, ...]
    relevant_document_ids: tuple[str, ...]
    annotation: Mapping[str, Any] = field(default_factory=dict)
    tags: tuple[str, ...] = ()

    @property
    def grades(self) -> dict[str, int]:
        """chunk_id -> grade for every JUDGED chunk."""
        return {j.chunk_id: j.grade for j in self.judgments}

    @property
    def relevant_set(self) -> frozenset[str]:
        return frozenset(j.chunk_id for j in self.judgments if j.grade >= RELEVANT_MIN_GRADE)

    @property
    def has_relevant(self) -> bool:
        return bool(self.relevant_set)

    @property
    def human_reviewed(self) -> bool:
        return bool(self.annotation.get("human_reviewed"))


@dataclass(frozen=True)
class Dataset:
    queries: tuple[EvalQuery, ...]
    path: Path
    sha256: str

    def __len__(self) -> int:
        return len(self.queries)

    def by_id(self) -> dict[str, EvalQuery]:
        return {q.query_id: q for q in self.queries}

    def select(self, query_ids: Iterable[str] | None = None, limit: int | None = None) -> tuple[EvalQuery, ...]:
        """A deterministic subset: the named queries (dataset order, unknown ids are an error) then the first ``limit``."""
        qs = self.queries
        if query_ids is not None:
            wanted = list(dict.fromkeys(query_ids))
            known = {q.query_id for q in qs}
            missing = [w for w in wanted if w not in known]
            if missing:
                raise DatasetError(f"unknown query id(s): {', '.join(missing)}")
            qs = tuple(q for q in qs if q.query_id in set(wanted))
        if limit is not None:
            if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
                raise DatasetError(f"limit must be a positive integer, got {limit!r}")
            qs = qs[:limit]
        return qs

    def summary(self) -> dict[str, Any]:
        def count(key: str) -> dict[str, int]:
            out: dict[str, int] = {}
            for q in self.queries:
                v = getattr(q, key)
                out[v] = out.get(v, 0) + 1
            return dict(sorted(out.items()))
        return {"queries": len(self.queries), "answerable": sum(q.answerable for q in self.queries),
                "unanswerable": sum(not q.answerable for q in self.queries),
                "judgments": sum(len(q.judgments) for q in self.queries),
                "judged_relevant_chunks": sum(len(q.relevant_set) for q in self.queries),
                "human_reviewed_queries": sum(q.human_reviewed for q in self.queries),
                "by_category": count("category"), "by_type": count("question_type"), "by_difficulty": count("difficulty")}


def _parse_judgment(qid: str, raw: Mapping[str, Any]) -> Judgment:
    for k in ("chunk_id", "document_id", "grade", "rationale", "judgment_source", "chunk_text_sha256"):
        if k not in raw:
            raise DatasetError(f"{qid}: judgment is missing {k!r}")
    if raw["judgment_source"] not in JUDGMENT_SOURCES:
        raise DatasetError(f"{qid}: unknown judgment_source {raw['judgment_source']!r}")
    if not isinstance(raw["chunk_id"], str) or not raw["chunk_id"].startswith(f"{raw['document_id']}v"):
        raise DatasetError(f"{qid}: chunk {raw['chunk_id']!r} does not belong to document {raw['document_id']!r}")
    return Judgment(raw["chunk_id"], raw["document_id"], check_grade(raw["grade"]), str(raw["rationale"]),
                    raw["judgment_source"], raw["chunk_text_sha256"], raw.get("chunk_index"))


def parse_query(raw: Mapping[str, Any], line: int | str = "?") -> EvalQuery:
    missing = [k for k in _REQUIRED if k not in raw]
    if missing:
        raise DatasetError(f"line {line}: missing field(s) {missing}")
    qid = raw["query_id"]
    if not isinstance(qid, str) or not qid.strip():
        raise DatasetError(f"line {line}: empty query_id")
    if not isinstance(raw["question"], str) or not raw["question"].strip():
        raise DatasetError(f"{qid}: empty question")
    if raw["category"] not in CATEGORIES:
        raise DatasetError(f"{qid}: unknown category {raw['category']!r}")
    if raw["question_type"] not in QUESTION_TYPES:
        raise DatasetError(f"{qid}: unknown question_type {raw['question_type']!r}")
    if raw["difficulty"] not in DIFFICULTIES:
        raise DatasetError(f"{qid}: unknown difficulty {raw['difficulty']!r}")
    if not isinstance(raw["answerable"], bool):
        raise DatasetError(f"{qid}: 'answerable' must be a boolean")
    tags = tuple(raw.get("tags") or ())
    bad_tags = [t for t in tags if t not in TAGS]
    if bad_tags:
        raise DatasetError(f"{qid}: unknown tag(s) {bad_tags}; expected a subset of {TAGS}")
    judgments = tuple(_parse_judgment(qid, j) for j in raw["relevance_judgments"])
    ids = [j.chunk_id for j in judgments]
    if len(set(ids)) != len(ids):
        dup = sorted({i for i in ids if ids.count(i) > 1})
        raise DatasetError(f"{qid}: chunk(s) judged more than once: {dup}")
    derived = [j.chunk_id for j in judgments if j.grade >= RELEVANT_MIN_GRADE]
    if sorted(raw["relevant_chunk_ids"]) != sorted(derived):
        raise DatasetError(f"{qid}: relevant_chunk_ids disagree with the graded judgments (grade >= {RELEVANT_MIN_GRADE})")
    derived_docs = sorted({j.document_id for j in judgments if j.grade >= RELEVANT_MIN_GRADE})
    if sorted(raw["relevant_document_ids"]) != derived_docs:
        raise DatasetError(f"{qid}: relevant_document_ids disagree with the graded judgments")
    if raw["answerable"]:
        if not derived:
            raise DatasetError(f"{qid}: an answerable question needs at least one relevant (grade >= 2) chunk")
        if not (isinstance(raw["reference_answer"], str) and raw["reference_answer"].strip()):
            raise DatasetError(f"{qid}: an answerable question needs a reference_answer")
        if not raw["expected_key_points"]:
            raise DatasetError(f"{qid}: an answerable question needs expected_key_points")
        if raw["question_type"] == "unanswerable":
            raise DatasetError(f"{qid}: question_type 'unanswerable' but answerable is true")
    else:
        if derived:
            raise DatasetError(f"{qid}: an unanswerable question must not have relevant chunks")
        if not (isinstance(raw["unanswerable_reason"], str) and raw["unanswerable_reason"].strip()):
            raise DatasetError(f"{qid}: an unanswerable question needs an explicit unanswerable_reason")
        if raw["question_type"] != "unanswerable":
            raise DatasetError(f"{qid}: answerable is false but question_type is {raw['question_type']!r}")
    return EvalQuery(qid, raw["question"].strip(), raw["category"], raw["question_type"], raw["difficulty"],
                     raw["answerable"], raw["unanswerable_reason"], raw["reference_answer"],
                     tuple(str(k) for k in raw["expected_key_points"]), judgments, tuple(raw["relevant_chunk_ids"]),
                     tuple(raw["relevant_document_ids"]), dict(raw["annotation"]), tags)


def load_dataset(path: str | Path = DATASET_PATH) -> Dataset:
    """Parse and validate the dataset file. Raises ``DatasetError`` with the offending line/query on any problem."""
    path = Path(path)
    if not path.is_file():
        raise DatasetError(f"evaluation dataset not found: {path}")
    queries: list[EvalQuery] = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DatasetError(f"line {n}: invalid JSON ({exc.msg})") from None
            if not isinstance(raw, dict):
                raise DatasetError(f"line {n}: expected a JSON object")
            queries.append(parse_query(raw, n))
    if not queries:
        raise DatasetError("the evaluation dataset is empty")
    seen: set[str] = set()
    for q in queries:
        if q.query_id in seen:
            raise DatasetError(f"duplicate query_id {q.query_id!r}")
        seen.add(q.query_id)
    return Dataset(tuple(queries), path, sha256_file(path))


def verify_against_chunks(dataset: Dataset, chunks_path: str | Path = CHUNKS_PATH) -> list[str]:
    """Problems found when the judgments are compared with the canonical chunk file (empty list == consistent).

    Every judged chunk must exist, belong to the document the judgment names, and have the text that was reviewed
    (SHA-256 of ``chunk_text``). A changed chunk file therefore invalidates the labels loudly instead of silently.
    """
    wanted = {j.chunk_id for q in dataset.queries for j in q.judgments}
    found: dict[str, tuple[str, str]] = {}
    with open(chunks_path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["chunk_id"] in wanted:
                found[row["chunk_id"]] = (row["arxiv_id"], sha256_text(row["chunk_text"]))
    problems: list[str] = []
    for q in dataset.queries:
        for j in q.judgments:
            hit = found.get(j.chunk_id)
            if hit is None:
                problems.append(f"{q.query_id}: chunk {j.chunk_id} not in the canonical chunk file")
            elif hit[0] != j.document_id:
                problems.append(f"{q.query_id}: chunk {j.chunk_id} belongs to {hit[0]}, not {j.document_id}")
            elif hit[1] != j.chunk_text_sha256:
                problems.append(f"{q.query_id}: chunk {j.chunk_id} text changed since it was judged")
    return problems


def load_chunk_store(path: str | Path = CHUNKS_PATH) -> dict[str, dict[str, Any]]:
    """Read-only map chunk_id -> canonical chunk record (used for chunk text, never written back)."""
    store: dict[str, dict[str, Any]] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                store[row["chunk_id"]] = row
    return store
