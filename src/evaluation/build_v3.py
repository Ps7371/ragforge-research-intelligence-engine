"""Phase 13 dataset builds: the development dataset ``v3`` and the sealed final-test dataset.

* ``evaluation_dataset_v3.jsonl`` = v2's bytes UNCHANGED + the Phase 13 development questions (q105...). v1 and v2 therefore
  remain exact prefixes of v3 (a test pins this), so no earlier label can change.
* the final-test dataset (kept in its own sealed directory, see ``sealed.py``) = questions never used for analysis, tuning or
  reporting before Stage 6 (ids ``t001``...). Its bytes are produced here; the caller decides where to write them.

Both are built from AI-authored PROPOSALS (``human_validated: false``) plus AI-graded pooled candidates. Every judgment is an AI
label (``human_reviewed: false``); human grades live in the review ledgers only. As in Phase 12, an AI pooled grade >= 2 on an
UNANSWERABLE proposal raises ``BuildError`` - the question must be reviewed and re-proposed, never silently flipped.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.evaluation import build_v2 as b2
from src.evaluation import dataset as ds
from src.evaluation import versioning as ver

BuildError = b2.BuildError
DEV_PROPOSALS_PATH = ds.EVAL_DIR / "proposals" / "question_proposals_phase13_dev.jsonl"
DEV_AI_GRADES_PATH = ds.EVAL_DIR / "pooling" / "ai_pooled_grades_v3.json"
SEALED_SEMVER = "1.0.0"
PHASE = "phase_13"


def load_proposals(path: str | Path) -> list[dict[str, Any]]:
    rows = b2.load_proposals(path)
    for r in rows:
        bad = [t for t in r.get("tags", []) if t not in ds.TAGS]
        if bad:
            raise BuildError(f"{r['proposal_id']}: unknown tag(s) {bad}")
    return rows


def _record(p: Mapping[str, Any], pooled: Mapping[str, Mapping[str, Any]], chunks: Mapping[str, Mapping[str, Any]],
            semver: str) -> dict[str, Any]:
    rec = b2._record(p, pooled, chunks)  # shared seed/pooled-judgment logic and the unanswerable guard
    rec["dataset_version"] = semver
    rec["introduced_in"] = PHASE
    rec["tags"] = list(p.get("tags", []))
    rec["annotation"]["split"] = p.get("split", "dev")
    return rec


def _lines(proposals: Sequence[Mapping[str, Any]], ai_grades: Mapping[str, Mapping[str, Mapping[str, Any]]] | None,
           chunks: Mapping[str, Mapping[str, Any]] | None, semver: str, taken_ids: set[str]) -> list[bytes]:
    ai_grades = ai_grades or {}
    chunks = chunks if chunks is not None else ds.load_chunk_store()
    out: list[bytes] = []
    for p in proposals:
        qid = p["proposed_query_id"]
        if qid in taken_ids:
            raise BuildError(f"{qid} collides with an existing query id")
        taken_ids.add(qid)
        rec = _record(p, ai_grades.get(qid, {}), chunks, semver)
        out.append((json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8"))
    return out


def build_v3_bytes(v2_path: str | Path, proposals: Sequence[Mapping[str, Any]],
                   ai_grades: Mapping[str, Mapping[str, Mapping[str, Any]]] | None = None,
                   chunks: Mapping[str, Mapping[str, Any]] | None = None) -> bytes:
    """v2's bytes unchanged, then one JSON line per development proposal."""
    base = Path(v2_path).read_bytes()
    if base and not base.endswith(b"\n"):
        base += b"\n"
    taken = {json.loads(l)["query_id"] for l in base.decode("utf-8").splitlines() if l.strip()}
    return b"".join([base, *_lines(proposals, ai_grades, chunks, ver.SEMVER["v3"], taken)])


def build_sealed_bytes(proposals: Sequence[Mapping[str, Any]],
                       ai_grades: Mapping[str, Mapping[str, Mapping[str, Any]]] | None = None,
                       chunks: Mapping[str, Mapping[str, Any]] | None = None) -> bytes:
    return b"".join(_lines(proposals, ai_grades, chunks, SEALED_SEMVER, set()))


def write_v3(path: str | Path = ver.VERSION_FILES["v3"], v2_path: str | Path = ver.VERSION_FILES["v2"],
             proposals_path: str | Path = DEV_PROPOSALS_PATH, ai_grades_path: str | Path = DEV_AI_GRADES_PATH) -> ds.Dataset:
    """Write v3 and validate it. Refuses to touch v1, v2 or the archive."""
    path = Path(path)
    protected = {Path(ver.VERSION_FILES["v1"]).resolve(), Path(ver.VERSION_FILES["v2"]).resolve(), ver.V1_ARCHIVE.resolve()}
    if path.resolve() in protected:
        raise BuildError("refusing to overwrite the v1/v2 dataset or the archive")
    data = build_v3_bytes(v2_path, load_proposals(proposals_path), b2.load_ai_grades(ai_grades_path))
    path.write_bytes(data)
    return ds.load_dataset(path)


def main() -> None:  # pragma: no cover - thin CLI
    d = write_v3()
    print(json.dumps(d.summary(), indent=2))
    print("sha256", d.sha256)


if __name__ == "__main__":  # pragma: no cover
    main()
