"""Human relevance-review workflow: queue, human labels, progress and AI/human agreement.

The AI labels in the dataset (``keyword_scan_review``, ``pooled_review``, ``seed_chunk_review``) are NOT ground truth. This
module lets a person grade the same (query, chunk) pairs without ever editing the dataset:

* ``relevance_review_queue.csv``   one row per (query, chunk). The AI grade and rationale are shown for reference; the
                                   reviewer fills ``human_grade`` (0-3), ``review_status`` and ``notes``. Rebuilding the queue
                                   PRESERVES any human fields already entered.
* ``relevance_reviewed.csv``       the ledger of completed human reviews, written by ``sync`` from the queue (or filled by hand).
                                   Only this file feeds the evaluation. It starts empty: nothing is pre-filled, ever.
* ``review_progress.json``         totals, pending, grade changes and AI/human agreement, recomputed from the two files.

An item counts as HUMAN-REVIEWED only when its ledger row has ``review_status == "reviewed"``, a valid grade (0-3) and a
named ``reviewer``. No function here assigns a human grade; the AI grade is stored in a different column and never copied over.

Tiers (which rows matter most): T1 pooled top-5 of some configuration, T2 pooled rank 6-10, T3 already judged but not pooled.
``required`` = pooled OR AI grade >= 1: those rows decide every top-10 metric, so a query is FULLY human-reviewed when all of
its required rows are reviewed (the rest are AI grade-0 chunks that no configuration retrieves).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from src.evaluation import dataset as ds
from src.evaluation.dataset import EvalQuery

REVIEW_DIR = ds.EVAL_DIR / "review"
QUEUE_PATH = REVIEW_DIR / "relevance_review_queue.csv"
REVIEWED_PATH = REVIEW_DIR / "relevance_reviewed.csv"
INSTRUCTIONS_PATH = REVIEW_DIR / "relevance_review_instructions.md"
PROGRESS_PATH = REVIEW_DIR / "review_progress.json"

QUEUE_COLUMNS = ("item_id", "query_id", "query_text", "question_type", "chunk_id", "doc_id", "chunk_index", "chunk_text", "tier", "required",
                 "ai_grade", "ai_judgment_source", "ai_rationale", "human_grade", "review_status", "notes")
REVIEWED_COLUMNS = ("item_id", "query_id", "chunk_id", "ai_grade", "human_grade", "review_status", "reviewer", "reviewed_at", "notes")
STATUSES = ("pending", "reviewed", "skipped", "unsure")
HUMAN_FIELDS = ("human_grade", "review_status", "notes")


class ReviewError(ValueError):
    """A review file is malformed: bad grade, duplicate record, unknown item, missing reviewer."""


def item_id(query_id: str, chunk_id: str) -> str:
    return f"{query_id}|{chunk_id}"


# --------------------------------------------------------------------------- #
# CSV helpers
# --------------------------------------------------------------------------- #
def _read_csv(path: Path) -> list[dict[str, str]]:
    if not Path(path).is_file():
        return []
    with open(path, encoding="utf-8-sig", newline="") as f:
        return [dict(r) for r in csv.DictReader(f)]


def _write_csv(path: Path, columns: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(columns), extrasaction="ignore", lineterminator="\r\n")
        w.writeheader()
        for r in rows:
            w.writerow({c: ("" if r.get(c) is None else r.get(c)) for c in columns})


def parse_human_grade(value: Any) -> int | None:
    """``None`` for blank; an int 0-3 otherwise. Anything else (2.5, 'high', 4, -1, True) is an error, never coerced."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ReviewError(f"invalid human grade {value!r}")
    if isinstance(value, int):
        g = value
    else:
        s = str(value).strip()
        if s == "":
            return None
        if not s.lstrip("-").isdigit():
            raise ReviewError(f"invalid human grade {value!r}; expected one of {ds.GRADES} or blank")
        g = int(s)
    if g not in ds.GRADES:
        raise ReviewError(f"invalid human grade {value!r}; expected one of {ds.GRADES}")
    return g


# --------------------------------------------------------------------------- #
# Queue
# --------------------------------------------------------------------------- #
def build_queue_rows(queries: Sequence[EvalQuery], pool: Mapping[str, Any], chunks: Mapping[str, Mapping[str, Any]],
                     existing: Iterable[Mapping[str, str]] = ()) -> tuple[list[dict[str, Any]], list[str]]:
    """Queue rows (pool order inside each query, which is config-blind) and the ids of preserved-but-orphaned human rows.

    ``existing`` is the current queue file: its human fields (grade, status, notes) are carried over by ``item_id``.
    """
    prior = {r["item_id"]: r for r in existing}
    rows: list[dict[str, Any]] = []
    used: set[str] = set()
    for q in queries:
        judged = {j.chunk_id: j for j in q.judgments}
        cands = pool["queries"].get(q.query_id, {}).get("candidates", [])
        pooled: dict[str, dict[str, Any]] = {c["chunk_id"]: c for c in cands}
        order = [c["chunk_id"] for c in cands] + [cid for cid in judged if cid not in pooled]
        for cid in order:
            if cid not in chunks:
                raise ReviewError(f"{q.query_id}: chunk {cid} is not in the canonical chunk file")
            c = chunks[cid]
            j = judged.get(cid)
            tier = ("T1" if pooled[cid]["in_top5"] else "T2") if cid in pooled else "T3"
            iid = item_id(q.query_id, cid)
            old = prior.get(iid, {})
            used.add(iid)
            rows.append({"item_id": iid, "query_id": q.query_id, "query_text": q.question, "question_type": q.question_type, "chunk_id": cid,
                         "doc_id": c["arxiv_id"], "chunk_index": c["chunk_index"], "chunk_text": c["chunk_text"],
                         "tier": tier, "required": "yes" if (cid in pooled or (j is not None and j.grade >= 1)) else "no",
                         "ai_grade": "" if j is None else j.grade, "ai_judgment_source": "" if j is None else j.judgment_source,
                         "ai_rationale": "" if j is None else j.rationale,
                         "human_grade": old.get("human_grade", ""), "review_status": old.get("review_status") or "pending",
                         "notes": old.get("notes", "")})
    orphans = []
    for iid, old in prior.items():
        if iid not in used:
            orphans.append(iid)
            rows.append({**{c: old.get(c, "") for c in QUEUE_COLUMNS}, "tier": "orphan"})
    return rows, orphans


def write_queue(rows: Sequence[Mapping[str, Any]], path: Path = QUEUE_PATH) -> None:
    _write_csv(path, QUEUE_COLUMNS, rows)


def read_queue(path: Path = QUEUE_PATH) -> list[dict[str, str]]:
    return _read_csv(path)


def check_queue(rows: Sequence[Mapping[str, str]]) -> None:
    """Reject duplicate items and invalid human fields in a queue file."""
    seen: set[str] = set()
    for r in rows:
        iid = r.get("item_id", "")
        if iid in seen:
            raise ReviewError(f"duplicate queue row {iid!r}")
        seen.add(iid)
        parse_human_grade(r.get("human_grade"))
        if (r.get("review_status") or "pending") not in STATUSES:
            raise ReviewError(f"{iid}: invalid review_status {r.get('review_status')!r}; expected one of {STATUSES}")


# --------------------------------------------------------------------------- #
# Ledger (the human labels the evaluation reads)
# --------------------------------------------------------------------------- #
def sync_from_queue(queue: Sequence[Mapping[str, str]], ledger: Sequence[Mapping[str, str]] = (),
                    reviewer: str = "", reviewed_at: str = "") -> list[dict[str, str]]:
    """Ledger rows for every queue row a person has graded (``human_grade`` filled and status ``reviewed``).

    Existing ledger rows are kept as they are (a re-sync never rewrites reviewer or time of an earlier record); a queue row whose
    grade now differs from its ledger row is reported as a conflict instead of being overwritten.
    """
    check_queue(queue)
    out = {r["item_id"]: dict(r) for r in ledger}
    for r in queue:
        g = parse_human_grade(r.get("human_grade"))
        status = r.get("review_status") or "pending"
        if g is None or status != "reviewed":
            continue
        iid = r["item_id"]
        if iid in out:
            if parse_human_grade(out[iid]["human_grade"]) != g:
                raise ReviewError(f"{iid}: queue grade {g} conflicts with the ledger grade {out[iid]['human_grade']}; "
                                  "edit the ledger row deliberately if the review changed")
            continue
        if not reviewer.strip():
            raise ReviewError("a reviewer name is required to record human reviews")
        out[iid] = {"item_id": iid, "query_id": r["query_id"], "chunk_id": r["chunk_id"], "ai_grade": r.get("ai_grade", ""),
                    "human_grade": str(g), "review_status": "reviewed", "reviewer": reviewer.strip(),
                    "reviewed_at": reviewed_at, "notes": r.get("notes", "")}
    return list(out.values())


def write_ledger(rows: Sequence[Mapping[str, Any]], path: Path = REVIEWED_PATH) -> None:
    _write_csv(path, REVIEWED_COLUMNS, rows)


def load_ledger(path: Path = REVIEWED_PATH, queue: Sequence[Mapping[str, str]] | None = None) -> dict[str, dict[str, Any]]:
    """``{item_id: record}`` of VALID human reviews. Raises ``ReviewError`` on a bad grade, duplicate record, unknown item
    (when ``queue`` is given) or a ``reviewed`` row with no reviewer; rows that are not ``reviewed`` are not human labels."""
    known = {r["item_id"] for r in queue} if queue is not None else None
    out: dict[str, dict[str, Any]] = {}
    for n, r in enumerate(_read_csv(path), start=2):
        iid = (r.get("item_id") or "").strip()
        if not iid:
            raise ReviewError(f"{Path(path).name} row {n}: missing item_id")
        if iid in out:
            raise ReviewError(f"duplicate review record for {iid!r} (row {n})")
        if known is not None and iid not in known:
            raise ReviewError(f"{iid!r} (row {n}) is not an item of the review queue")
        status = (r.get("review_status") or "").strip()
        if status not in STATUSES:
            raise ReviewError(f"{iid}: invalid review_status {status!r}; expected one of {STATUSES}")
        g = parse_human_grade(r.get("human_grade"))
        if status == "reviewed":
            if g is None:
                raise ReviewError(f"{iid}: status 'reviewed' needs a human_grade")
            if not (r.get("reviewer") or "").strip():
                raise ReviewError(f"{iid}: a reviewed row needs a reviewer")
        out[iid] = {**r, "human_grade": g}
    return {k: v for k, v in out.items() if v["review_status"] == "reviewed"}


# --------------------------------------------------------------------------- #
# Progress and agreement
# --------------------------------------------------------------------------- #
def _ai(row: Mapping[str, Any]) -> int | None:
    v = row.get("ai_grade")
    return None if v in (None, "") else int(v)


def agreement(pairs: Sequence[tuple[int, int]]) -> dict[str, Any]:
    """AI vs human agreement over (ai_grade, human_grade) pairs. Empty input gives ``n: 0`` and no statistics."""
    n = len(pairs)
    if n == 0:
        return {"n": 0}
    exact = sum(a == h for a, h in pairs) / n
    binary = sum((a >= ds.RELEVANT_MIN_GRADE) == (h >= ds.RELEVANT_MIN_GRADE) for a, h in pairs) / n
    within1 = sum(abs(a - h) <= 1 for a, h in pairs) / n
    confusion = [[sum(1 for a, h in pairs if a == i and h == j) for j in ds.GRADES] for i in ds.GRADES]
    return {"n": n, "exact_agreement": round(exact, 4), "binary_agreement": round(binary, 4),
            "within_one_agreement": round(within1, 4), "mean_abs_diff": round(sum(abs(a - h) for a, h in pairs) / n, 4),
            "cohen_kappa": _kappa(pairs, ds.GRADES), "cohen_kappa_binary": _kappa(
                [(int(a >= ds.RELEVANT_MIN_GRADE), int(h >= ds.RELEVANT_MIN_GRADE)) for a, h in pairs], (0, 1)),
            "confusion_matrix_rows_ai_cols_human": confusion, "grades": list(ds.GRADES)}


def _kappa(pairs: Sequence[tuple[int, int]], labels: Sequence[int]) -> float | None:
    n = len(pairs)
    po = sum(a == h for a, h in pairs) / n
    pe = sum((sum(1 for a, _ in pairs if a == k) / n) * (sum(1 for _, h in pairs if h == k) / n) for k in labels)
    return None if abs(1 - pe) < 1e-12 else round((po - pe) / (1 - pe), 4)


def progress(queue: Sequence[Mapping[str, Any]], ledger: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Review progress recomputed from the queue and the ledger (never stored state)."""
    by_item = {r["item_id"]: r for r in queue}
    req = {k for k, r in by_item.items() if r.get("required") == "yes"}
    reviewed = {k for k in ledger if k in by_item}
    pairs, changes = [], 0
    for k in reviewed:
        a, h = _ai(by_item[k]), ledger[k]["human_grade"]
        if a is not None:
            pairs.append((a, h))
            changes += a != h
    per_q: dict[str, dict[str, int]] = {}
    for k, r in by_item.items():
        d = per_q.setdefault(r["query_id"], {"required": 0, "required_reviewed": 0, "items": 0, "reviewed": 0})
        d["items"] += 1
        d["reviewed"] += k in reviewed
        if k in req:
            d["required"] += 1
            d["required_reviewed"] += k in reviewed
    fully = sorted(q for q, d in per_q.items() if d["required"] and d["required_reviewed"] == d["required"])
    partial = sorted(q for q, d in per_q.items() if d["required_reviewed"] and q not in fully)
    n_rev = len(reviewed)
    tiers = {t: {"total": sum(1 for r in queue if r.get("tier") == t),
                 "reviewed": sum(1 for k in reviewed if by_item[k].get("tier") == t)} for t in ("T1", "T2", "T3", "orphan")}
    return {"status": "not_started" if n_rev == 0 else ("complete" if n_rev == len(by_item) else "in_progress"),
            "queue_items": len(by_item), "queries": len(per_q), "required_items": len(req),
            "human_reviewed_items": n_rev, "pending_items": len(by_item) - n_rev,
            "required_reviewed": len(req & reviewed), "required_pending": len(req - reviewed),
            "items_with_ai_grade_reviewed": len(pairs), "items_without_ai_grade_reviewed": n_rev - len(pairs),
            "grade_changes_vs_ai": changes, "tiers": tiers,
            "fully_human_reviewed_queries": fully, "partially_reviewed_queries": partial,
            "agreement_ai_vs_human": agreement(pairs),
            "note": "AI grades are not ground truth; a row is human-reviewed only when the ledger has a reviewed record with a "
                    "named reviewer."}


def human_grades_by_query(queue: Sequence[Mapping[str, Any]], ledger: Mapping[str, Mapping[str, Any]]
                          ) -> dict[str, dict[str, int]]:
    """``{query_id: {chunk_id: human_grade}}`` for reviewed items only (no AI grade is ever mixed in)."""
    out: dict[str, dict[str, int]] = {}
    for r in queue:
        h = ledger.get(r["item_id"])
        if h is not None:
            out.setdefault(r["query_id"], {})[r["chunk_id"]] = h["human_grade"]
    return out


def fully_reviewed_queries(queue: Sequence[Mapping[str, Any]], ledger: Mapping[str, Mapping[str, Any]]) -> list[str]:
    return progress(queue, ledger)["fully_human_reviewed_queries"]


def write_progress(prog: Mapping[str, Any], path: Path = PROGRESS_PATH) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(prog, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv: Sequence[str] | None = None) -> int:
    import argparse
    from src.evaluation import versioning as ver
    ap = argparse.ArgumentParser(description="Human relevance-review workflow (queue / sync / progress).")
    ap.add_argument("command", choices=("queue", "sync", "progress"))
    ap.add_argument("--dataset-version", default="v2")
    ap.add_argument("--reviewer", default="", help="name recorded for newly synced reviews (required by sync)")
    ap.add_argument("--reviewed-at", default="", help="date recorded for newly synced reviews")
    a = ap.parse_args(argv)
    if a.command == "queue":
        from src.evaluation import pooling
        dset = ds.load_dataset(ver.dataset_path(a.dataset_version))
        pool = json.loads(pooling.POOL_PATH.read_text(encoding="utf-8"))
        rows, orphans = build_queue_rows(dset.queries, pool, ds.load_chunk_store(), read_queue())
        write_queue(rows)
        print(f"queue: {len(rows)} rows ({len(orphans)} orphaned human rows preserved)")
    elif a.command == "sync":
        queue = read_queue()
        led = sync_from_queue(queue, list(_read_csv(REVIEWED_PATH)), a.reviewer, a.reviewed_at)
        write_ledger(led)
        print(f"ledger: {len(led)} records")
    queue = read_queue()
    prog = progress(queue, load_ledger(queue=queue))
    write_progress(prog)
    print(json.dumps({k: prog[k] for k in ("status", "queue_items", "required_items", "human_reviewed_items", "pending_items")}))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
