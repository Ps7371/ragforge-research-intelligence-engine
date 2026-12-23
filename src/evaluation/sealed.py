"""The sealed final-test set (Phase 13).

Purpose: a benchmark that no tuning decision has ever seen. The rules this module enforces mechanically:

1. The sealed questions live ONLY in ``data/evaluation/sealed_test/`` (their own dataset, pooling, grades and review files). They
   are never merged into ``evaluation_dataset_v*.jsonl`` and no development loader reads that directory.
2. ``seal()`` records the dataset's SHA-256, the SHA-256 of the sorted question ids, the question counts and the sealing date in
   ``seal_manifest.json`` and marks the files read-only. ``verify_seal()`` reports any later change (it never repairs anything).
3. The only sanctioned reader is ``load_sealed(reason)``. It refuses an empty reason and APPENDS one line per access to
   ``sealed_access_log.jsonl`` (time, reason, file hash), so any peeking is visible in the project history.
4. Allowed uses before Stage 6: label creation (pooling and AI grading) and human review of the sealed queue. NO metric may be
   computed on sealed data and no optimisation module may reference this directory (a test scans the source tree).
5. ``check_disjoint`` proves the sealed and development sets share no query id and no (near-)duplicate question.

Nothing here prints question text; reports show counts and hashes only.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import re
import stat
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.evaluation import dataset as ds

SEALED_DIR = ds.EVAL_DIR / "sealed_test"
SEALED_DATASET = SEALED_DIR / "final_test_v1.jsonl"
SEAL_MANIFEST = SEALED_DIR / "seal_manifest.json"
ACCESS_LOG = SEALED_DIR / "sealed_access_log.jsonl"
SPLITS_PATH = ds.EVAL_DIR / "splits_manifest.json"
ALLOWED_PURPOSES = ("label_creation", "human_review_queue", "seal_verification", "stage6_final_evaluation")
_STOP = frozenset("the a an of in on for to and or is are was were be by with as at from that this it its which what how why "
                  "does do did can into their than then".split())


class SealError(RuntimeError):
    """A sealed-set rule was violated (no reason given, tampered files, overlap with development questions)."""


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat()


def ids_hash(query_ids: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(sorted(query_ids)).encode("utf-8")).hexdigest()


def _tokens(text: str) -> frozenset[str]:
    return frozenset(w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP)


def jaccard(a: str, b: str) -> float:
    ta, tb = _tokens(a), _tokens(b)
    return len(ta & tb) / max(1, len(ta | tb))


def _set_readonly(path: Path, readonly: bool) -> None:
    mode = stat.S_IREAD | stat.S_IRGRP | stat.S_IROTH if readonly else stat.S_IWRITE | stat.S_IREAD
    os.chmod(path, mode)


def seal(dataset_path: Path = SEALED_DATASET, manifest_path: Path = SEAL_MANIFEST, note: str = "") -> dict[str, Any]:
    """Write the seal manifest for an existing sealed dataset and make it read-only. Refuses to re-seal a sealed set."""
    dataset_path, manifest_path = Path(dataset_path), Path(manifest_path)
    if manifest_path.exists():
        raise SealError("the sealed set already has a seal manifest; sealing is one-way (create a new versioned file instead)")
    dset = ds.load_dataset(dataset_path)
    s = dset.summary()
    manifest = {"seal_manifest_version": 1, "sealed_at": _now(), "dataset_file": dataset_path.name, "sha256": dset.sha256,
                "query_ids_sha256": ids_hash([q.query_id for q in dset.queries]), "queries": s["queries"],
                "answerable": s["answerable"], "unanswerable": s["unanswerable"], "by_category": s["by_category"],
                "by_type": s["by_type"], "by_difficulty": s["by_difficulty"],
                "judgments": s["judgments"], "human_reviewed_queries": s["human_reviewed_queries"],
                "rules": ["no tuning, threshold or configuration choice may use these questions or their labels",
                          "no metric is computed on this set before Stage 6",
                          "every read through load_sealed() is appended to sealed_access_log.jsonl",
                          "labels are AI-assigned until a human completes the sealed review queue"],
                "note": note}
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    for p in (dataset_path, manifest_path):
        _set_readonly(p, True)
    return manifest


def verify_seal(dataset_path: Path = SEALED_DATASET, manifest_path: Path = SEAL_MANIFEST) -> list[str]:
    """Problems found (empty == intact). Does not read or print question text."""
    problems: list[str] = []
    dataset_path, manifest_path = Path(dataset_path), Path(manifest_path)
    if not manifest_path.is_file():
        return ["seal manifest missing"]
    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not dataset_path.is_file():
        return ["sealed dataset missing"]
    if ds.sha256_file(dataset_path) != m["sha256"]:
        problems.append("sealed dataset sha256 differs from the seal manifest (the sealed set was modified)")
    return problems


def log_access(reason: str, purpose: str, path: Path = ACCESS_LOG, who: str = "claude_code_session") -> dict[str, Any]:
    if purpose not in ALLOWED_PURPOSES:
        raise SealError(f"unknown purpose {purpose!r}; expected one of {ALLOWED_PURPOSES}")
    if not isinstance(reason, str) or len(reason.strip()) < 10:
        raise SealError("opening the sealed set requires a reason of at least 10 characters")
    entry = {"time": _now(), "purpose": purpose, "reason": reason.strip(), "who": who}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry


def read_access_log(path: Path = ACCESS_LOG) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.is_file():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def load_sealed(reason: str, purpose: str = "label_creation", dataset_path: Path = SEALED_DATASET,
                manifest_path: Path = SEAL_MANIFEST, log_path: Path = ACCESS_LOG) -> ds.Dataset:
    """The only sanctioned way to read sealed questions. Logs the access, refuses a tampered set, never prints content.

    ``stage6_final_evaluation`` is the only purpose that may be used for scoring; callers in earlier stages must use
    ``label_creation`` or ``human_review_queue``.
    """
    log_access(reason, purpose, log_path)
    if Path(manifest_path).is_file():
        problems = verify_seal(dataset_path, manifest_path)
        if problems:
            raise SealError("; ".join(problems))
    return ds.load_dataset(dataset_path)


def check_disjoint(dev: ds.Dataset, sealed: ds.Dataset, max_jaccard: float = 0.5) -> list[str]:
    """Problems if the sets share an id or contain near-duplicate questions. Messages carry ids only, never text."""
    problems: list[str] = []
    dev_ids = {q.query_id for q in dev.queries}
    for q in sealed.queries:
        if q.query_id in dev_ids:
            problems.append(f"query id {q.query_id} appears in both the development and the sealed set")
    for sq in sealed.queries:
        for dq in dev.queries:
            if jaccard(sq.question, dq.question) >= max_jaccard:
                problems.append(f"sealed {sq.query_id} is a near-duplicate of development {dq.query_id}")
    return problems


def write_splits_manifest(dev: ds.Dataset, dev_version: str, dev_semver: str, sealed_manifest: Mapping[str, Any],
                          dev_original_ids: Sequence[str], path: Path = SPLITS_PATH,
                          sealed_extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Record the train/dev/test separation in one reviewable file (counts and hashes only)."""
    m = {"splits_manifest_version": 1, "written_at": _now(),
         "development": {"dataset_version": dev_version, "dataset_semver": dev_semver, "dataset_file": dev.path.name,
                         "sha256": dev.sha256, "queries": len(dev), "query_ids_sha256": ids_hash([q.query_id for q in dev.queries]),
                         "role": "all tuning, error analysis and experiment selection",
                         "seen_by_phase12_analysis": len(dev_original_ids)},
         "sealed_test": {"dataset_file": sealed_manifest["dataset_file"], "sha256": sealed_manifest["sha256"],
                         "query_ids_sha256": sealed_manifest["query_ids_sha256"], "queries": sealed_manifest["queries"],
                         "sealed_at": sealed_manifest["sealed_at"],
                         "role": "one-time final evaluation in Stage 6; never used for tuning", **dict(sealed_extra or {})},
         "rules": ["development and sealed sets share no query id and no near-duplicate question",
                   "no sealed metric is computed before Stage 6", "sealed access is logged in sealed_access_log.jsonl"]}
    Path(path).write_text(json.dumps(m, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return m
