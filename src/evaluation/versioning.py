"""Evaluation dataset versions and the manifest that identifies them.

* ``v1`` (Phase 11): ``evaluation_dataset.jsonl``; never modified, archived in ``archive/phase_11_baseline/``.
* ``v2`` (Phase 12): ``evaluation_dataset_v2.jsonl``; v1's lines byte-for-byte, plus the Phase 12 questions.
* ``v3`` (Phase 13): ``evaluation_dataset_v3.jsonl``; v2's lines byte-for-byte, plus the Phase 13 DEVELOPMENT questions. The
  sealed final-test set is NOT a version here: it lives in its own sealed directory and is handled only by ``sealed.py``.

``dataset_manifest.json`` records, per version: file, SHA-256, question counts, judgment counts by source, the annotation
scale, the creation date and the review status. Human-review counts are NOT part of the dataset file (human grades live in
``review/relevance_reviewed.csv``); they are written here only by ``refresh_review_counts`` from the review progress, so the
manifest never claims review that did not happen. Results identify the dataset version by name and hash.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from src.evaluation import dataset as ds

EVAL_DIR = ds.EVAL_DIR
MANIFEST_PATH = EVAL_DIR / "dataset_manifest.json"
VERSION_FILES = {"v1": EVAL_DIR / "evaluation_dataset.jsonl", "v2": EVAL_DIR / "evaluation_dataset_v2.jsonl",
                 "v3": EVAL_DIR / "evaluation_dataset_v3.jsonl"}
V1_ARCHIVE = EVAL_DIR / "archive" / "phase_11_baseline" / "evaluation_dataset_v1.jsonl"
SEMVER = {"v1": "1.0.0", "v2": "2.0.0", "v3": "3.0.0"}
PHASE = {"v1": "phase_11", "v2": "phase_12", "v3": "phase_13"}
ANNOTATION_SCALE = {"0": "not relevant", "1": "partially relevant", "2": "relevant", "3": "highly relevant",
                    "binary_relevant_threshold": ds.RELEVANT_MIN_GRADE}


class VersionError(ValueError):
    """Unknown dataset version or a manifest that disagrees with the files."""


def dataset_path(version: str) -> Path:
    if version not in VERSION_FILES:
        raise VersionError(f"unknown dataset version {version!r}; choose from {sorted(VERSION_FILES)}")
    return VERSION_FILES[version]


def describe_version(version: str, path: Path | None = None, created: str | None = None,
                     review: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Manifest entry for one dataset version, computed from the file itself."""
    path = Path(path) if path else dataset_path(version)
    dset = ds.load_dataset(path)
    s = dset.summary()
    by_source: dict[str, int] = {}
    for q in dset.queries:
        for j in q.judgments:
            by_source[j.judgment_source] = by_source.get(j.judgment_source, 0) + 1
    review = dict(review or {})
    total = s["judgments"]
    human = int(review.get("human_reviewed_judgments", 0))
    return {"version": version, "dataset_semver": SEMVER[version], "introduced_in": PHASE[version],
            "file": path.name, "sha256": dset.sha256, "queries": s["queries"], "answerable": s["answerable"],
            "unanswerable": s["unanswerable"], "judgments": total, "judged_relevant_chunks": s["judged_relevant_chunks"],
            "judgments_by_source": dict(sorted(by_source.items())),
            "human_reviewed_judgments": human, "pending_human_review_judgments": total - human,
            "annotation_scale": ANNOTATION_SCALE, "created": created or "unknown",
            "review_status": review.get("review_status") or ("ai_annotated_pending_human_review"
                                                              if human == 0 else "partially_human_reviewed"),
            "by_category": s["by_category"], "by_type": s["by_type"], "by_difficulty": s["by_difficulty"]}


def build_manifest(created: Mapping[str, str], review: Mapping[str, Mapping[str, Any]] | None = None,
                   versions: tuple[str, ...] = ("v1", "v2", "v3")) -> dict[str, Any]:
    review = review or {}
    out = {"manifest_version": 1, "versions": {}}
    for v in versions:
        if dataset_path(v).is_file():
            out["versions"][v] = describe_version(v, created=created.get(v), review=review.get(v))
    return out


def write_manifest(manifest: Mapping[str, Any], path: Path = MANIFEST_PATH) -> None:
    Path(path).write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def read_manifest(path: Path = MANIFEST_PATH) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        raise VersionError(f"dataset manifest not found: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def verify_manifest(manifest: Mapping[str, Any] | None = None) -> list[str]:
    """Problems found comparing the manifest with the dataset files (empty == consistent). Never raises on a mismatch."""
    manifest = manifest if manifest is not None else read_manifest()
    problems: list[str] = []
    for v, entry in manifest.get("versions", {}).items():
        try:
            p = dataset_path(v)
        except VersionError as exc:
            problems.append(str(exc)); continue
        if not p.is_file():
            problems.append(f"{v}: dataset file missing ({p.name})"); continue
        actual = ds.sha256_file(p)
        if actual != entry.get("sha256"):
            problems.append(f"{v}: sha256 differs from the manifest (file {actual[:12]}..., manifest {str(entry.get('sha256'))[:12]}...)")
    return problems


def v1_is_unchanged() -> bool:
    """The live v1 file equals the archived Phase 11 baseline byte for byte."""
    return V1_ARCHIVE.is_file() and ds.sha256_file(V1_ARCHIVE) == ds.sha256_file(VERSION_FILES["v1"])


def version_stamp(version: str, dataset: ds.Dataset) -> dict[str, Any]:
    """What every result file records about the dataset it was computed on."""
    return {"dataset_version": version, "dataset_semver": SEMVER[version], "dataset_file": dataset.path.name,
            "dataset_sha256": dataset.sha256, "queries": len(dataset)}
