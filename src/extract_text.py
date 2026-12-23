"""Extract and lightly clean text from the collected arXiv PDFs (Phase 3).

For every record in ``data/processed/papers_metadata.json`` the matching PDF in
``data/raw/`` is located by arXiv ID, read page by page with ``pypdf``, cleaned
conservatively, and written to ``data/processed/extracted/<pdf-stem>.json``.
A run summary is written to ``data/processed/extraction_report.json``.

Guarantees
----------
* Inputs are read-only: PDFs and collection metadata are never modified.
* Failures are isolated: one unreadable PDF (or page) never stops the run.
* Repeatable: per-document output contains no timestamps, so re-running on the
  same inputs produces byte-identical files (written atomically).
* No fabricated metadata: PDFs without a metadata record are reported, not
  extracted; metadata records without a PDF are reported as ``missing_pdf``.

Cleaning is deliberately conservative. Line structure is preserved (no
paragraph re-flowing), so equations, tables and code listings are not merged.
What *is* done: ligature expansion (fi, fl, ...), removal of control and
zero-width characters, removal of ``(cid:NNN)`` font-mapping placeholders,
joining of words split by an end-of-line hyphen (``retrie-\\nval`` ->
``retrieval``), and whitespace normalisation.

Run:  uv run python -m src.extract_text
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pypdf
from pypdf import PdfReader

# --------------------------------------------------------------------------- #
# Paths and constants
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
METADATA_JSON = PROCESSED_DIR / "papers_metadata.json"
EXTRACTED_DIR = PROCESSED_DIR / "extracted"
REPORT_JSON = PROCESSED_DIR / "extraction_report.json"
LOG_DIR = PROJECT_ROOT / "logs"
LOG_FILE = LOG_DIR / "extract_text.log"

SCHEMA_VERSION = 1
CLEANING_VERSION = 1

MIN_PAGE_CHARS = 10  # a page with fewer cleaned characters counts as empty
MIN_DOC_CHARS = 1000  # fewer total characters -> "insufficient_text"
MAX_EMPTY_PAGE_RATIO = 0.5  # more empty pages than this -> "insufficient_text"

# Status values
OK = "ok"
PARTIAL = "partial"  # some pages raised errors, the rest extracted fine
INSUFFICIENT = "insufficient_text"  # readable PDF but (almost) no text, e.g. scanned
FAILED = "failed"  # PDF could not be opened/parsed at all
MISSING_PDF = "missing_pdf"  # metadata record without a PDF file

METADATA_FIELDS = (
    "arxiv_id", "version", "title", "authors", "abstract", "published", "updated",
    "primary_category", "categories", "pdf_url", "topic", "topic_label",
)

log = logging.getLogger("extract_text")


# --------------------------------------------------------------------------- #
# Cleaning
# --------------------------------------------------------------------------- #
_LIGATURES = {
    "\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi",
    "\ufb04": "ffl", "\ufb05": "st", "\ufb06": "st",
}
_LIGATURE_RE = re.compile("|".join(map(re.escape, _LIGATURES)))
_CID_RE = re.compile(r"\(cid:\d+\)")
# C0 controls (except \t \n), DEL, lone surrogates, soft hyphen, zero-width chars, BOM.
_JUNK_RE = re.compile("[\x00-\x08\x0b-\x1f\x7f\ud800-\udfff\u00ad\u200b\u200c\u200d\u2060\ufeff]")
_SPACE_RE = re.compile("[\u00a0\u1680\u2000-\u200a\u202f\u205f\u3000]")
_HYPHEN_BREAK_RE = re.compile(r"(?<=[a-z]{2})-\n(?=[a-z])")
_INLINE_WS_RE = re.compile(r"[ \t]{2,}")
_BLANK_RUN_RE = re.compile(r"\n{3,}")


@dataclass
class CleaningStats:
    cid_artifacts: int = 0
    junk_chars: int = 0
    hyphen_joins: int = 0

    def add(self, other: CleaningStats) -> None:
        self.cid_artifacts += other.cid_artifacts
        self.junk_chars += other.junk_chars
        self.hyphen_joins += other.hyphen_joins

    def as_dict(self) -> dict[str, int]:
        return {"cid_artifacts": self.cid_artifacts, "junk_chars": self.junk_chars,
                "hyphen_joins": self.hyphen_joins}


def clean_text(raw: str) -> tuple[str, CleaningStats]:
    """Conservatively clean one page of extracted text."""
    stats = CleaningStats()
    text = raw.replace("\r\n", "\n").replace("\r", "\n").replace("\f", "\n")
    text = _LIGATURE_RE.sub(lambda m: _LIGATURES[m.group(0)], text)
    text, stats.cid_artifacts = _CID_RE.subn("", text)
    text, stats.junk_chars = _JUNK_RE.subn("", text)
    text = _SPACE_RE.sub(" ", text)
    # Normalise whitespace per line first so "word- \nnext" style breaks are caught too.
    text = "\n".join(_INLINE_WS_RE.sub(" ", line.strip()) for line in text.split("\n"))
    text, stats.hyphen_joins = _HYPHEN_BREAK_RE.subn("", text)
    text = _BLANK_RUN_RE.sub("\n\n", text).strip()
    return text, stats


# --------------------------------------------------------------------------- #
# Matching PDFs to metadata
# --------------------------------------------------------------------------- #
_OLD_STYLE_ID = re.compile(r"[a-z\-]+(?:\.[A-Z]{2})?_\d{7}")


def parse_pdf_filename(path: Path) -> tuple[str, str]:
    """'2306.03314v1.pdf' -> ('2306.03314', 'v1'); 'quant-ph_0201082v1.pdf' -> ('quant-ph/0201082', 'v1')."""
    m = re.fullmatch(r"(?P<id>.+?)(?P<ver>v\d+)?", path.stem)
    assert m is not None
    arxiv_id = m.group("id")
    if _OLD_STYLE_ID.fullmatch(arxiv_id):
        arxiv_id = arxiv_id.replace("_", "/", 1)
    return arxiv_id, m.group("ver") or ""


def index_pdfs(raw_dir: Path) -> dict[str, list[Path]]:
    """Map arXiv ID -> PDF files in ``raw_dir`` (several versions possible)."""
    index: dict[str, list[Path]] = {}
    for pdf in sorted(raw_dir.glob("*.pdf")):
        index.setdefault(parse_pdf_filename(pdf)[0], []).append(pdf)
    return index


def load_metadata(metadata_path: Path) -> list[dict[str, Any]]:
    data = json.loads(metadata_path.read_text(encoding="utf-8"))
    papers = data["papers"] if isinstance(data, dict) else data
    seen: set[str] = set()
    for rec in papers:
        aid = rec.get("arxiv_id")
        if not aid:
            raise ValueError("metadata record without arxiv_id")
        if aid in seen:
            raise ValueError(f"duplicate arxiv_id in metadata: {aid}")
        seen.add(aid)
    return papers


# --------------------------------------------------------------------------- #
# Extraction
# --------------------------------------------------------------------------- #
@dataclass
class DocResult:
    arxiv_id: str
    status: str
    pdf_path: str | None = None
    output_path: str | None = None
    page_count: int = 0
    char_count: int = 0
    raw_char_count: int = 0
    empty_pages: int = 0
    error_pages: int = 0
    empty_page_numbers: list[int] = field(default_factory=list)
    error_page_numbers: list[int] = field(default_factory=list)
    cleaning: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    error: str | None = None

    def stats_dict(self) -> dict[str, Any]:
        return {
            "page_count": self.page_count,
            "char_count": self.char_count,
            "raw_char_count": self.raw_char_count,
            "empty_page_count": self.empty_pages,
            "empty_page_numbers": self.empty_page_numbers,
            "error_page_count": self.error_pages,
            "error_page_numbers": self.error_page_numbers,
            "cleaning": self.cleaning,
        }


def classify(page_count: int, char_count: int, empty_pages: int, error_pages: int,
             warnings: list[str]) -> str:
    """Decide the document status from its page statistics."""
    empty_ratio = empty_pages / page_count if page_count else 1.0
    if char_count < MIN_DOC_CHARS or empty_ratio > MAX_EMPTY_PAGE_RATIO:
        warnings.append(
            f"insufficient text: {char_count} chars, {empty_pages}/{page_count} empty pages "
            f"(minimum {MIN_DOC_CHARS} chars, max {MAX_EMPTY_PAGE_RATIO:.0%} empty pages); "
            "possibly a scanned PDF"
        )
        return INSUFFICIENT
    return PARTIAL if error_pages else OK


def extract_pdf(pdf_path: Path) -> tuple[list[dict[str, Any]], DocResult]:
    """Extract one PDF page by page. Never raises; failures go into the result."""
    result = DocResult(arxiv_id="", status=FAILED)
    pages: list[dict[str, Any]] = []
    try:
        reader = PdfReader(str(pdf_path))
        if reader.is_encrypted:
            raise ValueError("PDF is encrypted")
        page_objects = list(reader.pages)
    except Exception as exc:  # pypdf raises many unrelated exception types
        result.error = f"cannot open PDF: {type(exc).__name__}: {exc}"
        return pages, result

    totals = CleaningStats()
    for number, page in enumerate(page_objects, start=1):
        entry: dict[str, Any] = {"page": number, "text": "", "char_count": 0, "empty": True, "error": None}
        try:
            raw = page.extract_text() or ""
        except Exception as exc:
            entry["error"] = f"{type(exc).__name__}: {exc}"
            result.error_pages += 1
            result.error_page_numbers.append(number)
            pages.append(entry)
            continue
        text, stats = clean_text(raw)
        totals.add(stats)
        entry.update(text=text, char_count=len(text), empty=len(text) < MIN_PAGE_CHARS)
        result.raw_char_count += len(raw)
        result.char_count += len(text)
        if entry["empty"]:
            result.empty_pages += 1
            result.empty_page_numbers.append(number)
        pages.append(entry)

    result.page_count = len(pages)
    result.cleaning = totals.as_dict()
    if result.error_pages:
        result.warnings.append(f"{result.error_pages} page(s) failed to extract: {result.error_page_numbers}")
    result.status = classify(result.page_count, result.char_count, result.empty_pages,
                             result.error_pages, result.warnings)
    return pages, result


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    os.replace(tmp, path)


def sha256_of(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def process_record(record: dict[str, Any], pdf_index: dict[str, list[Path]],
                   output_dir: Path, project_root: Path) -> tuple[DocResult, set[Path]]:
    """Extract the PDF belonging to one metadata record. Returns (result, PDFs consumed)."""
    aid = record["arxiv_id"]
    candidates = pdf_index.get(aid, [])
    if not candidates:
        return DocResult(arxiv_id=aid, status=MISSING_PDF,
                         error=f"no PDF named for arXiv ID {aid} in the raw directory"), set()

    wanted_version = record.get("version", "")
    chosen = next((p for p in candidates if parse_pdf_filename(p)[1] == wanted_version), candidates[0])
    version_warning = None
    if parse_pdf_filename(chosen)[1] != wanted_version:
        version_warning = (f"PDF version '{parse_pdf_filename(chosen)[1]}' differs from "
                           f"metadata version '{wanted_version}'")

    def rel(p: Path) -> str:
        try:
            return p.relative_to(project_root).as_posix()
        except ValueError:
            return p.as_posix()

    pages, result = extract_pdf(chosen)
    result.arxiv_id = aid
    result.pdf_path = rel(chosen)
    if version_warning:
        result.warnings.append(version_warning)
    expected_pages = record.get("pdf_pages")
    if result.status != FAILED and expected_pages and expected_pages != result.page_count:
        result.warnings.append(f"page count {result.page_count} differs from metadata pdf_pages={expected_pages}")

    if result.status == FAILED:
        log.error("FAILED %s: %s", aid, result.error)
        return result, {chosen}

    document = {
        "schema_version": SCHEMA_VERSION,
        "cleaning_version": CLEANING_VERSION,
        "arxiv_id": aid,
        "metadata": {k: record[k] for k in METADATA_FIELDS if k in record},
        "source": {"pdf_path": result.pdf_path, "pdf_sha256": sha256_of(chosen), "extractor": f"pypdf {pypdf.__version__}"},
        "extraction": {"status": result.status, "warnings": result.warnings, **result.stats_dict()},
        "pages": pages,
    }
    out = output_dir / f"{chosen.stem}.json"
    try:
        atomic_write_json(out, document)
    except OSError as exc:
        result.status = FAILED
        result.error = f"could not write output: {exc}"
        log.error("FAILED %s: %s", aid, result.error)
        return result, {chosen}
    result.output_path = rel(out)
    level = logging.INFO if result.status == OK else logging.WARNING
    log.log(level, "%s %s (%d pages, %d chars, %d empty)", result.status.upper(), aid,
            result.page_count, result.char_count, result.empty_pages)
    return result, {chosen}


def run_extraction(raw_dir: Path = RAW_DIR, metadata_path: Path = METADATA_JSON,
                   output_dir: Path = EXTRACTED_DIR, report_path: Path = REPORT_JSON,
                   project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Extract every PDF that has a metadata record; write documents + report."""
    records = load_metadata(metadata_path)
    pdf_index = index_pdfs(raw_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results: list[DocResult] = []
    consumed: set[Path] = set()
    for record in sorted(records, key=lambda r: r["arxiv_id"]):
        try:
            result, used = process_record(record, pdf_index, output_dir, project_root)
        except Exception as exc:  # last-resort isolation: never stop the whole run
            log.exception("Unexpected error for %s", record.get("arxiv_id"))
            result, used = DocResult(arxiv_id=record["arxiv_id"], status=FAILED,
                                     error=f"unexpected error: {type(exc).__name__}: {exc}"), set()
        if result.status == MISSING_PDF:
            log.error("MISSING_PDF %s", result.arxiv_id)
        results.append(result)
        consumed |= used

    unmatched = sorted(
        p.relative_to(project_root).as_posix() if p.is_relative_to(project_root) else p.as_posix()
        for paths in pdf_index.values() for p in paths if p not in consumed
    )
    for name in unmatched:
        log.warning("PDF without a matching metadata record (not extracted): %s", name)

    def count(status: str) -> int:
        return sum(1 for r in results if r.status == status)

    extracted = [r for r in results if r.output_path]
    summary = {
        "metadata_records": len(records),
        "pdfs_found": sum(len(v) for v in pdf_index.values()),
        "documents_written": len(extracted),
        "ok": count(OK),
        "partial": count(PARTIAL),
        "insufficient_text": count(INSUFFICIENT),
        "failed": count(FAILED),
        "missing_pdf": count(MISSING_PDF),
        "unmatched_pdfs": len(unmatched),
        "total_pages": sum(r.page_count for r in extracted),
        "total_chars": sum(r.char_count for r in extracted),
        "total_empty_pages": sum(r.empty_pages for r in extracted),
    }
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "extractor": f"pypdf {pypdf.__version__}",
        "schema_version": SCHEMA_VERSION,
        "cleaning_version": CLEANING_VERSION,
        "thresholds": {"min_page_chars": MIN_PAGE_CHARS, "min_doc_chars": MIN_DOC_CHARS,
                       "max_empty_page_ratio": MAX_EMPTY_PAGE_RATIO},
        "summary": summary,
        "unmatched_pdfs": unmatched,
        "documents": [
            {"arxiv_id": r.arxiv_id, "status": r.status, "pdf_path": r.pdf_path,
             "output_path": r.output_path, **r.stats_dict(), "warnings": r.warnings, "error": r.error}
            for r in results
        ],
    }
    atomic_write_json(report_path, report)
    return report


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def print_report(report: dict[str, Any], report_path: Path) -> None:
    s = report["summary"]
    bar = "=" * 72
    print(f"\n{bar}\nEXTRACTION REPORT\n{bar}")
    print(f"Metadata records              : {s['metadata_records']}")
    print(f"PDFs found in raw directory   : {s['pdfs_found']}")
    print(f"Documents written             : {s['documents_written']}")
    print(f"  ok                          : {s['ok']}")
    print(f"  partial (page errors)       : {s['partial']}")
    print(f"  insufficient text           : {s['insufficient_text']}")
    print(f"Failed (unreadable PDF)       : {s['failed']}")
    print(f"Missing PDF                   : {s['missing_pdf']}")
    print(f"PDFs without metadata         : {s['unmatched_pdfs']}")
    print(f"Total pages / characters      : {s['total_pages']} / {s['total_chars']}")
    print(f"Empty pages (all documents)   : {s['total_empty_pages']}")
    problems = [d for d in report["documents"] if d["status"] != OK or d["warnings"]]
    if problems:
        print("\nDocuments needing attention:")
        for d in problems:
            detail = d["error"] or "; ".join(d["warnings"])
            print(f"  - {d['arxiv_id']:<14} {d['status']:<18} {detail}")
    try:
        shown = report_path.relative_to(PROJECT_ROOT)
    except ValueError:
        shown = report_path
    print(f"\nReport: {shown}")


def setup_logging(verbose: bool) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s", "%Y-%m-%d %H:%M:%S")
    file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
    file_handler.setFormatter(fmt)
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    console.setLevel(logging.DEBUG if verbose else logging.WARNING)
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    root.handlers[:] = [file_handler, console]
    logging.getLogger("pypdf").setLevel(logging.ERROR)


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Extract and clean text from the collected PDFs.")
    parser.add_argument("--verbose", action="store_true", help="show per-document progress on the console")
    args = parser.parse_args(argv)
    setup_logging(args.verbose)
    try:
        report = run_extraction()
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f"Cannot start extraction: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print_report(report, REPORT_JSON)
    s = report["summary"]
    return 0 if not (s["failed"] or s["missing_pdf"] or s["insufficient_text"]) else 1


if __name__ == "__main__":
    sys.exit(main())
