"""Collect a topic-balanced corpus of arXiv research papers (Phase 2).

Searches arXiv through the ``arxiv`` package, downloads the original PDFs into
``data/raw/``, validates them, and records real arXiv metadata in
``data/processed/papers_metadata.json`` (+ a CSV copy).

Design notes
------------
* Resumable: the metadata JSON is the source of truth. On start-up every record
  is re-validated against its PDF on disk; only missing papers are fetched.
* Topic quotas are strict. A paper is only ever counted for the topic whose
  search found it *and* whose keyword filter matched its title/abstract. If a
  topic cannot be filled, the shortfall is reported - it is never back-filled
  with papers from other topics.
* Each paper is assigned to exactly one topic. Topics are processed from the
  most specific to the most general (see ``PROCESS_ORDER``), so e.g. a RAG
  paper is not swallowed by the broader LLM topic.
* Polite to arXiv: one request at a time, >= 3 s between requests (API pages
  and PDF downloads share one spacing rule), retry/backoff on 429/503.

Run:  uv run python -m src.collect_papers
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import arxiv
import requests
from pypdf import PdfReader

# --------------------------------------------------------------------------- #
# Paths and constants
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
LOG_DIR = PROJECT_ROOT / "logs"
METADATA_JSON = PROCESSED_DIR / "papers_metadata.json"
METADATA_CSV = PROCESSED_DIR / "papers_metadata.csv"
STATE_JSON = PROCESSED_DIR / "collection_state.json"
LOG_FILE = LOG_DIR / "collect_papers.log"

MIN_DELAY_SECONDS = 3.0  # arXiv API terms: no more than 1 request / 3 s
API_PAGE_SIZE = 100
MAX_RESULTS_PER_QUERY = 300
DOWNLOAD_ATTEMPTS = 3
MAX_ATTEMPTS_PER_PAPER = 3  # across all runs; then the paper is given up on
MIN_PDF_BYTES = 5 * 1024
USER_AGENT = "rag-pipeline-from-scratch/0.1 (educational research-paper collector)"

CSV_FIELDS = [
    "arxiv_id", "version", "title", "authors", "abstract", "published", "updated",
    "primary_category", "categories", "pdf_url", "topic", "topic_label",
    "pdf_path", "pdf_size_bytes", "pdf_pages", "pdf_sha256", "downloaded_at",
]

log = logging.getLogger("collect_papers")


# --------------------------------------------------------------------------- #
# Topic definitions
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Topic:
    key: str
    label: str
    target: int
    queries: tuple[str, ...]  # tried in order until the quota is filled
    keywords: tuple[str, ...]  # regexes; title+abstract must match at least one
    _compiled: tuple[re.Pattern[str], ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "_compiled", tuple(re.compile(k, re.IGNORECASE) for k in self.keywords)
        )

    def is_relevant(self, title: str, abstract: str) -> bool:
        text = f"{title}\n{abstract}"
        return any(p.search(text) for p in self._compiled)


_CL_AI_LG = "(cat:cs.CL OR cat:cs.AI OR cat:cs.LG)"

TOPICS: dict[str, Topic] = {
    t.key: t
    for t in (
        Topic(
            key="llm",
            label="Large Language Models",
            target=10,
            queries=(
                f'(ti:"large language model" OR ti:"large language models") AND {_CL_AI_LG}',
                '(abs:"instruction tuning" OR abs:"in-context learning" OR abs:"chain-of-thought") AND cat:cs.CL',
                '(abs:LLM OR abs:LLMs) AND (abs:pretraining OR abs:alignment OR abs:"scaling laws") AND (cat:cs.CL OR cat:cs.LG)',
                'ti:"language model" AND (abs:hallucination OR abs:reasoning OR abs:"fine-tuning") AND cat:cs.CL',
                '(ti:GPT OR ti:LLaMA OR ti:"foundation model" OR ti:"foundation models") AND (cat:cs.CL OR cat:cs.AI)',
            ),
            keywords=(r"language model", r"\bLLMs?\b", r"\bGPT", r"foundation model", r"in-context learning", r"instruction[- ]tun"),
        ),
        Topic(
            key="rag",
            label="Retrieval-Augmented Generation",
            target=10,
            queries=(
                '(ti:"retrieval-augmented" OR ti:"retrieval augmented") AND (cat:cs.CL OR cat:cs.IR OR cat:cs.AI OR cat:cs.LG)',
                'abs:"retrieval-augmented generation" AND (cat:cs.CL OR cat:cs.IR OR cat:cs.AI)',
                'ti:RAG AND (abs:retrieval OR abs:"language model") AND (cat:cs.CL OR cat:cs.IR OR cat:cs.AI)',
                '(abs:"retrieval-augmented" OR abs:"retrieval augmented") AND (abs:"question answering" OR abs:"knowledge-intensive") AND cat:cs.CL',
                '(abs:"retrieval-enhanced" OR abs:"retrieval-based generation" OR abs:"augmented generation") AND (cat:cs.CL OR cat:cs.IR)',
            ),
            keywords=(r"retrieval[- ]augment", r"\bRAG\b", r"retrieval[- ]enhanced", r"retrieval[- ]based generation", r"augmented generation"),
        ),
        Topic(
            key="ml",
            label="Machine Learning",
            target=8,
            queries=(
                'ti:"machine learning" AND (cat:cs.LG OR cat:stat.ML)',
                '(abs:"gradient boosting" OR abs:"random forest" OR abs:"support vector" OR abs:"kernel methods") AND (cat:cs.LG OR cat:stat.ML)',
                '(abs:"semi-supervised" OR abs:"active learning" OR abs:"transfer learning" OR abs:"meta-learning") AND (cat:cs.LG OR cat:stat.ML)',
                '(abs:"federated learning" OR abs:"representation learning" OR abs:"reinforcement learning") AND (cat:cs.LG OR cat:stat.ML)',
                'abs:"statistical learning" AND (abs:generalization OR abs:"sample complexity") AND (cat:cs.LG OR cat:stat.ML)',
            ),
            keywords=(r"machine learning", r"\blearning\b", r"classifier", r"boosting", r"random forest", r"kernel"),
        ),
        Topic(
            key="dl",
            label="Deep Learning and Transformers",
            target=7,
            queries=(
                '(ti:transformer OR ti:transformers) AND abs:attention AND (cat:cs.LG OR cat:cs.CL OR cat:cs.CV)',
                '(abs:"self-attention" OR abs:"multi-head attention") AND (cat:cs.LG OR cat:cs.CL OR cat:cs.CV)',
                '(ti:"deep learning" OR ti:"deep neural network" OR ti:"deep neural networks") AND (cat:cs.LG OR cat:cs.NE OR cat:cs.CV)',
                '(abs:"vision transformer" OR abs:BERT OR abs:"encoder-decoder") AND (cat:cs.LG OR cat:cs.CL OR cat:cs.CV)',
                '(abs:"convolutional neural network" OR abs:"residual network" OR abs:"batch normalization") AND (cat:cs.LG OR cat:cs.CV OR cat:cs.NE)',
            ),
            keywords=(r"transformer", r"attention", r"deep learning", r"neural network", r"\bBERT\b", r"convolutional"),
        ),
        Topic(
            key="nlp_ir",
            label="NLP and Information Retrieval",
            target=8,
            queries=(
                '(ti:"information retrieval" OR ti:"passage retrieval" OR ti:"dense retrieval") AND cat:cs.IR',
                '(abs:"question answering" OR abs:"named entity recognition" OR abs:"text classification") AND cat:cs.CL',
                '(ti:"neural ranking" OR ti:reranking OR ti:"learning to rank") AND cat:cs.IR',
                '(abs:"machine translation" OR abs:"text summarization" OR abs:"sentiment analysis" OR abs:"semantic parsing") AND cat:cs.CL',
                '(abs:BM25 OR abs:"sparse retrieval" OR abs:"query expansion") AND cat:cs.IR',
            ),
            keywords=(r"retriev", r"ranking", r"\bNLP\b", r"natural language", r"question answering", r"translation", r"summariz", r"sentiment", r"entity recognition", r"parsing", r"text classification", r"search"),
        ),
        Topic(
            key="agents_eval",
            label="AI Agents and Evaluation",
            target=7,
            queries=(
                '(ti:agent OR ti:agents OR ti:agentic) AND (abs:"language model" OR abs:LLM) AND (cat:cs.AI OR cat:cs.CL OR cat:cs.MA)',
                '(abs:"tool use" OR abs:"tool learning" OR abs:"function calling" OR abs:"multi-agent") AND (abs:LLM OR abs:"language model") AND (cat:cs.AI OR cat:cs.CL OR cat:cs.MA)',
                '(ti:benchmark OR ti:evaluation) AND (abs:"language model" OR abs:agents) AND (cat:cs.CL OR cat:cs.AI)',
                '(abs:"LLM-as-a-judge" OR abs:"LLM as a judge" OR abs:"LLM-based evaluation") AND (cat:cs.CL OR cat:cs.AI)',
                '(abs:agent AND abs:benchmark) AND (cat:cs.AI OR cat:cs.CL OR cat:cs.SE)',
            ),
            keywords=(r"\bagent", r"agentic", r"evaluat", r"benchmark", r"LLM-as-a-judge", r"tool use", r"multi-agent"),
        ),
    )
}

FULL_TARGET = sum(t.target for t in TOPICS.values())  # 50

# Most specific first, so broad topics do not absorb papers of narrower ones.
PROCESS_ORDER = ("rag", "agents_eval", "nlp_ir", "dl", "llm", "ml")
# Report order follows the project specification.
REPORT_ORDER = ("llm", "rag", "ml", "dl", "nlp_ir", "agents_eval")


# --------------------------------------------------------------------------- #
# Errors and helpers
# --------------------------------------------------------------------------- #
class MissingMetadataError(Exception):
    """A required arXiv metadata field is absent or empty."""


class InvalidPDFError(Exception):
    """The downloaded file is not a complete, readable PDF."""


class DownloadError(Exception):
    """The PDF could not be downloaded after all retries."""


class RateLimiter:
    """Enforces a minimum gap between consecutive arXiv requests."""

    def __init__(self, interval: float) -> None:
        self.interval = interval
        self._last = 0.0

    def wait(self) -> None:
        gap = time.monotonic() - self._last
        if gap < self.interval:
            time.sleep(self.interval - gap)
        self._last = time.monotonic()

    def mark(self) -> None:
        self._last = time.monotonic()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def split_arxiv_id(short_id: str) -> tuple[str, str]:
    """'2107.05580v2' -> ('2107.05580', 'v2'); 'quant-ph/0201082v1' -> ('quant-ph/0201082', 'v1')."""
    m = re.fullmatch(r"(?P<base>.+?)(?P<ver>v\d+)?", short_id.strip())
    assert m is not None
    return m.group("base"), m.group("ver") or ""


def pdf_filename(arxiv_id: str, version: str) -> str:
    return f"{arxiv_id.replace('/', '_')}{version}.pdf"


def atomic_write_text(path: Path, text: str, encoding: str = "utf-8", newline: str | None = None) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding=encoding, newline=newline) as fh:
        fh.write(text)
    os.replace(tmp, path)


def validate_pdf(path: Path) -> tuple[int, int, str]:
    """Return (size_bytes, page_count, sha256) or raise InvalidPDFError."""
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise InvalidPDFError(f"cannot stat file: {exc}") from exc
    if size < MIN_PDF_BYTES:
        raise InvalidPDFError(f"file too small ({size} bytes)")
    with open(path, "rb") as fh:
        head = fh.read(1024)
        fh.seek(max(0, size - 2048))
        tail = fh.read()
    if b"%PDF-" not in head:
        raise InvalidPDFError("missing %PDF header (not a PDF, possibly an HTML error page)")
    if b"%%EOF" not in tail:
        raise InvalidPDFError("missing %%EOF marker (truncated download)")
    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted:
            raise InvalidPDFError("PDF is encrypted")
        pages = len(reader.pages)
        if pages < 1:
            raise InvalidPDFError("PDF has no pages")
        reader.pages[0].extract_text()  # proves page content is parseable
    except InvalidPDFError:
        raise
    except Exception as exc:  # pypdf raises many unrelated exception types
        raise InvalidPDFError(f"unreadable PDF: {type(exc).__name__}: {exc}") from exc
    sha = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            sha.update(block)
    return size, pages, sha.hexdigest()


def extract_metadata(result: arxiv.Result) -> dict[str, Any]:
    """Pull real metadata from an arXiv result; never invent missing fields."""
    short_id = (result.get_short_id() or "").strip()
    title = " ".join((result.title or "").split())
    abstract = " ".join((result.summary or "").split())
    authors = [a.name.strip() for a in (result.authors or []) if a.name and a.name.strip()]
    missing = [
        name
        for name, value in (
            ("arxiv_id", short_id), ("title", title), ("abstract", abstract),
            ("authors", authors), ("published", result.published),
            ("updated", result.updated), ("primary_category", result.primary_category),
            ("pdf_url", result.pdf_url),
        )
        if not value
    ]
    if missing:
        raise MissingMetadataError(f"{short_id or '<unknown id>'}: missing {', '.join(missing)}")
    base_id, version = split_arxiv_id(short_id)
    return {
        "arxiv_id": base_id,
        "version": version,
        "title": title,
        "authors": authors,
        "abstract": abstract,
        "published": result.published.isoformat(),
        "updated": result.updated.isoformat(),
        "primary_category": result.primary_category,
        "categories": list(result.categories or []),
        "pdf_url": result.pdf_url,
    }


# --------------------------------------------------------------------------- #
# Collector
# --------------------------------------------------------------------------- #
class Collector:
    def __init__(self, targets: dict[str, int], delay: float) -> None:
        self.targets = targets
        self.limiter = RateLimiter(delay)
        self.client = arxiv.Client(page_size=API_PAGE_SIZE, delay_seconds=delay, num_retries=3)
        self.session = requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT

        self.records: dict[str, dict[str, Any]] = {}  # arxiv base id -> metadata
        self.failed: dict[str, dict[str, Any]] = {}  # persistent failure state
        self.prior_ids: set[str] = set()  # ids already collected before this run
        self.existing_by_topic: dict[str, int] = {}  # valid papers per topic at start-up

        # per-run statistics
        self.discovered: set[str] = set()
        self.seen_prior: set[str] = set()
        self.downloaded_this_run: list[str] = []
        self.failed_this_run: dict[str, str] = {}
        self.missing_metadata: list[str] = []
        self.duplicates_skipped = 0
        self.already_collected = 0
        self.irrelevant_skipped = 0
        self.gave_up_skipped = 0
        self.search_errors: list[str] = []
        self.dropped_on_startup: list[str] = []

    # ---- persistence ------------------------------------------------------ #
    def load(self) -> None:
        for leftover in RAW_DIR.glob("*.part"):
            leftover.unlink(missing_ok=True)
        if STATE_JSON.exists():
            try:
                self.failed = json.loads(STATE_JSON.read_text(encoding="utf-8")).get("failed", {})
            except (json.JSONDecodeError, OSError) as exc:
                log.warning("Could not read %s (%s); starting with empty failure state", STATE_JSON.name, exc)
        if not METADATA_JSON.exists():
            return
        try:
            saved = json.loads(METADATA_JSON.read_text(encoding="utf-8")).get("papers", [])
        except (json.JSONDecodeError, OSError) as exc:
            raise SystemExit(f"Refusing to continue: {METADATA_JSON} is unreadable ({exc}). Fix or move it aside.")
        log.info("Resuming: validating %d previously collected PDFs ...", len(saved))
        for rec in saved:
            aid = rec.get("arxiv_id")
            if not aid or aid in self.records or rec.get("topic") not in TOPICS:
                self.dropped_on_startup.append(f"{aid}: bad or duplicate record")
                continue
            try:
                validate_pdf(PROJECT_ROOT / rec["pdf_path"])
            except (InvalidPDFError, KeyError) as exc:
                log.warning("Dropping %s from collection (will re-download): %s", aid, exc)
                self.dropped_on_startup.append(f"{aid}: {exc}")
                continue
            self.records[aid] = rec
        self.prior_ids = set(self.records)
        for rec in self.records.values():
            self.existing_by_topic[rec["topic"]] = self.existing_by_topic.get(rec["topic"], 0) + 1
        log.info("Resume state: %d valid papers already collected", len(self.records))

    def save(self) -> None:
        papers = sorted(self.records.values(), key=lambda r: (r["topic"], r["arxiv_id"]))
        payload = {"generated_at": utc_now(), "total_papers": len(papers), "papers": papers}
        atomic_write_text(METADATA_JSON, json.dumps(payload, indent=2, ensure_ascii=False))

        tmp = METADATA_CSV.with_suffix(".csv.tmp")
        with open(tmp, "w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS, extrasaction="ignore")
            writer.writeheader()
            for rec in papers:
                row = dict(rec)
                row["authors"] = "; ".join(rec["authors"])
                row["categories"] = " ".join(rec["categories"])
                writer.writerow(row)
        os.replace(tmp, METADATA_CSV)

        atomic_write_text(STATE_JSON, json.dumps({"updated_at": utc_now(), "failed": self.failed}, indent=2, ensure_ascii=False))

    # ---- counting --------------------------------------------------------- #
    def count(self, topic_key: str) -> int:
        return sum(1 for r in self.records.values() if r["topic"] == topic_key)

    @property
    def total_target(self) -> int:
        return sum(self.targets.values())

    def total_reached(self) -> bool:
        """True once the overall target is met; collection stops automatically."""
        return len(self.records) >= self.total_target

    def needs_more(self, topic_key: str) -> bool:
        # Existing papers above a category quota are kept (never deleted) and
        # count towards the overall total, so the total cap also ends collection.
        return self.count(topic_key) < self.targets[topic_key] and not self.total_reached()

    # ---- main loop -------------------------------------------------------- #
    def run(self) -> None:
        for key in PROCESS_ORDER:
            topic = TOPICS[key]
            if self.total_reached():
                log.info("Overall target reached (%d/%d valid unique papers) - stopping.",
                         len(self.records), self.total_target)
                return
            if not self.needs_more(key):
                log.info("[%s] quota already met (%d/%d)", topic.label, self.count(key), self.targets[key])
                continue
            log.info("[%s] collecting: %d/%d so far", topic.label, self.count(key), self.targets[key])
            self.collect_topic(topic)
            if self.count(key) < self.targets[key]:
                if self.total_reached():
                    log.warning("[%s] %d/%d: overall total reached first (surplus papers kept from earlier runs)",
                                topic.label, self.count(key), self.targets[key])
                else:
                    log.warning("[%s] SHORTFALL: %d/%d - all queries exhausted; NOT back-filling from other topics",
                                topic.label, self.count(key), self.targets[key])

    def collect_topic(self, topic: Topic) -> None:
        for qi, query in enumerate(topic.queries, 1):
            if not self.needs_more(topic.key):
                return
            log.info("[%s] query %d/%d: %s", topic.label, qi, len(topic.queries), query)
            for attempt in (1, 2):
                try:
                    self.run_query(topic, query)
                    break
                except (arxiv.ArxivError, requests.RequestException) as exc:
                    msg = f"[{topic.key}] query {qi} attempt {attempt}: {type(exc).__name__}: {exc}"
                    log.error("Search failed - %s", msg)
                    self.search_errors.append(msg)
                    if attempt == 1:
                        log.info("Waiting 30 s before retrying the search ...")
                        time.sleep(30)

    def run_query(self, topic: Topic, query: str) -> None:
        search = arxiv.Search(
            query=query,
            max_results=MAX_RESULTS_PER_QUERY,
            sort_by=arxiv.SortCriterion.Relevance,
            sort_order=arxiv.SortOrder.Descending,
        )
        results = iter(self.client.results(search))
        while self.needs_more(topic.key):
            try:
                result = next(results)
            except StopIteration:
                return
            self.limiter.mark()  # API page fetches count towards request spacing
            self.handle_result(topic, result)

    def handle_result(self, topic: Topic, result: arxiv.Result) -> None:
        try:
            meta = extract_metadata(result)
        except MissingMetadataError as exc:
            log.warning("Skipping paper with missing metadata: %s", exc)
            self.missing_metadata.append(str(exc))
            return

        aid = meta["arxiv_id"]
        self.discovered.add(aid)

        if aid in self.records:
            if aid in self.prior_ids and aid not in self.seen_prior:
                self.seen_prior.add(aid)
                self.already_collected += 1
            else:
                self.duplicates_skipped += 1
            log.debug("Duplicate/already collected: %s", aid)
            return
        if aid in self.failed_this_run:
            self.duplicates_skipped += 1
            return
        if self.failed.get(aid, {}).get("attempts", 0) >= MAX_ATTEMPTS_PER_PAPER:
            self.gave_up_skipped += 1
            log.debug("Skipping %s: failed %d times in earlier runs", aid, MAX_ATTEMPTS_PER_PAPER)
            return
        if not topic.is_relevant(meta["title"], meta["abstract"]):
            self.irrelevant_skipped += 1
            log.debug("Not relevant to %s: %s", topic.key, meta["title"])
            return

        dest = RAW_DIR / pdf_filename(aid, meta["version"])
        log.info("[%s %d/%d] downloading %s%s - %s", topic.key, self.count(topic.key) + 1,
                 self.targets[topic.key], aid, meta["version"], meta["title"][:90])
        try:
            size, pages, sha = self.download_pdf(meta["pdf_url"], dest)
        except DownloadError as exc:
            reason = str(exc)
            log.error("FAILED %s: %s", aid, reason)
            self.failed_this_run[aid] = reason
            entry = self.failed.setdefault(aid, {"attempts": 0})
            entry.update(attempts=entry["attempts"] + 1, last_error=reason, title=meta["title"],
                         topic=topic.key, last_attempt=utc_now())
            self.save()
            return

        meta.update(
            topic=topic.key,
            topic_label=topic.label,
            pdf_path=dest.relative_to(PROJECT_ROOT).as_posix(),
            pdf_size_bytes=size,
            pdf_pages=pages,
            pdf_sha256=sha,
            downloaded_at=utc_now(),
        )
        self.records[aid] = meta
        self.failed.pop(aid, None)
        self.downloaded_this_run.append(aid)
        self.save()
        log.info("OK %s (%d pages, %.1f KB)", aid, pages, size / 1024)

    # ---- download --------------------------------------------------------- #
    def download_pdf(self, pdf_url: str, dest: Path) -> tuple[int, int, str]:
        url = pdf_url.replace("http://", "https://", 1)
        part = dest.with_suffix(".pdf.part")
        last_error = "unknown error"
        try:
            for attempt in range(1, DOWNLOAD_ATTEMPTS + 1):
                self.limiter.wait()
                try:
                    resp = self.session.get(url, stream=True, timeout=(15, 90))
                    try:
                        if resp.status_code in (429, 503):
                            wait = self._retry_after(resp, default=60.0 * attempt)
                            last_error = f"HTTP {resp.status_code} (rate limited/unavailable)"
                            log.warning("%s on %s; backing off %.0f s (attempt %d/%d)",
                                        last_error, url, wait, attempt, DOWNLOAD_ATTEMPTS)
                            time.sleep(wait)
                            continue
                        if resp.status_code in (400, 404, 410):
                            raise DownloadError(f"HTTP {resp.status_code} for {url}")
                        resp.raise_for_status()
                        with open(part, "wb") as fh:
                            for chunk in resp.iter_content(chunk_size=1 << 16):
                                fh.write(chunk)
                    finally:
                        resp.close()
                    self.limiter.mark()
                    result = validate_pdf(part)
                    os.replace(part, dest)
                    return result
                except InvalidPDFError as exc:
                    last_error = f"invalid PDF: {exc}"
                except requests.RequestException as exc:
                    last_error = f"network error: {type(exc).__name__}: {exc}"
                except OSError as exc:
                    last_error = f"file error: {exc}"
                log.warning("Download attempt %d/%d failed for %s: %s", attempt, DOWNLOAD_ATTEMPTS, url, last_error)
                part.unlink(missing_ok=True)
                if attempt < DOWNLOAD_ATTEMPTS:
                    time.sleep(self.limiter.interval * 2 ** attempt)
            raise DownloadError(f"{last_error} (after {DOWNLOAD_ATTEMPTS} attempts)")
        finally:
            part.unlink(missing_ok=True)

    @staticmethod
    def _retry_after(resp: requests.Response, default: float) -> float:
        header = resp.headers.get("Retry-After", "")
        try:
            return min(max(float(header), 1.0), 300.0)
        except ValueError:
            return min(default, 300.0)

    # ---- report ----------------------------------------------------------- #
    def report(self, interrupted: bool) -> bool:
        """Print the final report. Returns True only if the target and every quota are met."""
        verified = {a: r for a, r in self.records.items() if (PROJECT_ROOT / r["pdf_path"]).is_file()}
        total = len(verified)
        total_target = self.total_target
        all_met = all(self.count(k) >= t for k, t in self.targets.items())
        gave_up = [a for a, e in self.failed.items() if e.get("attempts", 0) >= MAX_ATTEMPTS_PER_PAPER]
        duplicates = self.duplicates_skipped + self.already_collected

        bar = "=" * 72
        print(f"\n{bar}\nCOLLECTION REPORT{'  (INTERRUPTED - progress saved, re-run to resume)' if interrupted else ''}\n{bar}")
        print(f"Existing valid papers (at start of this run)       : {len(self.prior_ids)}")
        print(f"Newly downloaded papers (this run)                 : {len(self.downloaded_this_run)}")
        print(f"Failed downloads (this run)                        : {len(self.failed_this_run)}")
        print(f"Duplicate papers skipped                           : {duplicates}")
        print(f"FINAL UNIQUE DOCUMENT COUNT (validated PDFs)       : {total} / {total_target}")
        print(f"\nOther counters: discovered {len(self.discovered)} unique IDs this run; "
              f"{len(self.missing_metadata)} skipped for missing metadata; "
              f"{self.irrelevant_skipped} off-topic; {self.gave_up_skipped} skipped after "
              f"{MAX_ATTEMPTS_PER_PAPER} failed attempts.")
        if self.dropped_on_startup:
            print(f"Re-queued on start-up (PDF missing/invalid): {len(self.dropped_on_startup)}")
        if self.search_errors:
            print(f"Search errors: {len(self.search_errors)} (see log)")

        print(f"\n{'Category':<34}{'Target':>7}{'Existing':>9}{'New':>5}{'Total':>7}  Status")
        print("-" * 76)
        for key in REPORT_ORDER:
            have, target = self.count(key), self.targets[key]
            existing = self.existing_by_topic.get(key, 0)
            new = have - existing
            if have > target:
                status = f"+{have - target} surplus (kept)"
            elif have == target:
                status = "met"
            else:
                status = f"SHORTFALL (-{target - have})"
            print(f"{TOPICS[key].label:<34}{target:>7}{existing:>9}{new:>5}{have:>7}  {status}")
        print("-" * 76)
        print(f"{'TOTAL':<34}{total_target:>7}{len(self.prior_ids):>9}{len(self.downloaded_this_run):>5}{total:>7}")

        if self.failed_this_run:
            print("\nFailed downloads this run:")
            for aid, reason in self.failed_this_run.items():
                print(f"  - {aid}: {reason}")
        if gave_up:
            print(f"\nPermanently given up on {len(gave_up)} paper(s): {', '.join(sorted(gave_up))}")
        if self.missing_metadata:
            print("\nSkipped for missing metadata:")
            for line in self.missing_metadata:
                print(f"  - {line}")

        print()
        complete = total >= total_target
        if complete and all_met and total_target != FULL_TARGET:
            print(f"RESULT: REDUCED RUN COMPLETE - {total} validated PDFs (smoke-test quotas). "
                  f"This is NOT the {FULL_TARGET}-paper target.")
        elif complete and all_met:
            print(f"RESULT: TARGET MET - {total} unique, validated PDFs, every category quota satisfied.")
        elif complete:
            print(f"RESULT: {total} unique validated PDFs collected, but not every category quota is met "
                  "(surplus papers from earlier runs were kept, not deleted).")
        else:
            print(f"RESULT: INCOMPLETE - {total} of {total_target} unique validated PDFs collected. "
                  "Shortfalls were NOT filled with off-topic papers.")
            if not interrupted:
                print("        Re-run to retry failures or add queries for short categories.")
        print(f"Metadata: {METADATA_JSON.relative_to(PROJECT_ROOT)} / {METADATA_CSV.name}   Log: {LOG_FILE.relative_to(PROJECT_ROOT)}")
        return complete and all_met


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def setup_logging(verbose: bool) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s", "%Y-%m-%d %H:%M:%S")
    file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
    file_handler.setFormatter(fmt)
    file_handler.setLevel(logging.DEBUG)
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    console.setLevel(logging.DEBUG if verbose else logging.INFO)
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    root.handlers[:] = [file_handler, console]
    for noisy in ("urllib3", "arxiv", "pypdf", "requests"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Collect arXiv papers for the RAG pipeline (resumable).")
    p.add_argument("--max-per-category", type=int, default=None, metavar="N",
                   help="cap every category quota at N (smoke test only; not the real target)")
    p.add_argument("--delay", type=float, default=MIN_DELAY_SECONDS,
                   help=f"seconds between arXiv requests (minimum {MIN_DELAY_SECONDS})")
    p.add_argument("--verbose", action="store_true", help="show debug output on the console")
    args = p.parse_args(argv)
    if args.delay < MIN_DELAY_SECONDS:
        p.error(f"--delay must be >= {MIN_DELAY_SECONDS} to respect arXiv's API limits")
    if args.max_per_category is not None and args.max_per_category < 1:
        p.error("--max-per-category must be >= 1")
    return args


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args(argv)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    setup_logging(args.verbose)

    targets = {k: t.target for k, t in TOPICS.items()}
    if args.max_per_category:
        targets = {k: min(v, args.max_per_category) for k, v in targets.items()}
        log.warning("REDUCED RUN: quotas capped at %d per category (total %d). This is not the full %d-paper target.",
                    args.max_per_category, sum(targets.values()), FULL_TARGET)

    collector = Collector(targets, args.delay)
    interrupted = False
    collector.load()  # outside the try: a failed load must never overwrite saved metadata
    try:
        collector.run()
    except KeyboardInterrupt:
        interrupted = True
        log.warning("Interrupted by user - saving progress.")
    finally:
        collector.save()
    complete = collector.report(interrupted)
    if interrupted:
        return 130
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
