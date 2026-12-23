"""Split the extracted papers into overlapping, paragraph-aware chunks (Phase 4).

Input : ``data/processed/extracted/*.json`` (written by ``src.extract_text``; read-only)
Output: ``data/processed/chunks.jsonl``         one JSON object per chunk
        ``data/processed/chunking_report.json`` run statistics and integrity checks

Tokenizer
---------
Tokens are counted with the WordPiece tokenizer of ``BAAI/bge-small-en-v1.5``, the
embedding model of this project (via the Rust ``tokenizers`` library, without special
tokens, truncation or padding). Chunk sizes are therefore measured in the units the
model sees; they are NOT characters or whitespace words. The model truncates at 512
tokens *including* [CLS] and [SEP], so a chunk may hold at most 510 content tokens.
The report records that limit (read from the model's own config files) and counts
chunks that exceed it. The tokenizer is injectable (``--tokenizer``) and recorded in
the report. Default size: 450 target / 50 overlap tokens.

Algorithm
---------
1. Pages of one document are joined with a blank line into one *document text*.
   Every chunk is an exact, contiguous slice of it (``char_start``/``char_end``),
   so nothing can be silently lost and overlap is literally shared text.
2. Paragraphs are detected per page. pypdf output has hard line breaks and almost
   no blank lines, so a paragraph break is inferred from line structure: blank
   lines, headings, captions, and a short line that ends a sentence and is followed
   by a capitalised line. Page boundaries always end a paragraph.
3. Each paragraph is cut into sentence *atoms*. An atom larger than the target is
   split further (lines, words, finally raw tokens), so every atom fits a chunk.
4. Atoms are packed greedily up to ``target_tokens``. If the chunk would end
   mid-paragraph, it is moved back to the last paragraph boundary provided it is
   still at least ``MIN_FILL_RATIO`` full. The next chunk starts with the trailing
   whole atoms of the previous chunk that fit in ``overlap_tokens``.

The paragraph heuristic only decides *where* to cut. Because chunks are contiguous
slices, a wrong guess can affect chunk quality but never drops or duplicates text
beyond the intended overlap.

Run:  uv run python -m src.chunk_documents
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import statistics
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from src.extract_text import EXTRACTED_DIR, LOG_DIR, PROCESSED_DIR, PROJECT_ROOT, atomic_write_json

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
CHUNKS_JSONL = PROCESSED_DIR / "chunks.jsonl"
REPORT_JSON = PROCESSED_DIR / "chunking_report.json"
LOG_FILE = LOG_DIR / "chunk_documents.log"

# Canonical configuration, chosen from the BGE comparison in src/compare_chunking.py:
# 450/50 keeps >=60 tokens of headroom under BGE's 512-token limit (which includes [CLS]/[SEP])
# and is the cheapest to embed; 500/100 left only 10 tokens of headroom.
DEFAULT_TARGET_TOKENS = 450
DEFAULT_OVERLAP_TOKENS = 50
DEFAULT_TOKENIZER = "BAAI/bge-small-en-v1.5"
MIN_FILL_RATIO = 0.6  # a chunk may end early at a paragraph boundary if >= 60% full
SCHEMA_VERSION = 1
EMBEDDING_REFERENCE_LIMITS = (256, 384, 512)

log = logging.getLogger("chunk_documents")


# --------------------------------------------------------------------------- #
# Tokenizers
# --------------------------------------------------------------------------- #
class Tokenizer(Protocol):
    name: str

    def offsets(self, text: str) -> list[tuple[int, int]]:
        """Character span (start, end) of every token in ``text``; no special tokens."""


class HFTokenizer:
    """Hugging Face fast tokenizer used purely for counting/locating tokens."""

    def __init__(self, model_name: str = DEFAULT_TOKENIZER) -> None:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import LocalEntryNotFoundError
        from tokenizers import Tokenizer as RustTokenizer

        try:
            path = hf_hub_download(model_name, "tokenizer.json", local_files_only=True)
        except LocalEntryNotFoundError:
            log.warning("Tokenizer %s is not cached locally; downloading tokenizer.json once", model_name)
            path = hf_hub_download(model_name, "tokenizer.json")
        self.name = model_name
        self._tok = RustTokenizer.from_file(path)
        self._tok.no_truncation()  # some model tokenizer.json files enable truncation
        self._tok.no_padding()

    def offsets(self, text: str) -> list[tuple[int, int]]:
        return list(self._tok.encode(text, add_special_tokens=False).offsets)

    def special_tokens_per_sequence(self) -> int:
        """Special tokens the model adds around one sequence (e.g. [CLS] and [SEP] = 2)."""
        return (len(self._tok.encode("x", add_special_tokens=True).ids)
                - len(self._tok.encode("x", add_special_tokens=False).ids))


# --------------------------------------------------------------------------- #
# Document text and paragraph detection
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Atom:
    start: int  # offsets into the document text
    end: int
    tokens: int
    page: int
    para_start: bool


@dataclass(frozen=True)
class Chunk:
    index: int
    atom_start: int  # first atom (inclusive)
    atom_end: int  # last atom (exclusive)
    char_start: int
    char_end: int
    text: str
    token_count: int
    page_start: int
    page_end: int
    overlap_tokens: int  # tokens shared with the previous chunk (atom estimate)


def build_document_text(pages: list[dict[str, Any]]) -> tuple[str, list[tuple[int, int, int]]]:
    """Join non-empty pages with a blank line. Returns (text, [(start, end, page_number)])."""
    parts: list[str] = []
    spans: list[tuple[int, int, int]] = []
    pos = 0
    for page in pages:
        text = (page.get("text") or "").strip()
        if not text:
            continue
        if parts:
            pos += 2  # the "\n\n" separator
        spans.append((pos, pos + len(text), int(page["page"])))
        parts.append(text)
        pos += len(text)
    return "\n\n".join(parts), spans


_HEADING_RE = re.compile(
    r"^(?:\d+(?:\.\d+)*\.?\s+[A-Z][^\n]*|[A-Z]\.\d*\s+[A-Z][^\n]*|Abstract|ABSTRACT|"
    r"References|REFERENCES|Acknowledg(?:e)?ments?|Appendix\b.*)$"
)
_CAPTION_RE = re.compile(r"^(?:Figure|Fig\.|Table|Algorithm)\s+\d+[:.]")
_SENTENCE_END_RE = re.compile(r"[.?!:][\"\u201d\u2019')\]]*$")
_PARA_STARTERS = "\u2022\u25aa\u2013-*"
SHORT_LINE_RATIO = 0.7  # a "short" line is < 70% of the page's typical full line width


def _is_heading(line: str) -> bool:
    return len(line) <= 80 and not line.endswith((".", ",", ";")) and bool(_HEADING_RE.match(line))


def paragraph_spans(text: str) -> list[tuple[int, int]]:
    """Infer paragraph spans (start, end) within one page of text."""
    lines = [(m.start(), m.end()) for m in re.finditer(r"[^\n]+", text)]
    lines = [(s, e) for s, e in lines if text[s:e].strip()]
    if not lines:
        return []
    lengths = sorted(e - s for s, e in lines)
    full_width = lengths[int(0.9 * (len(lines) - 1))]

    starts = [0]  # indexes of lines that begin a paragraph
    for i in range(1, len(lines)):
        ps, pe = lines[i - 1]
        s, e = lines[i]
        prev, cur = text[ps:pe].strip(), text[s:e].strip()
        blank_gap = text[pe:s].count("\n") >= 2
        short_sentence_end = (
            len(prev) < SHORT_LINE_RATIO * full_width
            and bool(_SENTENCE_END_RE.search(prev))
            and (cur[0].isupper() or cur[0].isdigit() or cur[0] in _PARA_STARTERS)
        )
        if blank_gap or _is_heading(prev) or _is_heading(cur) or _CAPTION_RE.match(cur) or short_sentence_end:
            starts.append(i)

    spans = []
    for k, first in enumerate(starts):
        last = (starts[k + 1] - 1) if k + 1 < len(starts) else len(lines) - 1
        spans.append((lines[first][0], lines[last][1]))
    return spans


_SENTENCE_BREAK_RE = re.compile(r"[.!?][\"\u201d\u2019')\]]*\s+(?=[A-Z0-9\"\u201c(\[])")


def _trim(text: str, s: int, e: int) -> tuple[int, int]:
    while s < e and text[s].isspace():
        s += 1
    while e > s and text[e - 1].isspace():
        e -= 1
    return s, e


def _split_on(text: str, s: int, e: int, pattern: re.Pattern[str]) -> list[tuple[int, int]]:
    """Cut text[s:e] after each regex match (the separator is dropped); pieces are trimmed."""
    pieces, cursor = [], s
    for m in pattern.finditer(text, s, e):
        body_end = m.end() - (len(m.group(0)) - len(m.group(0).rstrip()))
        pieces.append(_trim(text, cursor, body_end))
        cursor = m.end()
    pieces.append(_trim(text, cursor, e))
    return [(a, b) for a, b in pieces if b > a]


_LINE_RE = re.compile(r"\n")
_WORD_RE = re.compile(r"\s+")


def split_to_limit(text: str, s: int, e: int, limit: int, tok: Tokenizer) -> list[tuple[int, int]]:
    """Cover text[s:e] with spans of at most ``limit`` tokens (lines, then words, then raw tokens)."""
    s, e = _trim(text, s, e)
    if e <= s:
        return []
    if len(tok.offsets(text[s:e])) <= limit:
        return [(s, e)]
    for pattern in (_LINE_RE, _WORD_RE):
        pieces = _split_on(text, s, e, pattern)
        if len(pieces) < 2:
            continue
        out: list[tuple[int, int]] = []
        cur: tuple[int, int] | None = None
        for a, b in pieces:
            if len(tok.offsets(text[a:b])) > limit:  # single piece still too large
                if cur:
                    out.append(cur)
                    cur = None
                out.extend(split_to_limit(text, a, b, limit, tok))
            elif cur and len(tok.offsets(text[cur[0]:b])) <= limit:
                cur = (cur[0], b)
            else:
                if cur:
                    out.append(cur)
                cur = (a, b)
        if cur:
            out.append(cur)
        return out
    # One unbroken run longer than the limit: cut on raw token boundaries.
    offs = tok.offsets(text[s:e])
    out, begin = [], s
    for k in range(limit, len(offs), limit):
        cut = s + offs[k][0]
        if cut > begin:
            out.append((begin, cut))
            begin = cut
    out.append((begin, e))
    return out


def build_atoms(text: str, page_spans: list[tuple[int, int, int]], tok: Tokenizer, limit: int) -> list[Atom]:
    atoms: list[Atom] = []
    for p_start, p_end, page in page_spans:
        for ps, pe in paragraph_spans(text[p_start:p_end]):
            first = True
            for ss, se in _split_on(text, p_start + ps, p_start + pe, _SENTENCE_BREAK_RE):
                for a, b in split_to_limit(text, ss, se, limit, tok):
                    atoms.append(Atom(a, b, len(tok.offsets(text[a:b])), page, first))
                    first = False
    return atoms


# --------------------------------------------------------------------------- #
# Chunk assembly
# --------------------------------------------------------------------------- #
def chunk_atoms(text: str, atoms: list[Atom], tok: Tokenizer, target: int, overlap: int,
                min_fill: float = MIN_FILL_RATIO) -> list[Chunk]:
    chunks: list[Chunk] = []
    n = len(atoms)
    start = 0
    carried = 0
    while start < n:
        end, total = start, 0
        while end < n and total + atoms[end].tokens <= target:
            total += atoms[end].tokens
            end += 1
        if end == start:  # cannot happen (atoms are <= target) but never loop forever
            end = start + 1
        if end < n and not atoms[end].para_start:
            # chunk would stop mid-paragraph: prefer the last paragraph boundary if still well filled
            running = 0
            best = None
            for k in range(start, end):
                if k > start and atoms[k].para_start and running >= min_fill * target:
                    best = k
                running += atoms[k].tokens
            if best is not None:
                end = best

        chunk_text = text[atoms[start].start:atoms[end - 1].end]
        count = len(tok.offsets(chunk_text))
        while count > target and end - start > 1:  # tokenisation was not perfectly additive
            end -= 1
            chunk_text = text[atoms[start].start:atoms[end - 1].end]
            count = len(tok.offsets(chunk_text))

        chunks.append(Chunk(
            index=len(chunks), atom_start=start, atom_end=end,
            char_start=atoms[start].start, char_end=atoms[end - 1].end,
            text=chunk_text, token_count=count,
            page_start=atoms[start].page, page_end=atoms[end - 1].page,
            overlap_tokens=carried,
        ))
        if end >= n:
            break
        # Overlap = trailing whole atoms of this chunk, but never so much that the next chunk
        # cannot also fit the first new atom: every chunk must add new text.
        budget = min(overlap, target - atoms[end].tokens)
        new_start, carried = end, 0
        while new_start - 1 > start and carried + atoms[new_start - 1].tokens <= budget:
            new_start -= 1
            carried += atoms[new_start].tokens
        start = new_start
    return chunks


def chunk_document_pages(pages: list[dict[str, Any]], tok: Tokenizer, target: int = DEFAULT_TARGET_TOKENS,
                         overlap: int = DEFAULT_OVERLAP_TOKENS) -> tuple[str, list[Atom], list[Chunk]]:
    if target < 1 or not 0 <= overlap < target:
        raise ValueError("need target_tokens >= 1 and 0 <= overlap_tokens < target_tokens")
    text, spans = build_document_text(pages)
    if not text:
        return text, [], []
    atoms = build_atoms(text, spans, tok, target)
    return text, atoms, chunk_atoms(text, atoms, tok, target, overlap)


def make_chunk_id(arxiv_id: str, version: str, index: int, chunk_text: str) -> str:
    digest = hashlib.sha256(chunk_text.encode("utf-8")).hexdigest()[:8]
    return f"{arxiv_id.replace('/', '_')}{version}-c{index:04d}-{digest}"


def chunk_records(doc: dict[str, Any], chunks: list[Chunk]) -> list[dict[str, Any]]:
    meta = doc.get("metadata", {})
    arxiv_id = doc["arxiv_id"]
    version = meta.get("version", "")
    return [
        {
            "chunk_id": make_chunk_id(arxiv_id, version, c.index, c.text),
            "arxiv_id": arxiv_id,
            "version": version,
            "title": meta.get("title"),
            "category": meta.get("topic_label"),
            "category_key": meta.get("topic"),
            "primary_category": meta.get("primary_category"),
            "chunk_index": c.index,
            "page_start": c.page_start,
            "page_end": c.page_end,
            "token_count": c.token_count,
            "overlap_tokens": c.overlap_tokens,
            "char_start": c.char_start,
            "char_end": c.char_end,
            "chunk_text": c.text,
        }
        for c in chunks
    ]


def uncovered_chars(text: str, chunks: list[Chunk]) -> int:
    """Number of non-whitespace characters of the document text not inside any chunk."""
    covered = bytearray(len(text))
    for c in chunks:
        covered[c.char_start:c.char_end] = b"\x01" * (c.char_end - c.char_start)
    return sum(1 for i, ch in enumerate(text) if not covered[i] and not ch.isspace())


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
def load_documents(input_dir: Path) -> tuple[list[dict[str, Any]], list[str]]:
    docs, bad = [], []
    for path in sorted(input_dir.glob("*.json")):
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
            if not doc.get("arxiv_id") or not isinstance(doc.get("pages"), list):
                raise ValueError("not an extracted-document file (needs arxiv_id and pages)")
            doc["_file"] = path.name
            docs.append(doc)
        except (OSError, ValueError) as exc:  # json.JSONDecodeError is a ValueError
            log.error("Skipping unreadable extracted file %s: %s", path.name, exc)
            bad.append(f"{path.name}: {exc}")
    return docs, bad


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def run_chunking(tok: Tokenizer, input_dir: Path = EXTRACTED_DIR, chunks_path: Path = CHUNKS_JSONL,
                 report_path: Path = REPORT_JSON, target: int = DEFAULT_TARGET_TOKENS,
                 overlap: int = DEFAULT_OVERLAP_TOKENS, model_limits: dict[str, Any] | None = None) -> dict[str, Any]:
    """``model_limits`` (optional): {"max_seq_length", "special_tokens_per_sequence"} of the embedding model."""
    docs, unreadable = load_documents(input_dir)
    rows: list[dict[str, Any]] = []
    doc_reports: list[dict[str, Any]] = []
    coverage_failures: list[str] = []
    source_chars = source_tokens = 0

    for doc in docs:
        try:
            text, atoms, chunks = chunk_document_pages(doc["pages"], tok, target, overlap)
        except Exception as exc:  # isolate failures per document
            log.exception("Chunking failed for %s", doc["arxiv_id"])
            unreadable.append(f"{doc['_file']}: chunking failed: {type(exc).__name__}: {exc}")
            continue
        meta = doc.get("metadata", {})
        lost = uncovered_chars(text, chunks)
        if lost:
            coverage_failures.append(f"{doc['arxiv_id']}: {lost} characters not covered by any chunk")
        rows.extend(chunk_records(doc, chunks))
        source_chars += sum(len(p.get("text") or "") for p in doc["pages"])
        source_tokens += sum(a.tokens for a in atoms)
        doc_reports.append({
            "arxiv_id": doc["arxiv_id"],
            "category": meta.get("topic_label"),
            "extraction_status": doc.get("extraction", {}).get("status"),
            "pages": len(doc["pages"]),
            "source_chars": sum(len(p.get("text") or "") for p in doc["pages"]),
            "source_tokens": sum(a.tokens for a in atoms),
            "chunks": len(chunks),
            "uncovered_chars": lost,
        })

    write_jsonl(chunks_path, rows)

    counts = [r["token_count"] for r in rows]
    per_category: dict[str, int] = {}
    for r in rows:
        per_category[r["category"] or "unknown"] = per_category.get(r["category"] or "unknown", 0) + 1
    ids = [r["chunk_id"] for r in rows]
    model_limit_report = None
    if model_limits:
        specials, max_seq = model_limits["special_tokens_per_sequence"], model_limits["max_seq_length"]
        model_limit_report = {
            "model": model_limits.get("model"),
            "max_seq_length": max_seq,
            "special_tokens_per_sequence": specials,
            "max_content_tokens": max_seq - specials,
            "chunks_exceeding_limit_including_special_tokens": sum(1 for c in counts if c + specials > max_seq),
            "max_chunk_tokens_including_special_tokens": (max(counts) + specials) if counts else 0,
        }
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "schema_version": SCHEMA_VERSION,
        "tokenizer": {"name": getattr(tok, "name", type(tok).__name__),
                      "counts": "tokens without special tokens, truncation or padding"},
        "parameters": {"target_tokens": target, "overlap_tokens": overlap, "min_fill_ratio": MIN_FILL_RATIO},
        "embedding_model_limit": model_limit_report,
        "summary": {
            "source_documents": len(docs),
            "documents_unreadable_or_failed": len(unreadable),
            "total_chunks": len(rows),
            "min_chunk_tokens": min(counts) if counts else 0,
            "max_chunk_tokens": max(counts) if counts else 0,
            "avg_chunk_tokens": round(statistics.fmean(counts), 1) if counts else 0,
            "median_chunk_tokens": statistics.median(counts) if counts else 0,
            "total_source_characters": source_chars,
            "total_source_tokens": source_tokens,
            "total_chunk_tokens": sum(counts),
            "empty_chunks": sum(1 for r in rows if not r["chunk_text"].strip()),
            "chunks_over_target": sum(1 for c in counts if c > target),
            "chunks_under_50_tokens": sum(1 for c in counts if c < 50),
            "chunks_above_embedding_limit": {str(n): sum(1 for c in counts if c > n)
                                             for n in EMBEDDING_REFERENCE_LIMITS},
            "duplicate_chunk_ids": len(ids) - len(set(ids)),
            "documents_with_zero_chunks": [d["arxiv_id"] for d in doc_reports if d["chunks"] == 0],
            "documents_with_uncovered_text": coverage_failures,
        },
        "per_category_chunks": dict(sorted(per_category.items())),
        "unreadable_inputs": unreadable,
        "documents": doc_reports,
    }
    atomic_write_json(report_path, report)
    return report


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def print_report(report: dict[str, Any]) -> None:
    s, p = report["summary"], report["parameters"]
    bar = "=" * 72
    print(f"\n{bar}\nCHUNKING REPORT\n{bar}")
    print(f"Tokenizer                     : {report['tokenizer']['name']}")
    print(f"Target / overlap (tokens)     : {p['target_tokens']} / {p['overlap_tokens']}")
    print(f"Source documents              : {s['source_documents']}")
    print(f"Total chunks                  : {s['total_chunks']}")
    print(f"Chunk tokens min/avg/median/max: {s['min_chunk_tokens']} / {s['avg_chunk_tokens']} / "
          f"{s['median_chunk_tokens']} / {s['max_chunk_tokens']}")
    print(f"Total source characters       : {s['total_source_characters']}")
    print(f"Total source / chunk tokens   : {s['total_source_tokens']} / {s['total_chunk_tokens']}")
    print(f"Empty chunks                  : {s['empty_chunks']}")
    print(f"Chunks over target            : {s['chunks_over_target']}")
    print(f"Chunks under 50 tokens        : {s['chunks_under_50_tokens']}")
    print(f"Chunks above reference limits : {s['chunks_above_embedding_limit']}")
    m = report.get("embedding_model_limit")
    if m:
        print(f"Model max_seq_length          : {m['max_seq_length']} incl. {m['special_tokens_per_sequence']} special tokens "
              f"(max chunk incl. specials: {m['max_chunk_tokens_including_special_tokens']})")
        print(f"Chunks exceeding model limit  : {m['chunks_exceeding_limit_including_special_tokens']}")
    print(f"Duplicate chunk IDs           : {s['duplicate_chunk_ids']}")
    print(f"Documents with zero chunks    : {s['documents_with_zero_chunks'] or 'none'}")
    print(f"Documents with uncovered text : {s['documents_with_uncovered_text'] or 'none'}")
    if report["unreadable_inputs"]:
        print(f"Unreadable/failed inputs      : {report['unreadable_inputs']}")
    print("\nChunks per category:")
    for name, n in report["per_category_chunks"].items():
        print(f"  {name:<36}{n:>6}")


def setup_logging() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s", "%Y-%m-%d %H:%M:%S")
    file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
    file_handler.setFormatter(fmt)
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    console.setLevel(logging.WARNING)
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers[:] = [file_handler, console]


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Chunk the extracted papers into overlapping token windows.")
    parser.add_argument("--target-tokens", type=int, default=DEFAULT_TARGET_TOKENS)
    parser.add_argument("--overlap-tokens", type=int, default=DEFAULT_OVERLAP_TOKENS)
    parser.add_argument("--tokenizer", default=DEFAULT_TOKENIZER, help="Hugging Face model name providing tokenizer.json")
    args = parser.parse_args(argv)
    if args.target_tokens < 1 or not 0 <= args.overlap_tokens < args.target_tokens:
        parser.error("need --target-tokens >= 1 and 0 <= --overlap-tokens < --target-tokens")
    setup_logging()
    try:
        tok = HFTokenizer(args.tokenizer)
    except Exception as exc:
        print(f"Cannot load tokenizer {args.tokenizer!r}: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    try:
        from src.compare_chunking import load_model_limits  # lazy: that module imports this one

        limits = load_model_limits(args.tokenizer, tok)
    except Exception as exc:  # without a known limit we cannot certify the chunks: say so, do not guess
        print(f"Cannot determine the model's sequence limit for {args.tokenizer!r}: {type(exc).__name__}: {exc}",
              file=sys.stderr)
        return 2
    report = run_chunking(tok, target=args.target_tokens, overlap=args.overlap_tokens, model_limits=limits)
    print_report(report)
    s = report["summary"]
    print(f"\nChunks: {CHUNKS_JSONL.relative_to(PROJECT_ROOT)}   Report: {REPORT_JSON.relative_to(PROJECT_ROOT)}")
    bad = (s["empty_chunks"] or s["chunks_over_target"] or s["duplicate_chunk_ids"]
           or s["documents_with_uncovered_text"] or report["unreadable_inputs"]
           or report["embedding_model_limit"]["chunks_exceeding_limit_including_special_tokens"])
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
