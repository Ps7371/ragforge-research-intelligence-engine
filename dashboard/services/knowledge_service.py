"""Read-only view of the indexed corpus for the Knowledge Explorer: paper metadata plus the canonical chunk file.

The data is loaded once into an immutable ``KnowledgeBase`` (the UI caches that object). Raw PDF files are never read or offered.
Passage search here is a plain keyword filter for browsing; it is NOT the retrieval pipeline (use the Retrieval Playground for that).
"""
from __future__ import annotations

import ast
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from dashboard import config

_TERM = re.compile(r"[\w\-\.]+", re.UNICODE)


@dataclass(frozen=True)
class Paper:
    arxiv_id: str
    version: str
    title: str
    authors: tuple[str, ...]
    abstract: str
    published: str
    category: str
    primary_category: str
    arxiv_categories: tuple[str, ...]
    pages: int | None
    chunk_count: int
    url: str


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    arxiv_id: str
    title: str
    category: str
    chunk_index: int
    page_start: int | None
    page_end: int | None
    token_count: int | None
    text: str

    @property
    def pages(self) -> str | None:
        a, b = self.page_start, self.page_end
        if a is None and b is None:
            return None
        return str(a if a is not None else b) if (a is None or b is None or a == b) else f"{a}-{b}"


@dataclass(frozen=True)
class KnowledgeBase:
    papers: tuple[Paper, ...]
    chunks: tuple[Chunk, ...]
    errors: tuple[str, ...] = ()
    _by_doc: dict[str, tuple[Chunk, ...]] = field(default_factory=dict, repr=False)

    @property
    def categories(self) -> tuple[str, ...]:
        return tuple(sorted({p.category for p in self.papers}))

    @property
    def category_counts(self) -> dict[str, int]:
        return dict(sorted(Counter(p.category for p in self.papers).items()))

    @property
    def total_chunks(self) -> int:
        return len(self.chunks)

    def chunks_of(self, arxiv_id: str) -> tuple[Chunk, ...]:
        return self._by_doc.get(arxiv_id, ())

    def paper(self, arxiv_id: str) -> Paper | None:
        return next((p for p in self.papers if p.arxiv_id == arxiv_id), None)


def _as_list(value: Any) -> tuple[str, ...]:
    if isinstance(value, (list, tuple)):
        return tuple(str(v) for v in value)
    if isinstance(value, str) and value.strip().startswith("["):
        try:  # the metadata file stores some lists as their Python repr
            parsed = ast.literal_eval(value)
            if isinstance(parsed, (list, tuple)):
                return tuple(str(v) for v in parsed)
        except (ValueError, SyntaxError):
            pass
    return (value,) if isinstance(value, str) and value else ()


def _int_or_none(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def load_knowledge(chunks_path: Path | None = None, metadata_path: Path | None = None) -> KnowledgeBase:
    chunks_path = Path(chunks_path) if chunks_path else config.CHUNKS_PATH
    metadata_path = Path(metadata_path) if metadata_path else config.PAPERS_METADATA_PATH
    errors: list[str] = []

    chunks: list[Chunk] = []
    try:
        with open(chunks_path, encoding="utf-8") as f:
            for n, line in enumerate(f, start=1):
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                    chunks.append(Chunk(chunk_id=r["chunk_id"], arxiv_id=str(r.get("arxiv_id") or ""), title=str(r.get("title") or ""),
                                        category=str(r.get("category") or "Uncategorised"), chunk_index=int(r.get("chunk_index") or 0),
                                        page_start=_int_or_none(r.get("page_start")), page_end=_int_or_none(r.get("page_end")),
                                        token_count=_int_or_none(r.get("token_count")), text=str(r.get("chunk_text") or "")))
                except (ValueError, KeyError, TypeError):
                    errors.append(f"{chunks_path.name} line {n} is malformed and was skipped")
    except OSError:
        errors.append(f"{chunks_path.name} could not be read")

    by_doc: dict[str, list[Chunk]] = {}
    for c in chunks:
        by_doc.setdefault(c.arxiv_id, []).append(c)
    counts = {k: len(v) for k, v in by_doc.items()}

    papers: list[Paper] = []
    try:
        raw = json.loads(metadata_path.read_text(encoding="utf-8"))
        for r in raw.get("papers", []):
            try:
                aid = str(r["arxiv_id"])
                papers.append(Paper(
                    arxiv_id=aid, version=str(r.get("version") or ""), title=" ".join(str(r.get("title") or aid).split()),
                    authors=_as_list(r.get("authors")), abstract=" ".join(str(r.get("abstract") or "").split()),
                    published=str(r.get("published") or "")[:10], category=str(r.get("topic_label") or "Uncategorised"),
                    primary_category=str(r.get("primary_category") or ""), arxiv_categories=_as_list(r.get("categories")),
                    pages=_int_or_none(r.get("pdf_pages")), chunk_count=counts.get(aid, 0), url=f"https://arxiv.org/abs/{aid}"))
            except (KeyError, TypeError):
                errors.append("a paper record in papers_metadata.json was malformed and was skipped")
    except (OSError, ValueError, AttributeError):
        errors.append(f"{metadata_path.name} could not be read")

    if not papers and chunks:  # fall back to what the chunk file itself knows
        seen: dict[str, Chunk] = {}
        for c in chunks:
            seen.setdefault(c.arxiv_id, c)
        papers = [Paper(a, "", c.title or a, (), "", "", c.category, "", (), None, counts[a], f"https://arxiv.org/abs/{a}")
                  for a, c in seen.items()]
        errors.append("paper metadata unavailable; titles and categories come from the chunk file")

    papers.sort(key=lambda p: (p.category, p.title.lower()))
    return KnowledgeBase(tuple(papers), tuple(chunks), tuple(errors), {k: tuple(v) for k, v in by_doc.items()})


def _json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def load_project_facts(chunking_report: Path | None = None, embedding_manifest: Path | None = None, locked_manifest: Path | None = None
                       ) -> dict[str, Any]:
    """Pipeline parameters read from the project's own manifests (never typed in): chunking, embeddings and the locked retrieval config."""
    chunking = _json(chunking_report or (config.ROOT / "data" / "processed" / "chunking_report.json"))
    emb = _json(embedding_manifest or config.EMBEDDING_MANIFEST_PATH)
    lock = _json(locked_manifest or config.LOCKED_MANIFEST_PATH).get("configuration", {})
    params = chunking.get("parameters", {})
    model = emb.get("model", {})
    return {
        "chunk_target_tokens": params.get("target_tokens"), "chunk_overlap_tokens": params.get("overlap_tokens"),
        "chunk_tokenizer": chunking.get("tokenizer", {}).get("name"), "avg_chunk_tokens": chunking.get("summary", {}).get("avg_chunk_tokens"),
        "embedding_model": model.get("name"), "embedding_revision": model.get("revision"), "embedding_dimension": model.get("dimension"),
        "embedding_similarity": emb.get("document_encoding", {}).get("similarity"),
        "embedding_matrix_shape": emb.get("embeddings", {}).get("shape"), "query_instruction": emb.get("document_encoding", {})
        .get("query_instruction_for_retrieval_phase"),
        "bm25": lock.get("bm25", {}), "dense": lock.get("dense", {}), "fusion": lock.get("fusion", {}), "reranker": lock.get("reranker", {}),
        "bibliography_filter": lock.get("bibliography_filter", {}), "locked_name": lock.get("name"),
    }


# --------------------------------------------------------------------------------------------------------------------------- #
# Pure filters (unit tested)
# --------------------------------------------------------------------------------------------------------------------------- #
def _terms(text: str) -> list[str]:
    return [t.lower() for t in _TERM.findall(text or "")]


def filter_papers(papers: Iterable[Paper], text: str = "", categories: Iterable[str] | None = None) -> list[Paper]:
    """Papers whose title, authors, abstract or arXiv id contain every search term (case-insensitive), within the chosen categories."""
    wanted = set(categories) if categories else None
    terms = _terms(text)
    out = []
    for p in papers:
        if wanted is not None and p.category not in wanted:
            continue
        hay = " ".join((p.title, " ".join(p.authors), p.abstract, p.arxiv_id)).lower()
        if all(t in hay for t in terms):
            out.append(p)
    return out


def search_passages(kb: KnowledgeBase, text: str, *, arxiv_id: str | None = None, categories: Iterable[str] | None = None,
                    limit: int = 50) -> tuple[list[Chunk], int]:
    """Keyword filter over chunk text: every term must appear. Ordered by number of term occurrences, then canonical order.
    Returns ``(first ``limit`` chunks, total matches)``. An empty search returns nothing (it would be the whole corpus)."""
    terms = _terms(text)
    if not terms:
        return [], 0
    wanted = set(categories) if categories else None
    scored: list[tuple[int, int, Chunk]] = []
    for pos, c in enumerate(kb.chunks):
        if arxiv_id and c.arxiv_id != arxiv_id:
            continue
        if wanted is not None and c.category not in wanted:
            continue
        low = c.text.lower()
        if all(t in low for t in terms):
            scored.append((-sum(low.count(t) for t in terms), pos, c))
    scored.sort(key=lambda x: (x[0], x[1]))
    return [c for _, _, c in scored[:limit]], len(scored)
