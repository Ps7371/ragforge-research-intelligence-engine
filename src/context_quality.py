"""Bibliography detection and context selection for answer generation (Phase 10B).

Problem
-------
Reference-list chunks ("Lewis, P., et al. 2020. Retrieval-augmented generation ... In NeurIPS") contain the exact words of
a topic ("retrieval augmented generation") and so rank high in retrieval and rerank, yet they say nothing about the topic.
Sent to the LLM they waste context and invite citations to a paper's *title* instead of its content.

Detection (read-only; nothing in ``data/processed`` is ever modified)
---------------------------------------------------------------------
A chunk is judged from several independent kinds of evidence, never from one regex count:

1. *Citation-string evidence* ("looks like reference entries"): venue/publisher vocabulary (arXiv preprint, Proceedings
   of, Conference on, NeurIPS, IEEE, doi ...), years, numbered or initial-style author entries (``[12] A. Author``).
   This evidence is NECESSARY: text that merely reads badly (math, tables, figure axes, code, tables of contents) has no
   citation strings and is never flagged, however few ordinary words it has.
2. *Prose evidence* ("does not read like sentences"): share of function words (the, of, and, ...). Prose is about 0.3,
   reference entries about 0.1-0.2.
3. *In-text citation penalty*: ``(Wang et al., 2023)`` and ``[12],`` inside sentences mean the chunk is a paragraph that
   CITES papers, which is legitimate content.
4. *Neighbouring chunks* of the same paper (when the canonical chunk file is available): reference lists run across
   consecutive chunks. A borderline chunk next to bibliography chunks is accepted; a borderline chunk with none is kept.
   Neighbours are used only if the chunk's id and text match the canonical file exactly (otherwise text-only).

Short chunks (< ``MIN_CHARS``) never qualify, and a chunk whose only reference-like content is a few years or venue
names (an introduction, a related-work paragraph) stays in. The decision is conservative: when unsure, keep the chunk.

Selection
---------
``select_context_chunks`` walks the reranked pool in rank order, drops bibliography chunks, and returns the first
``n`` survivors together with a record of every examined chunk and why it was kept or removed. Queries that ask for
references or a bibliography switch the filter off, since there the reference lists ARE the content.
"""

from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

DEFAULT_THRESHOLD = 0.55
MIN_CHARS = 200
STRONG_MARGIN = 0.15  # text-only decision needs threshold + margin; below that a neighbouring bibliography chunk is required
MIN_CITE_EVIDENCE = 0.30  # necessary: how reference-like the strings are, 0..1
SANDWICH_SCORE = 0.35  # a chunk between two bibliography chunks needs at least this much
SANDWICH_CITE = 0.20

_STOPWORDS = frozenset(
    "the of and to in is that for we with this are as on by be an it which from can our have has not or at these their been "
    "was were also such more than its into other each both between using used use based".split())
_WORD = re.compile(r"[A-Za-z]+")
_YEAR = re.compile(r"\b(?:19|20)\d\d[a-z]?\b")
_VENUE = re.compile(
    r"arXiv preprint|arXiv:\d{4}\.\d{4,5}|abs/\d{4}\.\d{4,5}|\bCoRR\b|Proceedings of|\bIn Proc\b|Conference on|"
    r"Journal of|Transactions on|Advances in Neural|\bpages \d+|\bpp\. ?\d+|\bvol\. ?\d+|\bNeurIPS\b|\bNIPS\b|\bEMNLP\b|"
    r"\bACL\b|\bICLR\b|\bICML\b|\bNAACL\b|\bSIGIR\b|\bAAAI\b|\bCVPR\b|\bIEEE\b|\bACM\b|Association for Computational|"
    r"\bdoi\b|University Press|MIT Press|Springer|Elsevier|Technical Report", re.IGNORECASE)
_NUMBERED_ENTRY = re.compile(r"\[\d{1,3}\]\s+(?:[A-Z]\.|[A-Z][a-z]+(?:,|\s+[A-Z]))")
_INITIALS = re.compile(r"\b[A-Z]\.(?:\s?[A-Z]\.)*\s")
# in-text citations: "(Wang et al., 2023)", "Gelman and Hill 2007;", "Smith et al. (2020)", "[12]," / "[3, 5]." in a sentence.
# A year followed by "." or "]" is NOT in-text: that is a reference entry ("et al. 2020. Title" / "[Wang et al., 2023] Xuezhi").
_INTEXT = re.compile(
    r"\b[A-Z][A-Za-z\-]+(?:\s+et al\.?|\s+(?:and|&)\s+[A-Z][A-Za-z\-]+),?\s+\(?(?:19|20)\d\d[a-z]?\s*[);,]"
    r"|\bet al\.?\s+\((?:19|20)\d\d"
    r"|\[\d{1,3}(?:\s*[,\u2013-]\s*\d{1,3})*\]\s*[.,;)]")
# author-year entries: "... and Kristina Toutanova. 2019. BERT: ..." (year, full stop, Title)
_YEAR_ENTRY = re.compile(r"\b(?:19|20)\d\d[a-z]?\.\s+[A-Z]")
_REFERENCE_QUERY = re.compile(
    r"\b(?:references?|bibliograph\w*|works cited|reference list|(?:papers?|works?|studies|articles?) (?:cited|referenced)"
    r"|cited (?:by|in)|who cites|which papers cite)\b", re.IGNORECASE)

_cl = lambda x: max(0.0, min(1.0, x))  # noqa: E731


# --------------------------------------------------------------------------- #
# Text-only assessment
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class TextSignals:
    stopword_ratio: float
    years_per_1k: float
    venues_per_1k: float
    entries_per_1k: float
    intext_per_1k: float
    chars: int


def text_signals(text: str) -> TextSignals:
    words = _WORD.findall(text)
    k = max(len(text), 1) / 1000
    stop = sum(w.lower() in _STOPWORDS for w in words) / max(len(words), 1)
    return TextSignals(stop, len(_YEAR.findall(text)) / k, len(_VENUE.findall(text)) / k,
                       (len(_NUMBERED_ENTRY.findall(text)) + len(_INITIALS.findall(text)) + len(_YEAR_ENTRY.findall(text))) / k,
                       len(_INTEXT.findall(text)) / k, len(text))


def score_signals(s: TextSignals) -> tuple[float, float, float, float]:
    """(score, citation evidence, non-prose evidence, in-text penalty), score in about [-0.5, 1]."""
    cite = 0.45 * _cl(s.venues_per_1k / 4) + 0.30 * _cl(s.years_per_1k / 6) + 0.25 * _cl(s.entries_per_1k / 8)
    nonprose = _cl((0.28 - s.stopword_ratio) / 0.12)
    penalty = _cl(s.intext_per_1k / 3)
    return 0.6 * cite + 0.4 * nonprose - 0.5 * penalty, cite, nonprose, penalty


def _prose_quarter(segment: str) -> bool:
    s = text_signals(segment)
    return s.stopword_ratio >= 0.30 and s.venues_per_1k < 1 and s.entries_per_1k < 3 and s.years_per_1k < 4


def has_prose_section(text: str, parts: int = 4) -> bool:
    """True if any quarter of the chunk reads as ordinary prose with no citation strings (a conclusion or
    acknowledgements paragraph followed by the start of the reference list, for instance)."""
    words = text.split()
    step = max(len(words) // parts, 1)
    chunks = [" ".join(words[i * step:(i + 1) * step if i < parts - 1 else len(words)]) for i in range(parts)]
    return any(_prose_quarter(c) for c in chunks if c)

@dataclass(frozen=True)
class Assessment:
    is_bibliography: bool
    score: float  # text score (see score_signals)
    reason: str
    cite_evidence: float
    prose_evidence: float  # 1.0 = reads like a reference list, 0.0 = reads like sentences
    intext_penalty: float
    neighbour_support: bool | None  # None = no neighbour information was available

    def to_dict(self) -> dict[str, Any]:
        return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in self.__dict__.items()}


def assess_text(text: str, threshold: float = DEFAULT_THRESHOLD) -> Assessment:
    """Context-free judgement of one chunk's text (no neighbour information)."""
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    if len(text) < MIN_CHARS:
        return Assessment(False, 0.0, "too_short_to_judge", 0.0, 0.0, 0.0, None)
    score, cite, nonprose, penalty = score_signals(text_signals(text))
    if cite < MIN_CITE_EVIDENCE:
        reason = "no_citation_string_evidence"
    elif score >= threshold and has_prose_section(text):
        reason = "mixed_prose_and_references"
    elif score < threshold:
        reason = "below_threshold"
    elif score >= threshold + STRONG_MARGIN:
        reason = "strong_text_evidence"
    else:
        reason = "borderline_needs_neighbour"
    return Assessment(reason == "strong_text_evidence", score, reason, cite, nonprose, penalty, None)


def query_wants_references(query: str) -> bool:
    """True when the question is about references/citations themselves (the filter is then not applied)."""
    return bool(_REFERENCE_QUERY.search(query or ""))


# --------------------------------------------------------------------------- #
# Detector with neighbour information from the canonical chunk file
# --------------------------------------------------------------------------- #
class BibliographyDetector:
    """Judges chunks with text evidence plus their neighbours in the same paper.

    Built from canonical chunk records (``chunk_id``, ``arxiv_id``, ``chunk_index``, ``chunk_text``), read-only. With no
    records it still works, from text alone.
    """

    def __init__(self, records: Iterable[Mapping[str, Any]] = (), threshold: float = DEFAULT_THRESHOLD) -> None:
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not 0.0 < threshold <= 1.0:
            raise ValueError(f"threshold must be a number in (0, 1], got {threshold!r}")
        self.threshold = float(threshold)
        self._by_id: dict[str, tuple[str, int, str]] = {}
        self._by_pos: dict[tuple[str, int], str] = {}
        self._text: dict[str, str] = {}
        for r in records:
            cid, doc, idx, text = r.get("chunk_id"), r.get("arxiv_id"), r.get("chunk_index"), r.get("chunk_text")
            if isinstance(cid, str) and isinstance(doc, str) and isinstance(idx, int) and isinstance(text, str):
                self._by_id[cid] = (doc, idx, text)
                self._by_pos[(doc, idx)] = cid
        self._text_cache: dict[str, Assessment] = {}

    def __len__(self) -> int:
        return len(self._by_id)

    @classmethod
    def from_file(cls, path: str | Path, threshold: float = DEFAULT_THRESHOLD) -> "BibliographyDetector":
        records = []
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    records.append(json.loads(line))
        return cls(records, threshold)

    def _text_assessment(self, chunk_id: str) -> Assessment | None:
        known = self._by_id.get(chunk_id)
        if known is None:
            return None
        if chunk_id not in self._text_cache:
            self._text_cache[chunk_id] = assess_text(known[2], self.threshold)
        return self._text_cache[chunk_id]

    def _neighbours(self, chunk_id: str, text: str) -> list[Assessment] | None:
        """Assessments of the chunks before/after, only if this chunk matches the canonical file exactly."""
        known = self._by_id.get(chunk_id)
        if known is None or known[2] != text:
            return None
        doc, idx, _ = known
        out = []
        for j in (idx - 1, idx + 1):
            cid = self._by_pos.get((doc, j))
            out.append(self._text_assessment(cid) if cid else None)
        return out  # [previous, next]; an entry is None at a paper boundary

    def assess(self, chunk: Any) -> Assessment:
        """Judge a retrieved chunk (object with ``chunk_id`` and ``chunk_text``)."""
        chunk_id, text = getattr(chunk, "chunk_id", None), getattr(chunk, "chunk_text", None)
        base = assess_text(text, self.threshold)
        if base.reason in ("too_short_to_judge", "no_citation_string_evidence", "mixed_prose_and_references"):
            return base  # no neighbour can rescue text without citation strings (tables, maths, code stay in)
        neighbours = self._neighbours(chunk_id, text) if isinstance(chunk_id, str) else None
        if neighbours is None:
            return base  # text-only: strong evidence decides; borderline stays in
        prev, nxt = neighbours
        prev_bib = prev is not None and (prev.is_bibliography or prev.score >= self.threshold and prev.cite_evidence >= MIN_CITE_EVIDENCE)
        next_bib = nxt is not None and (nxt.is_bibliography or nxt.score >= self.threshold and nxt.cite_evidence >= MIN_CITE_EVIDENCE)
        support = prev_bib or next_bib
        fields = dict(score=base.score, cite_evidence=base.cite_evidence, prose_evidence=base.prose_evidence,
                      intext_penalty=base.intext_penalty, neighbour_support=support)
        if base.score >= self.threshold + STRONG_MARGIN:
            return Assessment(reason="strong_text_evidence", is_bibliography=True, **fields)
        if base.score >= self.threshold and support:
            return Assessment(reason="text_and_neighbour_evidence", is_bibliography=True, **fields)
        if prev_bib and next_bib and base.score >= SANDWICH_SCORE and base.cite_evidence >= SANDWICH_CITE:
            return Assessment(reason="between_bibliography_chunks", is_bibliography=True, **fields)
        reason = "borderline_no_neighbour_support" if base.score >= self.threshold else "below_threshold"
        return Assessment(reason=reason, is_bibliography=False, **fields)


_DETECTORS: dict[tuple[str, float], BibliographyDetector] = {}
_DETECTOR_LOCK = threading.Lock()


def get_default_detector(path: str | Path | None = None, threshold: float = DEFAULT_THRESHOLD) -> BibliographyDetector:
    """Process-wide detector over the canonical chunks (text-only if the file is missing)."""
    from src.chunk_documents import CHUNKS_JSONL

    path = Path(path) if path is not None else Path(CHUNKS_JSONL)
    key = (str(path.resolve()), float(threshold))
    with _DETECTOR_LOCK:
        if key not in _DETECTORS:
            try:
                _DETECTORS[key] = BibliographyDetector.from_file(path, threshold)
            except (OSError, ValueError):  # missing / unreadable file: text-only evidence still works
                _DETECTORS[key] = BibliographyDetector((), threshold)
        return _DETECTORS[key]


# --------------------------------------------------------------------------- #
# Selection
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Decision:
    chunk_id: str
    rank: int | None  # rank the reranker gave it
    kept: bool
    reason: str
    score: float
    assessment: Assessment | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"chunk_id": self.chunk_id, "rank": self.rank, "kept": self.kept, "reason": self.reason,
                "score": round(self.score, 3), "assessment": self.assessment.to_dict() if self.assessment else None}


@dataclass(frozen=True)
class Selection:
    kept: tuple[Any, ...]  # chunks to use, rank order, at most ``n``
    removed: tuple[Decision, ...]  # bibliography chunks that were dropped
    decisions: tuple[Decision, ...]  # every chunk examined, in rank order
    filter_applied: bool
    filter_skipped_reason: str | None  # why the filter was off, if it was
    pool_size: int


def select_context_chunks(chunks: Sequence[Any], n: int, *, detector: BibliographyDetector | None = None,
                          enabled: bool = True, query: str = "") -> Selection:
    """First ``n`` non-bibliography chunks of the ranked ``chunks`` (rank order preserved)."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(f"n must be a positive integer, got {n!r}")
    skipped: str | None = None
    if not enabled:
        skipped = "disabled"
    elif query_wants_references(query):
        skipped = "query_asks_for_references"
    detector = detector if detector is not None else get_default_detector()
    kept: list[Any] = []
    removed: list[Decision] = []
    decisions: list[Decision] = []
    for chunk in chunks:
        if len(kept) >= n:  # chunks ranked below the n-th survivor are never examined
            break
        cid = getattr(chunk, "chunk_id", "?")
        rank = getattr(chunk, "rank", None)
        rank = rank if isinstance(rank, int) and not isinstance(rank, bool) else None
        if skipped is not None:
            decisions.append(Decision(cid, rank, True, skipped, 0.0))
            kept.append(chunk)
            continue
        a = detector.assess(chunk)
        d = Decision(cid, rank, not a.is_bibliography, a.reason, a.score, a)
        decisions.append(d)
        if a.is_bibliography:
            removed.append(d)
        else:
            kept.append(chunk)
    return Selection(tuple(kept), tuple(removed), tuple(decisions), skipped is None, skipped, len(chunks))
