"""Compare chunk size / overlap configurations for one embedding model (experiment only).

Reuses the canonical chunker (``src.chunk_documents``) unchanged, but measures every chunk
with the tokenizer of the embedding model that will actually be used, and checks it against
that model's real maximum sequence length (read from the model's own config files).

Nothing here touches the canonical outputs:
  * ``data/processed/chunks.jsonl`` and ``chunking_report.json`` are never written (an output
    directory that would contain them is refused); the canonical chunks are only *read* once,
    to re-measure them in the target model's tokens.
  * ``data/processed/extracted/*.json`` is read-only input.
Results go to ``data/processed/experiments/<model>_chunking/``:
  comparison_report.json            all metrics
  t<target>_o<overlap>/chunks.jsonl chunks of each configuration (same schema as the canonical file)

No embeddings are generated and no model weights or LLM APIs are used; only the model's
small config + tokenizer files are needed.

Run:  uv run python -m src.compare_chunking
      uv run python -m src.compare_chunking --configs 500:100 450:50 350:50
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import statistics
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src import chunk_documents as cd
from src.extract_text import EXTRACTED_DIR, LOG_DIR, PROCESSED_DIR, PROJECT_ROOT, atomic_write_json

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_CONFIGS: tuple[tuple[int, int], ...] = ((500, 100), (450, 50), (350, 50))
SMALL_CHUNK_TOKENS = 100
EXPERIMENTS_DIR = PROCESSED_DIR / "experiments"
LOG_FILE = LOG_DIR / "compare_chunking.log"

log = logging.getLogger("compare_chunking")


# --------------------------------------------------------------------------- #
# Model limits
# --------------------------------------------------------------------------- #
def load_model_limits(model_name: str, tok: Any = None) -> dict[str, Any]:
    """Read the model's real sequence limit from its own files (never assumed).

    ``max_seq_length`` (sentence-transformers) is what the model truncates at; it counts
    the special tokens. ``max_position_embeddings`` is the hard architectural ceiling.
    """
    from huggingface_hub import hf_hub_download

    def read(name: str) -> dict[str, Any]:
        for local_only in (True, False):  # cache first; the network only if it is not cached yet
            try:
                path = hf_hub_download(model_name, name, local_files_only=local_only)
                return json.loads(Path(path).read_text(encoding="utf-8"))
            except Exception as exc:
                last = exc
        log.info("%s not available for %s (%s)", name, model_name, type(last).__name__)
        return {}  # the file may simply not exist for this model

    st, cfg, tk = read("sentence_bert_config.json"), read("config.json"), read("tokenizer_config.json")
    candidates = [v for v in (st.get("max_seq_length"), cfg.get("max_position_embeddings"),
                              tk.get("model_max_length")) if isinstance(v, int) and 0 < v < 100_000]
    if not candidates:
        raise RuntimeError(f"cannot determine the maximum sequence length of {model_name}")
    max_seq = st.get("max_seq_length") if isinstance(st.get("max_seq_length"), int) else min(candidates)
    specials = tok.special_tokens_per_sequence() if hasattr(tok, "special_tokens_per_sequence") else 2
    return {
        "model": model_name,
        "max_seq_length": max_seq,
        "max_position_embeddings": cfg.get("max_position_embeddings"),
        "tokenizer_model_max_length": tk.get("model_max_length"),
        "tokenizer_class": tk.get("tokenizer_class"),
        "lowercases_input": tk.get("do_lower_case"),
        "special_tokens_per_sequence": specials,
        "max_content_tokens": max_seq - specials,
        "embedding_dim": cfg.get("hidden_size"),
        "source": "sentence_bert_config.json / config.json / tokenizer_config.json",
    }


# --------------------------------------------------------------------------- #
# Per-chunk facts and summary statistics
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ChunkFact:
    arxiv_id: str
    category: str
    tokens: int  # content tokens in the model's tokenizer (no special tokens)
    overlap_tokens: int | None  # exact tokens shared with the previous chunk (None = unknown)
    first_in_doc: bool
    ends_at_paragraph: bool | None  # None = not known (e.g. re-measured canonical file)
    multi_page: bool


def exact_overlap_tokens(prev_end: int, cur_start: int, cur_text: str, tok: cd.Tokenizer) -> int:
    """Tokens of the text that this chunk shares with the previous one (read off char offsets)."""
    shared = prev_end - cur_start
    return len(tok.offsets(cur_text[:shared])) if shared > 0 else 0


def _pct(part: float, whole: float) -> float:
    return round(100.0 * part / whole, 2) if whole else 0.0


def summarize(facts: list[ChunkFact], limits: dict[str, Any], target: int | None = None,
              overlap: int | None = None) -> dict[str, Any]:
    """Aggregate chunk facts into the comparison metrics (token counts are the model's own)."""
    counts = [f.tokens for f in facts]
    specials, max_seq = limits["special_tokens_per_sequence"], limits["max_seq_length"]
    total = sum(counts)
    later = [f for f in facts if not f.first_in_doc]
    known = [f for f in later if f.overlap_tokens is not None]
    overlap_total = sum(f.overlap_tokens for f in known)
    known_para = [f for f in facts if f.ends_at_paragraph is not None]
    per_cat: dict[str, int] = {}
    per_doc: dict[str, int] = {}
    for f in facts:
        per_cat[f.category] = per_cat.get(f.category, 0) + 1
        per_doc[f.arxiv_id] = per_doc.get(f.arxiv_id, 0) + 1
    top2 = sorted(per_doc.values(), reverse=True)[:2]
    unique_tokens = total - overlap_total
    # A "hard cut" is a boundary inside a paragraph where the next chunk carries no overlap:
    # the sentence stream is severed with no shared context on either side.
    boundaries = mid_paragraph = hard_cuts = 0
    for cur, nxt in zip(facts, facts[1:]):
        if nxt.first_in_doc or cur.ends_at_paragraph is None:
            continue
        boundaries += 1
        if not cur.ends_at_paragraph:
            mid_paragraph += 1
            hard_cuts += nxt.overlap_tokens == 0
    return {
        "target_tokens": target,
        "overlap_tokens": overlap,
        "total_chunks": len(facts),
        "tokens": {
            "min": min(counts) if counts else 0,
            "max": max(counts) if counts else 0,
            "avg": round(statistics.fmean(counts), 1) if counts else 0,
            "median": statistics.median(counts) if counts else 0,
            "p10": sorted(counts)[int(0.1 * (len(counts) - 1))] if counts else 0,
            "p90": sorted(counts)[int(0.9 * (len(counts) - 1))] if counts else 0,
        },
        "model_limit": {
            "max_seq_length": max_seq,
            "counted_with_special_tokens": True,
            "chunks_exceeding_limit": sum(1 for c in counts if c + specials > max_seq),
            "max_tokens_with_special_tokens": (max(counts) + specials) if counts else 0,
            "chunks_within_16_tokens_of_limit": sum(1 for c in counts if max_seq - 16 <= c + specials <= max_seq),
        },
        "overlap": {
            "nominal_pct_of_target": _pct(overlap, target) if overlap is not None and target else None,
            "measured_overlap_tokens": overlap_total,
            "measured_pct_of_chunk_tokens": _pct(overlap_total, total),
            "extra_embedding_cost_pct": _pct(overlap_total, unique_tokens),
            "mean_overlap_tokens_per_later_chunk": round(overlap_total / len(known), 1) if known else 0,
            "later_chunks_with_zero_overlap": sum(1 for f in known if f.overlap_tokens == 0),
        },
        "small_chunks": {
            f"under_{SMALL_CHUNK_TOKENS}_tokens": sum(1 for c in counts if c < SMALL_CHUNK_TOKENS),
            "under_50_tokens": sum(1 for c in counts if c < 50),
            f"pct_under_{SMALL_CHUNK_TOKENS}": _pct(sum(1 for c in counts if c < SMALL_CHUNK_TOKENS), len(counts)),
        },
        "structure": {
            "pct_chunks_ending_at_paragraph_boundary":
                _pct(sum(1 for f in known_para if f.ends_at_paragraph), len(known_para)) if known_para else None,
            "chunk_boundaries": boundaries,
            "boundaries_inside_a_paragraph": mid_paragraph,
            "hard_cuts_mid_paragraph_without_overlap": hard_cuts,
            "pct_boundaries_that_are_hard_cuts": _pct(hard_cuts, boundaries) if boundaries else None,
            "chunks_spanning_multiple_pages": sum(1 for f in facts if f.multi_page),
            "top2_documents_share_of_chunks_pct": _pct(sum(top2), len(facts)),
        },
        "compute": {
            "total_content_tokens_embedded": total,
            "total_tokens_with_special_tokens": total + specials * len(facts),
            "unique_source_tokens": unique_tokens,
            "attention_cost_proxy_sum_len_squared": sum((c + specials) ** 2 for c in counts),
        },
        "per_category_chunks": dict(sorted(per_cat.items())),
    }


def add_relative_costs(results: list[dict[str, Any]], baseline: dict[str, Any]) -> None:
    """Express each configuration's embedding cost relative to ``baseline`` (1.00 = same)."""
    base_tok = baseline["compute"]["total_tokens_with_special_tokens"]
    base_att = baseline["compute"]["attention_cost_proxy_sum_len_squared"]
    for r in results:
        c = r["compute"]
        c["relative_tokens_vs_baseline"] = round(c["total_tokens_with_special_tokens"] / base_tok, 3)
        c["relative_attention_vs_baseline"] = round(c["attention_cost_proxy_sum_len_squared"] / base_att, 3)


# --------------------------------------------------------------------------- #
# Running one configuration
# --------------------------------------------------------------------------- #
def chunk_corpus(docs: list[dict[str, Any]], tok: cd.Tokenizer, target: int, overlap: int
                 ) -> tuple[list[dict[str, Any]], list[ChunkFact], list[str], int]:
    """Chunk every document. Returns (records, facts, coverage_failures, source_chars)."""
    rows: list[dict[str, Any]] = []
    facts: list[ChunkFact] = []
    failures: list[str] = []
    source_chars = 0
    for doc in docs:
        text, atoms, chunks = cd.chunk_document_pages(doc["pages"], tok, target, overlap)
        source_chars += sum(len(p.get("text") or "") for p in doc["pages"])
        lost = cd.uncovered_chars(text, chunks)
        if lost:
            failures.append(f"{doc['arxiv_id']}: {lost} characters not covered by any chunk")
        if any(text[c.char_start:c.char_end] != c.text for c in chunks):
            failures.append(f"{doc['arxiv_id']}: chunk text is not an exact slice of the document")
        category = doc.get("metadata", {}).get("topic_label") or "unknown"
        rows.extend(cd.chunk_records(doc, chunks))
        for i, c in enumerate(chunks):
            facts.append(ChunkFact(
                arxiv_id=doc["arxiv_id"], category=category, tokens=c.token_count,
                overlap_tokens=exact_overlap_tokens(chunks[i - 1].char_end, c.char_start, c.text, tok) if i else 0,
                first_in_doc=i == 0,
                ends_at_paragraph=c.atom_end >= len(atoms) or atoms[c.atom_end].para_start,
                multi_page=c.page_start != c.page_end,
            ))
    return rows, facts, failures, source_chars


def rows_fingerprint(rows: list[dict[str, Any]]) -> str:
    h = hashlib.sha256()
    for row in rows:
        h.update(json.dumps(row, ensure_ascii=False).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def run_config(docs: list[dict[str, Any]], tok: cd.Tokenizer, limits: dict[str, Any], target: int, overlap: int,
               out_dir: Path | None, verify_determinism: bool = True) -> dict[str, Any]:
    started = time.perf_counter()
    rows, facts, failures, source_chars = chunk_corpus(docs, tok, target, overlap)
    fingerprint = rows_fingerprint(rows)
    result = summarize(facts, limits, target, overlap)
    ids = [r["chunk_id"] for r in rows]
    deterministic: bool | None = None
    if verify_determinism:
        rows2, _, _, _ = chunk_corpus(docs, tok, target, overlap)
        deterministic = [r["chunk_id"] for r in rows2] == ids and rows_fingerprint(rows2) == fingerprint
    result["integrity"] = {
        "source_documents": len(docs),
        "total_source_characters": source_chars,
        "empty_chunks": sum(1 for r in rows if not r["chunk_text"].strip()),
        "duplicate_chunk_ids": len(ids) - len(set(ids)),
        "documents_with_zero_chunks": sorted({d["arxiv_id"] for d in docs} - {r["arxiv_id"] for r in rows}),
        "coverage_failures": failures,
        "exact_source_coverage": not failures,
        "chunk_ids_deterministic_across_two_runs": deterministic,
        "chunks_fingerprint_sha256": fingerprint,
    }
    result["seconds"] = round(time.perf_counter() - started, 1)
    if out_dir is not None:
        cfg_dir = out_dir / f"t{target}_o{overlap}"
        cd.write_jsonl(cfg_dir / "chunks.jsonl", rows)
        result["chunks_file"] = str((cfg_dir / "chunks.jsonl").relative_to(PROJECT_ROOT)) \
            if cfg_dir.is_relative_to(PROJECT_ROOT) else str(cfg_dir / "chunks.jsonl")
    return result


def remeasure_chunks_file(path: Path, tok: cd.Tokenizer, limits: dict[str, Any]) -> dict[str, Any]:
    """Re-count an existing chunks.jsonl (read-only) with the model's tokenizer."""
    facts: list[ChunkFact] = []
    prev: dict[str, Any] | None = None
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            same_doc = prev is not None and prev["arxiv_id"] == row["arxiv_id"]
            facts.append(ChunkFact(
                arxiv_id=row["arxiv_id"], category=row.get("category") or "unknown",
                tokens=len(tok.offsets(row["chunk_text"])),
                overlap_tokens=exact_overlap_tokens(prev["char_end"], row["char_start"], row["chunk_text"], tok)
                if same_doc else 0,
                first_in_doc=not same_doc, ends_at_paragraph=None,
                multi_page=row["page_start"] != row["page_end"],
            ))
            prev = row
    return summarize(facts, limits)


def check_out_dir(out_dir: Path) -> None:
    """Refuse any output location that could hold or replace the canonical chunk files."""
    resolved = out_dir.resolve()
    canonical_dir = cd.CHUNKS_JSONL.parent.resolve()
    if resolved == canonical_dir or resolved in canonical_dir.parents:
        raise ValueError(f"refusing to write experiments into {resolved}: it holds the canonical chunk files")
    if resolved == cd.CHUNKS_JSONL.resolve() or resolved == cd.REPORT_JSON.resolve():
        raise ValueError("refusing to overwrite a canonical file")


def run_comparison(tok: cd.Tokenizer, limits: dict[str, Any], configs: list[tuple[int, int]],
                   out_dir: Path | None, input_dir: Path = EXTRACTED_DIR,
                   canonical_chunks: Path | None = cd.CHUNKS_JSONL, verify_determinism: bool = True,
                   report_path: Path | None = None) -> dict[str, Any]:
    if out_dir is not None:
        check_out_dir(out_dir)
    for target, overlap in configs:
        if target < 1 or not 0 <= overlap < target:
            raise ValueError(f"invalid configuration {target}:{overlap}")
        if target > limits["max_content_tokens"]:
            raise ValueError(f"target {target} exceeds the model's content capacity {limits['max_content_tokens']}")
    docs, unreadable = cd.load_documents(input_dir)
    results = []
    for target, overlap in configs:
        log.info("Chunking %d documents with target=%d overlap=%d", len(docs), target, overlap)
        r = run_config(docs, tok, limits, target, overlap, out_dir, verify_determinism)
        results.append(r)

    canonical = None
    if canonical_chunks is not None and canonical_chunks.exists():
        canonical = remeasure_chunks_file(canonical_chunks, tok, limits)
        canonical["note"] = ("existing canonical chunks.jsonl (chunked with the MPNet tokenizer at 500/100), "
                             "re-counted with the model tokenizer; read-only")
    baseline = results[0]
    add_relative_costs(results + ([canonical] if canonical else []), baseline)
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "purpose": "chunk configuration comparison for one embedding model (experiment, not canonical)",
        "model": limits,
        "chunker": {"module": "src.chunk_documents", "min_fill_ratio": cd.MIN_FILL_RATIO,
                    "tokens_counted_with": getattr(tok, "name", type(tok).__name__)},
        "unreadable_inputs": unreadable,
        "baseline_for_relative_costs": f"{baseline['target_tokens']}/{baseline['overlap_tokens']}",
        "configurations": results,
        "canonical_chunks_remeasured_with_model_tokenizer": canonical,
    }
    if report_path is not None:
        atomic_write_json(report_path, report)
    return report


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def print_comparison(report: dict[str, Any]) -> None:
    m = report["model"]
    rows = [(f"{r['target_tokens']}/{r['overlap_tokens']}", r) for r in report["configurations"]]
    canon = report["canonical_chunks_remeasured_with_model_tokenizer"]
    if canon:
        rows.append(("500/100 (MPNet-chunked, existing)", canon))
    bar = "=" * 100
    print(f"\n{bar}\nCHUNK CONFIGURATION COMPARISON  -  {m['model']}\n{bar}")
    print(f"max_seq_length {m['max_seq_length']} (includes {m['special_tokens_per_sequence']} special tokens "
          f"-> {m['max_content_tokens']} content tokens); max_position_embeddings {m['max_position_embeddings']}")
    print(f"{'metric':<40}" + "".join(f"{name:>20}" for name, _ in rows))

    def line(label: str, fn: Any) -> None:
        print(f"{label:<40}" + "".join(f"{str(fn(r)):>20}" for _, r in rows))

    line("total chunks", lambda r: r["total_chunks"])
    line("tokens avg", lambda r: r["tokens"]["avg"])
    line("tokens median", lambda r: r["tokens"]["median"])
    line("tokens min", lambda r: r["tokens"]["min"])
    line("tokens max", lambda r: r["tokens"]["max"])
    line("chunks exceeding model limit", lambda r: r["model_limit"]["chunks_exceeding_limit"])
    line("overlap % of chunk tokens (measured)", lambda r: r["overlap"]["measured_pct_of_chunk_tokens"])
    line("extra embedding cost from overlap %", lambda r: r["overlap"]["extra_embedding_cost_pct"])
    line("later chunks with zero overlap", lambda r: r["overlap"]["later_chunks_with_zero_overlap"])
    line(f"chunks under {SMALL_CHUNK_TOKENS} tokens", lambda r: r["small_chunks"][f"under_{SMALL_CHUNK_TOKENS}_tokens"])
    line("chunks ending at paragraph end %", lambda r: r["structure"]["pct_chunks_ending_at_paragraph_boundary"])
    line("hard cuts (mid-paragraph, no overlap)", lambda r: r["structure"]["hard_cuts_mid_paragraph_without_overlap"])
    line("hard cuts % of boundaries", lambda r: r["structure"]["pct_boundaries_that_are_hard_cuts"])
    line("total tokens to embed", lambda r: r["compute"]["total_tokens_with_special_tokens"])
    line("relative tokens (vs first)", lambda r: r["compute"]["relative_tokens_vs_baseline"])
    line("relative attention cost (vs first)", lambda r: r["compute"]["relative_attention_vs_baseline"])
    for name, r in rows:
        if "integrity" in r:
            i = r["integrity"]
            print(f"  [{name}] exact coverage={i['exact_source_coverage']}  deterministic={i['chunk_ids_deterministic_across_two_runs']}"
                  f"  duplicate ids={i['duplicate_chunk_ids']}  empty={i['empty_chunks']}  zero-chunk docs={i['documents_with_zero_chunks'] or 'none'}")


def parse_config(value: str) -> tuple[int, int]:
    try:
        target, overlap = value.split(":")
        return int(target), int(overlap)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"configuration must look like 500:100, got {value!r}") from exc


def model_slug(model: str) -> str:
    return model.split("/")[-1].replace(".", "_").replace("-", "_")


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Compare chunking configurations using the embedding model's tokenizer.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--configs", nargs="+", type=parse_config, default=list(DEFAULT_CONFIGS),
                        help="TARGET:OVERLAP pairs, e.g. 500:100 450:50 350:50 (first = cost baseline)")
    parser.add_argument("--out-dir", type=Path, default=None, help="default: data/processed/experiments/<model>_chunking")
    parser.add_argument("--no-determinism-check", action="store_true", help="skip the second chunking pass")
    args = parser.parse_args(argv)

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s",
                        handlers=[logging.FileHandler(LOG_FILE, encoding="utf-8")])
    out_dir = args.out_dir or EXPERIMENTS_DIR / f"{model_slug(args.model)}_chunking"
    try:
        check_out_dir(out_dir)
        tok = cd.HFTokenizer(args.model)
        limits = load_model_limits(args.model, tok)
        report = run_comparison(tok, limits, args.configs, out_dir,
                                verify_determinism=not args.no_determinism_check,
                                report_path=out_dir / "comparison_report.json")
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print_comparison(report)
    print(f"\nReport: {(out_dir / 'comparison_report.json')}")
    bad = any(not r["integrity"]["exact_source_coverage"] or r["integrity"]["duplicate_chunk_ids"]
              or r["integrity"]["empty_chunks"] or r["integrity"]["chunk_ids_deterministic_across_two_runs"] is False
              for r in report["configurations"])
    return 1 if bad or report["unreadable_inputs"] else 0


if __name__ == "__main__":
    sys.exit(main())
