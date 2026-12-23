# Phase 13, Stage 2C-finish checkpoint (read-only audit; nothing sealed)

> **Superseded in part.** This is the audit as it stood before sealing. Later the same day the label policy changed (seed labels are now included in the
> primary metrics, with a `no_seed` sensitivity view) and the set was sealed at 2026-12-20T05:12:32Z. See `phase13_stage2_results.md` for the current state.

Date: 2026-12-20. Counts, ids and hashes only: no sealed question, answer or rationale text appears in this file. The sealed set is **not
sealed**; the `seal` command was not run. Sealed reads were made only through `sealed.log_access` (purpose `seal_verification`), so each is in
`data/evaluation/sealed_test/sealed_access_log.jsonl`.

## 1. Source diffs (current vs the last Phase 12 versions recovered from Claude Code file history)

The project has no git history. Prior versions were recovered from `~/.claude/file-history` (first backup after the stated time). `dataset.py` and
`pooling.py` backups are from about 01:39 on 2026-12-20, close to the end of Phase 12. The `evaluate_retrieval.py` backup is from about 00:46 and
is therefore older, so some of its diff may be Phase 12 work.

| File | Change | Compatibility / leakage assessment |
|---|---|---|
| `dataset.py` | +8 / -1: optional `tags` field (`TAGS` constant, validation, `EvalQuery.tags`, default `()`) | Additive. v1 and v2 records carry no tags and parse identically. Tags are not part of any hash. Duplicate tags are not rejected (minor). No leakage path. |
| `pooling.py` | +16 / -6: CLI `--dataset-path`, `--only` first-run branch, pool only the queries that were run, write `overlength_fallbacks.json` (hashes only) | Pool logic, depth (10) and shuffle seed (12) unchanged. **Hazard:** `--out-dir` defaults to the Phase 12 pooling directory, so running `--dataset-path <sealed>` without `--out-dir` would overwrite `pooling/retrieval_runs_v2.json` and `pooled_candidates.json` (Phase 12 baselines). The CLI also reads the dataset with `ds.load_dataset`, bypassing `load_sealed`, so that access would not be logged. Both need a guard before sealed pooling (proposed for 2D). |
| `evaluate_retrieval.py` | +19 / -2: `rerank_with_fallback` (production `overlength="error"` first, explicit `truncate` retry on `OverlengthError`, event recorded as query SHA-256 + char count) | Queries that fit are unaffected, so Phase 12 results are reproducible. The retry silently changes reranker input for over-long (query, chunk) pairs, and that is reported only if the run writes `overlength_fallbacks.json`. No dev run produced one. `OVERLENGTH_FALLBACKS` is a process-global list. The BOM was removed from the file header (harmless). |

`src/reranker.py` and the other 13 protected files are unchanged (see section 5). No sealed id or text is referenced by any optimisation, analysis or
retrieval module (grep for `sealed_test|SEALED_DIR|load_sealed` in `src/`: only `sealed.py` and `run_phase13.py` match; `pooling.py` mentions "the sealed set" only in a CLI help string).

Test note: `tests/test_dataset_versioning.py::test_unknown_dataset_version_is_rejected` was a stale Phase 12 test (it used `"v3"` as the example of an
unknown version; `v3` is now registered). The example is now `"v9"`. No source change.

## 2. Development / sealed disjointness (72 sealed questions)

| Compared against | exact | normalized | word-Jaccard >= 0.5 | >= 0.4 | char-5-gram >= 0.5 |
|---|---|---|---|---|---|
| Phase 11 v1 (36), Phase 12 v2 (104), dev v3 (120) | 0 | 0 | 0 | 0 | 0 |
| Phase 13 dev proposals (16), Phase 12 proposals | 0 | 0 | 0 | 0 | 0 |

* Highest similarity to any development question: word-Jaccard 0.37 (1 question at >= 0.3), char-5-gram 0.29.
* `check_disjoint(dev v3, sealed)`: 0 problems. Shared query ids: 0. Near-duplicate pairs inside the sealed set: 0.
* Reference answers vs dev reference answers: max word-Jaccard 0.18.
* No sealed question appears verbatim in any of 191 project files outside `sealed_test/` (data, results, logs, docs, source, tests).
* Evidence: the 65 sealed evidence chunks share **0** chunks with dev relevant chunks; 8 of them were judged (as non-relevant) for some development question; 41 of the 50 papers are shared between the sets (expected: one corpus).

## 3. Provenance of the 65 sealed judgments (blocker investigation)

* **Origin established.** All 65 are `judgment_source: seed_chunk_review`, grades 63 x 3 and 2 x 2, on the 56 answerable questions only (47 questions with 1 chunk, 9 with 2). Unanswerable questions have 0 judgments.
* **Created by:** the question author (a Claude sub-agent, `proposed_by: Claude (AI assistant)`) at question-writing time. Each chunk is the *seed* the question was written from; the grade is the author's `provisional_grade`. `question_proposals_sealed.jsonl` (written 02:20:27) records them and `final_test_v1.jsonl` (02:20:34) is derived from them.
* **Verified by rebuild:** `build_v3.build_sealed_bytes(proposals, ai_grades=None)` reproduces `final_test_v1.jsonl` **byte for byte** (SHA-256 prefix `f245b6af0d62206b`). No pooled grading, human grading or import contributed.
* **Timing (session transcript, UTC):** proposals written 20:50:20; `run_phase13.py` written 20:51:12; dev pooling files for the 16 new dev questions written 20:53 (02:23 local). The sealed questions were never run through any retriever; `sealed_test/pooling/` is empty; no access-log existed before this checkpoint (so `load_sealed` had never been used).
* **Authoring brief** (`p13_author_brief.md`, previous session's scratch): authors received the unused-chunk list and the 104 existing questions, were told to avoid them, could not edit the project, and wrote `dev` and `test` entries in one pass. The brief gives them no retrieval results, but it does not technically prevent reading project result files (whether they did cannot be verified), and the author is the same model family as the grader and the Phase 12 analyst.
* **Used in tuning?** No evidence of it: no retrieval run, configuration, threshold or model selection touched the sealed questions (no sealed id or text in any result, pool, log or dev file).
* **Chunk text hashes** of all 65 match the canonical chunk file (0 problems from `verify_against_chunks`).
* **Timestamps** are verifiable only through file mtimes and the session transcript, not cryptographically.

**Label status (proposed policy, in the draft splits manifest):** the 65 labels are real but are *provisional AI author labels*: they were written by the same agent that wrote the question, cover only the seed chunk(s) (no pooled candidates, so recall would be under-counted), and have 0 human review. They must not be treated as ground truth. Rule: **excluded from final benchmark metrics** until superseded by independent pooled AI grades (Stage 2D) and, where available, human grades; report AI-label and human-label results separately.

## 4. Sealed set quality (72 questions)

| Check | Sealed | Dev v3 (for comparison) |
|---|---|---|
| Answerable / unanswerable | 56 / 16 (22.2% unanswerable) | 99 / 21 (17.5%) |
| Category | 12 per category (balanced) | 18-22 per category |
| Type | factual 20, technical 12, conceptual 9, comparison 8, multi_passage 7, unanswerable 16 | conceptual 27, technical 35, factual 24, comparison 8, multi_passage 5, unanswerable 21 |
| Difficulty | easy 13, medium 36, hard 23 | easy 12, medium 81, hard 27 |
| Tags | numerical 35, formula 13, terminology_confusion 8, multi_hop 7 | numerical 2, formula 2 (dev authors were not asked to tag) |

* Evidence availability: all 56 answerable questions have their evidence chunk(s) in the canonical store with matching text hashes. A lexical heuristic (share of key-point words found in the evidence; **not** a correctness check) gives a mean of 0.80 and flags 3 questions below 0.5 (t033, t045, t059) for human attention.
* Unanswerable absence: for all 16, every declared `absent_terms` regex has zero matches in the 4,161 chunks (checked with plain substring matching of the stored terms). This is evidence of term absence, not proof that the claim is unsupported; the human review queue covers it.
* Limitations to state when reporting: (a) the sealed set is deliberately skewed toward numeric/formula questions (49% tagged numerical) and toward harder questions, so absolute scores will differ from the development set and are not directly comparable; (b) the questions were written from chunks, which favours lexical overlap; (c) author, grader and analyst are the same model family; (d) sealed and development questions were authored in one pass by the same authors, so independence is by construction of questions and evidence chunks, not by authorship.

## 5. Integrity

| Item | Result |
|---|---|
| 14-file Phase 12 reference snapshot | **recovered** (`p12_before.txt`, 14 lines, written 2026-12-19 23:30 local); **14 of 14 match**. Copy saved in `data/evaluation/phase13_drafts/`. |
| Phase 11 archive (9 files) | all match their manifest |
| v1 / v2 | `02de8c3b...6347dae` / `3de4e27c...ac0340b`, unchanged; v1 live == archive |
| v3 (dev) | 120 questions, v2's bytes are an exact prefix (pinned by a test) |
| Canonical chunks | SHA-256 matches the embedding manifest; 4,161 unique ids |
| Embeddings | `.npy` shape (4161, 384) float32, finite, all norms 1.0; `.npy`, map and manifest SHA-256 match; map order == chunk order; sequential vector index; 4,161 / 4,161 chunk text hashes match |

## 6. Draft manifests (`data/evaluation/phase13_drafts/`)

`dataset_manifest.draft.json` (adds v3 and review-queue counts; v1/v2 entries identical to the live manifest), `splits_manifest.draft.json`
(`status: DRAFT`, `sealed_at: null`, `seal_command_run: false`), `protected_files_phase12_reference.sha256.txt`, `protected_files_verification.json`.
The live `dataset_manifest.json` was not modified (hash checked before and after).

## 7. Unresolved before sealing

1. Your decision on the label policy in section 3 (keep the 65 provisional seed labels in the sealed bytes but exclude them from final metrics, or rewrite the sealed file before sealing).
2. Your decision on the three flagged questions (t033, t045, t059): keep, or replace before sealing.
3. Guard `pooling.py` against overwriting the Phase 12 pool and route sealed pooling through `load_sealed` (2D).
4. Seal approval.
