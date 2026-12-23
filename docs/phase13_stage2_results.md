# Phase 13, Stage 2: retrieval benchmark (development set) and label audit

> **AI-annotated, seed-anchored evaluation; no human validation.** Every relevance label below is an AI judgment. No human has reviewed any of
> them, and nothing here is independently verified ground truth. Numbers are estimates on 99 answerable questions and carry the confidence intervals shown.

Date: 2026-12-20. Raw data for every number: `data/evaluation/results/v3_benchmark/` (see section 6).

## 1. What was evaluated

| Item | Value |
|---|---|
| Dataset | development set v3: 120 questions (99 answerable, 21 unanswerable), SHA-256 `6bb05636...` (full value in `export_manifest.json`) |
| Systems | the five Phase 12 configurations, unchanged: BM25, Dense (bge-small-en-v1.5), Hybrid RRF (k=60), Hybrid + cross-encoder reranker, Hybrid + reranker + bibliography filter |
| Rankings | the cached depth-10 runs of Phase 12 (104 questions) and Phase 13 (16 new development questions); nothing was re-run |
| Pool | union of every configuration's top 10 per question: 2,069 (question, chunk) pairs |
| Labels | 2,141 AI labels in three layers: 72 seed labels, 1,937 pooled grades, 132 keyword-scan grades (layers overlap on 72 seed chunks) |

### Labels and how they were combined

* **Seed labels (72)** are the grades a question's author gave the chunk it wrote the question from. They are preserved exactly, never overwritten, and used in the primary metrics.
* **Pooled grades**: 1,005 new blind grades were added in this stage: every pooled candidate that was still unjudged at ranks 6-10 (933) plus **a blind second opinion on all 72 seed chunks**. Graders saw only the question, reference answer, key points and chunk text; no seed grade, source label or system name. Earlier pooled grades (top-5 pool) are kept.
* **Result: judged coverage is 1.000 at K = 1, 3, 5 and 10 for all five configurations** (Phase 12 had 1.000 at K=5 and about 0.70 at K=10). No unjudged chunk is ever treated as grade 0; the export leaves the grade blank and flags it.
* **Views.** `primary` = seed grade if present, else pooled, else keyword. `no_seed` = pooled (or keyword) only; seed-only chunks become unjudged. The gap between them is the influence of the seed labels.

### Seed-versus-pooled conflicts (72 seed chunks with a blind second opinion)

| Outcome | Count |
|---|---|
| Same grade | 69 |
| Different grade, same side of the relevance threshold (>= 2) | 2 (q102, q114: seed 3, pooled 2) |
| Relevance flip | 1 (q040: seed 2, pooled 1) |

Handling: `primary` keeps the seed grade; `no_seed` uses the pooled grade; both views are reported. The full list is `conflicts.csv`.
The blind graders were given the reference answer (as in earlier rounds), which the question's author also wrote, so this is not a fully independent check.

## 2. Retrieval metrics (primary view, 99 answerable questions, macro-averaged)

| Metric | BM25 | Dense | Hybrid | Hybrid + rerank | + filter |
|---|---|---|---|---|---|
| Precision@1 | 0.727 | 0.636 | 0.727 | 0.828 | 0.828 |
| Precision@3 | 0.566 | 0.502 | 0.576 | 0.606 | 0.606 |
| Precision@5 | 0.469 | 0.432 | 0.493 | 0.487 | 0.487 |
| Precision@10 | 0.355 | 0.311 | 0.351 | 0.354 | 0.355 |
| Recall@1 | 0.232 | 0.214 | 0.234 | 0.279 | 0.279 |
| Recall@3 | 0.485 | 0.422 | 0.478 | 0.499 | 0.499 |
| Recall@5 | 0.622 | 0.576 | 0.661 | 0.637 | 0.637 |
| Recall@10 | 0.834 | 0.762 | 0.834 | 0.833 | 0.835 |
| Hit rate@1 | 0.727 | 0.636 | 0.727 | 0.828 | 0.828 |
| Hit rate@3 | 0.909 | 0.859 | 0.909 | 0.939 | 0.939 |
| Hit rate@5 | 0.949 | 0.919 | 0.980 | 0.980 | 0.980 |
| Hit rate@10 | 0.990 | 0.980 | 1.000 | 0.980 | 0.980 |
| MRR | 0.822 | 0.759 | 0.826 | 0.892 | 0.892 |
| nDCG@1 | 0.657 | 0.596 | 0.658 | 0.772 | 0.772 |
| nDCG@3 | 0.679 | 0.622 | 0.684 | 0.751 | 0.752 |
| nDCG@5 | 0.707 | 0.648 | 0.728 | 0.758 | 0.759 |
| nDCG@10 | 0.767 | 0.696 | 0.768 | 0.800 | 0.802 |
| MAP@10 | 0.620 | 0.541 | 0.625 | 0.657 | 0.658 |
| Judged coverage@5 / @10 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |

nDCG@10 95% bootstrap CIs (queries resampled): BM25 0.732-0.800, Dense 0.656-0.737, Hybrid 0.733-0.803, Hybrid + rerank 0.766-0.832, + filter 0.768-0.835.
Recall is against the judged relevant set; AP@K is normalised by min(R, K); definitions are in `benchmark.py` and `verify_export_standalone.py`.

### Seed-label sensitivity (`no_seed` view)

Dropping every seed label changes no metric by more than **0.006** (largest: Dense nDCG@1 0.596 to 0.590, Dense MAP@10 0.541 to 0.539, Hybrid + rerank + filter nDCG@10 0.802 to 0.803).
All 99 answerable questions keep at least one relevant chunk without seeds, because the blind second opinions and the pooled grades cover the seed chunks.
On this development set the conclusions do not depend on the seed labels.

### Paired comparisons (primary view; 95% bootstrap CI of the mean per-question difference)

| Comparison | nDCG@5 | nDCG@10 | MRR | MAP@10 |
|---|---|---|---|---|
| BM25 to Hybrid | +0.022 [-0.014, +0.055] | +0.001 [-0.025, +0.026] | +0.004 [-0.055, +0.061] | +0.004 [-0.038, +0.045] |
| Dense to Hybrid | +0.080 [+0.052, +0.108] | +0.072 [+0.051, +0.093] | +0.068 [+0.022, +0.115] | +0.084 [+0.051, +0.114] |
| Hybrid to Hybrid + rerank | +0.030 [-0.003, +0.064] | +0.031 [+0.003, +0.060] | +0.065 [+0.013, +0.117] | +0.032 [-0.012, +0.075] |
| Rerank to Rerank + filter | +0.001 [+0.000, +0.002] | +0.002 [+0.001, +0.004] | +0.000 [+0.000, +0.000] | +0.001 [+0.000, +0.004] |

No multiple-comparison correction is applied (16 comparisons shown per view; the same file holds the `no_seed` view).
Reading: Hybrid is clearly better than Dense; Hybrid is **not** distinguishable from BM25; the reranker's gain over Hybrid is supported for nDCG@10 and MRR, whose intervals only just clear zero, and is not supported for nDCG@5 or MAP@10;
the bibliography filter changes almost nothing. The nDCG@5 reranker gain here (+0.030) is smaller than the Phase 12 figure (+0.042 on 88 questions with top-5-only labels).
Phase 12's figures used a different question set and partial coverage at K=10, so they are not directly comparable.

## 3. Unanswerable questions: abstention, false answers, unsupported answers

No generation is involved. A configuration "answers" a question when its top-1 score is at least a threshold tau, otherwise it abstains. Rates are reported separately:

* correct abstention = abstained unanswerable / unanswerable (21); false answer rate = answered unanswerable / unanswerable;
* false abstention = abstained answerable / answerable (99);
* unsupported answer rate = answered questions whose top 5 hold no chunk graded >= 2, divided by answered questions (primary view; the `no_seed` value is identical here).

Seed labels play no part for unanswerable questions (they have none). Thresholds were calibrated **on this development set** (so these numbers are in-sample and optimistic) and are frozen in
`abstention_thresholds_dev.json` for the one-time sealed evaluation. `retain90` = largest tau that still answers >= 90% of answerable questions.

| Configuration | AUROC (answerable vs unanswerable top-1) | Never abstain: false answers / unsupported | retain90: correct abstain / false abstain / unsupported | youden: correct abstain / false abstain / unsupported |
|---|---|---|---|---|
| BM25 | 0.766 | 100% / 21.7% | 38.1% / 9.1% / 16.5% | 61.9% / 17.2% / 12.2% |
| Dense | 0.843 | 100% / 24.2% | 47.6% / 9.1% / 15.8% | 76.2% / 22.2% / 11.0% |
| Hybrid (RRF) | 0.649 | 100% / 19.2% | 42.9% / 7.1% / 13.5% | 57.1% / 15.2% / 11.8% |
| Hybrid + rerank | 0.896 | 100% / 19.2% | 71.4% / 9.1% / 7.3% | 81.0% / 13.1% / 5.6% |
| + filter | 0.896 | 100% / 19.2% | 71.4% / 9.1% / 7.3% | 81.0% / 13.1% / 5.6% |

The reranker's score separates answerable from unanswerable questions best, but at 90% answerable retention it still answers 29% of unanswerable questions (n = 21, so each question is about 5 points).
**q113** is labelled unanswerable but one blind grader gave a garbled table chunk a 2; it is flagged, not flipped (see `export_manifest.json`).

## 4. Limitations to state with any figure from this document

* All labels are AI-generated; 0 of 2,141 are human reviewed. Seed labels were written by the same agent that wrote the question; pooled grades by the same model family.
* Pool-based labelling can only credit chunks that one of the five systems retrieved; a new system's novel results would need grading before comparison.
* 99 answerable questions give wide intervals; differences below about 0.03 nDCG should not be quoted as improvements.
* Calibrated abstention thresholds are in-sample on 21 unanswerable questions.
* This is the development set: it was used for Phase 12 analysis and is not a held-out test.

## 5. Sealed test set (labels and rankings only; no metric computed)

| Item | State |
|---|---|
| Sealed | 2026-12-20T05:12:32Z, file SHA-256 `f245b6af0d62...`, read-only, `verify_seal()` clean after every later step. Seal ran after the label-policy decision and before any retrieval on these questions. |
| Questions | 72 (56 answerable, 16 unanswerable), disjoint from development (0 exact, 0 near-duplicate, 0 shared ids; see `phase13_stage2c_checkpoint.md`) |
| Pooling | all five configurations, depth 10: 1,261 candidates for 72 questions (about 11 min). One query needed the reranker's explicit truncation fallback (7 chunks were 4-7 tokens over the 512-token limit); recorded by hash in `sealed_test/pooling/overlength_fallbacks.json` |
| Seed labels | 65, preserved unchanged inside the sealed file, included in the primary view |
| Blind AI grades | 1,262: the whole pool plus the one seed chunk outside it (grade counts 0: 557, 1: 548, 2: 96, 3: 61), written by 9 grading agents that saw no seed grade or system name |
| Seed vs blind second opinion (65 seed chunks) | 52 same grade, 12 different grade on the same side of the threshold, 1 relevance flip. Exact agreement is 80% (development: 96%) |
| Judged coverage | 1.000 at every K up to 10, all configurations, both views |
| Answerable questions with at least one relevant chunk | 56 of 56 in the primary view and 56 of 56 in the `no_seed` view |
| Flagged | **t036** is labelled unanswerable but has a chunk graded >= 2 by the blind grader. Flagged, not flipped; a human or a re-proposal should decide before Stage 6 |
| Review queue | 1,262 items built (priority-ordered, `sealed_test/review/`), 0 reviewed, none required to proceed |

Retrieval and abstention metrics for this set are **withheld until Stage 6** (the sealing rule: nothing is scored before the one final evaluation). `run_phase13 export --package sealed` writes labels,
rankings, scores, provenance and judged coverage only, and a test pins that it never computes a metric. Stage 6 will apply the same code, the same two views, and the abstention thresholds frozen from the development
set (`abstention_thresholds_dev.json`).

## 6. How the labels were produced

Grading brief: `data/evaluation/pooling/grading_brief_depth10.md` (grades 0-3, judge the passage text only, never promote the closest passage to 2-3, reference answer given only to say what a good answer contains).
Candidates were shuffled per question and carried no seed grade, source label or configuration name. Seven agents graded the development batches (1,005 grades) and nine the sealed batches (1,262 grades);
each output was validated for completeness (every candidate once, grade 0-3, non-empty rationale) before merging. Grades files: `data/evaluation/pooling/ai_pooled_grades_v3_depth10.json` (development) and
`data/evaluation/sealed_test/pooling/ai_pooled_grades.json` (sealed). Neither dataset file was rewritten: the labels are a separate layer, merged in memory by `benchmark.LabelBook`.

## 7. Files (`data/evaluation/results/v3_benchmark/`)

`labels_long.csv` (per query and chunk: seed, pooled, keyword grades, both views, conflict, provenance), `labels_rationales.jsonl`, `conflicts.csv`,
`retrieval_ranked_long.csv` (every ranked chunk: rank, score, grades per layer and view, judged flag), `judged_coverage.csv`, `judged_coverage_per_query.csv`,
`per_query_metrics.csv`, `aggregate_metrics.csv`, `paired_comparisons.json`, `abstention.json`, `abstention_thresholds_dev.json`, `export_manifest.json` (input hashes),
and `verify_export_standalone.py`, a standard-library-only script that recomputes every metric from the raw CSVs
(`python verify_export_standalone.py`; result on this export: 21,780 values compared, 0 mismatches).
