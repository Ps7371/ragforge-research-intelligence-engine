# Phase 13, Stage 4 plan: retrieval experiments (proposal, not started)

**Status: proposal only. Nothing in this document has been run. Stage 4 starts only after explicit approval.**
Label for all results: AI-annotated, seed-anchored evaluation; no human validation.
Written for: the project owner, to approve, reorder or cut experiments.
Evidence base: `docs/phase13_stage3_error_analysis.md` (development set v3 only).

## 1. What Stage 3 says Stage 4 should aim at

- The right paper is found almost always (document hit@5 = 100%). The loss is **passage ranking inside the paper**: 15 of 17 top-1 failures are right-paper, wrong-passage.
- The 50-candidate pool is not the bottleneck: oracle re-ordering of the pool gives nDCG@5 0.999 against 0.765 today.
- The reranker is net positive (14 questions gain the top slot, 3 lose it) but noisy in ranks 2-5 and weak on numerical, formula and table passages.
- First-stage fusion is close to BM25; the bibliography filter is harmless.

So experiments are ordered by how directly they attack **ranking quality**, and cheap, download-free ones come first.

## 2. Rules for every experiment (so the dev set is not over-fitted)

1. **One change at a time against the frozen baseline** (`hybrid_rerank_filter`, Stage 2 numbers: nDCG@10 0.802, hit@1 0.828, MRR 0.892). Baseline artifacts are read-only.
2. **Values are fixed before the run**, written into the experiment's config file: at most 2 variants for experiments 1, 3, 4 and 7, a single model for 2 and 5. No grid searches, no picking the best of many on dev.
3. **Same evaluation path as Stage 2** (`benchmark.LabelBook`, primary and no-seed views, judged coverage). New chunks that enter a top 10 and are unjudged must be graded (AI, same rubric, kept in a separate grades layer) before any metric is reported. Unjudged is never treated as irrelevant.
4. **Decision rule.** Report paired bootstrap 95% CIs for delta nDCG@10, MRR, hit@1 and nDCG@5 vs the baseline. Call an experiment *adopt-worthy* only if the CI for delta nDCG@10 or delta MRR excludes 0, net hit@1 gain is at least 3 questions, and no per-config safety check below fails. Anything else is reported as "no evidence of benefit".
5. **Safety checks:** top-1 losses must not exceed top-1 gains; judged coverage@10 stays at 1.0; latency is reported (mean and p95 per query, cold start separately); formula/numerical-tagged and hard-question slices are shown, not tuned on.
6. **The final test split is not touched in Stage 4.** At most one configuration (the adopted one, plus the baseline) goes to the Stage 6 evaluation.
7. **Outputs go to a new directory per experiment** (`data/evaluation/results/stage4/<name>/`). Nothing under Phase 11, Phase 12 or Stage 2 paths is overwritten; the 14 protected files and the canonical chunks stay byte-identical (integrity re-checked at the end of the stage).
8. **Budget: 0 rupees.** No paid or hosted API, no generation calls. Local model downloads only for experiments 2 and 5, one model each, and only after you name the model.
9. **Time boxes:** each experiment is split into checkpoints of about 10-12 minutes with results saved after each.

## 3. Ranked experiments

### E1. Blend cross-encoder and hybrid ranks (existing model, no download)
- **Why:** 36 questions regress by a mean 0.091 nDCG@5, almost all in ranks 2-5 while the best relevant chunk stays first (33 of 36). A blend keeps the cross-encoder's top-1 gains and moderates its tail reordering.
- **Change:** final order = reciprocal-rank fusion of the hybrid rank and the cross-encoder rank (k = 60, equal weights: no free parameter). Optional second variant: min-max score interpolation with weight 0.5. Both fixed in advance.
- **Data:** cross-encoder scores for q001-q104 are cached in `regression_live.json` (all 50). The 16 newer dev questions need one cross-encoder pass (16 x 50 pairs, about 1 minute with the current model).
- **Success looks like:** fewer rank-2-5 regressions without losing the 14 top-1 gains. **Upper bound** on gain: +0.037 nDCG@5 over the 88 questions if every regression were recovered; expect a fraction.
- **Risk:** low-moderate. Cross-encoder margins on the demoted chunks are not thin (mean 1.57 logits), so a rank blend may fix only a minority of cases. That is a legitimate negative result.
- **Runtime:** minutes. **Download:** none.

### E2. One alternative cross-encoder (approved: exactly one)
- **Why:** the largest ceiling. The pool contains the answer for every question; ranking headroom is 0.23 nDCG@5. The current model (ms-marco MiniLM-L-6) is a web-search model and demotes numerical, table and formula passages.
- **Change:** swap the model, nothing else. **Candidate to confirm before download:** `BAAI/bge-reranker-base` (same family as the embedder, trained on a broader mix). Alternatives you may prefer: `cross-encoder/ms-marco-MiniLM-L-12-v2` (smaller step, same family).
- **Measure:** quality plus latency (the current model costs 3.5 s per query for 50 candidates; a base-size model is likely slower, so run it with pool 20 if E3 has already been accepted).
- **Risk:** moderate: latency, and no guarantee on formula passages.
- **Runtime:** 120 questions x 50 pairs on CPU, roughly 10-20 minutes for a base-size model (estimate, to be measured). **Download:** one model, hundreds of MB.

### E3. Rerank pool depth 50 -> 20 (latency, not quality)
- **Why:** cached-score diagnostic shows nDCG@5 0.765 / 0.769 / 0.766 / 0.767 for pools 50 / 20 / 30 / 10 and identical hit@1; the best relevant chunk is always in the hybrid top 10. Pool depth costs time and adds distractors from ranks 11-50 (17 of the 51 promoted distractors).
- **Change:** `rerank_candidates` 50 -> 20 (one alternative only).
- **Success looks like:** no quality change (CI includes 0, point estimate within 0.01) and a measured latency reduction (expected near 60%, if cost scales with pool; to be measured).
- **Risk:** very low. **Runtime:** minutes. **Download:** none.

### E4. Front-matter / overview prior in the reranker stage
- **Why:** 5 of 17 top-1 distractors are title/abstract/contribution/roadmap chunks (3.7% of chunks; p = 0.0003, post-hoc).
- **Change:** one fixed penalty (for example -1.0 cross-encoder logit) on chunks with page_start <= 1 or chunk_index <= 2, skipped when the question asks for an overview (contains terms such as overview, summary, main contribution, abstract, what is the paper about). The term list is written before the run and is not tuned.
- **Upper bound:** +5 percentage points hit@1 (5 questions of 99). **Risk:** moderate: overview and contribution questions legitimately rely on these chunks. The experiment must report the dev questions whose relevant chunks are front matter.
- **Runtime:** seconds. **Download:** none.

### E5. One alternative embedding model (approved: exactly one)
- **Why:** Dense is the weakest retriever (nDCG@10 0.696; 49 Dense-only relevant chunks at top 10). Benefit for the final pipeline is likely small because the candidate pool is already complete.
- **Change:** new embeddings in a **separate folder**, same chunk ids and order, new Dense index and hybrid. **Candidate to confirm:** `BAAI/bge-base-en-v1.5` (same family, larger, 768 dimensions).
- **Risk:** low (nothing is overwritten). Encoding 4,161 chunks on CPU is minutes for a base model (estimate). **Download:** one model.
- **Run it last,** and only if E1-E4 leave the first stage as the visible weakness.

### E6. BM25 tokenisation and parameters
- **Why:** BM25 has no stemming and is the strongest single retriever; five questions are rescued by Dense only.
- **Change:** one variant with light stemming (same index, new tokenizer); optionally k1 = 1.2 / b = 0.75 as the second fixed value. No sweeps.
- **Expected benefit:** small. **Risk:** low. **Runtime:** minutes. **Download:** none (check that a stemmer is already installed; otherwise skip).

### E7. Fusion variants (RRF k, BM25-weighted RRF)
- **Why:** hybrid is below BM25 by >= 0.10 on 15 questions; per-question oracle gap 0.039 (upper bound, not reachable).
- **Prerequisite:** cache the 100-deep BM25 and Dense lists for all 120 questions (retrieval only, no download).
- **Change:** at most two fixed variants (k = 20; BM25 weight 2 : 1). **Expected benefit:** small after reranking. **Risk:** low.

### E8. Chunking changes (defer)
- **Evidence:** 3 adjacent-chunk confusions and 2 multi-passage shortfalls. **Cost:** re-chunk, re-embed, transfer labels by character offsets, lose comparability with all Phase 11/12 numbers. **Risk:** high. Recommended only if E1-E5 fail and you accept a new baseline.

### Not recommended
- Bibliography-filter changes: 0 regressions, 0 relevant chunks removed, 13 questions affected.
- Contextual chunk headers (paper title prepended): the paper is already found in 98-100% of questions.
- Query-rewriting with a language model: needs generation calls (out of budget).

## 4. Proposed order and checkpoints

| batch | experiments | downloads | approx. effort |
|---|---|---|---|
| A (free, local, fast) | E3, E1, E4 | none | 3 checkpoints |
| B (cheap first-stage) | E6, E7 (after caching deep lists) | none | 2 checkpoints |
| C (needs your model confirmation) | E2, then E5 | one model each | 2-3 checkpoints each |
| D | combine only the adopt-worthy single changes into one candidate, re-evaluate once on dev | none | 1 checkpoint |
| E | Stage 5-6 handoff: freeze the candidate, grade nothing further on dev, single run on the final split | - | separate approval |

## 5. Decisions needed from you before Stage 4

1. Approve the order above, or cut or reorder experiments.
2. Name the one cross-encoder (E2) and the one embedding model (E5), or tell me to skip them. The two named above are suggestions only; nothing is downloaded until you confirm.
3. Confirm that AI grading of newly surfaced unjudged chunks during Stage 4 stays in scope (same rubric; kept as a separate layer; no paid API; done by me, not a hosted model).
