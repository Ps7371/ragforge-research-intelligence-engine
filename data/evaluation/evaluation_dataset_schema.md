# Evaluation dataset schema

File: `data/evaluation/evaluation_dataset.jsonl` — UTF-8, one JSON object per line, one line per question.
The loader (`src/evaluation/dataset.py`) validates every rule below and fails loudly on a violation; it never repairs a
record. Evaluation code only ever **reads** this file.

## Fields

| Field | Type | Meaning |
|---|---|---|
| `dataset_version` | string | Schema/content version (`1.0.0`). |
| `query_id` | string | Unique id, `q001`, `q002`, ... |
| `question` | string | The natural-language question, as a user would type it. |
| `category` | string | One of the six corpus categories (see below). The category of the paper(s) the question is about. |
| `question_type` | string | `factual`, `conceptual`, `technical`, `comparison`, `multi_passage` or `unanswerable`. |
| `difficulty` | string | `easy`, `medium` or `hard` (annotator's judgment of how hard it is to find and combine the evidence). |
| `answerable` | bool | `true` if the corpus contains the answer; `false` if it does not. |
| `unanswerable_reason` | string \| null | **Required when `answerable` is false**: why the corpus cannot answer it. `null` otherwise. |
| `reference_answer` | string \| null | Short reference answer written from the judged-relevant chunks. `null` for unanswerable questions. |
| `expected_key_points` | string[] | The facts a correct answer must contain (non-empty for answerable questions). Used by the key-point metrics. |
| `relevant_chunk_ids` | string[] | **Derived**: the chunks with grade >= 2. Re-derived and compared on load. |
| `relevant_document_ids` | string[] | **Derived**: the arXiv ids (no version) of those chunks. Re-derived and compared on load. |
| `relevance_judgments` | object[] | The ground truth. One entry per judged chunk (below). |
| `annotation` | object | Provenance of the labels (below). |

Categories: `Large Language Models`, `Retrieval-Augmented Generation`, `Machine Learning`,
`Deep Learning and Transformers`, `NLP and Information Retrieval`, `AI Agents and Evaluation`.

### `relevance_judgments[]`

| Field | Type | Meaning |
|---|---|---|
| `chunk_id` | string | Canonical chunk id from `data/processed/chunks.jsonl`, e.g. `2305.06983v2-c0006-3b07a7bc`. Must exist. |
| `document_id` | string | arXiv id without version; the chunk id must start with `<document_id>v`. |
| `chunk_index` | int | Position of the chunk in its paper (informational). |
| `grade` | int 0-3 | Graded relevance (below). A bool, float or string is rejected. |
| `rationale` | string | Why this grade. Required: a grade without a reason is not accepted. |
| `judgment_source` | string | `keyword_scan_review`, `pooled_review` or `human_review`. |
| `chunk_text_sha256` | string | SHA-256 of the `chunk_text` that was judged. If the chunk file changes, the label is flagged as stale. |

A chunk may be judged at most once per query.

### Relevance grades

| Grade | Meaning |
|---|---|
| 3 | **Highly relevant** — states the answer (or an essential part of it) directly. |
| 2 | **Relevant** — contains information that helps answer the question; a reader could use it as a cited source. |
| 1 | **Partially relevant** — on topic, or contains only a fragment or background; not sufficient on its own. |
| 0 | **Not relevant** — reviewed and judged not helpful (including hard negatives: same paper or similar vocabulary but no answer). |

For binary metrics (Precision, Recall, Hit Rate, MRR) a chunk is **relevant when its grade >= 2**. nDCG uses the grades
(gain `2^grade - 1`).

**Unjudged is not grade 0.** A chunk with no judgment for a query has not been reviewed. Metrics score it as non-relevant
(the usual convention) and report `judged@K`, the share of the top K that has any judgment, so the assumption stays visible.

### `annotation`

| Field | Meaning |
|---|---|
| `status` | `ai_annotated_pending_human_review` until a human reviews the query; set to a different value only by a human reviewer. |
| `annotator` | Who wrote the labels (`Claude (AI assistant)`). |
| `human_reviewed` | `false` until a human has checked **every** judgment of the query. |
| `judged_chunks` | Number of judged chunks for the query. |

## Rules enforced on load

* every required field is present; enums are valid; `query_id` values are unique;
* `answerable: true` needs at least one grade >= 2 chunk, a `reference_answer` and `expected_key_points`;
* `answerable: false` needs an explicit `unanswerable_reason`, `question_type: "unanswerable"` and **no** grade >= 2 chunk;
* `relevant_chunk_ids` / `relevant_document_ids` must equal what the judgments imply;
* grades are in `{0,1,2,3}`; no chunk is judged twice; each chunk belongs to its stated document.

`verify_against_chunks()` additionally checks, against the canonical chunk file, that every judged chunk exists, belongs to the
stated paper and still has the text that was reviewed (SHA-256). The evaluation CLI refuses to run if this fails.

## Example (abridged)

```json
{"dataset_version": "1.0.0", "query_id": "q001", "question": "...", "category": "Large Language Models",
 "question_type": "conceptual", "difficulty": "medium", "answerable": true, "unanswerable_reason": null,
 "reference_answer": "...", "expected_key_points": ["...", "..."],
 "relevant_chunk_ids": ["2501.09223v4-c0407-60d92901"], "relevant_document_ids": ["2501.09223"],
 "relevance_judgments": [{"chunk_id": "2501.09223v4-c0407-60d92901", "document_id": "2501.09223", "chunk_index": 407,
   "grade": 3, "rationale": "...", "judgment_source": "pooled_review", "chunk_text_sha256": "..."}],
 "annotation": {"status": "ai_annotated_pending_human_review", "annotator": "Claude (AI assistant)",
                "human_reviewed": false, "judged_chunks": 11}}
```

## Citation review file (separate, optional)

Citation metrics need human verdicts that do not live in this dataset. `--mode citation` writes
`results/citation_review_template.jsonl`; a reviewer fills in `verdict` (`supported`, `partially_supported`, `unsupported`;
`null` = unreviewed) and the file is passed back with `--citation-reviews`. Rows are matched on
`(query_id, claim_key, citation_label)`; `claim_key` hashes the claim text, so a changed answer shows up as unreviewed.


## Phase 12 additions (dataset v2)

* New optional top-level fields on v2 lines: `dataset_version` (`"2.0.0"`) and `introduced_in` (`"phase_12"`). v1 lines keep
  `dataset_version "1.0.0"` and have no `introduced_in`. `annotation.proposal_id` links a new question to its entry in
  `proposals/question_proposals.jsonl`.
* New `judgment_source` value **`seed_chunk_review`**: the chunk the question was authored from. Allowed sources are now
  `keyword_scan_review`, `pooled_review`, `seed_chunk_review` and `human_review`. Only `human_review` is a human label; the
  dataset files contain none. Human grades are kept in `review/relevance_reviewed.csv` and overlaid at evaluation time, so the
  AI labels in the dataset are never overwritten.
* Pooled judgments on new questions can include chunks graded 0 or 1 beside the seeds; a question with unjudged pooled chunks
  (ranks 6-10) simply has no judgment for them. The rules above (relevant ids derived from grades, unanswerable questions have
  no grade >= 2 chunk, answerable ones have at least one) apply to v2 unchanged.
* The grade scale is identical: 0 not relevant, 1 partially relevant, 2 relevant, 3 highly relevant; relevant means >= 2.
