# Relevance review - development set v3 (Phase 13)

You are grading whether a text passage (a "chunk") from a research paper helps answer a question. Your grades become the
**human labels** used to check and correct the AI labels. Nothing here is pre-filled with a human grade: until you grade an item, it
is counted as AI-labelled only, and no report may call it "human validated".

## What to open

* `review_page.html` - double-click it. It works offline, in any modern browser, and keeps your progress in the browser
  (you can close the tab and come back). Use **Export CSV** regularly and keep the exported file: that file is your backup and the
  thing you hand back.
* `relevance_review_queue.csv` - the same items as a spreadsheet (read-only reference; the page is the intended tool).

## The grades

| Grade | Meaning |
|---|---|
| **0** | Not relevant: nothing useful for answering this question (different topic, or only shares a word). |
| **1** | Related: mentions the topic or gives background, but does not answer the question. |
| **2** | Relevant: contains part of the answer or most of it; a reader could use it to answer. |
| **3** | Highly relevant: answers the question (or holds the essential fact/number/formula needed). |

Grade the passage against **the question**, not against how good the passage is. Relevant means grade 2 or 3 (that is the threshold the
evaluation uses). For multi-part and comparison questions, a passage holding one needed part is a 2; a passage holding all of it is a 3.

Questions labelled **unanswerable** are believed NOT to be answerable from the corpus. Grade 2 or 3 only if a passage genuinely answers
them - if you find one, that is important: it means the question is not truly unanswerable (use the notes box to say so).

Use **Unsure** when you cannot decide (truncated text, garbled formula, ambiguous question). Unsure items go to the adjudication
queue. Use **Skip** to come back later. Do not guess just to finish.

## Grade first, then compare

The page hides the AI grade and the retrieval information (which search system found the passage, at which rank) so they do not
anchor you. Tick "show AI grade and retrieval info" only after you have formed your own judgement - for example when you want to
understand a disagreement. Your grade is what you recorded, not what was shown.

## Order of work (you do not have to finish everything)

The queue is sorted so the most informative items come first. Filter "to do - first pass (priority)" shows the items with a priority
score of at least 7: pooled top-5 candidates that are also reranker changes, unanswerable questions, system disagreements,
formula-heavy passages or multi-passage questions. `queue_summary.json` lists the item counts and a rough time estimate
(about 25 seconds per item). Partial review is fine and is counted exactly as far as it goes. A query is reported as "fully
human-reviewed" only when all of its required items are reviewed.

Priority reasons (shown in the optional info line): `pooled_top5`, `reranker_top5_change`, `unanswerable_question`,
`system_disagreement`, `formula_heavy_chunk`, `multi_passage_question`.

## Handing your work back

1. In the page, type your **reviewer name** and press **Export CSV** (the file is named `review_export_<package>_<date>.csv`).
2. Import it into the ledger (repeatable, safe to run again after a longer session; the file may be cumulative):

```
uv run python -m src.evaluation.run_phase13 review-import --package dev --file <path-to-export.csv>
uv run python -m src.evaluation.run_phase13 adjudicate --package dev
uv run python -m src.evaluation.run_phase13 progress --package dev
```

The import rejects unknown items, grades outside 0-3, a "reviewed" row without a reviewer name, duplicate rows and any change to
an item already in the ledger (unless you pass `--allow-revision`, which is recorded in `review_revisions.jsonl`). It never edits the
dataset files and never copies an AI grade into a human grade.

To continue on another day or computer: open the page again (same browser) or click **Load saved export…** and select your last export.

## Adjudication

`adjudication_queue.csv` lists items where your grade and the AI grade differ by 2 or more, where one says relevant (2-3) and the other
not (0-1), or that you marked Unsure. A second reviewer (or you, after a break) fills `adjudicated_grade`, `adjudicator` and
`adjudication_notes`. An adjudicated grade supersedes the first grade for evaluation; the AI grade and the first human grade stay in
the files.

## Files

| File | Role |
|---|---|
| `relevance_review_queue.csv` | items with priority, AI grade (reference only) and your fields |
| `review_page.html` | the offline review page |
| `relevance_reviewed.csv` | the ledger of human reviews (starts empty; written only by the import) |
| `adjudication_queue.csv` | disagreements and unsure items |
| `review_progress.json` | counts recomputed from the files above |
| `queue_summary.json` | queue size, priority counts, time estimates |

The Phase 12 review files in the parent folder are kept for the record; review this v3 package instead (it contains every Phase 12
item plus the new Phase 13 development questions).
