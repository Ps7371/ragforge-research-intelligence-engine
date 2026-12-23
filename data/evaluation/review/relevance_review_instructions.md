# Human relevance review: instructions

**Status: no human review has been done.** Every grade currently in the dataset was assigned by an AI assistant (Claude) and
is a hypothesis, not ground truth. This queue exists so a person can grade the same (question, passage) pairs independently.

## What you are grading

Each row of `relevance_review_queue.csv` is one **question** and one **passage** (a chunk of a paper). Decide how useful the
passage is for answering the question **using only the passage text**. Judge the passage, not the paper it comes from.

| Grade | Meaning | Test |
|---|---|---|
| **3** | Highly relevant | The passage answers the question, or the key facts of a good answer are in it. |
| **2** | Relevant | The passage contains a substantial part of the answer but needs other passages to be complete. |
| **1** | Partially relevant | On topic and related, but does not itself provide the answer (background, a neighbouring detail, same method but a different aspect). |
| **0** | Not relevant | Does not help answer the question (including bibliography/reference lists, wrong topic, or only a shared keyword). |

For binary metrics a passage counts as relevant at **grade 2 or 3**. Grades 2 and 3 therefore change results; the 0/1 line
matters less than the 1/2 line, so spend your care there.

## Rules

- Do not use outside knowledge. If the answer is true in the world but is not in the passage, the passage is not relevant.
- Grade each row on its own. The same passage can be a 3 for one question and a 0 for another.
- **The AI grade and its rationale are shown for reference only.** Form your own judgment first and look at the AI grade
  afterwards; disagreeing with it is expected and useful. Do not just copy it.
- The AI grade column may be **blank**: that passage was retrieved by a system but never judged. Grade it normally.
- Questions with `question_type = unanswerable` are meant to have **no**
  passage that answers them. If you find a passage graded 2 or 3 for such a question, the question is not unanswerable:
  add a note, it will be re-reviewed. That outcome is a finding, not a mistake.
- If you cannot decide, set `review_status` to `unsure` and explain in `notes`; leave `human_grade` blank or give your best grade.

## How to record a review

1. Open `relevance_review_queue.csv` in a spreadsheet (UTF-8). Do not sort away or delete rows; do not edit any column other
   than `human_grade`, `review_status` and `notes`.
2. Enter `human_grade` as a whole number 0, 1, 2 or 3 and set `review_status` to `reviewed` (other values: `pending`,
   `skipped`, `unsure`). Anything else, such as 2.5, 4 or "high", is rejected.
3. Save, then record the review in the ledger, with your name and the date:

   ```
   uv run python -m src.evaluation.review sync --reviewer "<your name>" --reviewed-at 2026-01-31
   ```

   This validates every row and appends the reviewed ones to `relevance_reviewed.csv`. The ledger is the only file the
   evaluation reads for human labels. A row is counted as human-reviewed only if the ledger has it with a reviewer's name.
4. `uv run python -m src.evaluation.review progress` rewrites `review_progress.json` (totals, pending, grade changes and AI/human
   agreement). Review can stop and resume at any time; already-reviewed rows are never overwritten or lost when the queue is
   regenerated.

## Order of work

`tier` and `required` tell you what to do first:

- **T1** passages that some retrieval configuration ranked in its top 5: these decide the headline metrics. Do these first.
- **T2** passages ranked 6-10.
- **T3** passages that were judged earlier but were not retrieved in the top 10.
- `required = yes` rows (T1, T2, and any passage with an AI grade of 1 or more) decide every top-10 metric. A question counts as
  **fully human-reviewed** when all its required rows are reviewed; only such questions enter the human-label metrics.
  Partially reviewed questions are counted and reported but not used for headline numbers.

Rows of one question are in shuffled order and do not show which retrieval system returned which passage, so that the
order cannot bias your grade.

## Re-running the evaluation

After reviewing, `uv run python -m src.evaluation.run_phase12 analyze` re-computes every table with the human labels and
reports, with exact counts, which numbers rest on human grades and which still rest on AI grades.
