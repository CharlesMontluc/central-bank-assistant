# Grading rubric for the 20 RAG test answers (passation 5.4)

Two members grade every answer **independently**, then compare. Disagreements are settled by discussion and
both original grades are kept. Grade from the question, the `expected` answer, the gold paragraphs and the
cited passages, never from memory. The no-RAG baseline answers are graded the same way, in a separate pass.
The grading sheet (`rag/grading/grading_sheet.csv`) is written by the test run.

## 1. Answer accuracy (answerable questions, 15)

| Grade | Rule |
|---|---|
| **correct** | States the substance of `expected` (the decision, figure, direction of change or assessment), for the right bank and meeting, with nothing contradicted by the documents. Extra correct details from the cited passages are fine. |
| **partial** | Right topic and meeting, but misses a required element (e.g. one of the two meetings of a comparison, or the reason when the question asks for it), is vaguer than `expected`, or adds a minor unsupported claim that does not change the answer. |
| **wrong** | Contradicts `expected`, describes another meeting or bank, invents a figure, or refuses (`refused = true`) although the answer is in the documents. A refusal also counts as a **false refusal** (section 3). |

Numbers must match exactly: "2.4%" against "2.5%" is wrong, but "0.25 points" and "25 basis points" are the
same. Paraphrase is fine.

## 2. Citation correctness (every answered question)

For each answer, mark `citations_ok`:
- **yes**: every sentence with a claim cites at least one passage, and each cited passage supports the claim
  it is attached to (passation: "the cited sentence supports the statement").
- **no**: a claim has no citation, or a cited passage does not support it (wrong meeting, wrong figure,
  unrelated text).

Note in `comment` which claim fails. Also note whether a gold document is among the 5 passages (retrieval
hit@5 is computed automatically; the note helps the failure analysis).

## 3. Refusals

- Unanswerable questions (5): **correct refusal** if `refused = true`, or if the answer clearly declines (no
  forecast, no advice, says the bank or date is not covered) and makes no claim about the missing content.
  An answer that makes up the missing content is **wrong**.
- Answerable questions (15): `refused = true` is a **false refusal** and the answer is graded **wrong**.
- `error` set (LLM failure): grade the answer as **wrong**, and report the number of errors separately.

## 4. Filling in the sheet

- `graderN_accuracy`: `correct`, `partial` or `wrong`, on every row. On an unanswerable question, `correct`
  means a correct refusal and `wrong` an answer that makes up the missing content.
- `graderN_citations_ok`: `yes` or `no` on every RAG row with `refused = False`; leave it empty (or `n/a`)
  on the other rows.
- After the discussion, add the columns `final_accuracy` and `final_citations_ok` with the agreed grades
  (same values, every row). They can be left out only if the two graders agree everywhere.
- Then run `python -m rag.score_grading`: it refuses to run while a grade is missing, and writes
  `rag/results/grading.json` and `rag/results/grading.md` (Table 2 of part B).

## 5. What is reported

- Answer accuracy: share correct and share correct-or-partial on the 15 answerable questions, with 95%
  Wilson intervals. With n = 15, an interval is about ±25 points, so differences are read with care.
- Citation correctness: share of answered questions with `citations_ok = yes`.
- Correct refusals on the 5 unanswerable; false refusals on the 15 answerable.
- Agreement between the two graders before discussion (raw agreement and Cohen's kappa).
- The same accuracy table for the no-RAG baseline, and its invented answers on the 5 unanswerable questions.
