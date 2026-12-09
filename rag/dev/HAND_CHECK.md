# Dev-set hand check

Two independent files in this folder; two people can each take one. Open them in Excel, Numbers or
LibreOffice (UTF-8), fill only the empty columns, do not reorder or delete rows, and save as CSV under the
same name.

## 1. `hand_check_questions.csv`: 37 questions, about 40 min

Each row is a generated question with the answer the generator expected and the source passage(s) it was
written from. `why` is `sample` (a stratified quarter of the 116 items) or `flagged` (the LLM judge disagreed
with the generator; see `flags`). For unanswerable items, `trap` says why the assistant must refuse.

Fill `decision`:
- `keep`: clear, something a real user could ask, and answered by the source passage(s). For an
  unanswerable row: really not answerable from Fed/ECB documents, for the reason in `trap`.
- `edit`: good idea, wrong wording. Write the new question in `edited_question` (still answered by the
  same passage).
- `drop`: ambiguous, wrong, trivial, or the expected answer is not in the source. For a comparison, also
  when the two passages do not talk about the same thing.

`comment` is optional (one line). Do not polish style.

## 2. `hand_check_relevance.csv`: 46 (question, passage) pairs, about 45 min

This checks the LLM judge, so its grades are hidden. Please do not look them up in `items.jsonl` before you
finish. Fill `relevant`:
- `2`: the passage contains the answer, or the part of it about one of the two meetings being compared.
  If the question names a meeting, month or year, the passage must come from it (see `document`).
- `1`: on the question's topic, but it does not answer it.
- `0`: not about the question's topic.

If you hesitate between two grades, take the lower one and add a `comment`.

When both files are saved, tell me. I merge them into `rag/dev_questions.jsonl` (reviewed items become
`hand_verified`) and report the judge's agreement with you.
