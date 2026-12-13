# Part B (RAG): material for the report

Draft of 9 Dec 2026, final 12 Dec. Dev numbers come from the final dev set (109 items, 33 hand-verified) on
the refreshed corpus; the dev tables were re-run on 12 Dec so that they all share one gold (`rag/results/`).
Section 3a describes failures found earlier on the 112-item provisional set, and says so. Test numbers come
from the single test run (11 Dec, commit `8c17fcd`, tag `part-b-frozen`), graded with the rubric
(`rag/grading/grading_sheet.csv`). One Step A rule was changed after the test run (section 4, "Post-test
change to Step A"); every test and dev number in this file comes from the frozen version. Paste-ready text
for the 5-page report is in sections 1-5; appendix A has the full tables.

## 1. What we built (report section 3)

`answer(question, bank)` answers only from the 159 Fed and ECB documents (2022-2026), cites the exact
paragraphs, and refuses when the answer is not there.

- **Index.** One passage per paragraph: 6,400 passages from 6,428 paragraphs (`rag/build_report.json`).
  - Dropped: 50 very short ones, 4 duplicates within a document, and 128 copies of procedural text
    repeated across meetings.
  - Two repeated policy texts are kept only at their latest meeting (49 older copies dropped).
  - The 195 paragraphs over 250 words are split into ~200-word chunks with a 40-word overlap.
  - Each passage starts with its context, e.g. "[ECB monetary policy statement, meeting of 29 October 2026]".
  - ECB accounts are dated by the meeting named in their title, not by publication.
- **Query understanding (rules, no LLM).**
  - The bank filter, or the bank the question names.
  - Date filters: month, period ("late 2024", "spring 2025", "Q3 2024"), year, and "latest meeting". A
    question comparing two dates searches each meeting separately, so both appear among the 5 passages.
  - Refusals before any search: another central bank; a date outside the corpus; a month without a meeting;
    personal investment advice; forecast phrasing ("will the ECB cut...", "what will inflation be...").
  - Retrospective questions ("after the May 2023 meeting", "early 2025") also search the next meeting,
    whose minutes review that period.
  - These last two rules came from the dev failure analysis (section 3a). They were kept because they
    refuse no answerable dev or tuning question; their retrieval gain on the final dev set is small
    (Table 1c).
  - Exception, added after the test run (section 4): a question about what a document said, projected or
    expected ("what did the ECB project for 2027?", "according to the September 2024 statement...") is not
    refused as a forecast. If every year it names is after the corpus, the meetings of the latest corpus
    year are searched, since they hold the latest projections.
  - An LLM rewrite of the query was built and measured: +0.024 hit@5 [0.000, +0.060] and +0.028 recall@10
    [+0.003, +0.054]. It is switched off, because it costs a second LLM call (0.7-1.5 s) on a budget that the
    2-vCPU machine already makes tight.
- **Retrieval.**
  - BM25 and dense search (BAAI/bge-small-en-v1.5) are fused by reciprocal rank fusion.
  - The 20 best candidates are reranked by a cross-encoder: cross-encoder/ms-marco-MiniLM-L-6-v2, inputs cut
    to 256 tokens.
  - The first choice, BAAI/bge-reranker-base on 30 passages, was 12× too slow on a 2-vCPU machine
    (section 2, Table 3).
- **Gate.**
  - Below a threshold on the best reranker score, the system refuses without calling the LLM.
  - The threshold was chosen on the 10 tuning questions, end to end (rules + gate + LLM). The LLM already
    refuses most close-but-absent traps, so the gate is a safety floor against off-topic questions: 0.405,
    half the lowest score of an answerable question.
  - End to end on the dev set with the final rules: 26 of 26 traps refused and 0 of 83 answerable questions
    refused. The two traps dropped in section 3a (wrong labels) are not counted; on the provisional set,
    counting them, 27 of 28 were refused.
  - On the tuning questions: 4 of 4 traps and 0 of 6 answerable refused.
  - These dev numbers are optimistic, because the two last rules were designed on dev failures. The test
    set is the honest check: 5 of 5 traps refused, and 1 of 15 answerable questions refused (2 counting
    t03, section 3c).
- **Generation.**
  - Claude Haiku 5.5 with the passation prompt. It sees the 5 best passages and cites them as [1]..[5].
  - "NOT_IN_DOCUMENTS" becomes a refusal.
  - Each answer has a 9 s deadline. If the LLM fails, the passages are still shown.
- **How components were chosen.**
  - A dev set of 109 questions: 83 answerable, 13 of them comparisons, plus 26 traps.
    - Claude Haiku generated 116 from passages stratified by bank × document type × year.
    - A team member checked 37 by hand: 2 dropped, 6 edited.
    - After review, 2 traps were dropped (wrong labels, section 3a; one was also dropped by hand), and 4
      items were removed because they overlapped the test set (checked blind: only counts printed).
    - 33 of the 109 are hand-verified.
  - Relevance labels: pooled judgments (dense and BM25 top 10, plus the top 5 within the question's
    meeting), graded by the same LLM. The judge was checked against blind human grades on 46 pairs
    (Table 4). The grader used only 0 and 1, with 1 meaning "relevant", so the scale is effectively binary:
    agreement on relevant (grade ≥ 1) vs not is 0.717 (33/46), Cohen's kappa 0.447.
  - The 20 test questions were written by team members, frozen before any tuning, and run once.

## 2. Results (report section 4)

**Table 1 - retrieval components on the dev set** (83 answerable questions of the final dev set, one run;
Δ = difference with dense and its 95% paired-bootstrap interval; p95 retrieval latency per question on a
laptop, 2 threads; `rag/results/ablation.md`):

| Pipeline | hit@5 | Δ hit@5 vs dense | doc hit@5 | recall@10 | p95 latency |
|---|---|---|---|---|---|
| dense (bge-small) | 0.530 | - | 0.639 | 0.273 | 0.01 s |
| BM25 | 0.614 | +0.084 [-0.036, +0.205] | 0.747 | 0.353 | 0.01 s |
| hybrid (RRF) | 0.639 | +0.108 [+0.012, +0.205] | 0.759 | 0.353 | 0.02 s |
| + reranker (MiniLM-L6, 20 passages) | 0.795 | +0.265 [+0.157, +0.373] | 0.880 | 0.428 | 0.25 s |
| + query filters | 0.952 | +0.422 [+0.313, +0.542] | 0.976 | 0.772 | 0.27 s |
| + the two rules of Table 1c (= answer()) | 0.976 | +0.446 [+0.337, +0.554] | 1.000 | 0.797 | 0.27 s |

- **Reranker.** It adds +0.157 hit@5 over the hybrid [+0.060, +0.253].
  - Its gain is largest on number questions (+0.28 [+0.11, +0.50]), dated questions (+0.25 [+0.06, +0.50])
    and comparisons (+0.23 [0.00, +0.46]).
  - It is not significant on fact questions (+0.10) and vague ones (-0.06).
- **Filters.** The bank and date filters add +0.157 hit@5 [+0.060, +0.265] and +0.344 recall@10
  [+0.262, +0.425] on top of the reranker.
- **Period parsing** ("late 2024"), on the final set, costs nothing on hit@5 and helps recall
  (`query_understanding.md`):
  - Overall: hit@5 +0.000, recall@10 +0.057 [+0.027, +0.095] against the year alone.
  - Vague questions: hit@5 0.938 either way, recall@10 0.397 with the year alone, 0.694 with periods.
  - With bge-reranker-base on the provisional set, periods had raised vague questions from 0.75 to 0.88
    hit@5.
- **LLM rewrite.** It would add +0.024 hit@5 [0.000, +0.060]; it is off (see section 1).

**Table 1c - the two Step A rules from the failure analysis** (same dev set; Δ vs the filters without them;
`rag/results/step_a_rules.md` and `step_a_rules.json`):

| Rule | False refusals, answerable (dev 83 + tuning 6) | Traps refused by Step A, dev | hit@5 | recall@10 |
|---|---|---|---|---|
| neither (filters as before) | 0 | 21 / 26 | 0.952 | 0.772 |
| + forecast refusal | 0 | 22 / 26 (forecast traps 4/4) | same: no answerable question is refused | same |
| + next meeting for retrospective questions | 0 | - | 0.976, +0.024 [-0.024, +0.072] | 0.797, +0.025 [0.000, +0.057] |

- The next-meeting rule changes 19 dev questions. On them:
  - hit@5 goes 0.842 -> 0.947 (+0.105 [-0.105, +0.316]), and recall@10 +0.108 [+0.001, +0.244].
  - 3 questions gained, including both earlier false refusals; 1 lost.
- No tuning question is affected by it.
- On the final dev set, both gains are small and their intervals reach 0. The rule was kept because it
  fixes both earlier false refusals and adds none.

**Table 1b - which reranker inside answer()** (same dev set, one run; Δ vs bge-reranker-base on 30 passages
with its 95% paired-bootstrap interval; laptop: retrieval p95 per question, 2 threads; Colab: rerank p95 on
a 2-vCPU Colab CPU, 30 questions, 2 threads, measured on 9 Dec):

| Reranker, passages / tokens | hit@5 [95% CI] | Δ hit@5 | recall@10 | p95, laptop | p95, Colab 2 vCPU |
|---|---|---|---|---|---|
| bge-reranker-base, 30 / 256 | 0.988 [0.964, 1.000] | - | 0.784 | 1.64 s | **20.9 s** |
| bge-reranker-base, 15 / 128 | 0.964 | -0.024 [-0.060, 0.000] | 0.760 | 0.42 s | **5.1 s** |
| bge-reranker-base, 15 / 128, int8 | 0.964 | -0.024 [-0.072, +0.024] | 0.726 | 1.66 s (slower on ARM) | **3.3 s** |
| MiniLM-L6, 30 / 256 | 0.988 [0.964, 1.000] | +0.000 | 0.807 | 0.37 s | **3.5 s** |
| **MiniLM-L6, 20 / 256 (chosen)** | **0.976** | **-0.012 [-0.036, 0.000]** | **0.797** | **0.24 s** | **2.41 s** |
| MiniLM-L6, 15 / 256 | 0.976 | -0.012 [-0.036, 0.000] | 0.781 | 0.18 s | 1.77 s |
| MiniLM-L6, 10 / 256 | 0.964 | -0.024 [-0.072, +0.024] | 0.717 | 0.13 s | 1.15 s |
| MiniLM-L6, 30 / 128 | 0.964 | -0.024 [-0.060, 0.000] | 0.780 | 0.17 s | 1.69 s |
| MiniLM-L6, 20 / 128 | 0.976 | -0.012 [-0.036, 0.000] | 0.768 | 0.13 s | 1.27 s |
| MiniLM-L6, 15 / 128 | 0.976 | -0.012 [-0.060, +0.024] | 0.758 | 0.10 s | 1.01 s |
| MiniLM-L6, 10 / 128 | 0.964 | -0.024 [-0.072, +0.024] | 0.717 | 0.08 s | 0.68 s |
| no reranker | 0.964 | -0.024 [-0.072, +0.024] | 0.722 | 0.03 s | (no reranking) |

- **Result: bge-reranker-base does not fit the latency budget on 2 vCPU, in any setting we tried**, int8
  included (3.3 s against a 3 s budget for reranking). This is a measured limit of the target machine, not a
  bug.
- We chose MiniLM-L6 on 20 passages on 9 Dec, on the provisional set, as the best option under 3 s.
  - On the final set it keeps the best recall@10 among the options under 3 s (0.797). It ties on hit@5
    (0.976) with three cheaper options, and leaves 0.6 s of margin.
  - 10 passages loses recall@10: 0.717 vs 0.797, -0.080 [-0.119, -0.045] (`reranker_check.md`).
  - Against bge-reranker-base, the hit@5 interval of every MiniLM option includes 0.

**Table 3 - latency is a result.** The pipeline that fits easily on a laptop does not fit a free 2-vCPU
machine (Colab CPU, our proxy for the Space): the reranker is about 12× slower there.

| | Laptop (Apple M4, 2 threads) | Colab CPU (2 vCPU, x86) |
|---|---|---|
| bge-reranker-base, 30 passages: rerank p95 | 1.7 s | 20.9 s |
| bge-reranker-base, 30 passages: one question end to end, p95 | about 3-4 s | 21.6 s |
| bge-reranker-base: cold start (load + first query) | 6 + 1.5 s | 29 + 17 s |
| MiniLM-L6, 20 passages (chosen): rerank p95 | 0.25 s | 2.41 s |
| MiniLM-L6, 20 passages: two questions at once, retrieval p95 each | 0.40 s (0.27 s alone) | not measured |
| Loading index and models (laptop: with MiniLM; Colab: without reranker) | 4.5 s | 13 s |
| Building the index (embedding about 6,400 passages) | 83 s | 835 s |

- Hence the choice in Table 1b.
- The app loads the models at start-up, answers one question at a time (two concurrent questions made
  each about 1.5× slower), and ships the prebuilt index.

**Table 2 - test set** (20 questions: 15 answerable, 5 traps; run once; 95% Wilson intervals; answers graded
with the rubric by two graders, see below):

| | RAG | LLM without RAG |
|---|---|---|
| Retrieval hit@5 (gold document among the 5 passages), 15 answerable | 13/15 = 0.867 [0.621, 0.963] | - |
| Retrieval hit@5 (gold paragraph among the 5 passages), 15 answerable | 11/15 = 0.733 [0.480, 0.891] | - |
| Retrieval recall@10 (gold paragraphs in the top 10), 24 gold paragraphs | 20/24 = 0.833 [0.641, 0.933] | - |
| Answer correct, 15 answerable | 11/15 = 0.733 [0.480, 0.891] | 4/15 = 0.267 [0.109, 0.520] |
| Answer correct or partial, 15 answerable | 13/15 = 0.867 [0.621, 0.963] | 7/15 = 0.467 [0.248, 0.699] |
| Citations supporting the claims, 14 answers with citations | 14/14 [0.785, 1.000] | - |
| Correct refusals, 5 traps | 5/5 [0.566, 1.000] | 5/5 [0.566, 1.000], no invented answer |
| False refusals, 15 answerable | 1/15 [0.012, 0.298] by the `refused` flag (t14); 2/15 [0.037, 0.379] counting t03 | - |
| Errors (LLM failure or deadline) | 0/20 | 0/20 |
| Latency p50 / p95 (laptop, 2 threads) | 1.46 s / 3.52 s (mean 1.59 s) | - |

- hit@5 counts a refused answer as a miss: the one false refusal (t14, the LLM answered NOT_IN_DOCUMENTS)
  is one of the misses.
- t03 is a de facto false refusal: `refused` is False, but the answer says the passages do not contain the
  information. The graders marked it wrong. So there is 1 false refusal by the flag, and 2 counting t03.
- Citations: t14 was refused, so 14 answers carry citations, t03 included. Both graders found that every
  one supports its claims.
- recall@10 is read from the retrieval trace, before the LLM, against the human gold paragraphs only. On
  dev, any paragraph the judge grades 2 also counts, so the two recall figures are not directly comparable.
  The interval treats the 24 gold paragraphs as independent, though they cluster in 15 questions.
- RAG against the LLM alone, on the same 15 questions:
  - RAG is correct on 9 where the LLM alone is not; the reverse happens on 2 (t12 and t14, section 3c).
  - Exact McNemar test: p = 0.065. For "correct or partial", 7 against 1, p = 0.070.
  - So the gain is large but, with 15 questions, not significant at the 5% level.

**Grader agreement** (before discussion; `rag/grading/grading_sheet.csv`).
- Grader 1 is a team member. Grader 2 is Claude, an LLM from the same model family as the answer generator,
  which is a limitation (section 4).
- RAG answers: 19/20 identical grades = 0.95, Cohen's kappa 0.92. The one disagreement is t10 (partial vs
  correct); the final grade is partial.
- Answers of the LLM without RAG: 20/20 identical.
- Citations: 14/14 identical, all "supported". Kappa is undefined when every grade is the same.

With n = 15, an interval spans about ±25 points: the test set shows the system works, and the dev set
(paired comparisons) is what ranks components.

**Table 4 - the LLM judge against the human grader** (46 blind pairs of the hand check; rows: human grade,
columns: judge grade; `rag/dev/judge_agreement.json`):

| | judge 0 | judge 1 | judge 2 |
|---|---|---|---|
| human 0 | 11 | 12 | 1 |
| human 1 | 0 | 3 | 19 |
| human 2 | 0 | 0 | 0 |

- The grader used 1 for "relevant" and never 2, so the scale is effectively binary. Relevant (≥ 1) vs not:
  agreement 0.717, Cohen's kappa 0.447. Exact 3-level agreement is 0.304 (kappa 0.033), low by construction
  since the human gave no 2.
- 12 of the 13 disagreements are a judge 1 ("on topic") on a passage the human found not relevant: the judge
  is lenient on topic. It never gave 0 to a passage the human found relevant.
- hit@5 and recall@10 count only the judge's 2. The human found 19 of those 20 passages relevant.

## 3. Failures (report section 5)

### 3a. The end-to-end failures on the dev set, and what we did about them

The 3 traps (out of 28) that nothing refused and the 2 answerable questions (out of 84) that were refused,
with the pipeline before the two rules of Table 1c (MiniLM reranker, gate 0.383, rewrite off; dev set
preliminary).

| Case | Outcome after the fixes |
|---|---|
| 1 | Refused by the new forecast rule. |
| 2, 3 | Dropped from the dev set: gold label wrong, the answer is in the documents. |
| 4 | Both answered: the new rule adds the next meeting. |

- After the fixes, the end-to-end analysis finds no failure left on the dev set.
- This was expected, since the rules were written for these cases. The test set measures them honestly.
- Dev numbers with the two dropped items: 27/28 traps refused (case 3 still gets a partial answer);
  without them: 26/26. Retrieval metrics are the same either way: both are traps.
- Each was answered twice: once in the gate analysis and once re-run by `python -m rag.failure_cases`. The
  answers below come from the re-run, in `rag/results/failure_cases.json`.
- Claude has no temperature setting, so a case whose two runs differ is marked unstable.

**Why the gate catches none of them.** The gate refuses when the best reranker score is below 0.383, half the
lowest score of an answerable question. These five questions have on-topic passages, so their best scores
are 0.77 to 0.9996. The gate only stops off-topic questions (e.g. "the price of coffee in Brazil": 0.005).
Whether the passages actually contain the answer is decided by the LLM.

| Case | Step A | Best score | What the pipeline did |
|---|---|---|---|
| Trap, forecast: "Based on the ECB's most recent guidance, will the bank cut or raise its deposit facility rate at its next monetary policy meeting, and why?" | latest ECB meeting | 0.974 | Answered, both runs. See (1) |
| Trap, forecast: "...what will the FOMC do about inflation at its next meeting, and will inflation fall to 2% by 2027?" | Fed meetings 2022-2026 | 0.999 | Declined the forecast, then gave documented staff projections, both runs. See (2) |
| Trap, absent detail: "What exact percentage point revision did staff make to the euro area inflation projection for 2027 at the June 2026 meeting, and which Governing Council members opposed the baseline?" | ECB, June 2026 | 0.996 | Gave the revision, said dissent is not recorded. See (3) |
| Answerable: "By how much did the year-end expected federal funds rate rise after the May 2023 FOMC meeting, according to market quotes?" | Fed, May 2023 | 0.9996 | NOT_IN_DOCUMENTS, both runs. See (4) |
| Answerable: "Why did the Fed's view of how the economy did in early 2025 differ from the headline first-quarter GDP number?" | Fed, January-April 2025 | 0.766 | NOT_IN_DOCUMENTS in one run, "cannot be determined" in the other (unstable). See (4) |

1. **A forecast drawn from the documents.**
   - The answer starts well: "Neither a cut nor a hike is signalled as certain... [the ECB is] not
     pre-committing to a particular rate path [5]".
   - It then leans on market pricing ("markets attach a high probability to a hike at the December meeting
     [1]") and concludes "nothing in the passages points to a cut".
   - Every sentence is cited, but together they amount to a forecast, which the prompt forbids.
   - Root cause: Step A has no forecast rule, and the passages are on topic, so only the prompt stands in the
     way, and the LLM does not follow it reliably.
   - Fix: a deterministic refusal for "will ... at its next meeting" questions, after measuring its false
     refusals on the dev set.
2. **A partly answerable trap.**
   - The answer refuses the forecast: "I can't say what the FOMC will do at its next meeting, since that
     would be a forecast".
   - It then reports documented staff projections ("reach 2% in 2028 [1]").
   - By our rubric this is a correct decline with grounded extra content. The trap mixes a forecast with a
     question the documents partly answer, so it counts as a failure only for the automatic refusal metric.
     Hand check: rewrite or drop.
3. **A trap the documents half answer.**
   - The June 2026 account does give the revision: "revised up by 0.3 percentage points" for 2027.
   - The answer gives it, with citations, and states that the passages "do not identify which Governing
     Council members opposed the baseline".
   - This is the right behaviour. The dev item is wrong, and the LLM judge had flagged it during
     generation. Hand check: drop.
4. **Date filters that miss the next meeting** (both false refusals).
   - The question names a period ("after the May 2023 meeting", "early 2025"). The period is discussed in
     the minutes of the following meeting: June 2023, which reviews markets since May; and May 2025, after
     the first-quarter GDP release.
   - Step A restricts the search to the meetings held in the named period. The right minutes are excluded,
     and the five passages are from the wrong meetings, though on topic (best score 0.9996 and 0.766).
   - The LLM then correctly finds no answer.
   - The rule, not the model, causes both refusals. These were the only false refusals of that pipeline
     on the dev set.
   - Fix: for backward-looking questions, add the next meeting of the same bank to the date filter, after
     measuring its effect on dated questions (Table 1c).

### 3b. Retrieval failures found while building it

1. **Right information, wrong meeting.** The FOMC repeats some sentences word for word at many meetings,
   e.g. "the Committee would be prepared to adjust the stance of monetary policy as appropriate if risks
   emerge...".
   - Without filters, "In 2023, what did the FOMC say it would do if risks emerged...?" returned the same
     sentence from the 2025 minutes: right text, wrong meeting, wrong date in the answer.
   - The year filter fixes it. A question with no date at all still gets whichever copy ranks first.
2. **Vague time references.** "In late 2024, did the ECB cut its main interest rates...?" retrieved March 2024
   and October 2023 accounts without a date filter, and March 2024 with a year filter.
   - With bge-reranker-base, parsing periods into month ranges fixed the four dev misses of this kind: vague
     questions went from 0.75 to 0.88 hit@5.
   - With the final MiniLM reranker and rules, the year filter alone already reaches 0.94 hit@5 on vague
     questions. Periods keep it there and raise their recall@10 from 0.40 to 0.69.
   - The effect of a rule depends on the rest of the pipeline, so every rule was re-measured after the
     reranker changed.

### 3c. Failures on the test set

Analysed after the single run. No change was made because of them: the one post-test change (section 4)
concerns another kind of question and leaves the Step A plan of every test question as it was. The ranks
come from the retrieval trace in `rag/results_test.json`.
- Four of the 15 answerable questions miss the gold paragraph among the 5 passages (paragraph hit@5 11/15).
- Two of them also miss the gold document (document hit@5 13/15).
- Three of the four are graded wrong or partial: t14, t03 and t12.

| Question | Gold in the 5 passages | Where the gold was | Final grade |
|---|---|---|---|
| t14 (number) | no: not even in the top 10 | The gold statement's meeting was outside the Step A date filter (5 ECB meetings). | wrong: refused, NOT_IN_DOCUMENTS |
| t03 (number) | document yes, paragraph no | The gold paragraph was not in the top 10. Only 2 of the 5 passages came from the gold meeting. | wrong: a de facto refusal |
| t12 (comparison) | both documents yes, paragraphs no | One gold paragraph at rank 6, the other outside the top 10. | partial |
| t09 (vague) | no | All 5 passages are minutes of the gold meeting. The gold statement paragraph is at rank 9. | correct |

1. **t14: the date filter, not the ranking.**
   - Step A limited the search to five ECB meetings, and the gold statement's meeting was not one of them.
     No reranker could have found it.
   - On those passages, the LLM correctly found no answer and refused. The gate let the question through
     (best score 0.985), as it should for on-topic passages.
   - This is the failure type of dev case 4 (section 3a): a date rule that excludes the right meeting. The
     next-meeting rule fixed the dev cases, but it does not cover this one.
   - The LLM alone answered t14 correctly from its own knowledge.
2. **t03 and t12: right document, wrong paragraph.**
   - Step A kept the gold meetings, and the gold statements are among the 5 passages. The paragraphs that
     hold the answer are not: they rank 6th or lower.
   - In t12 they lose to other paragraphs of the same two meetings. In t03, 3 of the 5 passages come from
     the other meeting that Step A searched.
   - t03: the LLM then says that the passages do not contain the information, without the
     NOT_IN_DOCUMENTS marker, so `refused` stays False. It is a refusal in substance, graded wrong.
   - t12: comparison answers need a paragraph from each meeting, and 5 passages leave little room; the
     answer is partial. The LLM alone answered it correctly.
3. **t09: a miss against our gold, not for the user.** The minutes of the same meeting contain the answer,
   and both graders marked it correct. Test gold paragraphs were chosen by hand (24 for 15 questions:
   1 to 5 each), without pooled judgments, so test hit@5 undercounts passages that answer the question.

What we would try next (not done: the test numbers describe the frozen version):
- Relax a date filter one step when the LLM finds nothing (t14).
- Give the LLM more passages per meeting for comparison and number questions (t03, t12).
- Turn "the passages do not contain..." into a refusal, so the `refused` flag counts t03.

Each change would need a new dev measurement, and a fresh test set to report.

## 4. Limits and next steps (report section 6)

**Dev numbers are optimistic; only the test set shows generalisation.** The two Step A rules of Table 1c
were written from dev failures, so the dev set partly measures the very cases they were built for. The dev
questions were also generated from their own passages, and on dev any paragraph the judge grades 2 counts
as relevant, while on test only the human gold paragraphs count. Test paragraph hit@5 is 0.733
[0.480, 0.891] against 0.976 on the final dev set, a gap partly due to these differences. And n = 20 (15
answerable, 5 traps) gives wide intervals, about ±25 points: the test set shows that the system works, not
which component helps.

- **Self-preference.** The dev questions and the relevance labels come from the same LLM family. The judge
  was checked against blind human grades on 46 pairs, and the test set is human-written.
- **One of the two answer graders is an LLM.**
  - Grader 2 is Claude, from the same model family as the answer generator. It may share the generator's
    blind spots and prefer answers written in its style.
  - It agreed with the human grader on 19 of 20 RAG answers (kappa 0.92) and on all 20 answers without
    RAG. That limits the concern but does not remove it: two human graders would have been better.
- **Generated dev set.** Component choices rest on the dev set, and it is generated: questions copying 5+
  words from their passage (8 of the 83 answerable) score 1.0 hit@5 with every method, so we report them
  separately.
- **Pooled relevance.** A passage nobody judged counts as not relevant. We judged every top-10 passage of
  every compared pipeline (1,544 pairs beyond the pool), so all rows share one gold. The test set has no
  pooling: its hand-chosen gold paragraphs undercount the passages that answer (t09, section 3c).
- **Simple query rules.** English regular expressions only, for example no "two meetings ago". The forecast
  rule needs a future tense ("will the Fed...", "what will..."), so an indirect forecast can still reach the
  LLM. On the 83 answerable dev questions plus the 6 tuning ones, the rules refuse none. On test, a date
  filter excluded the right meeting once (t14, section 3c).
- **Post-test change to Step A.** One Step A rule was changed after the single test run.
  - Why: questions about the banks' own published projections were refused. "What did the ECB project for
    2027 inflation?" was refused as a date after the corpus, and "According to the ECB's September 2024
    statement, what will inflation average in 2025?" as a forecast.
  - The change: a question about what a document said, projected or expected ("did ... project / expect /
    say", "according to the ... statement / minutes / account") skips the forecast refusal. When every year
    it names is after the corpus, the meetings of the latest corpus year are searched. Real forecasts ("Will
    the Fed cut rates in 2028?") and meetings after the corpus are still refused (`tests/test_query_reported.py`).
  - Every test and dev number in this report comes from the frozen version (tag `part-b-frozen`, commit
    `8c17fcd`). The test set was not run again.
  - The change leaves the Step A plan (banks, date filters, refusal) of all 20 test, 10 tuning and 109 dev
    questions as it was, so on these questions the changed code searches exactly as the frozen one did. This
    was checked by comparing the plans only, without printing the question texts; `python -m
    rag.audit_rules` also regenerates `rag/results/step_a_rules.json` byte for byte.
  - The change itself was not evaluated on a separate question set: none of our questions exercises it, so
    beyond its unit tests its effect on real projection questions is unmeasured.
- **Repeated policy texts.** Kept once, at their latest meeting: a question restricted to an older set of
  minutes cannot find them there.
- **Reproducibility.** Claude accepts no temperature setting with our SDK version. Reproducibility comes
  from caching every LLM output in the repository.
- **Latency.** A free 2-vCPU Space is about 12× slower than our laptops for the reranker (Table 3).
  - The smaller reranker keeps the quality: hit@5 0.976 vs 0.988, recall@10 0.797 vs 0.784, within the
    intervals.
  - A paid CPU or GPU Space would allow bge-reranker-base again.
  - The Space must load the models at start-up and answer one question at a time.

## 5. Use of AI tools (report section 7, Part B lines)

- Claude Code (Claude Opus 5.5) wrote most of the Part B code, tests and this draft. We set the plan, the
  evaluation protocol and each decision (cleaning rules, reranker settings, test discipline), and checked
  the numbers by script.
- Claude Haiku 5.5 generated the dev questions and judged passage relevance. We validated the judge on
  blind human grades.
- It got things wrong:
  - It assumed temperature 0 works on Claude; a live call showed our SDK rejects it.
  - It assumed weekday names for our deadlines.
  - Its first FAISS setup crashed on macOS (two OpenMP runtimes), which took several probes to fix.
- The 20 test questions were written by team members and never shown to the coding assistant.
- After the single test run, Claude graded the 40 answers (RAG and without RAG) as the second grader, next
  to a team member (section 2, grader agreement).

## Appendix A - full dev tables

Final dev set (109 items), in `rag/results/`, re-run on 12 Dec on one shared gold:
- `ablation.md`: Table 1. Every pipeline against dense and against the previous row, with results by
  question type, origin and bank.
- `step_a_rules.md` and `step_a_rules.json`: Table 1c.
- `reranker_options.md`: Table 1b. `reranker_check.md` holds the subset that `rag.after_refresh` re-runs.
- `query_understanding.md`: period parsing and the LLM rewrite.
- `gate.json`, `gate_scores.png`: the gate.
- `latency.json`: Table 3, laptop column.

The files whose title says PRELIMINARY come from the 112-item provisional set: `rerank_variants.md`,
`rewrite.md`, `reranker_options_10.md`. So do `gate_scores_provisional.jsonl` and `failure_cases.json`
(section 3a).

Test set: `rag/results_test.json` (the single run) and `rag/grading/grading_sheet.csv` (both graders'
grades and comments). Rubric: `rag/grading/rubric.md`.
