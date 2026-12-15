---
title: Central Bank Communications Assistant
emoji: 🏦
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: 6.33.0
app_file: app.py
pinned: false
---

# Central Bank Communications Assistant

**Live demo:** https://huggingface.co/spaces/lucasmd9/central-bank-assistant

Ask a question about Federal Reserve or ECB monetary policy and get a short answer drawn only from 159
official documents: FOMC statements and minutes, ECB monetary policy statements and accounts, from the ECB
meeting of 16 December 2021 to the Fed meeting of 9 December 2026. The answer cites the bank, meeting and
paragraph it used, and the assistant refuses when the answer is not in the documents, when another central bank or a date after the corpus is asked
about, or when a forecast or investment advice is asked for. Each cited sentence is tagged hawkish, neutral
or dovish by a roberta-base model fine-tuned on human-labelled central bank sentences.

Group project, Business Data Science (AIDAMS).
Team: Lucas Magret Delord, Erdem Sanver, Charles Montluc, Adrien Labergere.

## Reproduce

One command per step, in order, from the repository root, after `pip install -r requirements.txt`.
Every output below is committed, so each step can be checked or skipped.

| Step | Command | Output |
|---|---|---|
| 1. Corpus | `python scripts/collect.py` | `data/documents.jsonl`, `data/sentences.csv` (about 15 min, one request per second) |
| | `python scripts/check_corpus.py` | printed checks: documents per year, empty pages, broken characters |
| 2. Human labels | `python scripts/load_human_labels.py` | `data/human_test.csv`, `data/human_train.csv`, `data/sentences_train.csv` |
| 3. Classifier | `notebooks/train_classifier.ipynb` on Colab (T4 GPU, about 30 min) | fine-tuned models in `classifier/runs/*/model/` (not in git; model (b), the retained one, is pushed to the Hugging Face Hub and read through `CLASSIFIER_MODEL`) |
| | `python -m classifier.eval_clf` | `classifier/results_test.md`, `classifier/results_test.csv` |
| | `python -m classifier.tone_decisions` | `classifier/tone_decisions.{csv,md,png}` |
| 4. RAG | `python -m rag.build_index` | `rag/index.faiss`, `rag/passages.parquet`, `rag/build_report.json` |
| | `python -m rag.after_refresh --skip-test` | dev-set evaluation in `rag/results/` |
| | test run: **already done, do not re-run** | `rag/results_test.json`, `rag/grading/grading_sheet.csv` (tag `part-b-frozen`) |
| 5. Grading | `python -m rag.score_grading` | `rag/results/grading.{json,md}` (after two people fill the grading sheet) |
| 6. Demo | `python app.py` | Gradio app on http://127.0.0.1:7860 |

**Keys.** Copy `.env.example` to `.env` and fill it in. The demo and the RAG need only
`LLM_ANSWER_PROVIDER=anthropic` and `ANTHROPIC_API_KEY`. The classifier steps also use
`LLM_LABEL_PROVIDER` and `LLM_BASELINE_PROVIDER` (a different provider) with their keys. On the Space,
the same values are secrets, plus `LLM_LOG_DISABLED=1` and `CLASSIFIER_MODEL=<Hub id of model (b)>`.

**Which steps call an LLM, and their caches.** Every LLM output used for a reported number is saved in the
repository, so the tables can be rebuilt without an API key:
- LLM labels of the training sentences (`python -m classifier.llm_label`): `data/llm_labels.csv`;
- zero-shot baseline and labeller agreement: `classifier/llm_test_cache_*.csv`;
- RAG dev questions and relevance judgments: `rag/dev/`, `rag/cache/llm_cache.jsonl`;
- the RAG test answers: `rag/results_test.json`.

The demo calls the LLM live, for every question.

**The test results must not be regenerated.** The RAG test set was run once, on the frozen commit `8c17fcd`
(tag `part-b-frozen`). Do not run `python -m rag.eval_rag --test` again, and do not edit
`rag/results_test.json`. Changes made to the RAG after that run are measured on the dev and tuning sets and
listed in `report/part_b.md`.

**Tests.** `pytest -q` runs everything. Five tests download models from the Hugging Face Hub; they are
skipped when the Hub is unreachable, and `pytest -m "not network"` leaves them out.

**Data licences.** WCB (Shah et al., 2025): CC BY-NC-SA 4.0. Trillion Dollar Words (Shah, Paturi and
Chava, 2023): CC BY-NC 4.0. Both are used for non-commercial research only. Fed and ECB documents are
public publications of the Federal Reserve and the European Central Bank.

## What it does

1. **RAG**: ask a question about central bank statements and minutes, get a short answer that cites
   the bank, date and paragraph, or a refusal when the answer is not in the documents.
2. **Fine-tuning**: a small encoder model tags the tone of each cited sentence as hawkish, neutral or dovish.


## Data

- **Core:** Fed FOMC statements and minutes; ECB monetary policy statements and accounts, 2022-2026.
- **If time allows:** BoE Monetary Policy Summaries and minutes; BoJ statements and Summaries of Opinions (English).
- **Training labels:** sentences of our corpus labelled by an LLM with the annotation guide of Shah et al. (ACL 2023);
  for comparison, the human training sentences of WCB and TDW (3,237 sentences).
- **Human test set (1,050 sentences):** all classifier results are reported on it.
  - ECB: WCB validation + test splits, 300 sentences (125 from 2022 onwards).
  - Fed: WCB validation + test splits and the TDW test split, 750 sentences (42 from 2022 onwards).
  - Test sentences that appear in TDW train are removed, since FOMC-RoBERTa was trained on it.
  - Every test sentence is removed from the sentences the LLM labels, so nothing is trained on its own test data.
    Near-duplicates count too: WCB splits sentences on "i.e.", so a sentence of our corpus that contains a test
    sentence (or is contained in one) is also removed (189 sentences removed in total, 27,482 left).
- **Sources and licences:**
  - WCB: Shah et al. (2025), *Words That Unite The World: A Unified Framework for Deciphering Central Bank
    Communications Globally*, CC BY-NC-SA 4.0.
  - TDW: Shah, Paturi and Chava (ACL 2023), *Trillion Dollar Words: A New Financial Dataset, Task & Market
    Analysis*, CC BY-NC 4.0.
  - Fed and ECB documents: public publications of the Federal Reserve and the European Central Bank.

## Tone classifier (part C)

Hawkish / neutral / dovish tone of a sentence (handover, section 6). Inputs are lower-cased
everywhere. Every reported number comes from one evaluation pass on `data/human_test.csv`.

| model | what it is | where it runs |
|---|---|---|
| (a) `finetuned_llm` | roberta-base fine-tuned on 3,000 corpus sentences labelled by the LLM | GPU |
| (b) `finetuned_human` | roberta-base fine-tuned on the human labels (WCB + TDW train): **retained, demo model** | GPU |
| (c) `finetuned_both` | roberta-base fine-tuned on both | GPU |
| `base_probe` | base model: frozen roberta-base embeddings + logistic regression, same data as (a) | GPU |
| `zero_shot` | simple prompt with `LLM_BASELINE_PROVIDER` (not the labelling LLM) | API |
| `fomc_roberta` | FOMC-RoBERTa off the shelf (Shah et al., 2023), trained on Fed text only | GPU |
| `llm_labeller` | the labelling LLM itself on the test set: LLM / human agreement | API |

```bash
python -m classifier.llm_label            # 3,000 sentences -> data/llm_labels.csv (needs .env, resumable)
python -m classifier.check_leakage        # no human_test sentence in any training data
python -m classifier.baselines --check-fomc-mapping --system fomc_roberta base_probe zero_shot llm_labeller
python -m classifier.finetune --variant llm        # also: human, both
python -m classifier.eval_clf             # once, at the end -> classifier/results_test.md
python -m classifier.build_decisions      # data/decisions.csv from the statements
python -m classifier.tone_decisions       # statement tone vs decisions -> classifier/tone_decisions.png
```

The GPU steps are in `notebooks/train_classifier.ipynb` (free Colab T4, about 30 minutes).
Predictions of every model are saved in `classifier/predictions_test.csv` and the LLM answers in
`data/llm_labels.csv` and `classifier/llm_test_cache_*.csv`, so the tables can be rebuilt without
calling the API.

For the demo: `from classifier.predict import classify, document_tone`. The model comes from
`CLASSIFIER_MODEL` (Hub id or folder), else `classifier/model/`, else FOMC-RoBERTa off the shelf.

`data/decisions.csv` (bank, meeting_date, decision, change_bp) is parsed from the official statement
text of each meeting, with the decision sentence kept in the `evidence` column.

## Repository layout

```
data/          documents.jsonl, sentences.csv, human_test.csv, human_train.csv, sentences_train.csv
scripts/       download and cleaning scripts
rag/           chunking, embeddings, retrieval, cited answers, RAG evaluation
classifier/    LLM labelling, fine-tuning, classifier evaluation
notebooks/     Colab experiments
report/        final report (PDF)
app.py         Gradio app for the Hugging Face Space
```

## Part B: calling the RAG (`answer()`), for Parts C and D

**Setup.**
- `pip install -r requirements.txt`.
- `.env` (or the Space's *Settings → Secrets*) needs only `LLM_ANSWER_PROVIDER=anthropic` and
  `ANTHROPIC_API_KEY=...`. Part C's own roles (label, baseline) are not needed for `answer()`.
- **On the Space, also set `LLM_LOG_DISABLED=1`.** Otherwise every prompt and answer is appended to
  `logs/llm_calls.jsonl`, and the file grows with every question asked in the demo.
- Build the index once, and again after each corpus refresh: `python -m rag.build_index`. It takes about
  1.5 min on a laptop and writes `rag/index.faiss` and `rag/passages.parquet`. The two files go into git
  after the 10 Dec refresh, so the Space will not have to build them.

**Call.**
```python
from rag.rag import answer, warm_up

warm_up()        # once at app start: loads the index, the two models and the LLM SDK (~6 s), runs one search
result = answer("What did the ECB decide at its October 2026 meeting?", bank="ECB")   # bank: All | Fed | ECB
```
From the shell: `python -m rag.rag "What did the ECB decide in October 2026?" --bank ECB --debug`.

**Return value** (never raises):

| Field | Content |
|---|---|
| `answer` | English text; `[k]` refers to `citations[k-1]` |
| `refused` | `True` when the answer is not in the documents, the bank is not covered, the date is after the corpus, there was no meeting that month, or investment advice or a forecast is asked; `answer` then says why |
| `citations` | 5 passages, best first: `doc_id, bank ("fed"/"ecb"), doc_type, meeting_date ("YYYY-MM-DD", the meeting, also for ECB accounts), paragraph, text, url, score` (reranker score in [0, 1]). Empty when refused |
| `error` | `None`, or what failed (LLM quota, network, timeout). The 5 passages are still in `citations`: show them |

**Coverage line.** "Corpus: meetings up to ..." comes from the data, never hard-coded:
`from rag import corpus; corpus.corpus_coverage(d.meta for d in corpus.load_documents())`
returns `{"ecb": "2026-10-29", "fed": "2026-10-28"}` before the 10 Dec refresh.

**Latency, and two rules for the app.** A free 2-vCPU machine (Colab CPU, our proxy for the Space) is about 12×
slower than a laptop for the reranker.
- With the first choice, `BAAI/bge-reranker-base` on 30 passages, reranking took 20.9 s at p95 on Colab.
- `answer()` therefore uses `cross-encoder/ms-marco-MiniLM-L-6-v2` on 20 passages, 256 tokens.
  - On Colab: reranking p95 2.41 s.
  - On a laptop: a full answer, LLM included, takes about 2-3 s.
  - On the dev set it finds the gold passage in the top 5 almost as often as bge-reranker-base: 0.940 against
    0.952, intervals overlapping (`rag/results/reranker_options.md`).
- Models downloaded on a new Space: 135 MB + 91 MB.

Whatever the machine, the app must:
1. **Call `warm_up()` once at start-up**, before the interface accepts questions. The first user must never
   hit a cold model: the earlier setup took 46 s cold on Colab.
   - `warm_up()` also times one rerank. If it takes more than 2 s, the process reranks 10 passages instead
     of 20.
   - It prints the mode to the log (`[rag] warm_up: rerank 20 passages per question; ...`) and returns it.
   - `answer_debug()` shows it too, under `rerank_mode`.
   - If the answer LLM is not configured, it logs `[rag] warm_up: answer LLM not configured: ...` and the
     app still runs: answers then show the passages only.
2. **Answer one question at a time.** Two concurrent questions roughly doubled the latency of each, so
   queue requests instead of running them in parallel. In Gradio, use the queue with a concurrency limit of 1
   (`Blocks.queue`; check the argument name for the installed version).

Each call has a 9 s deadline. Past it, `error` is set and the passages are returned.
- The LLM call gets what is left of the 9 s as its whole budget, retries included. There is at most one
  retry, and only if time is left.
- So a hanging or overloaded API never holds the app past the deadline: the user sees the passages instead.

The pipeline and its evaluation are described in `rag/rag.py` and `rag/results/` (numbers preliminary).

## Working rules

- Do not push directly to `main`: work on a branch and open a pull request.
- Someone else reviews the pull request before it is merged.
- Never commit API keys. Put them in a local `.env` file (ignored by git) or in Hugging Face Space secrets.
