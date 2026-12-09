# Central Bank Communications Assistant

Cited answers and policy tone for central bank communications, beyond the Fed.
Group project, Business Data Science (AIDAMS).

Team: Lucas Magret Delord, Erdem Sanver, Charles Montluc, Adrien Labergere.

## What it does

1. **RAG**: ask a question about central bank statements and minutes, get a short answer that cites
   the bank, date and paragraph, or a refusal when the answer is not in the documents.
2. **Fine-tuning**: a small encoder model tags the tone of each cited sentence as hawkish, neutral or dovish.

Demo: Gradio app on a Hugging Face Space (link to come).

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
- **Sources and licences:**
  - WCB: Shah et al. (2025), *Words That Unite The World: A Unified Framework for Deciphering Central Bank
    Communications Globally*, CC BY-NC-SA 4.0.
  - TDW: Shah, Paturi and Chava (ACL 2023), *Trillion Dollar Words: A New Financial Dataset, Task & Market
    Analysis*, CC BY-NC 4.0.
  - Fed and ECB documents: public publications of the Federal Reserve and the European Central Bank.

## Tone classifier (part C)

Hawkish / neutral / dovish tone of a sentence. All inputs are lower-cased (the WCB test sentences
are lower-cased in the source data). Every result is reported on `data/human_test.csv`.

| system | what it is | where it runs |
|---|---|---|
| `majority` | most frequent training label | CPU |
| `tfidf` | TF-IDF 1-2 grams + logistic regression on the human training labels | CPU |
| `fomc_roberta` | FOMC-RoBERTa (Shah et al., 2023) off the shelf, trained on Fed text only | GPU |
| `probe` | frozen roberta-base, mean-pooled embeddings + logistic regression | GPU |
| `zero_shot` | an LLM prompted with the label definitions (role `baseline` in `common/llm.py`) | API |
| `llm_labeller` | the LLM that labels our corpus, scored on the human test set | API |
| `finetuned_<source>_seed<n>` | roberta-base fine-tuned on `human`, `llm` or `both` labels | GPU |

```bash
python -m classifier.baselines --system majority tfidf          # CPU, seconds
python -m classifier.label_with_llm --target test               # LLM labeller vs human labels (needs .env)
python -m classifier.label_with_llm --target corpus --n 6000    # -> data/llm_labels.csv (needs .env)
python -m classifier.zero_shot                                  # needs .env
# GPU parts (FOMC-RoBERTa, probe, fine-tuning on 3 seeds): notebooks/classifier_colab.ipynb
python -m classifier.evaluate --reference fomc_roberta          # -> classifier/results/results.md
```

For the demo: `from classifier.predict import predict` returns the label and the class probabilities
of each sentence. The model comes from `CLASSIFIER_MODEL` (local folder or Hub id), else
`classifier/model/`, else FOMC-RoBERTa off the shelf.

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

## How to run

```bash
pip install -r requirements.txt

# 1. Download and clean the Fed and ECB documents (about 15 minutes, one request per second)
python scripts/collect.py
#    -> data/documents.jsonl, data/sentences.csv

# 2. Check the corpus: documents per year, empty pages, repeated boilerplate, sample paragraphs
python scripts/check_corpus.py

# 3. Human-labelled data (WCB + TDW) and leakage protection
python scripts/load_human_labels.py
#    -> data/human_test.csv, data/human_train.csv,
#       data/sentences_train.csv (our sentences minus every human test sentence)

# 4. Run the demo
python app.py
```

Full step-by-step instructions will be added as each part is built.

## Working rules

- Do not push directly to `main`: work on a branch and open a pull request.
- Someone else reviews the pull request before it is merged.
- Never commit API keys. Put them in a local `.env` file (ignored by git) or in Hugging Face Space secrets.
