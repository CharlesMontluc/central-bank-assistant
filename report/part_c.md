# Part C (tone classifier): material for the report

Draft of 10 Dec 2026. Every number comes from the single evaluation pass on `data/human_test.csv`
(`classifier/results_test.md`) or from `classifier/tone_decisions.md`. FOMC-RoBERTa is not in the
tables yet: the model is gated on Hugging Face and access was pending at the time of the run.
`[TO WRITE]` marks what only the team can write.

## 1. What we built (report section 3)

The classifier labels each sentence of a Fed or ECB text as **hawkish** (points to tighter policy),
**dovish** (points to looser policy) or **neutral**. The demo shows the label of every cited sentence,
and `document_tone` = (hawkish - dovish) / sentences sums up a whole document.

- **LLM labels.** Claude Haiku 5.5 labelled 3,000 sentences of our 2022-2026 corpus
  (`data/llm_labels.csv`): seed 42, at least 8 words, 1,500 Fed and 1,500 ECB, stratified by document
  type. 20 sentences per call, JSON answer checked, one retry. The prompt gives the three definitions
  and rules adapted from the annotation guide of Shah et al. (2023). Result: 51 % neutral, 25 % hawkish,
  24 % dovish.
- **Human labels.** WCB and Trillion Dollar Words training sets (3,237 sentences) for training; their
  test sets (1,050 sentences: 750 Fed, 300 ECB) for the evaluation, used once at the end.
- **No leakage.** No test sentence, and no sentence that contains or is contained in a test sentence,
  is used for training or validation (`classifier/check_leakage.py`: 0 found in every variant).
- **Three variants of roberta-base** (125M parameters), fine-tuned with the same settings: learning
  rate 2e-5, batch 16, 4 epochs, max length 128, seed 42, best epoch on validation macro-F1.
  - (a) LLM labels only: 2,617 sentences
  - (b) human labels only: 3,228 sentences
  - (c) both: 5,845 sentences
  - Validation: the same 301 LLM-labelled sentences for all three.
  - Training takes 1 to 3 minutes per variant on a free Colab T4 GPU.
- **Baselines.** The base model (frozen roberta-base embeddings + logistic regression, trained on the
  same data as (a)); a zero-shot prompt with another provider than the labeller (gpt-oss-120b via
  Groq); and the labelling LLM itself scored on the human test set.
- **Inputs are lower-cased everywhere**, because the WCB test sentences are lower-cased in the source.

## 2. Results (report section 4)

Macro-F1 on the human test set, 95 % bootstrap interval (1,000 resamples). Full table, with accuracy and
the Fed 2022+ slice (42 sentences, indicative only), in `classifier/results_test.md`.

| Model | All (1,050) | Fed (750) | ECB (300) | ECB 2022+ (125) |
|---|---|---|---|---|
| **(b) roberta-base, human labels** | **0.713** [0.685, 0.740] | **0.706** | **0.729** | **0.790** |
| (c) roberta-base, LLM + human | 0.697 [0.668, 0.727] | 0.694 | 0.700 | 0.725 |
| LLM labeller (Claude Haiku 5.5) | 0.696 [0.667, 0.722] | 0.684 | 0.721 | 0.759 |
| Zero-shot prompt (gpt-oss-120b) | 0.679 [0.649, 0.707] | 0.673 | 0.690 | 0.732 |
| (a) roberta-base, LLM labels | 0.575 [0.541, 0.607] | 0.563 | 0.604 | 0.690 |
| Base model (frozen) + log. reg. | 0.529 [0.496, 0.558] | 0.508 | 0.581 | 0.676 |

Paired bootstrap tests against (b), macro-F1 difference on all 1,050 sentences:

| Compared with (b) | Difference | p-value |
|---|---|---|
| (a) LLM labels | -0.138 [-0.171, -0.104] | < 0.001 |
| Base model (frozen) | -0.184 [-0.218, -0.150] | < 0.001 |
| (c) LLM + human | -0.016 [-0.040, +0.008] | 0.18 |
| Zero-shot prompt | -0.034 [-0.068, +0.001] | 0.06 |
| LLM labeller | -0.017 [-0.051, +0.016] | 0.31 |

What the numbers say:
- **(b) is the retained model.** The handover made (a) the demo model unless (b) or (c) was clearly
  better; (b) beats (a) by 0.14 macro-F1 (p < 0.001), on both banks and on the ECB from 2022.
- **Fine-tuning works:** (b) is 0.18 above the frozen base model (p < 0.001).
- **(b) matches the LLMs but does not beat them significantly.** It is 0.034 above the zero-shot prompt
  (p = 0.06) and 0.017 above the labeller (p = 0.31). The gain is practical rather than statistical: a
  125M-parameter model that runs locally, costs nothing per sentence and answers in milliseconds.
- **Adding the LLM labels to the human ones does not help:** (c) is level with (b) overall and 0.064
  below on the ECB 2022+ (p = 0.02).
- **Training on LLM labels alone loses accuracy.** (a) scores 0.575 although its teacher scores 0.696.
  It inherits the labeller's leaning to neutral and amplifies it: (a) predicts neutral for 59 % of the
  test sentences, the human labels say 42 %. Of the dovish sentences it misses, 145 of 178 go to neutral.
- **Validation on LLM labels picked the wrong model.** On the LLM-labelled validation set, (a) ranks
  first (0.754) and (b) last (0.675). Validation rewards agreement with the labeller, not with humans,
  so model choice needs a human-labelled check. Lesson for next time: keep a small human validation set.
- **ECB 2022+ is easier than the rest** for every model (0.79 for (b)), probably because those sentences
  are closest in time and wording to our 2022-2026 corpus.

## 3. Does the tone follow the decisions? (2022-2026, no human labels)

For each of the 78 Fed and ECB meetings in the corpus (`data/decisions.csv`, parsed from the
official statements), model (b) labels every sentence of the monetary policy statement.
Chart: `classifier/tone_decisions.png`.

| Bank | Hikes | Holds | Cuts | Spearman (tone vs change in bp) |
|---|---|---|---|---|
| Fed | +0.28 (12) | +0.04 (21) | -0.34 (6) | 0.64, p < 0.001 |
| ECB | +0.13 (12) | -0.02 (19) | -0.10 (8) | 0.60, p < 0.001 |

Mean statement tone by decision (number of meetings in brackets).

- **The tone follows the decisions without having seen them.** At the Fed, every hike statement has a
  positive tone and every cut statement a negative one. At the ECB, 11 of 12 hikes are positive and
  6 of 8 cuts negative.
- **The ECB is less contrasted** (mean +0.13 vs -0.10), in line with its longer and more balanced
  statements.
- **Exceptions for the failure analysis:**
  - "dovish hikes" at the ECB: 15 June 2023 (-0.03) and 16 March 2023 (+0.01), hikes announced as
    the end of the cycle approached and, in March 2023, amid the banking turmoil;
  - "hawkish holds" at the Fed in 2026 (28 October +0.50, 17 June and 29 July +0.43), holds whose
    statements stress inflation risks.
- **Limit:** this measures the tone of the text, not the market surprise, which would need
  market-implied rate expectations.

## 4. Failure analysis (report section 5)

Errors of (b) on the test set (confusion matrix in `classifier/results_test.md`): 299 of 1,050.

1. **Descriptive sentences that humans call neutral** (142 errors: 76 read as dovish, 66 as hawkish).
   Example: "net issuance of bonds was particularly strong" (Fed 2011), labelled neutral, predicted
   dovish. The model reads a direction into economic data that the annotators did not.
2. **Sentences that turn halfway** (hawkish read as dovish: 53). Example (Fed 2004): "the risks were in
   the direction of a heightening in inflation pressures despite their belief that growth in overall
   demand now seemed..." The second clause pulls the model the wrong way.
3. **Speeches and press conferences**, part of the test set but absent from our statement-heavy
   training data: conversational sentences ("I think we all agree that the economy is making
   progress") are often misread.
4. **Sentences that defeat every model:** 80 sentences are misclassified by all six systems. Several
   are ambiguous even for a reader (e.g. "the members commented that ... a moderation in the pace of
   asset purchases may soon be warranted", labelled neutral), which suggests label noise in the
   reference itself.
5. **Time shift:** the test sentences go back to the 1990s (median year 2016) while our corpus
   starts in 2022. All models do best on the ECB 2022+ slice.

## 5. What we would do next

- Score FOMC-RoBERTa (Shah et al., 2023), the finance-specific baseline, once Hugging Face access is
  granted: `python -m classifier.baselines --check-fomc-mapping --system fomc_roberta`, then rerun
  `eval_clf`.
- Label a few hundred 2022-2026 sentences by hand, to validate on humans and measure the tone of
  recent communication directly.
- Train on whole sentences with their context (the previous sentence), for the sentences that turn
  halfway.
- Add the BoE and the BoJ.

## 6. Use of AI tools `[TO WRITE]`

What helped, and where the tools went wrong, in the team's own words. Facts from part C that can be
used: the LLM labeller's answers failed the JSON check on some batches and were retried; the default
Groq model of `common/llm.py` no longer existed and had to be replaced; and validation on LLM labels
picked the wrong model (section 2).
