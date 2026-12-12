"""Part B settings in one place. Evaluation outputs record the values they ran with."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS_PATH = ROOT / "data" / "documents.jsonl"
INDEX_DIR = ROOT / "rag"
INDEX_FILE = "index.faiss"
PASSAGES_FILE = "passages.parquet"
BUILD_REPORT_FILE = "build_report.json"

EMBED_MODEL = "BAAI/bge-small-en-v1.5"

# Cleaning (rules applied in this order; counts go to build_report.json)
MIN_PARAGRAPH_WORDS = 15          # shorter: list items, "X voted as an alternate member", greetings
BOILERPLATE_SHARE = 0.5           # text found in >= 50% of the documents of the same bank and type
BOILERPLATE_MIN_DOCS = 3
# Fed statements are 3-5 paragraphs of policy text; their repeated paragraphs (forward guidance)
# are content, not boilerplate.
BOILERPLATE_EXEMPT = frozenset({("fed", "statement")})
# Repeated texts that carry policy content (reviewed by hand on 9 Dec 2026). When one reaches the
# boilerplate threshold, only its copy from the latest meeting is kept instead of dropping every copy.
# Limitation: a question restricted to an older meeting cannot find these texts.
BOILERPLATE_KEEP_NEWEST = (
    "In assessing the appropriate stance of monetary policy",   # forward guidance quoted in Fed minutes
    "Engage in dollar roll and coupon swap transactions",       # Desk directive on agency MBS (Fed minutes)
)

# Chunking (passation 5.1): paragraphs over 250 words -> ~200-word chunks, 40-word overlap
MAX_PARAGRAPH_WORDS = 250
CHUNK_WORDS = 200
CHUNK_OVERLAP_WORDS = 40

# Searchable, but not a monetary policy meeting: never "latest", "previous meeting" or a comparison point.
NON_MEETING_DOCS = {
    "fed_statement_20250822": "Fed statement on longer-run goals and monetary policy strategy, 22 August 2025",
}

SEED = 42

# Retrieval
EMBED_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # bge-*-en-v1.5 query instruction

# Offline LLM work (dev set, relevance judgments): every result is cached in the repo and paid for once
CACHE_DIR = INDEX_DIR / "cache"
LLM_CACHE_FILE = CACHE_DIR / "llm_cache.jsonl"
OFFLINE_LLM_ROLE = "label"        # Claude Haiku 5.5 in .env; never the role the RAG answers with
LLM_WORKERS = 8                   # concurrent offline calls

# Dev set (rag/make_dev_set.py): ~116 generated items, ~1/3 hand-checked
DEV_DIR = INDEX_DIR / "dev"
DEV_QUESTIONS_FILE = INDEX_DIR / "dev_questions.jsonl"
EXTRA_JUDGMENTS_FILE = DEV_DIR / "extra_judgments.jsonl"   # graded during evaluations, outside the pool
DEV_SINGLE_PER_CELL = 18          # per bank x doc type -> 72 single-passage questions
DEV_COMPARISONS_PER_BANK = 8      # two meetings of the same bank and doc type, same topic
DEV_UNANSWERABLE = {"other_bank": 5, "forecast": 5, "advice": 4, "after_corpus": 5, "no_meeting": 4,
                    "absent_detail": 5}
DEV_QUESTION_TYPES = ("fact", "number", "vague", "dated")   # rotated over the single-passage slots
DEV_MIN_WORDS = 40                # source passages shorter than this make poor questions
DEV_PAIR_SIMILARITY = (0.75, 0.97)  # cosine range for "same topic, different text" comparison pairs
POOL_K = 10                       # judged pool: dense top-10 + BM25 top-10 over the whole corpus ...
POOL_MEETING_K = 5                # ... + dense top-5 + BM25 top-5 within the source meeting(s)
HAND_CHECK_SHARE = 1 / 4          # stratified share reviewed by hand (+ every flagged item): ~1 hour
HAND_CHECK_PAIRS_PER_ITEM = 2     # blind (question, passage) pairs per reviewed item, to validate the judge

# Retrieval evaluation (rag/eval_retrieval.py)
RESULTS_DIR = INDEX_DIR / "results"
EVAL_THREADS = 2                  # torch threads while timing, like the 2-vCPU Space
EVAL_CANDIDATES = 20              # passages each arm returns; metrics look at the top 10

# Hybrid retrieval and reranking (P5)
RRF_K = 60                        # reciprocal rank fusion constant (Cormack et al. 2009)
HYBRID_CANDIDATES = 50            # per retriever, before fusion
RERANKERS = {"bge": "BAAI/bge-reranker-base", "minilm": "cross-encoder/ms-marco-MiniLM-L-6-v2"}   # 1,134 / 91 MB
# Chosen 9 Dec 2026 (rag/results/reranker_options*.md, Colab benchmark): on a 2-vCPU Colab CPU, the proxy for the
# Space, bge-reranker-base needs 20.9 s (30 passages), 5.1 s (15/128) or 3.3 s (15/128 int8) at p95: over the 3 s
# rule. MiniLM-L6 on 20 passages / 256 tokens: 2.41 s p95 on Colab, hit@5 0.940 vs 0.952 for bge 30/256 on the
# provisional dev set (-0.012 [-0.036, 0.000]), recall@10 0.780 (10 passages: 1.15 s but recall@10 0.714).
RERANK_MODEL = RERANKERS["minilm"]
FALLBACK_RERANK_MODEL = RERANKERS["minilm"]
RERANK_INT8 = False               # dynamic int8 quantisation of the reranker's linear layers (CPU)
RERANK_N = 20                     # fused passages rescored per question (per compared meeting: RERANK_N // 2)
RERANK_MAX_LENGTH = 256           # tokens per (question, passage) pair; pairs: median 199, p95 339, max 392
# Start-up guard against slow hardware: warm_up() times one rerank of RERANK_N passages; above RERANK_SLOW_S the
# process uses RERANK_N_SLOW passages (Colab 2 vCPU: 20 passages 2.41 s p95, 10 passages 1.15 s).
RERANK_SLOW_S = 2.0
RERANK_N_SLOW = 10

# answer() (rag/rag.py)
ANSWER_TOP_K = 5                  # passages given to the LLM and returned as citations
ANSWER_DEADLINE_S = 9.0           # one deadline per answer() call (Space rule: under 10 s)
ANSWER_MIN_LLM_S = 1.0            # below this much time left, the LLM is not called
ANSWER_MAX_TOKENS = 400
# Confidence gate on the best reranker score (sigmoid, 0-1): below it, refuse without calling the LLM.
# Re-tuned for MiniLM 20/256 (python -m rag.tune_gate --with-llm, rag/results/gate.json): on the 10 tuning
# questions, end to end (Step A + gate + LLM), every threshold up to the lowest answerable score refuses 4/4
# traps and 0/6 answerable; the LLM already refuses most close-but-absent traps (their scores, 0.93-0.999,
# overlap the answerable ones). So the gate is a safety floor for off-topic questions: half the lowest
# answerable score. With the two Step A rules on (lowest answerable 0.81 -> 0.405), end to end: dev 26/26 traps
# and 0/84 answerable refused; tuning 4/4 and 0/6 (optimistic on dev: the rules came from dev failures).
# (The 0.015 used with bge-reranker-base does not carry over: the two models' scores differ in scale.)
GATE_THRESHOLD = 0.4051

# The single test run (rag/eval_rag.py; passation 5.4)
QUESTIONS_FILE = INDEX_DIR / "questions.json"
TEST_RESULTS_FILE = INDEX_DIR / "results_test.json"       # the passation's path
GRADING_SHEET_FILE = INDEX_DIR / "grading" / "grading_sheet.csv"

# Step A rules added after the dev failure analysis (report 3a); each is kept only if, on the dev and tuning
# questions, it adds no false refusal and the ablation does not get worse (rag/results/step_a_rules.md).
# Forecast rule: 0 false refusals on 84 + 6 answerable (dev + tuning), dev forecast traps refused by Step A 3/4 -> 4/4.
# Next-meeting rule (periods, "after/following/since the ... meeting"): changes 17 dev questions; overall hit@5
# +0.024 [-0.024, +0.071], recall@10 +0.029 [+0.004, +0.061]; on the 17: recall@10 +0.141 [+0.029, +0.282].
STEP_A_FORECAST = True            # refuse forecast phrasing ("will the ECB cut at its next meeting?")
STEP_A_NEXT_MEETING = True        # retrospective questions also search the next meeting's documents

# Step B: LLM query rewrite (rag/rewrite.py). Off (team decision): with MiniLM 20/256 and periods, filters_rewrite vs
# filters on the provisional dev set is hit@5 +0.024 [0.000, +0.060], recall@10 +0.043 [+0.015, +0.074]
# (rag/results/ablation.md), for a second LLM call of 0.7-1.5 s on a tight 2-vCPU budget.
USE_REWRITE = False
REWRITE_TIMEOUT_S = 1.5           # not back in time -> search with the question alone
REWRITE_MAX_TOKENS = 100
