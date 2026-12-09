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
