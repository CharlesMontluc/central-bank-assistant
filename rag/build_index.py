"""Build the RAG index from data/documents.jsonl with one command.

    python -m rag.build_index                  # -> rag/index.faiss, rag/passages.parquet, rag/build_report.json
    python -m rag.build_index --threads 2      # time the build as on a 2-vCPU Hugging Face Space

Steps: clean and chunk the paragraphs (rag/corpus.py); embed "[context] text" with bge-small, normalised
so that inner product = cosine; store the vectors in a FAISS IndexFlatIP whose row i is row i of
passages.parquet; write build_report.json (counts, every dropped paragraph and its rule, timings, sizes,
corpus coverage). Run it again after each corpus refresh: nothing about the corpus is hard-coded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from rag import config, corpus
from rag.vector_index import write_index


def embed(texts: list[str], model_name: str = config.EMBED_MODEL, batch_size: int = 64) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device="cpu")
    vectors = model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                           convert_to_numpy=True, show_progress_bar=False)
    return np.ascontiguousarray(vectors, dtype=np.float32)


def build_report(docs: list[corpus.Document], passages: list[corpus.Passage], dropped: list[corpus.Dropped],
                 data_path: Path) -> dict:
    """Counts and coverage of a build (pure; timings and file sizes are added by main)."""
    metas = [doc.meta for doc in docs]
    by_type = sorted({(doc.bank, doc.doc_type) for doc in docs})
    doc_by_id = {doc.doc_id: doc for doc in docs}
    procedural = Counter((doc_by_id[d.doc_id].bank, doc_by_id[d.doc_id].doc_type, d.text)
                         for d in dropped if d.rule == "boilerplate")
    single_copies = []
    for (bank, doc_type, text), doc_id in sorted(corpus.newest_copies(docs, corpus.boilerplate_texts(docs)).items()):
        single_copies.append({
            "bank": bank, "doc_type": doc_type, "text": text,
            "kept_passage": next((p.passage_id for p in passages if p.doc_id == doc_id and p.text == text), doc_id),
            "kept_meeting_date": doc_by_id[doc_id].meeting_date,
            "dropped_copies": sorted(d.doc_id for d in dropped
                                     if d.rule == "boilerplate_older_copy" and d.text == text),
        })
    return {
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "documents_path": str(data_path.resolve().relative_to(config.ROOT)) if data_path.resolve().is_relative_to(
            config.ROOT) else str(data_path),
        "documents_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
        "embed_model": config.EMBED_MODEL,
        "n_documents": len(docs),
        "n_paragraphs": sum(len(doc.paragraphs) for doc in docs),
        "n_paragraphs_kept": len({(p.doc_id, p.paragraph) for p in passages}),
        "n_paragraphs_chunked": len({(p.doc_id, p.paragraph) for p in passages if p.n_chunks > 1}),
        "n_passages": len(passages),
        "dropped_per_rule": dict(Counter(d.rule for d in dropped)),
        "boilerplate_procedural": [{"bank": bank, "doc_type": doc_type, "text": text, "copies_dropped": n}
                                   for (bank, doc_type, text), n in procedural.most_common()],
        "boilerplate_single_copies": single_copies,
        "non_meeting_documents": sorted(doc.doc_id for doc in docs if not doc.is_meeting),
        "corpus_coverage": corpus.corpus_coverage(metas),
        "latest_meeting_per_type": {f"{bank}/{doc_type}": corpus.latest_meeting(metas, bank, doc_type)
                                    for bank, doc_type in by_type},
        "dropped": [asdict(d) for d in dropped],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=config.DOCUMENTS_PATH)
    parser.add_argument("--out", type=Path, default=config.INDEX_DIR)
    parser.add_argument("--threads", type=int, default=None, help="CPU threads for the embedding (default: all)")
    args = parser.parse_args()

    if args.threads:
        import torch

        torch.set_num_threads(args.threads)
    timings = {}
    start = time.perf_counter()
    docs = corpus.load_documents(args.data)
    passages, dropped = corpus.build_passages(docs)
    timings["clean_s"] = time.perf_counter() - start

    start = time.perf_counter()
    vectors = embed([p.indexed_text for p in passages])
    timings["embed_s"] = time.perf_counter() - start

    start = time.perf_counter()
    args.out.mkdir(parents=True, exist_ok=True)
    index_path, passages_path = args.out / config.INDEX_FILE, args.out / config.PASSAGES_FILE
    write_index(vectors, index_path)
    pd.DataFrame([asdict(p) for p in passages]).to_parquet(passages_path, index=False, compression="zstd")
    timings["write_s"] = time.perf_counter() - start

    report = build_report(docs, passages, dropped, args.data)
    report["threads"] = args.threads or "all"
    report["timings_s"] = {k: round(v, 2) for k, v in timings.items()} | {"total_s": round(sum(timings.values()), 2)}
    report["file_sizes_mb"] = {path.name: round(path.stat().st_size / 1e6, 2) for path in (index_path, passages_path)}
    (args.out / config.BUILD_REPORT_FILE).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                                                     encoding="utf-8")

    print(f"{report['n_documents']} documents, {report['n_paragraphs']} paragraphs -> "
          f"{report['n_paragraphs_kept']} kept ({report['n_paragraphs_chunked']} chunked) -> "
          f"{report['n_passages']} passages")
    print(f"dropped per rule: {report['dropped_per_rule']}")
    print(f"policy boilerplate kept once: {[c['kept_passage'] for c in report['boilerplate_single_copies']]}")
    print(f"corpus coverage: {report['corpus_coverage']}  per type: {report['latest_meeting_per_type']}")
    print(f"timings (s): {report['timings_s']}  files (MB): {report['file_sizes_mb']}")


if __name__ == "__main__":
    main()
