"""Build data/decisions.csv: the rate decision of every Fed and ECB meeting in the corpus (handover, 6.5).

Source: the official monetary policy statements in data/documents.jsonl (federalreserve.gov and
ecb.europa.eu). The decision sentence is parsed from each statement and kept in the `evidence`
column so every row can be checked by eye.

    Fed: "decided to raise / maintain / keep / lower the target range ... to X to Y percent";
         change_bp = change of the upper bound since the previous statement.
    ECB: "decided to raise / increase / lower the three key ECB interest rates (or the deposit facility
         rate) by N basis points" or "keep ... unchanged". The four 2022 statements before July
         announce no rate decision (rates were unchanged; only asset purchases changed): hold, 0 bp.
         From September 2024 the ECB steers through the deposit facility rate: its change is used.

The Fed document of 22 August 2025 is the new long-run strategy, not a meeting: excluded.

Columns: bank, meeting_date, decision (hike / hold / cut), change_bp, doc_id, evidence.

Usage:
    python -m classifier.build_decisions
"""
from __future__ import annotations

import argparse
import json
import re
from fractions import Fraction
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
NOT_A_MEETING = {"fed_statement_20250822"}
FED_RE = re.compile(r"decided to (raise|maintain|keep|lower) the target range for the federal funds rate"
                    r"[^.]*?(?:to|at) ([\d\-/‑ ]+?) to ([\d\-/‑ ]+?) percent")
ECB_RE = re.compile(r"decided to (raise|increase|lower|reduce|keep) the (?:three key ECB interest rates|"
                    r"deposit facility rate)[^.]*?(?:by (\d+) basis points|unchanged)")


def parse_rate(text: str) -> float:
    """'4-1/4' -> 4.25, '3' -> 3.0, '1/4' -> 0.25 (hyphens may be non-breaking)."""
    text = text.replace("‑", "-").strip()
    whole, _, frac = text.partition("-") if "/" in text and "-" in text else ("", "", text) if "/" in text else (text, "", "")
    return float(int(whole or 0) + (Fraction(frac) if frac else 0))


def fed_decisions(docs: list[dict]) -> list[dict]:
    rows, previous_upper = [], 0.25   # December 2021: 0 to 1/4 percent
    for doc in sorted(docs, key=lambda d: d["date"]):
        text = " ".join(p["text"] for p in doc["paragraphs"])
        m = FED_RE.search(text)
        if not m:
            raise ValueError(f"{doc['doc_id']}: no decision sentence found")
        upper = parse_rate(m.group(3))
        change = round((upper - previous_upper) * 100)
        decision = "hike" if change > 0 else "cut" if change < 0 else "hold"
        if (m.group(1) == "raise") != (decision == "hike") or (m.group(1) == "lower") != (decision == "cut"):
            raise ValueError(f"{doc['doc_id']}: verb {m.group(1)!r} disagrees with the range change {change} bp")
        rows.append({"bank": "fed", "meeting_date": doc["date"], "decision": decision, "change_bp": change,
                     "doc_id": doc["doc_id"], "evidence": m.group(0)})
        previous_upper = upper
    return rows


def ecb_decisions(docs: list[dict]) -> list[dict]:
    rows = []
    for doc in sorted(docs, key=lambda d: d["date"]):
        text = " ".join(p["text"] for p in doc["paragraphs"])
        m = ECB_RE.search(text)
        if m:
            verb, bp = m.group(1), int(m.group(2) or 0)
            change = bp if verb in ("raise", "increase") else -bp if verb in ("lower", "reduce") else 0
            evidence = m.group(0)
        elif doc["date"] < "2022-07-01":
            change, evidence = 0, "no rate decision announced (key ECB interest rates unchanged)"
        else:
            raise ValueError(f"{doc['doc_id']}: no decision sentence found")
        decision = "hike" if change > 0 else "cut" if change < 0 else "hold"
        rows.append({"bank": "ecb", "meeting_date": doc["date"], "decision": decision, "change_bp": change,
                     "doc_id": doc["doc_id"], "evidence": evidence})
    return rows


def build(data: Path = DATA) -> pd.DataFrame:
    docs = [json.loads(line) for line in open(data / "documents.jsonl", encoding="utf-8")]
    statements = [d for d in docs if d["doc_type"] == "statement" and d["doc_id"] not in NOT_A_MEETING]
    rows = fed_decisions([d for d in statements if d["bank"] == "fed"]) + \
        ecb_decisions([d for d in statements if d["bank"] == "ecb"])
    return pd.DataFrame(rows).sort_values(["bank", "meeting_date"]).reset_index(drop=True)


def main() -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    table = build()
    table.to_csv(DATA / "decisions.csv", index=False)
    print(table.groupby(["bank", "decision"]).size().unstack(fill_value=0).to_string())
    print(f"-> {DATA / 'decisions.csv'} ({len(table)} meetings)")


if __name__ == "__main__":
    main()
