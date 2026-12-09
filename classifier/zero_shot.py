"""Zero-shot LLM baseline (role "baseline" in common/llm.py, a different provider from the labeller).

Usage:
    python -m classifier.zero_shot     -> classifier/predictions/zero_shot.csv
"""
from __future__ import annotations

from classifier.baselines import write_predictions
from classifier.data import load_test
from classifier.labels import normalise
from classifier.llm_tone import ToneLLM


def main() -> None:
    llm = ToneLLM("baseline")
    print(f"zero-shot baseline: {llm.settings.provider} / {llm.settings.model}")
    test = load_test()
    labels, _ = llm.label(test["text"].map(normalise).tolist())
    print(f"unparseable answers: {sum(l is None for l in labels)} (counted as neutral)")
    print(write_predictions("zero_shot", test, [l or "neutral" for l in labels]))


if __name__ == "__main__":
    main()
