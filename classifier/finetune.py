"""Fine-tune an encoder (roberta-base by default) to classify sentence tone.

Training data (--source):
    human   WCB + TDW human labels (minus the validation split)
    llm     our 2022-2026 Fed and ECB sentences labelled by an LLM (classifier/label_with_llm.py)
    both    the two together
The checkpoint with the best validation macro-F1 is kept; validation is always the same human split.

Outputs, in --out (default classifier/runs/<model>_<source>_seed<seed>/):
    model/            best checkpoint (load it with classifier.predict)
    log.jsonl         one line per epoch: train loss, val accuracy and macro-F1
    config.json       the arguments of the run
and classifier/predictions/finetuned_<source>_seed<seed>.csv on the human test set.

Usage (GPU, e.g. Colab T4; about 5 minutes for the human data):
    python -m classifier.finetune --source human
    python -m classifier.finetune --source both --seed 1
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd

from classifier.baselines import PREDICTIONS, write_predictions
from classifier.data import load_test, load_train_val
from classifier.labels import ID2LABEL, LABEL2ID, LABELS, normalise
from classifier.metrics import scores

RUNS = Path(__file__).resolve().parent / "runs"


def set_seed(seed: int) -> None:
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def encode(tokenizer, texts: list[str], max_length: int):
    return tokenizer([normalise(t) for t in texts], truncation=True, max_length=max_length,
                     padding=True, return_tensors="pt")


def predict_texts(model, tokenizer, texts: list[str], max_length: int, batch_size: int = 64) -> list[str]:
    import torch
    model.eval()
    preds = []
    for i in range(0, len(texts), batch_size):
        enc = encode(tokenizer, texts[i:i + batch_size], max_length).to(model.device)
        with torch.no_grad(), torch.autocast(model.device.type, enabled=model.device.type == "cuda"):
            preds += model(**enc).logits.argmax(-1).tolist()
    return [ID2LABEL[p] for p in preds]


def train(args: argparse.Namespace) -> dict:
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    name = f"{args.model.split('/')[-1]}_{args.source}_seed{args.seed}"
    out = args.out or RUNS / name
    out.mkdir(parents=True, exist_ok=True)

    train_df, val_df = load_train_val(source=args.source, seed=args.seed)
    if args.limit:
        train_df = train_df.head(args.limit)
    print(f"{name}: {len(train_df)} training sentences, {len(val_df)} validation sentences, device {device}")
    (out / "config.json").write_text(json.dumps({**vars(args), "out": str(out), "n_train": len(train_df),
                                                 "n_val": len(val_df)}, indent=2, default=str))

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID).to(device)

    rows = list(zip(train_df["text"], train_df["label"].map(LABEL2ID)))
    loader = DataLoader(rows, batch_size=args.batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(args.seed),
                        collate_fn=lambda b: (encode(tokenizer, [t for t, _ in b], args.max_length),
                                              torch.tensor([y for _, y in b])))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total = len(loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.06 * total), total)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")

    best, log = -1.0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        start, losses = time.time(), []
        for enc, y in loader:
            enc, y = enc.to(device), y.to(device)
            with torch.autocast(device, enabled=device == "cuda"):
                loss = torch.nn.functional.cross_entropy(model(**enc).logits, y)
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            losses.append(loss.item())
        val = scores(val_df["label"], predict_texts(model, tokenizer, val_df["text"].tolist(), args.max_length))
        entry = {"epoch": epoch, "train_loss": float(np.mean(losses)), **{f"val_{k}": v for k, v in val.items()},
                 "seconds": round(time.time() - start, 1)}
        log.append(entry)
        print(json.dumps(entry))
        if val["macro_f1"] > best:
            best = val["macro_f1"]
            model.save_pretrained(out / "model")
            tokenizer.save_pretrained(out / "model")
    (out / "log.jsonl").write_text("\n".join(json.dumps(e) for e in log) + "\n")

    # Test predictions from the best checkpoint.
    model = AutoModelForSequenceClassification.from_pretrained(out / "model").to(device)
    test = load_test()
    preds = predict_texts(model, tokenizer, test["text"].tolist(), args.max_length)
    path = write_predictions(f"finetuned_{args.source}_seed{args.seed}", test, preds, PREDICTIONS)
    print(f"best val macro-F1 {best:.3f}; test predictions: {path}")
    return {"run": name, "best_val_macro_f1": best, "predictions": str(path)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="roberta-base")
    parser.add_argument("--source", default="human", choices=["human", "llm", "both"])
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, help="train on the first N sentences only (smoke test)")
    parser.add_argument("--out", type=Path)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
