"""Fine-tune roberta-base to classify sentence tone (handover, section 6.3).

Variants (--variant):
    llm     (a) the 3,000 LLM-labelled corpus sentences (90 % train split): the demo model, unless
            (b) or (c) is clearly better
    human   (b) WCB + TDW human training labels
    both    (c) the two together
Settings of the handover: 3 to 5 epochs (default 4), learning rate 2e-5, batch 16, max length 128,
seed 42. The best epoch is chosen on validation macro-F1; validation is the same 10 % LLM-labelled
split for the three variants. The human test set is only predicted at the end, never used to choose.

Outputs, in --out (default classifier/runs/<variant>/):
    model/        best checkpoint (not in git: push it to the Hub with --push-to-hub)
    log.jsonl     one line per epoch: train loss, validation accuracy and macro-F1
    config.json   the arguments of the run
and a column finetuned_<variant> in classifier/predictions_test.csv.

Usage (GPU, Colab T4: a few minutes per variant):
    python -m classifier.finetune --variant llm
    python -m classifier.finetune --variant llm --push-to-hub <org>/central-bank-tone-roberta
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd

from classifier.baselines import write_predictions
from classifier.data import VARIANTS, load_test, load_variant
from classifier.labels import ID2LABEL, LABEL2ID, LABELS, best_device, normalise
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
        with torch.no_grad(), torch.autocast("cuda", enabled=model.device.type == "cuda"):
            preds += model(**enc).logits.argmax(-1).tolist()
    return [ID2LABEL[p] for p in preds]


def train(args: argparse.Namespace) -> dict:
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    set_seed(args.seed)
    device = best_device()   # cuda on Colab, mps on an Apple-silicon Mac, else cpu
    name = args.variant
    out = args.out or RUNS / name
    out.mkdir(parents=True, exist_ok=True)

    train_df, val_df = load_variant(args.variant, seed=args.seed)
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
            with torch.autocast("cuda", enabled=device == "cuda"):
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
    path = write_predictions(f"finetuned_{args.variant}", test["id"], preds)
    print(f"best val macro-F1 {best:.3f}; test predictions in {path} (scored once, by eval_clf)")
    if args.push_to_hub:
        model.push_to_hub(args.push_to_hub, private=True)
        tokenizer.push_to_hub(args.push_to_hub, private=True)
        print(f"model pushed to the Hub: {args.push_to_hub} (give this name to part D)")
    return {"run": name, "best_val_macro_f1": best, "predictions": str(path)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="roberta-base")
    parser.add_argument("--variant", default="llm", choices=VARIANTS)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, help="train on the first N sentences only (smoke test)")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--push-to-hub", metavar="REPO_ID", help="push the best checkpoint to this Hub repo")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
