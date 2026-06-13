"""
OPTIONAL deep-learning track: fine-tune DistilBERT for review sentiment
using PyTorch + HuggingFace Transformers.

This is the "scale-up" head of the project. It is NOT required to run the
baseline (which is pure NumPy). Run this on a machine with a GPU, or on
Google Colab / Amazon SageMaker, after `pip install -r requirements.txt`.

Usage:
    pip install torch transformers datasets scikit-learn
    python transformer/train_distilbert.py --train ../data/reviews_train.csv \
        --test ../data/reviews_test.csv --epochs 2

Swap in the real Amazon Reviews dataset (e.g. the HuggingFace
`amazon_polarity` dataset) by passing its CSV with `text,label` columns.
"""
import argparse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="../data/reviews_train.csv")
    ap.add_argument("--test", default="../data/reviews_test.csv")
    ap.add_argument("--model", default="distilbert-base-uncased")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max_len", type=int, default=128)
    args = ap.parse_args()

    # Imports are inside main so the file can be inspected without the deps.
    import numpy as np
    import pandas as pd
    import torch
    from torch.utils.data import Dataset, DataLoader
    from transformers import (AutoTokenizer,
                              AutoModelForSequenceClassification,
                              get_linear_schedule_with_warmup)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)

    class ReviewDS(Dataset):
        def __init__(self, df):
            self.texts = df["text"].tolist()
            self.labels = df["label"].tolist()

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, i):
            enc = tokenizer(self.texts[i], truncation=True,
                            padding="max_length", max_length=args.max_len,
                            return_tensors="pt")
            return {
                "input_ids": enc["input_ids"].squeeze(0),
                "attention_mask": enc["attention_mask"].squeeze(0),
                "labels": torch.tensor(self.labels[i], dtype=torch.long),
            }

    train_df = pd.read_csv(args.train)
    test_df = pd.read_csv(args.test)
    train_loader = DataLoader(ReviewDS(train_df), batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(ReviewDS(test_df), batch_size=args.batch_size)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=2).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr)
    total_steps = len(train_loader) * args.epochs
    sched = get_linear_schedule_with_warmup(optim, 0, total_steps)

    for epoch in range(args.epochs):
        model.train()
        running = 0.0
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            optim.zero_grad()
            out = model(**batch)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            sched.step()
            running += out.loss.item()
        print(f"epoch {epoch+1}: train_loss={running/len(train_loader):.4f}")

    # evaluation
    model.eval()
    preds, gold = [], []
    with torch.no_grad():
        for batch in test_loader:
            labels = batch.pop("labels")
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(**batch).logits
            preds.extend(logits.argmax(-1).cpu().numpy().tolist())
            gold.extend(labels.numpy().tolist())

    preds, gold = np.array(preds), np.array(gold)
    acc = (preds == gold).mean()
    tp = int(((preds == 1) & (gold == 1)).sum())
    fp = int(((preds == 1) & (gold == 0)).sum())
    fn = int(((preds == 0) & (gold == 1)).sum())
    prec = tp / (tp + fp) if (tp + fp) else 0
    rec = tp / (tp + fn) if (tp + fn) else 0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0
    print(f"\nDistilBERT  accuracy={acc*100:.2f}%  precision={prec*100:.2f}%  "
          f"recall={rec*100:.2f}%  f1={f1:.4f}")

    model.save_pretrained("distilbert_review_model")
    tokenizer.save_pretrained("distilbert_review_model")
    print("Saved fine-tuned model -> distilbert_review_model/")


if __name__ == "__main__":
    main()
