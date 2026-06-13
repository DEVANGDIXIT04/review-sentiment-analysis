"""
Generate a realistic, offline sample of Amazon-style product reviews
labeled by sentiment (positive / negative).

This exists so the project runs end-to-end without downloading the full
Amazon Reviews dataset. To train on real data instead, drop a CSV with
`text,label` columns into data/ and point train_baseline.py at it.

Usage:
    python data/generate_sample_data.py
"""
import csv
import os
import random

random.seed(42)

# Vocabulary with sentiment signal. Neutral words are shared by both
# classes so the task is non-trivial (the model must learn weighting).
POS_PHRASES = [
    "absolutely love this product",
    "works perfectly and exceeded my expectations",
    "great value for the money",
    "excellent build quality and fast delivery",
    "highly recommend to everyone",
    "best purchase I have made this year",
    "fantastic performance and very reliable",
    "super easy to set up and use",
    "comfortable durable and well designed",
    "amazing battery life and crisp display",
    "five stars worth every rupee",
    "impressed with the quality and packaging",
]
NEG_PHRASES = [
    "terrible product stopped working after a week",
    "very disappointed waste of money",
    "poor build quality and cheap materials",
    "arrived broken and customer service ignored me",
    "would not recommend to anyone",
    "worst purchase I have ever made",
    "stopped charging within two days",
    "completely useless and overpriced",
    "flimsy design and constant errors",
    "battery drains fast and screen flickers",
    "one star do not buy this",
    "refund requested item not as described",
]
NEUTRAL_FILLER = [
    "I bought this last month", "the box was sealed", "ordered online",
    "delivered on time", "using it daily", "for my home office",
    "as a gift for my brother", "after reading reviews", "the color is black",
    "it is medium sized", "came with a manual", "set up over the weekend",
]


def make_review(sentiment: str) -> str:
    core = random.choice(POS_PHRASES if sentiment == "positive" else NEG_PHRASES)
    parts = [core]
    for _ in range(random.randint(1, 3)):
        parts.append(random.choice(NEUTRAL_FILLER))
    # occasionally borrow one opposite-signal clause to add ambiguity
    if random.random() < 0.18:
        opp = NEG_PHRASES if sentiment == "positive" else POS_PHRASES
        parts.append("but " + random.choice(opp))
    random.shuffle(parts)
    return ". ".join(parts) + "."


def build(n: int):
    rows = []
    for _ in range(n):
        sent = random.choice(["positive", "negative"])
        text = make_review(sent)
        label = 1 if sent == "positive" else 0
        # ~5% label noise to keep accuracy realistic (not 100%)
        if random.random() < 0.05:
            label = 1 - label
        rows.append((text, label))
    random.shuffle(rows)
    return rows


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["text", "label"])
        w.writerows(rows)


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    train = build(4000)
    test = build(1000)
    write_csv(os.path.join(here, "reviews_train.csv"), train)
    write_csv(os.path.join(here, "reviews_test.csv"), test)
    print(f"Wrote {len(train)} train and {len(test)} test reviews to data/")
