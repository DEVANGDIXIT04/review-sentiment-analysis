# ReviewSense — Amazon Product Review Sentiment Analysis

An end-to-end NLP system that classifies product reviews as **positive** or
**negative**. The core ML — TF-IDF, Multinomial Naive Bayes, and Logistic
Regression — is **implemented from scratch in NumPy** (no scikit-learn), so
every piece of math is auditable. An optional **DistilBERT fine-tuning** track
(PyTorch + HuggingFace) shows how the same task scales to transformers.

Built as a portfolio project for the **Amazon ML Summer School 2026**
application by Devang Dixit ([github.com/DEVANGDIXIT04](https://github.com/DEVANGDIXIT04)).

## Why this project

Review sentiment is a real Amazon-scale problem (it powers ratings, search
ranking, and seller insights). Implementing the classic ML stack by hand
demonstrates the probability, linear-algebra, and optimization foundations the
program's selection test focuses on, while the transformer track shows modern
deep-learning fluency.

## Results (measured on a 1,000-review held-out test set)

| Model | Accuracy | Precision | Recall | F1 |
|-------|----------|-----------|--------|-----|
| Multinomial Naive Bayes (from scratch) | **87.8%** | 87.5% | 87.1% | **0.873** |
| Logistic Regression + TF-IDF (from scratch) | 87.3% | 87.7% | 85.7% | 0.867 |
| DistilBERT fine-tuned (optional, GPU) | run `transformer/train_distilbert.py` | — | — | — |

Metrics are written to `results/metrics.json` by the training script.

## Architecture

```
raw review text
      │
      ▼
preprocess.py   ── lowercase, regex tokenize, stop-word removal
      │
      ▼
tfidf.py        ── TF-IDF vectorizer (smoothed IDF, L2-normalized)
      │
      ├──────────────► naive_bayes.py   (Multinomial NB, Laplace smoothing)
      │
      └──────────────► logistic_regression.py (sigmoid + BCE + GD + L2)
                                │
                                ▼
                         evaluate.py    (accuracy / precision / recall / F1)
```

## Project layout

```
review-sentiment-analysis/
├── data/
│   ├── generate_sample_data.py   # offline, realistic sample dataset
│   ├── reviews_train.csv         # generated (4,000 rows)
│   └── reviews_test.csv          # generated (1,000 rows)
├── src/
│   ├── preprocess.py             # tokenization + cleaning
│   ├── tfidf.py                  # TF-IDF from scratch
│   ├── naive_bayes.py            # Multinomial NB from scratch
│   ├── logistic_regression.py    # LR + gradient descent from scratch
│   ├── evaluate.py               # metrics from scratch
│   ├── train_baseline.py         # end-to-end driver
│   └── predict.py                # interactive inference
├── transformer/
│   └── train_distilbert.py       # optional PyTorch/HuggingFace fine-tune
├── results/metrics.json          # written by training run
├── requirements.txt
└── README.md
```

## Quick start

```bash
# 1. install (baseline needs only numpy + pandas)
pip install -r requirements.txt

# 2. generate the offline sample dataset
python data/generate_sample_data.py

# 3. train + evaluate the from-scratch models
python src/train_baseline.py

# 4. classify your own review
python src/predict.py "battery dies in an hour, total waste of money"
```

## Using the real Amazon Reviews dataset

The pipeline reads any CSV with `text,label` columns (`label`: 1 = positive,
0 = negative). To train on real data, download a dataset such as the
HuggingFace [`amazon_polarity`](https://huggingface.co/datasets/amazon_polarity)
corpus (~3.6M reviews, 1.5 GB), export it to that schema, and point the
scripts at it:

```bash
python src/train_baseline.py --train data/amazon_train.csv --test data/amazon_test.csv
```

## Deep-learning track (optional)

```bash
pip install torch transformers datasets
python transformer/train_distilbert.py --epochs 2
```

Fine-tunes `distilbert-base-uncased` for binary sentiment and saves the model
to `distilbert_review_model/`. Designed to run on Google Colab or Amazon
SageMaker if you don't have a local GPU.

## What I learned / implemented by hand

- Smoothed TF-IDF weighting and L2 row normalization
- Multinomial Naive Bayes with Laplace smoothing in log-space
- Numerically stable sigmoid, binary cross-entropy, and the analytic gradient
- Full-batch gradient descent with L2 regularization
- Precision / recall / F1 and confusion-matrix computation

## License

MIT
