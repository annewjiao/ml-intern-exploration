#!/usr/bin/env python3
"""
Lightweight sentiment analysis fine-tuning alternative: Scikit-learn baseline on the financial_phrasebank dataset.
- Data format: data/financial_phrasebank/train.jsonl with fields: sentence, label (0,1,2).
- Uses TfidfVectorizer + LogisticRegression (multiclass) as a quick smoke test without PyTorch.
- Performs a stratified split to create a validation set.
- Outputs accuracy on the validation split and saves the trained model to disk for reuse.
"""
import json
import random
from typing import List

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
import joblib


DATA_PATH = "data/financial_phrasebank/train.jsonl"


def load_dataset(path: str):
    samples: List[dict] = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            sent = obj.get('sentence') or obj.get('text') or obj.get('text_input') or obj.get('content')
            label = obj.get('label')
            if sent is None or label is None:
                continue
            samples.append({'text': str(sent), 'label': int(label)})
    return samples


def main(subset_size: int = None, test_size: float = 0.2, random_seed: int = 42, C: float = 1.0, max_features: int = 5000):
    data = load_dataset(DATA_PATH)
    if subset_size is not None:
        random.Random(random_seed).shuffle(data)
        data = data[:subset_size]
    texts = [d['text'] for d in data]
    labels = [d['label'] for d in data]

    # Stratified split to preserve label distribution
    X_train, X_val, y_train, y_val = train_test_split(texts, labels, test_size=test_size, random_state=random_seed, stratify=labels)

    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(stop_words='english', ngram_range=(1, 2), max_features=max_features)),
        ('clf', LogisticRegression(max_iter=1000, C=C))
    ])

    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_val)
    acc = accuracy_score(y_val, preds)

    print(f"Validation accuracy (TF-IDF + LogisticRegression, C={C}, max_features={max_features}): {acc:.4f}")
    # Save artifacts
    joblib.dump(pipeline, 'sst2_financial_sklearn_pipeline.joblib')
    print("Saved pipeline to sst2_financial_sklearn_pipeline.joblib")


if __name__ == '__main__':
    # Simple CLI to allow quick smoke run
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--subset_size', type=int, default=None)
    p.add_argument('--test_size', type=float, default=0.2)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--C', type=float, default=1.0)
    p.add_argument('--max_features', type=int, default=5000)
    args = p.parse_args()
    main(subset_size=args.subset_size, test_size=args.test_size, random_seed=args.seed, C=args.C, max_features=args.max_features)
