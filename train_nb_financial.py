#!/usr/bin/env python3
"""
Pure-Python Naive Bayes sentiment classifier for the 3-class financial_phrasebank dataset.
- Data format: data/financial_phrasebank/train.jsonl with fields: sentence, label (0,1,2).
- Trains on a subset (smoke test) and evaluates on a held-out validation split.
- No external ML libraries required.
- Saves a simple NB model to disk for reuse.
"""
import json
import random
import math
import pickle
import re
from typing import List, Dict, Tuple

DATA_PATH = "data/financial_phrasebank/train.jsonl"

WORD_RE = re.compile(r"[A-Za-z']+")


def load_dataset(subset_size: int | None = None, seed: int = 42) -> List[Dict]:
    with open(DATA_PATH, 'r', encoding='utf-8') as f:
        lines = [json.loads(line) for line in f if line.strip()]
    samples = []
    for item in lines:
        text = item.get("sentence") or item.get("text")
        label = item.get("label")
        if text is None or label is None:
            continue
        try:
            lbl = int(label)
        except Exception:
            continue
        if lbl not in {0,1,2}:
            continue
        samples.append({"text": text, "label": lbl})
    if subset_size is not None:
        rnd = random.Random(seed)
        rnd.shuffle(samples)
        samples = samples[:subset_size]
    return samples


def tokenize(text: str) -> List[str]:
    return [w.lower() for w in WORD_RE.findall(text) if w.isalpha()]


def train_nb(train_texts: List[str], train_labels: List[int], alpha: float = 1.0) -> Dict:
    # build vocabulary and counts per class
    vocab = set()
    word_counts = {0: {}, 1: {}, 2: {}}
    class_totals = {0: 0, 1: 0, 2: 0}
    priors = {0: 0.0, 1: 0.0, 2: 0.0}
    n_docs = len(train_texts)
    for t, y in zip(train_texts, train_labels):
        toks = tokenize(t)
        class_totals[y] += len(toks)
        for w in toks:
            vocab.add(w)
            word_counts[y][w] = word_counts[y].get(w, 0) + 1
        priors[y] += 1
    # convert priors to probabilities
    for c in range(3):
        priors[c] = priors[c] / n_docs if n_docs>0 else 0.0
    # compute conditional log-probabilities with Laplace smoothing
    vocab_size = len(vocab) if len(vocab)>0 else 1
    cond = {0: {}, 1: {}, 2: {}}
    for c in range(3):
        total = class_totals[c] + alpha * vocab_size
        for w in vocab:
            count = word_counts[c].get(w, 0)
            cond[c][w] = (count + alpha) / total
    model = {
        'vocab': sorted(vocab),
        'priors': priors,
        'cond': cond,
        'alpha': alpha,
        'vocab_size': vocab_size
    }
    return model


def predict_nb(model: Dict, text: str) -> int:
    toks = tokenize(text)
    scores = {}
    for c in range(3):
        logp = math.log(model['priors'][c] + 1e-12)
        for w in toks:
            if w in model['cond'][c]:
                prob = model['cond'][c][w]
            else:
                prob = model['alpha'] / (sum(model['cond'][c].values()) + model['vocab_size'] * model['alpha'])
            logp += math.log(max(1e-12, prob))
        scores[c] = logp
    return max(scores, key=scores.get)


def evaluate(model: Dict, texts: List[str], labels: List[int]) -> float:
    correct = 0
    for t, y in zip(texts, labels):
        pred = predict_nb(model, t)
        if pred == y:
            correct += 1
    return correct / len(texts) if len(texts)>0 else 0.0


def main(subset_size: int | None = None, random_seed: int = 42, test_split: float = 0.2, output_model: str = "nb_financial_model.pkl"):
    samples = load_dataset(subset_size=subset_size, seed=random_seed)
    if len(samples) < 2:
        raise SystemExit("Not enough data to train NB model")
    texts = [s['text'] for s in samples]
    labels = [s['label'] for s in samples]

    # train/validation split
    random.Random(random_seed).shuffle(samples)
    cut = max(1, int((1 - test_split) * len(samples)))
    train = samples[:cut]
    val = samples[cut:]
    train_texts = [s['text'] for s in train]
    train_labels = [s['label'] for s in train]
    val_texts = [s['text'] for s in val]
    val_labels = [s['label'] for s in val]

    model = train_nb(train_texts, train_labels, alpha=1.0)
    acc = evaluate(model, val_texts, val_labels)
    print(f"NB Financial 3-class validation accuracy: {acc:.4f}")
    with open(output_model, 'wb') as f:
        pickle.dump(model, f)
    print(f"NB model saved to {output_model}")


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--subset_size', type=int, default=None)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--test_split', type=float, default=0.2)
    p.add_argument('--output_model', type=str, default='nb_financial_model.pkl')
    args = p.parse_args()
    main(subset_size=args.subset_size, random_seed=args.seed, test_split=args.test_split, output_model=args.output_model)
