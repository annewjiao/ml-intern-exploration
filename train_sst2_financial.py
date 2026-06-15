#!/usr/bin/env python3
"""
Fine-tune a sentiment analysis model on local financial phrasebank data (data/financial_phrasebank/train.jsonl).
- Data format assumed: JSONL with fields: sentence, label (1/2).
- Maps label to 0/1 (label-1).
- Uses a standard Transformer model (bert-base-uncased) for sequence classification.
- Supports a small smoke test on a subset for quick validation.
- Pushes to Hugging Face Hub if credentials are available.
"""

import json
import random
import argparse
from typing import Dict, List

import datasets
import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)


def load_local_financial_dataset(subset_size: int = None, random_seed: int = 42):
    path = "data/financial_phrasebank/train.jsonl"
    with open(path, "r", encoding="utf-8") as f:
        lines = [json.loads(line) for line in f if line.strip()]
    # Normalize fields to expected keys: text and label
    samples = []
    for item in lines:
        sent = item.get("sentence") or item.get("text") or item.get("prompt")
        label = item.get("label")
        if sent is None or label is None:
            continue
        # Convert label to 0/1
        try:
            lid = int(label)
        except Exception:
            continue
        # SST-like binary sentiment label encoding: 1/2 -> 0/1
        y = bool(lid - 1)
        samples.append({"text": str(sent), "label": int(y)})

    if subset_size is not None:
        rnd = random.Random(random_seed)
        rnd.shuffle(samples)
        samples = samples[:subset_size]

    # Build a HuggingFace dataset
    ds = Dataset.from_list(samples)
    # Ensure 'text' and 'label' columns exist
    if "text" not in ds.column_names or "label" not in ds.column_names:
        raise ValueError("Dataset missing required columns: text, label")
    # Simple train/val split if data is large
    total = len(ds)
    if total < 2:
        raise ValueError("Not enough samples in dataset for training.")
    train_size = max(1, int(0.8 * total))
    train_ds = ds.select(range(train_size))
    val_ds = ds.select(range(train_size, total))
    return train_ds, val_ds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset_size", type=int, default=None, help="Number of samples to use for smoke test")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs")
    parser.add_argument("--output_dir", type=str, default="./finetune-sst2-financial-bert", help="Output directory for training artifacts")
    parser.add_argument("--push_to_hub", action="store_true", help="Push the trained model to HF Hub")
    parser.add_argument("--hub_model_id", type=str, default=None, help="Hub model ID to push to if push_to_hub")
    args = parser.parse_args()

    print("Loading tokenizer and model...")
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    model = AutoModelForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=2)

    # Prepare dataset
    train_ds, val_ds = load_local_financial_dataset(subset_size=args.subset_size, random_seed=42)
    print(f"Train samples: {len(train_ds)}, Val samples: {len(val_ds)}")

    def tokenize(batch):
        return tokenizer(batch["text"], padding="max_length", truncation=True, max_length=128)

    train_ds = train_ds.map(tokenize, batched=True)
    val_ds = val_ds.map(tokenize, batched=True)

    train_ds = train_ds.remove_columns([c for c in train_ds.column_names if c not in ["input_ids", "attention_mask", "label"]])
    val_ds = val_ds.remove_columns([c for c in val_ds.column_names if c not in ["input_ids", "attention_mask", "label"]])

    train_ds.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])
    val_ds.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])

    data_collator = DataCollatorWithPadding(tokenizer)

    def compute_metrics(eval_pred):
        import numpy as np
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)
        accuracy = (predictions == labels).astype(float).mean()
        return {"accuracy": accuracy}

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        evaluation_strategy="epoch",
        per_device_train_batch_size=8,
        per_device_eval_batch_size=16,
        num_train_epochs=args.epochs,
        learning_rate=2e-5,
        weight_decay=0.01,
        logging_dir=f"{args.output_dir}/logs",
        logging_strategy="steps",
        logging_steps=10,
        disable_tqdm=True,
        push_to_hub=args.push_to_hub,
        hub_model_id=args.hub_model_id if args.hub_model_id else None,
        report_to=["trackio"] if True else [],
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    print("Starting training...")
    trainer.train()
    print("Evaluating on validation set...")
    results = trainer.evaluate()
    print("Eval results:", results)

    print("Saving final model...")
    trainer.save_model(args.output_dir)

    if args.push_to_hub:
        print("Pushed to hub (please check hub URL and permissions).")


if __name__ == "__main__":
    main()
