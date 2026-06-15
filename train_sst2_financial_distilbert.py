#!/usr/bin/env python3
"""
Fine-tune a 3-class sentiment model on local financial_phrasebank data using DistilBERT (lighter) via HF Transformers.
- Data format assumed: data/financial_phrasebank/train.jsonl with fields: sentence, label (0,1,2).
- Uses distilbert-base-uncased with a 3-label classifier.
- Includes a small smoke-test path for quick validation on subsets.
- Pushes to Hugging Face Hub if credentials/hub_model_id provided.
"""

import json
import random
import argparse
from typing import List

from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, DataCollatorWithPadding
from transformers import TrainingArguments, Trainer

DATA_PATH = "data/financial_phrasebank/train.jsonl"


def load_dataset_subset(subset_size: int | None = None, random_seed: int = 42):
    samples: List[dict] = []
    with open(DATA_PATH, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            sent = obj.get("sentence")
            label = obj.get("label")
            if sent is None or label is None:
                continue
            samples.append({"text": str(sent), "label": int(label)})
    if subset_size is not None:
        rnd = random.Random(random_seed)
        rnd.shuffle(samples)
        samples = samples[:subset_size]
    ds = Dataset.from_list(samples)
    total = len(ds)
    if total < 2:
        raise ValueError("Not enough samples for training")
    train_size = max(1, int(0.8 * total))
    train_ds = ds.select(range(train_size))
    val_ds = ds.select(range(train_size, total))
    return train_ds, val_ds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset_size", type=int, default=None, help="Number of samples for smoke test")
    parser.add_argument("--epochs", type=int, default=2, help="Number of training epochs")
    parser.add_argument("--output_dir", type=str, default="./sst2-financial-distilbert", help="Output dir")
    parser.add_argument("--model_name", type=str, default="distilbert-base-uncased", help="Model name from HF hub")
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--bs", type=int, default=16)
    parser.add_argument("--push_to_hub", action="store_true")
    parser.add_argument("--hub_model_id", type=str, default=None)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=3)

    train_ds, val_ds = load_dataset_subset(subset_size=args.subset_size, random_seed=42)
    print(f"Train {len(train_ds)} samples | Val {len(val_ds)} samples")

    def tokenize(batch):
        return tokenizer(batch["text"], padding="max_length", truncation=True, max_length=128)

    train_ds = train_ds.map(tokenize, batched=True)
    val_ds = val_ds.map(tokenize, batched=True)

    keep_cols = ["input_ids", "attention_mask", "label"]
    train_ds = train_ds.remove_columns([c for c in train_ds.column_names if c not in keep_cols])
    val_ds = val_ds.remove_columns([c for c in val_ds.column_names if c not in keep_cols])

    train_ds.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])
    val_ds.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])

    data_collator = DataCollatorWithPadding(tokenizer)

    def compute_metrics(eval_pred):
        import numpy as np
        logits, labels = eval_pred
        preds = logits.argmax(-1)
        accuracy = (preds == labels).astype(float).mean()
        return {"accuracy": accuracy}

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        evaluation_strategy="epoch",
        per_device_train_batch_size=args.bs,
        per_device_eval_batch_size=args.bs,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        weight_decay=0.01,
        logging_dir=f"{args.output_dir}/logs",
        logging_strategy="steps",
        logging_steps=10,
        disable_tqdm=True,
        push_to_hub=args.push_to_hub,
        hub_model_id=args.hub_model_id if args.hub_model_id else None,
        report_to=["trackio"] if args.push_to_hub else [],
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
        print("Pushed to hub (check the Hub URL).")


if __name__ == "__main__":
    main()
