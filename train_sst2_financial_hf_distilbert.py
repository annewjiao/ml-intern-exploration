#!/usr/bin/env python3
"""
Fine-tune a 3-class sentiment model on local financial_phrasebank data using DistilBERT (lighter) via HF Transformers.
- Data format assumed: data/financial_phrasebank/train.jsonl with fields: sentence, label (0,1,2).
- Uses distilbert-base-uncased with a 3-label classifier.
- Includes a small smoke-test subset for quick validation.
- Tracks with TrackIO; can push to HF Hub if hub_model_id is provided.
"""

import json
import random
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


def main(subset_size: int | None = None, epochs: int = 3, output_dir: str = "./sst2-financial-distilbert", push_to_hub: bool = False, hub_model_id: str | None = None):
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=3)

    train_ds, val_ds = load_dataset_subset(subset_size=subset_size, random_seed=42)
    print(f"Train: {len(train_ds)} | Val: {len(val_ds)}")

    def tokenize(batch):
        return tokenizer(batch["text"], padding="max_length", truncation=True, max_length=128)

    train_ds = train_ds.map(tokenize, batched=True)
    val_ds = val_ds.map(tokenize, batched=True)

    keep_cols = ["input_ids", "attention_mask", "label"]
    train_ds = train_ds.remove_columns([c for c in train_ds.column_names if c not in keep_cols])
    val_ds = val_ds.remove_columns([c for c in val_ds.column_names if c not in keep_cols])
    train_ds = train_ds.rename_column("label", "labels")
    val_ds = val_ds.rename_column("label", "labels")

    train_ds.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
    val_ds.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

    data_collator = DataCollatorWithPadding(tokenizer)

    def compute_metrics(eval_pred):
        import numpy as np
        logits, labels = eval_pred
        preds = logits.argmax(dim=-1)
        acc = (preds == labels).astype(float).mean()
        return {"accuracy": acc}

    training_args = TrainingArguments(
        output_dir=output_dir,
        evaluation_strategy="epoch",
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        num_train_epochs=epochs,
        learning_rate=2e-5,
        weight_decay=0.01,
        logging_dir=f"{output_dir}/logs",
        logging_strategy="steps",
        logging_steps=20,
        disable_tqdm=True,
        push_to_hub=push_to_hub,
        hub_model_id=hub_model_id,
        report_to=["trackio"] if push_to_hub else [],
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
    trainer.save_model(output_dir)

    if push_to_hub:
        print("Pushed to hub (check the Hub URL).")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--subset_size", type=int, default=None)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--output_dir", type=str, default="./sst2-financial-distilbert")
    p.add_argument("--push_to_hub", action="store_true")
    p.add_argument("--hub_model_id", type=str, default=None)
    args = p.parse_args()
    main(subset_size=args.subset_size, epochs=args.epochs, output_dir=args.output_dir, push_to_hub=args.push_to_hub, hub_model_id=args.hub_model_id)
