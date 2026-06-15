#!/usr/bin/env python3
"""
Fine-tune a sentiment analysis model on local financial phrasebank data (data/financial_phrasebank/train.jsonl).
- Data format assumed: JSONL with fields: sentence and label (0,1,2).
- Uses a standard Transformer model (bert-base-uncased) for sequence classification with 3 labels.
- Includes a small smoke-test friendly path and optional trackio integration for monitoring.
- Pushes to Hugging Face Hub if credentials and hub_model_id are provided.
"""

import json
import random
import argparse
from typing import List

import numpy as np
try:
    import datasets
except Exception:
    datasets = None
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
    samples: List[dict] = []
    for item in lines:
        sent = item.get("sentence")
        if sent is None:
            continue
        label = item.get("label")
        if label is None:
            continue
        try:
            lid = int(label)
        except Exception:
            continue
        if lid not in {0,1,2}:
            continue
        samples.append({"text": str(sent), "label": int(lid)})

    if subset_size is not None:
        rnd = random.Random(random_seed)
        rnd.shuffle(samples)
        samples = samples[:subset_size]

    ds = Dataset.from_list(samples)
    total = len(ds)
    if total < 2:
        raise ValueError("Not enough samples in dataset for training. Need at least 2 samples.")
    train_size = max(1, int(0.8 * total))
    train_ds = ds.select(range(train_size))
    val_ds = ds.select(range(train_size, total))
    return train_ds, val_ds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset_size", type=int, default=None, help="Number of samples to use for training subset (smoke test).")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs.")
    parser.add_argument("--output_dir", type=str, default="./sst2-financial-full", help="Output directory for training artifacts")
    parser.add_argument("--model_name", type=str, default="bert-base-uncased", help="Pretrained model identifier")
    parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate for training")
    parser.add_argument("--batch_size", type=int, default=16, help="Per-device train batch size")
    parser.add_argument("--push_to_hub", action="store_true", help="Push to HF Hub after training")
    parser.add_argument("--hub_model_id", type=str, default=None, help="Hub model id to push to if push_to_hub is True")
    parser.add_argument("--trackio", action="store_true", help="Enable TrackIO tracking in training logs")
    parser.add_argument("--trackio_space_id", type=str, default=None, help="TrackIO Space ID for dashboard (env TRACKIO_SPACE_ID works too)")
    parser.add_argument("--trackio_project", type=str, default=None, help="TrackIO Project name for dashboard")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=3)

    train_ds, val_ds = load_local_financial_dataset(subset_size=args.subset_size, random_seed=42)
    print(f"Training samples: {len(train_ds)}, Validation samples: {len(val_ds)}")

    def tokenize(batch):
        return tokenizer(batch["text"], padding="max_length", truncation=True, max_length=128)

    train_ds = train_ds.map(tokenize, batched=True)
    val_ds = val_ds.map(tokenize, batched=True)

    # Keep only the needed columns: input_ids, attention_mask, label
    keep_cols = ["input_ids", "attention_mask", "label"]
    train_ds = train_ds.remove_columns([c for c in train_ds.column_names if c not in keep_cols])
    val_ds = val_ds.remove_columns([c for c in val_ds.column_names if c not in keep_cols])

    train_ds.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])
    val_ds.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])

    data_collator = DataCollatorWithPadding(tokenizer)

    def compute_metrics(eval_pred):
        import numpy as np
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        acc = (preds == labels).astype(float).mean()
        return {"accuracy": acc}

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        evaluation_strategy="epoch",
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        weight_decay=0.01,
        logging_dir=f"{args.output_dir}/logs",
        logging_strategy="steps",
        logging_steps=50,
        disable_tqdm=True,
        push_to_hub=args.push_to_hub,
        hub_model_id=args.hub_model_id if args.hub_model_id else None,
        report_to=["trackio"] if args.trackio else [],
        trackio_space_id=args.trackio_space_id,
        trackio_project=args.trackio_project,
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
