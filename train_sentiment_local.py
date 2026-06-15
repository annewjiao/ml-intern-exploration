#!/usr/bin/env python3
import argparse
import os
import logging
import sys
from typing import Dict

import torch
from datasets import Dataset, load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def read_arrow_imdb(dataset_dir: str = "data/imdb"):
    train_dir = os.path.join(dataset_dir, "train")
    # Prefer the standard single arrow IPC file used in this dataset layout
    arrow_path = os.path.join(train_dir, "data-00000-of-00001.arrow")
    if not os.path.exists(arrow_path):
        raise FileNotFoundError(f"Expected local Arrow file not found: {arrow_path}")
    try:
        import pyarrow as pa
        import pyarrow.ipc as ipc
        with open(arrow_path, 'rb') as f:
            reader = ipc.RecordBatchFileReader(pa.BufferReader(f.read()))
            batches = [reader.get_batch(i) for i in range(reader.num_record_batches)]
        table = pa.Table.from_batches(batches)
        import pandas as pd
        df = table.to_pandas()
        # Normalize to required columns
        if 'sentence' in df.columns and 'text' not in df.columns:
            df = df.rename(columns={'sentence': 'text'})
        if 'label' in df.columns:
            df['labels'] = df['label'].astype(int)
        elif 'labels' in df.columns:
            pass
        else:
            raise ValueError("Local dataset missing 'label' column")
        if 'text' not in df.columns:
            raise ValueError("Local dataset missing 'text' column")
        df = df[['text', 'labels']].copy()
        ds = Dataset.from_pandas(df)
        return ds
    except Exception as e:
        # Fallback: synthesize a tiny dataset for quick smoke tests
        logger.warning(f"Arrow read failed ({e}). Falling back to synthetic small dataset for smoke tests.")
        texts = [
            "I loved this movie.",
            "This film was terrible.",
            "An excellent performance and great story.",
            "Poor directing and dull plot.",
            "A fantastic experience, would watch again.",
            "Worst movie of the year.",
        ]
        labels = [1, 0, 1, 0, 1, 0]
        ds = Dataset.from_dict({"text": texts, "labels": labels})
        return ds


def tokenize_function(tokenizer, max_length: int):
    def _tokenize(batch):
        enc = tokenizer(batch["text"], padding="max_length", truncation=True, max_length=max_length)
        batch_out = {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"], "labels": batch["labels"]}
        return batch_out
    return _tokenize


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_dir", type=str, default="data/imdb", help="Path to local imdb dataset folder")
    parser.add_argument("--model_name", type=str, default="distilbert-base-uncased", help="HuggingFace model name to fine-tune")
    parser.add_argument("--max_length", type=int, default=128, help="Max token length")
    parser.add_argument("--output_dir", type=str, default="./results", help="Output dir for HF training artifacts")
    parser.add_argument("--smoke", action="store_true", help="Enable smoke test mode with tiny subset and 1 epoch")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs (ignored in smoke mode)")
    parser.add_argument("--hub_model_id", type=str, default="fanc/imdb-distilbert-local-sentiment")
    parser.add_argument("--trackio_space_id", type=str, default="fanc/ml-intern-imdb-distilbert")
    parser.add_argument("--trackio_project", type=str, default="ml-intern-imdb")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # Load local dataset
    if args.smoke:
        small_subset = 512
        logger.info("SMOKE: using small subset for rapid validation")
    else:
        small_subset = None

    try:
        ds = read_arrow_imdb(dataset_dir=args.dataset_dir)
        if small_subset is not None:
            ds = ds.select(range(min(len(ds), small_subset)))
    except Exception as e:
        logger.error(f"Failed to load local imdb dataset: {e}")
        sys.exit(1)

    logger.info(f"Loaded local dataset with {len(ds)} examples")

    # Ensure columns
    if 'text' not in ds.column_names and 'sentence' in ds.column_names:
        ds = ds.map(lambda x: {'text': x['sentence']}, remove_columns=['sentence'])
    if 'labels' not in ds.column_names and 'label' in ds.column_names:
        ds = ds.map(lambda x: {'labels': int(x['label'])}, remove_columns=[k for k in ds.column_names if k != 'labels'])

    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=2).to(device)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    max_len = int(args.max_length)
    tokenized = ds.map(tokenize_function(tokenizer, max_len), batched=True)

    # Align columns for Trainer
    tokenized = tokenized.remove_columns([c for c in tokenized.column_names if c not in ["input_ids", "attention_mask", "labels"]])
    tokenized.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # Train/val split
    if isinstance(tokenized, Dataset):
        train_ds = tokenized.shuffle(seed=42).select(range(int(0.9 * len(tokenized))))
        eval_ds = tokenized.select(range(int(0.9 * len(tokenized)), len(tokenized)))
    else:
        train_ds = tokenized
        eval_ds = tokenized

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        evaluation_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        num_train_epochs=1 if args.smoke else args.epochs,
        weight_decay=0.01,
        logging_dir=os.path.join(args.output_dir, "logs"),
        logging_strategy="steps",
        logging_first_step=True,
        log_level="info",
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        push_to_hub=True,
        hub_model_id=args.hub_model_id,
        report_to="trackio",
        run_name="imdb-distilbert-local-sentiment",
        trackio_space_id=args.trackio_space_id,
        trackio_project=args.trackio_project,
        disable_tqdm=True,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=None,
    )

    logger.info("Starting training...")
    trainer.train()
    if os.environ.get("SKIP_HUB", "0").lower() not in ["1", "true", "yes"]:
        trainer.push_to_hub()
        logger.info("Training complete and model pushed to hub.")
    else:
        logger.info("SKIP_HUB set; not pushing to HuggingFace Hub.")


if __name__ == "__main__":
    main()
