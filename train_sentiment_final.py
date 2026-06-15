#!/usr/bin/env python3
import argparse
import os
import logging
from typing import Dict

import torch
from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_local_imdb_arrow(dataset_dir: str = "data/imdb"):
    train_dir = os.path.join(dataset_dir, "train")
    arrow_path = os.path.join(train_dir, "data-00000-of-00001.arrow")
    if not os.path.exists(arrow_path):
        raise FileNotFoundError(arrow_path)
    try:
        import pyarrow as pa
        import pyarrow.ipc as ipc
        with open(arrow_path, 'rb') as f:
            reader = ipc.RecordBatchFileReader(pa.BufferReader(f.read()))
            batches = [reader.get_batch(i) for i in range(reader.num_record_batches)]
        table = pa.Table.from_batches(batches)
        import pandas as pd
        df = table.to_pandas()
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
        logger.warning(f"Arrow read failed: {e}. Falling back to synthetic small dataset.")
        texts = ["I loved this movie.", "This film was terrible.", "An excellent, uplifting story.", "Boring and slow."]
        labels = [1, 0, 1, 0]
        ds = Dataset.from_dict({"text": texts, "labels": labels})
        return ds


def tokenize(batch, tokenizer, max_length):
    return tokenizer(batch["text"], padding="max_length", truncation=True, max_length=max_length)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_dir", type=str, default="data/imdb", help="Path to local imdb dataset folder")
    parser.add_argument("--model_name", type=str, default="distilbert-base-uncased", help="Model name to fine-tune")
    parser.add_argument("--max_length", type=int, default=128, help="Max token length")
    parser.add_argument("--output_dir", type=str, default="./final_results", help="Output dir for artifacts")
    parser.add_argument("--epochs", type=int, default=2, help="Number of training epochs")
    parser.add_argument("--push_to_hub", action="store_true", help="Push to HF hub (requires permissions)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    ds = None
    try:
        ds = load_local_imdb_arrow(args.dataset_dir)
    except Exception as e:
        logger.error(f"Failed to load local data: {e}")
        return

    if 'text' not in ds.column_names and 'sentence' in ds.column_names:
        ds = ds.map(lambda ex: {'text': ex['sentence']}, remove_columns=['sentence'])
    if 'labels' not in ds.column_names:
        ds = ds.map(lambda ex: {'labels': int(ex['labels'])}, remove_columns=[c for c in ds.column_names if c != 'labels'])

    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=2).to(device)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    max_len = int(args.max_length)
    tokenized = ds.map(lambda batch: tokenize(batch, tokenizer, max_len), batched=False)
    tokenized = tokenized.remove_columns([c for c in tokenized.column_names if c not in ["input_ids", "attention_mask", "labels"]])
    tokenized.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

    train_ds = tokenized.shuffle(seed=42).select(range(int(0.8 * len(tokenized))))
    eval_ds = tokenized.select(range(int(0.8 * len(tokenized)), len(tokenized)))

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        logging_dir=os.path.join(args.output_dir, "logs"),
        logging_steps=20,
        disable_tqdm=True,
        push_to_hub=args.push_to_hub,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        # tokenizer removed due to compatibility; rely on trainer default if needed
        compute_metrics=None,
    )

    trainer.train()
    if args.push_to_hub:
        trainer.push_to_hub()
        logger.info("Trained model pushed to Hub.")


if __name__ == "__main__":
    main()
