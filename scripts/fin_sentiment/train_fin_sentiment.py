#!/usr/bin/env python3
"""
Train a small LLM (BERT-family) for financial sentiment analysis on Financial Phrase Bank (3-class).
This script supports multiple configurations and reports validation accuracy after each run.
It is designed for local, single-machine execution (no hf_jobs) with a GPU if available.
"""
import os
import sys
from dataclasses import dataclass
from typing import Optional

import numpy as np
from datasets import load_dataset
from transformers import (AutoTokenizer, AutoModelForSequenceClassification, BertForSequenceClassification,
                          DistilBertForSequenceClassification, BertTokenizer, DistilBertTokenizer,
                          TrainingArguments, Trainer, GlueDataTrainingArguments)
from transformers.trainer_utils import is_main_process
from sklearn.metrics import accuracy_score

# Simple helper to map HF dataset; returns tokenized dataset

def tokenize_function(tokenizer, max_len):
    def _fn(batch):
        # The Financial Phrase Bank dataset uses 'sentence' as the text column
        text = batch.get('sentence') or batch.get('text') or batch.get('title')
        return tokenizer(text, padding='max_length', truncation=True, max_length=max_len)
    return _fn


def compute_metrics(p):
    preds = p.predictions
    if isinstance(preds, tuple):
        preds = preds[0]
    preds = np.argmax(preds, axis=1)
    labels = p.label_ids
    acc = accuracy_score(labels, preds)
    return {"accuracy": acc}


def main(argv):
    # Simple CLI-like argument parsing (positional for ease)
    # Expected: python train_fin_sentiment.py <config_idx> [--subset N]
    if len(argv) < 2:
        print("Usage: train_fin_sentiment.py <config_idx> [--subset N], where config_idx in {1,2,3}")
        return 1
    cfg_idx = int(argv[1])
    subset = 0
    # parse optional --subset
    for i in range(2, len(argv)):
        if argv[i] == "--subset" and i+1 < len(argv):
            subset = int(argv[i+1])

    # Validate dataset exists (will raise if not)
    dataset = load_dataset("atrost/financial_phrasebank", "default")  # train/validation/test
    # Plane config per index
    # Config 1: Baseline BERT-medium-ish settings
    configs = {
        1: {
            "model_name": "bert-base-uncased",
            "max_len": 64,
            "batch_size": 16,
            "epochs": 4,
            "lr": 2e-5,
            "warmup_ratio": 0.2,
            "use_distil": False,
            "grad_accum": 1,
            "notes": "Baseline BERT fine-tune on FPHB 3-class"
        },
        2: {
            "model_name": "distilbert-base-uncased",
            "max_len": 64,
            "batch_size": 16,
            "epochs": 4,
            "lr": 2e-5,
            "warmup_ratio": 0.2,
            "use_distil": True,
            "grad_accum": 1,
            "notes": "DistilBERT baseline for compact model"
        },
        3: {
            "model_name": "bert-base-uncased",
            "max_len": 64,
            "batch_size": 8,
            "epochs": 4,
            "lr": 3e-5,
            "warmup_ratio": 0.15,
            "use_distil": False,
            "grad_accum": 2,
            "notes": "Smaller effective batch via gradient_accumulation"
        }
    }

    if cfg_idx not in configs:
        print(f"Unknown config {cfg_idx}. Choose 1, 2 or 3.")
        return 1

    cfg = configs[cfg_idx]

    # Subset handling for quick iteration
    if subset and subset > 0:
        train_ds = dataset["train"].shuffle(seed=42).select(range(subset))
        valid_ds = dataset["validation"].shuffle(seed=42).select(range(min(subset, 200)))  # small val subset
    else:
        train_ds = dataset["train"]
        valid_ds = dataset["validation"]

    # Choose tokenizer and model
    model_name = cfg["model_name"]
    max_len = cfg["max_len"]
    batch_size = cfg["batch_size"]
    epochs = cfg["epochs"]
    lr = cfg["lr"]
    warmup = cfg["warmup_ratio"]
    grad_acc = cfg["grad_accum"]

    # Load tokenizer and model according to selected model type
    if cfg["use_distil"]:
        tokenizer = DistilBertTokenizer.from_pretrained(model_name)
        model = DistilBertForSequenceClassification.from_pretrained(model_name, num_labels=3)
    else:
        tokenizer = BertTokenizer.from_pretrained(model_name)
        model = BertForSequenceClassification.from_pretrained(model_name, num_labels=3)

    # Tokenize datasets
    tokenized_train = train_ds.map(lambda batch: tokenize_function(tokenizer, max_len)(batch), batched=True)
    tokenized_valid = valid_ds.map(lambda batch: tokenize_function(tokenizer, max_len)(batch), batched=True)

    # Rename label column to 'labels' expected by Trainer
    if 'label' in tokenized_train.column_names:
        tokenized_train = tokenized_train.rename_column('label','labels')
    if 'label' in tokenized_valid.column_names:
        tokenized_valid = tokenized_valid.rename_column('label','labels')

    tokenized_train = tokenized_train.remove_columns([c for c in tokenized_train.column_names if c not in ["input_ids","attention_mask","token_type_ids","labels"]]) if 'token_type_ids' in tokenized_train.column_names else tokenized_train
    tokenized_valid = tokenized_valid.remove_columns([c for c in tokenized_valid.column_names if c not in ["input_ids","attention_mask","token_type_ids","labels"]]) if 'token_type_ids' in tokenized_valid.column_names else tokenized_valid

    tokenized_train.set_format("torch")
    tokenized_valid.set_format("torch")

    # Training arguments
    from transformers import DataCollatorWithPadding
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    args = TrainingArguments(
        output_dir=f"fin_sentiment_{cfg_idx}_{model_name.split('/')[-1]}",
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=epochs,
        learning_rate=lr,
        warmup_ratio=warmup,
        eval_strategy="epoch",
        logging_strategy="steps",
        logging_steps=50,
        disable_tqdm=True,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        greater_is_better=True,
        save_strategy="epoch"
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_valid,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    print(f"Running config {cfg_idx}: model={model_name}, max_len={max_len}, batch={batch_size}, epochs={epochs}, lr={lr}")
    trainer.train()
    eval_result = trainer.evaluate()
    print("Validation results:", eval_result)
    # Persist accuracy for the caller to parse
    with open(f"fin_sentiment_config_{cfg_idx}.txt", "w") as f:
        acc = eval_result.get("eval_accuracy") or eval_result.get("accuracy") or eval_result.get("eval_acc")
        f.write(str(acc))
    return 0

if __name__ == "__main__":
    sys.exit(main(sys.argv))
