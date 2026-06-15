#!/usr/bin/env python3
"""
Cleaner HF Trainer-based fine-tuning for Financial Phrase Bank 3-class sentiment.
- Uses bert-base-uncased by default.
- No external hf_jobs; runs locally on available GPU.
- Expects: --model_name (e.g., bert-base-uncased), --max_len, --train_batch, --eval_batch, --epochs, --lr, --output_dir
"""
import argparse
from datasets import load_dataset
from transformers import (AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer)
import torch
import numpy as np

def tokenize(batch, tokenizer, max_len):
    return tokenizer(batch["sentence"], padding="max_length", truncation=True, max_length=max_len)

def compute_metrics(pred):
    preds = pred.predictions
    labels = pred.label_ids
    preds = np.argmax(preds, axis=1)
    acc = (preds == labels).mean()
    return {"accuracy": float(acc)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_name', type=str, default='bert-base-uncased')
    parser.add_argument('--max_len', type=int, default=64)
    parser.add_argument('--train_batch', type=int, default=16)
    parser.add_argument('--eval_batch', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=4)
    parser.add_argument('--lr', type=float, default=2e-5)
    parser.add_argument('--output_dir', type=str, default='fin_sentiment_trainer')
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    ds = load_dataset('atrost/financial_phrasebank', 'default')
    train_ds = ds['train']
    valid_ds = ds['validation']

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    train_tok = train_ds.map(lambda b: tokenize(b, tokenizer, args.max_len), batched=True)
    valid_tok = valid_ds.map(lambda b: tokenize(b, tokenizer, args.max_len), batched=True)

    # Ensure labels column is named 'labels' for HF trainer
    if 'label' in train_tok.column_names:
        train_tok = train_tok.rename_column('label', 'labels')
    if 'label' in valid_tok.column_names:
        valid_tok = valid_tok.rename_column('label', 'labels')

    # Remove unused columns and set format
    keep_cols = ['input_ids', 'attention_mask', 'labels']
    for col in list(train_tok.column_names):
        if col not in ['input_ids','attention_mask','labels']:
            train_tok = train_tok.remove_columns(col)
    for col in list(valid_tok.column_names):
        if col not in ['input_ids','attention_mask','labels']:
            valid_tok = valid_tok.remove_columns(col)

    train_tok.set_format("torch", columns=["input_ids","attention_mask","labels"])
    valid_tok.set_format("torch", columns=["input_ids","attention_mask","labels"])
    valid_tok.set_format(type(valid_tok), columns=valid_tok.column_names)

    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=3)
    model.to(device)

    args_tr = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.train_batch,
        per_device_eval_batch_size=args.eval_batch,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        evaluation_strategy='epoch',
        logging_strategy='steps',
        logging_steps=50,
        disable_tqdm=True,
        load_best_model_at_end=True,
        metric_for_best_model='accuracy',
        greater_is_better=True,
        save_strategy='epoch',
    )

    trainer = Trainer(
        model=model,
        args=args_tr,
        train_dataset=train_tok,
        eval_dataset=valid_tok,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    eval_res = trainer.evaluate()
    print("Eval results:", eval_res)
    return 0

if __name__ == '__main__':
    main()
