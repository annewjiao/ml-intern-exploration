#!/usr/bin/env python3
import argparse
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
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


def run_config(cfg):
    model_name = cfg["model_name"]
    max_len = cfg["max_len"]
    train_batch = cfg["train_batch"]
    eval_batch = cfg["eval_batch"]
    epochs = cfg["epochs"]
    lr = cfg["lr"]
    output_dir = f"fin_sentiment_{model_name.split('/')[-1]}_config{cfg['id']}"

    ds = load_dataset('atrost/financial_phrasebank', 'default')
    train_ds = ds['train']
    valid_ds = ds['validation']

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    train_tok = train_ds.map(lambda b: tokenize(b, tokenizer, max_len), batched=True)
    valid_tok = valid_ds.map(lambda b: tokenize(b, tokenizer, max_len), batched=True)

    if 'label' in train_tok.column_names:
        train_tok = train_tok.rename_column('label','labels')
    if 'label' in valid_tok.column_names:
        valid_tok = valid_tok.rename_column('label','labels')

    train_tok.set_format('torch', columns=["input_ids","attention_mask","labels"])
    valid_tok.set_format('torch', columns=["input_ids","attention_mask","labels"])

    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=3)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device)

    # Compatibility: older transformers may not support evaluation_strategy; try to use eval_strategy if available
    args_dict = {
        'output_dir': output_dir,
        'per_device_train_batch_size': train_batch,
        'per_device_eval_batch_size': eval_batch,
        'num_train_epochs': epochs,
        'learning_rate': lr,
        'logging_strategy': 'steps',
        'logging_steps': 50,
        'disable_tqdm': True,
        'load_best_model_at_end': True,
        'metric_for_best_model': 'accuracy',
        'greater_is_better': True,
        'save_strategy': 'epoch',
    }
    # Build TrainingArguments with flexible kwargs
    try:
        args = TrainingArguments(**args_dict, eval_strategy='epoch')
    except TypeError:
        # Fallback for older API
        args = TrainingArguments(**args_dict)

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_tok,
        eval_dataset=valid_tok,
        compute_metrics=compute_metrics,
    )

    print(f"Starting config {cfg['id']}: {model_name} max_len={max_len} epochs={epochs} lr={lr}")
    trainer.train()
    eval_res = trainer.evaluate()
    print("Eval results:", eval_res)
    best = eval_res.get('eval_accuracy') or eval_res.get('accuracy')
    return best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=int, choices=[1,2,3], default=1)
    args = parser.parse_args()

    configs = {
        1: {"id":1, "model_name":"bert-base-uncased", "max_len":64, "train_batch":16, "eval_batch":16, "epochs":4, "lr":2e-5},
        2: {"id":2, "model_name":"distilbert-base-uncased", "max_len":64, "train_batch":16, "eval_batch":16, "epochs":4, "lr":2e-5},
        3: {"id":3, "model_name":"bert-base-uncased", "max_len":64, "train_batch":8, "eval_batch":16, "epochs":3, "lr":3e-5}
    }

    cfg = configs[args.config]
    best_acc = run_config(cfg)
    print(f"Config {cfg['id']} best validation accuracy: {best_acc}")


if __name__ == '__main__':
    main()
