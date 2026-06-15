#!/usr/bin/env python3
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


def main():
    model_name = "bert-base-uncased"
    max_len = 64
    train_batch = 16
    eval_batch = 32
    epochs = 3
    lr = 2e-5
    output_dir = "fin_sentiment_trainer2"
    train_subset = 1500
    valid_subset = 300

    ds = load_dataset('atrost/financial_phrasebank', 'default')
    train_ds = ds['train'].select(range(train_subset))
    valid_ds = ds['validation'].select(range(valid_subset))

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    train_tok = train_ds.map(lambda b: tokenize(b, tokenizer, max_len), batched=True)
    valid_tok = valid_ds.map(lambda b: tokenize(b, tokenizer, max_len), batched=True)

    if 'label' in train_tok.column_names:
        train_tok = train_tok.rename_column('label','labels')
    if 'label' in valid_tok.column_names:
        valid_tok = valid_tok.rename_column('label','labels')

    train_tok.set_format(type(train_tok), columns=["input_ids","attention_mask","labels"])
    valid_tok.set_format(type(valid_tok), columns=["input_ids","attention_mask","labels"])

    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=3)

    model.to('cuda' if torch.cuda.is_available() else 'cpu')

    args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=train_batch,
        per_device_eval_batch_size=eval_batch,
        num_train_epochs=epochs,
        learning_rate=lr,
        evaluation_strategy='epoch',
        save_strategy='epoch',
        logging_strategy='steps',
        logging_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model='accuracy',
        greater_is_better=True,
        disable_tqdm=True,
    )

    trainer = Trainer(
        model=model,
        args=args,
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
