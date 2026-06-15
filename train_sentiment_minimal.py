#!/usr/bin/env python3
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
import torch
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    model_name = "distilbert-base-uncased"
    texts = ["I loved this movie!", "This film was terrible.", "An excellent, uplifting story.", "Boring and slow."]
    labels = [1, 0, 1, 0]
    ds = Dataset.from_dict({"text": texts, "labels": labels})

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    def tokenize(batch):
        return tokenizer(batch["text"], padding="max_length", truncation=True, max_length=64)
    tokenized = ds.map(tokenize, batched=True)
    tokenized = tokenized.remove_columns([c for c in tokenized.column_names if c not in ["input_ids", "attention_mask", "labels"]])
    tokenized.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    train_args = TrainingArguments(
        output_dir="./minimal_results",
        evaluation_strategy="epoch",
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        num_train_epochs=1,
        logging_dir='./minimal_logs',
        logging_strategy='steps',
        logging_steps=1,
        logging_first_step=True,
        disable_tqdm=True,
        push_to_hub=False
    )
    trainer = Trainer(model=model, args=train_args, train_dataset=tokenized, eval_dataset=tokenized, tokenizer=tokenizer)
    trainer.train()


if __name__ == "__main__":
    main()
