#!/usr/bin/env python3
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
import torch
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def build_small_dataset():
    texts = ["I love this product.", "This is terrible.", "Amazing experience, would buy again.", "Not good, very disappointing."]
    labels = [1, 0, 1, 0]
    ds = Dataset.from_dict({"text": texts, "labels": labels})
    return ds


def main():
    model_name = "distilbert-base-uncased"
    ds = build_small_dataset()

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    def tokenize(batch):
        return tokenizer(batch["text"], padding="max_length", truncation=True, max_length=64)
    tokenized = ds.map(tokenize, batched=True)
    tokenized = tokenized.remove_columns([c for c in tokenized.column_names if c not in ["input_ids", "attention_mask", "labels"]])
    tokenized.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    train_args = TrainingArguments(
        output_dir="./minimal_results2",
        evaluation_strategy="epoch" if hasattr(TrainingArguments, 'evaluation_strategy') else None,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        num_train_epochs=3,
        learning_rate=2e-5,
        weight_decay=0.01,
        logging_dir='./minimal_logs2',
        logging_steps=1,
        logging_first_step=True,
        disable_tqdm=True,
        push_to_hub=False
    )
    trainer = Trainer(model=model, args=train_args, train_dataset=tokenized, eval_dataset=tokenized, tokenizer=tokenizer)
    trainer.train()
    logger.info("Minimal2 training finished.")


if __name__ == "__main__":
    main()
