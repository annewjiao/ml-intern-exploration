#!/usr/bin/env python3
"""
Lightweight local fine-tuning loop for Financial Phrase Bank 3-class sentiment.
This uses HuggingFace tokenization + PyTorch training loop (no HF Trainer) to maximize compatibility.
"""
import argparse
import math
import os
from typing import List

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from datasets import load_dataset

# Simple dataset wrapper to yield input tensors
class HFSeqDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels
    def __len__(self):
        return len(self.labels)
    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def compute_accuracy(preds, labels):
    pred_ids = preds.argmax(-1)
    return (pred_ids == labels).float().mean().item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_name', type=str, default='bert-base-uncased')
    parser.add_argument('--max_len', type=int, default=64)
    parser.add_argument('--train_batch', type=int, default=16)
    parser.add_argument('--eval_batch', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=4)
    parser.add_argument('--lr', type=float, default=2e-5)
    parser.add_argument('--output_dir', type=str, default='fin_sentiment_py')
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Using device: {device}')

    # Load dataset
    ds = load_dataset('atrost/financial_phrasebank', 'default')
    train = ds['train']
    valid = ds['validation']

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    def tokenize(batch):
        return tokenizer(batch['sentence'], padding='max_length', truncation=True, max_length=args.max_len)
    train_enc = train.map(tokenize, batched=True)
    valid_enc = valid.map(tokenize, batched=True)

    # Convert to PyTorch tensors
    train_texts = train_enc['input_ids']
    train_masks = train_enc['attention_mask']
    train_labels = train_enc['label']
    valid_texts = valid_enc['input_ids']
    valid_masks = valid_enc['attention_mask']
    valid_labels = valid_enc['label']

    # Build datasets
    def to_tensors(ids, masks, labels):
        enc = {
            'input_ids': torch.tensor(ids, dtype=torch.long),
            'attention_mask': torch.tensor(masks, dtype=torch.long)
        }
        dsizes = len(labels)
        y = torch.tensor(labels, dtype=torch.long)
        return enc, y
    train_enc_dict, train_y = to_tensors(train_texts, train_masks, train_labels)
    valid_enc_dict, valid_y = to_tensors(valid_texts, valid_masks, valid_labels)

    train_data = HFSeqDataset(train_texts, list(train_labels))
    valid_data = HFSeqDataset(valid_texts, list(valid_labels))

    train_loader = DataLoader(train_data, batch_size=args.train_batch, shuffle=True)
    valid_loader = DataLoader(valid_data, batch_size=args.eval_batch)

    # Model
    num_labels = 3
    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=num_labels)
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    total_steps = len(train_loader) * args.epochs
    criterion = nn.CrossEntropyLoss()

    model.train()
    for epoch in range(args.epochs):
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1}/{args.epochs} - loss: {avg_loss:.4f}")
        # evaluate after each epoch
        model.eval()
        with torch.no_grad():
            preds = []
            true = []
            for batch in valid_loader:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['labels'].to(device)
                out = model(input_ids=input_ids, attention_mask=attention_mask)
                preds.append(out.logits)
                true.append(labels)
            preds = torch.cat(preds, dim=0)
            true = torch.cat(true, dim=0)
            acc = compute_accuracy(preds, true)
        print(f"Validation accuracy: {acc:.4f}")
        model.train()

    # Save model
    os.makedirs(args.output_dir, exist_ok=True)
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved fine-tuned model to {args.output_dir}")

if __name__ == '__main__':
    main()
