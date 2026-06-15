#!/usr/bin/env python3
import argparse
import math
import os
import time
from typing import Dict

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from datasets import load_dataset


class HFFinPhraseDataset(Dataset):
    def __init__(self, hf_dataset, split: str, max_len: int, tokenizer):
        self.hf = hf_dataset
        self.split = split
        self.max_len = max_len
        self.tokenizer = tokenizer
        self._len = len(self.hf[split])

    def __len__(self):
        return self._len

    def __getitem__(self, idx):
        row = self.hf[self.split][idx]
        text = row['sentence']
        label = int(row['label'])
        enc = self.tokenizer(text, padding='max_length', truncation=True, max_length=self.max_len, return_tensors='pt')
        input_ids = enc['input_ids'].squeeze(0)
        attention_mask = enc['attention_mask'].squeeze(0)
        return {'input_ids': input_ids, 'attention_mask': attention_mask, 'labels': torch.tensor(label, dtype=torch.long)}


def accuracy(preds, labels):
    pred_ids = preds.argmax(dim=-1)
    return (pred_ids == labels).float().mean().item()


def train_config(config: Dict):
    model_name = config['model_name']
    max_len = config['max_len']
    train_batch = config['train_batch']
    eval_batch = config['eval_batch']
    epochs = config['epochs']
    lr = config['lr']
    ds = load_dataset('atrost/financial_phrasebank', 'default')
    train_ds = ds['train']
    valid_ds = ds['validation']

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    train_tok = train_ds.map(lambda b: {'sentence': b['sentence'], 'label': b['label']}, batched=False)
    valid_tok = valid_ds.map(lambda b: {'sentence': b['sentence'], 'label': b['label']}, batched=False)

    train_loader = DataLoader(HFFinPhraseDataset(train_ds, 'train', max_len, tokenizer), batch_size=train_batch, shuffle=True)
    valid_loader = DataLoader(HFFinPhraseDataset(valid_ds, 'validation', max_len, tokenizer), batch_size=eval_batch)

    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=3)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    for epoch in range(epochs):
        model.train()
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
        model.eval()
        with torch.no_grad():
            all_preds = []
            all_labels = []
            for batch in valid_loader:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['labels'].to(device)
                out = model(input_ids=input_ids, attention_mask=attention_mask)
                all_preds.append(out.logits.cpu())
                all_labels.append(labels.cpu())
            preds = torch.cat(all_preds, dim=0)
            labels = torch.cat(all_labels, dim=0)
            acc = accuracy(preds, labels)
        print(f"Epoch {epoch+1}/{epochs} - loss={avg_loss:.4f} - val_acc={acc:.4f}")
    outdir = f"fin_sentiment_finbert_local_lr{lr}"
    os.makedirs(outdir, exist_ok=True)
    model.save_pretrained(outdir)
    tokenizer.save_pretrained(outdir)
    print(f"Saved FinBERT-like model to {outdir}")
    return acc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_name', type=str, default='yiyanghkust/finbert-base-uncased')
    parser.add_argument('--max_len', type=int, default=64)
    parser.add_argument('--train_batch', type=int, default=16)
    parser.add_argument('--eval_batch', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--lr', type=float, default=2e-5)
    args = parser.parse_args()

    cfg = {
        'model_name': args.model_name,
        'max_len': args.max_len,
        'train_batch': args.train_batch,
        'eval_batch': args.eval_batch,
        'epochs': args.epochs,
        'lr': args.lr
    }
    train_config(cfg)

if __name__ == '__main__':
    main()
