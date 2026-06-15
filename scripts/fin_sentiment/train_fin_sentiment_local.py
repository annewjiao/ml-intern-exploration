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


def convert_examples_to_features(examples, tokenizer, max_len):
    # Tokenize already handled by dataset.map for speed; this function is not used directly
    return None


class HFFinPhraseDataset(Dataset):
    def __init__(self, hf_dataset, split: str, max_len: int, tokenizer):
        self.hf = hf_dataset
        self.split = split
        self.max_len = max_len
        self.tokenizer = tokenizer
        # warmup: ensure dataset is loaded
        self._len = len(self.hf[split])

    def __len__(self):
        return self._len

    def __getitem__(self, idx):
        row = self.hf[self.split][idx]
        # Expect fields: input_ids, attention_mask if pre-tokenized; otherwise, fallback to tokenize here
        if 'input_ids' in row:
            input_ids = torch.tensor(row['input_ids'], dtype=torch.long)
            attention_mask = torch.tensor(row['attention_mask'], dtype=torch.long)
            label = torch.tensor(row['label'], dtype=torch.long)
            return {'input_ids': input_ids, 'attention_mask': attention_mask, 'labels': label}
        else:
            text = row['sentence']
            encoding = self.tokenizer(text, padding='max_length', truncation=True, max_length=self.max_len, return_tensors='pt')
            return {
                'input_ids': encoding['input_ids'].squeeze(0),
                'attention_mask': encoding['attention_mask'].squeeze(0),
                'labels': torch.tensor(row['label'], dtype=torch.long)
            }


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
    # Tokenize label-free; we rely on pre-tokenized dataset if available
    # Prepare datasets for PyTorch loader
    train_tokenized = train_ds.map(lambda x: {'sentence': x['sentence'], 'label': x['label']}, batched=False)
    valid_tokenized = valid_ds.map(lambda x: {'sentence': x['sentence'], 'label': x['label']}, batched=False)

    # Save to temporary in-memory structure (we'll wrap with a simple PyTorch dataset that uses item indexing on the HF dataset)
    train_loader = DataLoader(HFFinPhraseDataset(ds, 'train', max_len, tokenizer), batch_size=train_batch, shuffle=True)
    valid_loader = DataLoader(HFFinPhraseDataset(ds, 'validation', max_len, tokenizer), batch_size=eval_batch)

    # Model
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
        # Evaluate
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
    # Save model
    outdir = f"fin_sentiment_local_{model_name.replace('/', '_')}_lr{lr}"
    os.makedirs(outdir, exist_ok=True)
    model.save_pretrained(outdir)
    tokenizer.save_pretrained(outdir)
    print(f"Saved model to {outdir}")
    return acc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=int, default=1, help='config id 1/2/3')
    args = parser.parse_args()

    configs = {
        1: {'id':1, 'model_name':'bert-base-uncased', 'max_len':64, 'train_batch':16, 'eval_batch':32, 'epochs':4, 'lr':2e-5},
        2: {'id':2, 'model_name':'distilbert-base-uncased', 'max_len':64, 'train_batch':16, 'eval_batch':32, 'epochs':4, 'lr':2e-5},
        3: {'id':3, 'model_name':'bert-base-uncased', 'max_len':64, 'train_batch':8, 'eval_batch':32, 'epochs':3, 'lr':3e-5},
    }
    cfg = configs[args.config]
    acc = train_config(cfg)
    print(f"Config {cfg['id']} final val acc: {acc}")

if __name__ == '__main__':
    main()
