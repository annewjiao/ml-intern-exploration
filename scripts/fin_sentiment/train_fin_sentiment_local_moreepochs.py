#!/usr/bin/env python3
import argparse
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from datasets import load_dataset
import numpy as np


def accuracy(preds, labels):
    pred_ids = preds.argmax(dim=-1)
    return (pred_ids == labels).float().mean().item()


class HFToTorchDataset(Dataset):
    def __init__(self, hf_ds, split, max_len, tokenizer):
        self.hf_ds = hf_ds
        self.split = split
        self.max_len = max_len
        self.tokenizer = tokenizer
        self.len = len(hf_ds[split])
    def __len__(self):
        return self.len
    def __getitem__(self, idx):
        row = self.hf_ds[self.split][idx]
        text = row['sentence']
        label = int(row['label'])
        enc = self.tokenizer(text, padding='max_length', truncation=True, max_length=self.max_len, return_tensors='pt')
        input_ids = enc['input_ids'].squeeze(0)
        attention_mask = enc['attention_mask'].squeeze(0)
        return {'input_ids': input_ids, 'attention_mask': attention_mask, 'labels': torch.tensor(label, dtype=torch.long)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_name', type=str, default='bert-base-uncased')
    parser.add_argument('--max_len', type=int, default=64)
    parser.add_argument('--train_batch', type=int, default=16)
    parser.add_argument('--eval_batch', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=6)
    parser.add_argument('--lr', type=float, default=2e-5)
    parser.add_argument('--output_dir', type=str, default='fin_sentiment_local_moreepochs')
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    ds = load_dataset('atrost/financial_phrasebank', 'default')
    train_ds = ds['train']
    valid_ds = ds['validation']

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    train_loader = DataLoader(HFToTorchDataset(train_ds, 'train', args.max_len, tokenizer), batch_size=args.train_batch, shuffle=True)
    valid_loader = DataLoader(HFToTorchDataset(valid_ds, 'validation', args.max_len, tokenizer), batch_size=args.eval_batch)

    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=3)
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    for epoch in range(args.epochs):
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
            labs = torch.cat(all_labels, dim=0)
            acc = accuracy(preds, labs)
        print(f"Epoch {epoch+1}/{args.epochs} - loss={avg_loss:.4f} - val_acc={acc:.4f}")
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved model to {args.output_dir}")

if __name__ == '__main__':
    main()
