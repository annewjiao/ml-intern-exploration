#!/usr/bin/env python3
import argparse
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
from torch.utils.data import DataLoader, Dataset


def tokenize(batch, tokenizer, max_len):
    return tokenizer(batch["sentence"], padding='max_length', truncation=True, max_length=max_len)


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
    parser.add_argument('--model_name', type=str, default='yiyanghkust/finbert-base-uncased')
    parser.add_argument('--max_len', type=int, default=64)
    parser.add_argument('--train_batch', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--lr', type=float, default=2e-5)
    parser.add_argument('--output_dir', type=str, default='fin_sentiment_finbert_small')
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    ds = load_dataset('atrost/financial_phrasebank', 'default')
    train_ds = ds['train']
    valid_ds = ds['validation']
    test_ds = ds['test']

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    train_loader = DataLoader(HFToTorchDataset(train_ds, 'train', args.max_len, tokenizer), batch_size=args.train_batch, shuffle=True)
    valid_loader = DataLoader(HFToTorchDataset(valid_ds, 'validation', args.max_len, tokenizer), batch_size=32)
    test_loader = DataLoader(HFToTorchDataset(test_ds, 'test', args.max_len, tokenizer), batch_size=32)

    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=3)
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    total_steps = len(train_loader) * args.epochs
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
            preds = []
            labs = []
            for batch in valid_loader:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['labels'].to(device)
                out = model(input_ids=input_ids, attention_mask=attention_mask)
                preds.append(out.logits.cpu())
                labs.append(labels.cpu())
            preds = torch.cat(preds, dim=0)
            labs = torch.cat(labs, dim=0)
            acc = accuracy(preds, labs)
        print(f"Epoch {epoch+1}/{args.epochs} - loss={avg_loss:.4f} - val_acc={acc:.4f}")
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved FinBERT-small to {args.output_dir}")

if __name__ == '__main__':
    main()
