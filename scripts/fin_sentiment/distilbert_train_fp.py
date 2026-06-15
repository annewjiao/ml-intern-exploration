#!/usr/bin/env python3
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
from datasets import load_dataset
import numpy as np

class FPBDataset(Dataset):
    def __init__(self, ds_split, max_len, tokenizer):
        self.ds = ds_split
        self.max_len = max_len
        self.tokenizer = tokenizer
        self.len = len(self.ds)
    def __len__(self):
        return self.len
    def __getitem__(self, idx):
        row = self.ds[idx]
        text = row['sentence']
        label = int(row['label'])
        enc = self.tokenizer(text, padding='max_length', truncation=True, max_length=self.max_len, return_tensors='pt')
        input_ids = enc['input_ids'].squeeze(0)
        attention_mask = enc['attention_mask'].squeeze(0)
        return {'input_ids': input_ids, 'attention_mask': attention_mask, 'labels': torch.tensor(label, dtype=torch.long)}

def accuracy(preds, labels):
    pred_ids = preds.argmax(dim=-1)
    return (pred_ids == labels).float().mean().item()


def main():
    model_name = 'distilbert-base-uncased'
    max_len = 64
    batch_size = 16
    epochs = 4
    lr = 2e-5
    outdir = 'distilbert_fp_config2'
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    ds = load_dataset('atrost/financial_phrasebank','default')
    train_ds = ds['train']
    valid_ds = ds['validation']

    tokenizer = DistilBertTokenizer.from_pretrained(model_name)
    train_ds_tok = train_ds
    valid_ds_tok = valid_ds

    train_loader = DataLoader(FPBDataset(train_ds_tok, max_len, tokenizer), batch_size=batch_size, shuffle=True)
    valid_loader = DataLoader(FPBDataset(valid_ds_tok, max_len, tokenizer), batch_size=batch_size)

    model = DistilBertForSequenceClassification.from_pretrained(model_name, num_labels=3)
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
            preds = np.concatenate([p.numpy() for p in all_preds], axis=0)
            labels = np.concatenate([l.numpy() for l in all_labels], axis=0)
            acc = (preds.argmax(axis=1) == labels).mean()
        print(f"Epoch {epoch+1}/{epochs} - loss={avg_loss:.4f} - val_acc={acc:.4f}")
    model.save_pretrained(outdir)
    tokenizer.save_pretrained(outdir)
    print(f"Saved DistilBERT FPB model to {outdir}")

if __name__ == '__main__':
    main()
