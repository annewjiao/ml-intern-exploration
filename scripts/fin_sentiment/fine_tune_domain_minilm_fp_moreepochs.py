#!/usr/bin/env python3
import torch
from torch.utils.data import DataLoader, Dataset
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification
from datasets import load_dataset

class FPBTextDataset(Dataset):
    def __init__(self, ds_split, tokenizer, max_len=64):
        self.texts = ds_split['sentence']
        self.labels = ds_split['label']
        self.tokenizer = tokenizer
        self.max_len = max_len
    def __len__(self):
        return len(self.labels)
    def __getitem__(self, idx):
        text = self.texts[idx]
        label = int(self.labels[idx])
        enc = self.tokenizer(text, padding='max_length', truncation=True, max_length=self.max_len, return_tensors='pt')
        input_ids = enc['input_ids'].squeeze(0)
        attention_mask = enc['attention_mask'].squeeze(0)
        return {'input_ids': input_ids, 'attention_mask': attention_mask, 'labels': torch.tensor(label, dtype=torch.long)}

def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    base_model_dir = 'finbert_domain_minilm_large_corrected'
    tokenizer = AutoTokenizer.from_pretrained(base_model_dir)
    base = AutoModel.from_pretrained(base_model_dir)
    hidden_size = base.config.hidden_size
    classifier = nn.Linear(hidden_size, 3).to(device)

    ds = load_dataset('atrost/financial_phrasebank','default')
    train_ds = ds['train']
    valid_ds = ds['validation']
    test_ds = ds['test']

    train_loader = DataLoader(FPBTextDataset(train_ds, tokenizer, max_len=64), batch_size=8, shuffle=True)
    valid_loader = DataLoader(FPBTextDataset(valid_ds, tokenizer, max_len=64), batch_size=32)
    test_loader = DataLoader(FPBTextDataset(test_ds, tokenizer, max_len=64), batch_size=32)

    base.to(device)
    base.train()
    classifier.train()
    optimizer = torch.optim.AdamW(list(base.parameters()) + list(classifier.parameters()), lr=2e-5)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(4):  # more epochs
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            out = base(input_ids=input_ids, attention_mask=attention_mask)
            cls = out.last_hidden_state[:,0,:]
            logits = classifier(cls)
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print("Epoch", epoch+1, "loss", total_loss/len(train_loader))

    # Evaluate on test
    base.eval(); classifier.eval()
    total=0; correct=0
    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            out = base(input_ids=input_ids, attention_mask=attention_mask)
            cls = out.last_hidden_state[:,0,:]
            logits = classifier(cls)
            pred = logits.argmax(dim=-1)
            total += labels.size(0)
            correct += (pred == labels).sum().item()
    acc = correct/total if total>0 else 0.0
    print(f"FPB test accuracy with domain-minilm-large-corrected base (more epochs): {acc:.4f}")

if __name__ == '__main__':
    main()
