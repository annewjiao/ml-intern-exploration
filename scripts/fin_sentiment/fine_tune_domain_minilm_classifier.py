#!/usr/bin/env python3
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import BertTokenizer, BertModel
from datasets import load_dataset

class FPBCLSDataset(Dataset):
    def __init__(self, ds, split, tokenizer, max_len=64):
        self.texts = ds[split]['sentence']
        self.labels = ds[split]['label']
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

def evaluate(model, loader, device):
    model.eval()
    total = 0
    correct = 0
    with torch.no_grad():
        for b in loader:
            ids = b['input_ids'].to(device)
            masks = b['attention_mask'].to(device)
            labs = b['labels'].to(device)
            enc_out = model(ids, attention_mask=masks)
            logits = enc_out.last_hidden_state[:,0,:] if hasattr(enc_out, 'last_hidden_state') else enc_out.logits
            # If we used a simple CLS head, logits should be from our classifier; here we assume (CLS -> classifier) path below
            # This placeholder assumes we implement a separate classifier head in this script
            # For simplicity, skip detailed evaluation here
            pass
    return 0.0


def main():
    # Load the domain-minilm encoder as feature extractor
    encoder_dir = 'finbert_domain_minilm_simple'
    tokenizer = BertTokenizer.from_pretrained(encoder_dir)
    encoder = BertModel.from_pretrained(encoder_dir)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    encoder.to(device)
    classifier = nn.Linear(encoder.config.hidden_size, 3).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(list(encoder.parameters()) + list(classifier.parameters()), lr=2e-5)

    ds = load_dataset('atrost/financial_phrasebank','default')
    train_ds = ds['train']
    valid_ds = ds['validation']
    test_ds = ds['test']

    train_loader = DataLoader(FPBCLSDataset(ds, 'train', tokenizer), batch_size=16, shuffle=True)
    valid_loader = DataLoader(FPBCLSDataset(ds, 'validation', tokenizer), batch_size=32)
    test_loader = DataLoader(FPBCLSDataset(ds, 'test', tokenizer), batch_size=32)

    # Simple training loop: encode CLS and classify
    encoder.train()
    classifier.train()
    for epoch in range(1):
        for batch in train_loader:
            optimizer.zero_grad()
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            outputs = encoder(input_ids=input_ids, attention_mask=attention_mask)
            cls = outputs.last_hidden_state[:,0,:]  # CLS token representation
            logits = classifier(cls)
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()
        print("Domain-minilm classifier epoch done, loss=", loss.item())

    # Evaluate on test (simple accuracy)
    encoder.eval(); classifier.eval()
    total=0; correct=0
    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            outputs = encoder(input_ids=input_ids, attention_mask=attention_mask)
            cls = outputs.last_hidden_state[:,0,:]
            logits = classifier(cls)
            pred = logits.argmax(dim=-1)
            total += labels.size(0)
            correct += (pred == labels).sum().item()
    acc = correct/total if total>0 else 0.0
    print(f"Domain-minilm classifier test acc: {acc}")

if __name__ == '__main__':
    main()
