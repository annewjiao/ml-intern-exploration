#!/usr/bin/env python3
import torch
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset

class TestDataset(Dataset):
    def __init__(self, sentences, labels, tokenizer, max_len=64):
        self.sentences = sentences
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len
    def __len__(self):
        return len(self.labels)
    def __getitem__(self, idx):
        text = self.sentences[idx]
        label = int(self.labels[idx])
        enc = self.tokenizer(text, padding='max_length', truncation=True, max_length=self.max_len, return_tensors='pt')
        input_ids = enc['input_ids'].squeeze(0)
        attention_mask = enc['attention_mask'].squeeze(0)
        return {'input_ids': input_ids, 'attention_mask': attention_mask, 'labels': torch.tensor(label, dtype=torch.long)}

def accuracy(preds, labels):
    pred_ids = preds.argmax(dim=-1)
    return (pred_ids == labels).float().mean().item()


def main():
    model_dir = 'distilbert_fp_config2'
    max_len = 64
    batch_size = 32

    ds = load_dataset('atrost/financial_phrasebank','default')
    test_ds = ds['test']
    sentences = test_ds['sentence']
    labels = test_ds['label']

    tokenizer = DistilBertTokenizer.from_pretrained(model_dir)
    test_dataset = TestDataset(sentences, labels, tokenizer, max_len=max_len)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)

    model = DistilBertForSequenceClassification.from_pretrained(model_dir, num_labels=3)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device)
    model.eval()

    all_preds = []
    all_labels = []
    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            all_preds.append(logits.cpu())
            all_labels.append(labels.cpu())
    preds = torch.cat(all_preds, dim=0)
    labs = torch.cat(all_labels, dim=0)
    acc = accuracy(preds, labs)
    print(f"DistilBERT FPB test accuracy: {acc:.4f}")

if __name__ == '__main__':
    main()
