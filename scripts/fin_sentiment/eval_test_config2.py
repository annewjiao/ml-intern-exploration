#!/usr/bin/env python3
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset

class HFTestDataset(Dataset):
    def __init__(self, sentences, labels, tokenizer, max_len):
        self.sentences = sentences
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len
    def __len__(self):
        return len(self.labels)
    def __getitem__(self, idx):
        enc = self.tokenizer(self.sentences[idx], padding='max_length', truncation=True, max_length=self.max_len, return_tensors='pt')
        input_ids = enc['input_ids'].squeeze(0)
        attention_mask = enc['attention_mask'].squeeze(0)
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return {'input_ids': input_ids, 'attention_mask': attention_mask, 'labels': label}

def accuracy(preds, labels):
    pred_ids = preds.argmax(dim=-1)
    return (pred_ids == labels).float().mean().item()

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_dir', type=str, required=True)
    parser.add_argument('--max_len', type=int, default=64)
    args = parser.parse_args()
    model_dir = args.model_dir
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, num_labels=3)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device)
    model.eval()

    ds = load_dataset('atrost/financial_phrasebank','default')
    test_ds = ds['test']
    sentences = test_ds['sentence']
    labels = test_ds['label']

    test_dataset = HFTestDataset(sentences, labels, tokenizer, args.max_len)
    test_loader = DataLoader(test_dataset, batch_size=32)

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
    pred_ids = preds.argmax(dim=-1)
    acc = (pred_ids == labs).float().mean().item()
    print(f"Test accuracy (config2): {acc:.4f}")

if __name__ == '__main__':
    main()
