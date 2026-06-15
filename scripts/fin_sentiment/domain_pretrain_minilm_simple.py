#!/usr/bin/env python3
"""
Lightweight Fin-MLM pretraining pilot (domain-adaptive MLM) using BertForMaskedLM on a small FPB subset.
This is a minimal local pilot to gauge feasibility before larger runs.
"""
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertForMaskedLM
from datasets import load_dataset
import random

class FPBMLMDataset(Dataset):
    def __init__(self, texts, tokenizer, max_len=64, mlm_prob=0.15):
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.mlm_prob = mlm_prob
    def __len__(self):
        return len(self.texts)
    def __getitem__(self, idx):
        text = self.texts[idx]
        enc = self.tokenizer(text, padding='max_length', truncation=True, max_length=self.max_len, return_tensors='pt')
        input_ids = enc['input_ids'].squeeze(0).clone()
        attention_mask = enc['attention_mask'].squeeze(0)
        # Create MLM labels: -100 means ignore in loss
        labels = input_ids.clone()
        # mask tokens with probability mlm_prob (avoid masking special tokens)
        special_mask = (input_ids == self.tokenizer.cls_token_id) | (input_ids == self.tokenizer.sep_token_id) | (input_ids == self.tokenizer.pad_token_id)
        prob_mask = torch.rand(input_ids.shape, dtype=torch.float32) < self.mlm_prob
        mask_positions = (~special_mask) & prob_mask
        labels[~mask_positions] = -100  # ignore non-masked tokens
        # 80% replace masked with [MASK], 10% random token, 10% keep original
        masked_input_ids = input_ids.clone()
        mask_token_id = self.tokenizer.mask_token_id
        for i in range(input_ids.size(0)):
            if mask_positions[i].item():
                r = random.random()
                if r < 0.8:
                    masked_input_ids[i] = mask_token_id
                elif r < 0.9:
                    masked_input_ids[i] = random.randint(0, self.tokenizer.vocab_size-1)
                else:
                    masked_input_ids[i] = input_ids[i]
        return {
            'input_ids': masked_input_ids,
            'labels': labels,
            'attention_mask': attention_mask
        }

def main():
    model_name = 'bert-base-uncased'
    max_len = 64
    batch_size = 8
    epochs = 1

    # Load a finance corpus subset: Financial PhraseBank train sentences
    ds = load_dataset('atrost/financial_phrasebank','default')
    texts = ds['train']['sentence']
    if len(texts) > 2000:
        texts = texts[:2000]
    tokenizer = BertTokenizer.from_pretrained(model_name)
    dataset = FPBMLMDataset(texts, tokenizer, max_len=max_len, mlm_prob=0.15)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = BertForMaskedLM.from_pretrained(model_name)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)

    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for batch in loader:
            optimizer.zero_grad()
            input_ids = batch['input_ids'].to(device)
            labels = batch['labels'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"MLM Epoch {epoch+1}/{epochs} - loss={total_loss/len(loader):.4f}")
    outdir = 'finbert_domain_minilm_simple'
    model.save_pretrained(outdir)
    tokenizer.save_pretrained(outdir)
    print(f"Domain MLM pretraining pilot finished. Output at {outdir}")

if __name__ == '__main__':
    main()
