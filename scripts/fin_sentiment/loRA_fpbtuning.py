#!/usr/bin/env python3
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, BertForSequenceClassification
from peft import LoraConfig, get_peft_model
from datasets import load_dataset

class FPBDataset(Dataset):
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
    model_name = 'bert-base-uncased'
    ds = load_dataset('atrost/financial_phrasebank','default')
    train_ds = ds['train']
    valid_ds = ds['validation']
    test_ds = ds['test']
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    train_loader = DataLoader(FPBDataset(train_ds, tokenizer), batch_size=8, shuffle=True)
    valid_loader = DataLoader(FPBDataset(valid_ds, tokenizer), batch_size=16)
    test_loader = DataLoader(FPBDataset(test_ds, tokenizer), batch_size=16)

    base_model = BertForSequenceClassification.from_pretrained(model_name, num_labels=3)
    config = LoraConfig(r=8, lora_alpha=16, target_modules=["encoder.layer.11.output.dense"], lora_dropout=0.1, bias="none", task_type="FEATURE_EXTRACTION")

    peft_model = get_peft_model(base_model, config)
    peft_model.print_trainable_parameters()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    peft_model.to(device)
    optimizer = torch.optim.AdamW(peft_model.parameters(), lr=2e-5)
    loss_fn = torch.nn.CrossEntropyLoss()

    peft_model.train()
    for batch in train_loader:
        optimizer.zero_grad()
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)
        outputs = peft_model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        break  # quick smoke test
    print("LoRA FPB fine-tune smoke test done (single batch).")

if __name__ == '__main__':
    main()
