#!/usr/bin/env python3
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, BertForSequenceClassification
from peft import LoraConfig, get_peft_model, TaskType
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

def simple_collate(batch):
    input_ids = torch.stack([b['input_ids'] for b in batch])
    attention_mask = torch.stack([b['attention_mask'] for b in batch])
    labels = torch.stack([b['labels'] for b in batch])
    return {'input_ids': input_ids, 'attention_mask': attention_mask, 'labels': labels}


def main():
    model_name = 'bert-base-uncased'
    max_len = 64
    batch_size = 8
    epochs = 4
    lr = 2e-5
    output_dir = 'loRA_fp_tune_final_bert'
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    ds = load_dataset('atrost/financial_phrasebank','default')
    train_split = ds['train']
    test_split = ds['test']

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    train_loader = DataLoader(FPBDataset(train_split, tokenizer, max_len=max_len), batch_size=batch_size, shuffle=True, collate_fn=simple_collate)
    test_loader = DataLoader(FPBDataset(test_split, tokenizer, max_len=max_len), batch_size=batch_size, shuffle=False, collate_fn=simple_collate)

    base_model = BertForSequenceClassification.from_pretrained(model_name, num_labels=3)
    base_model.to(device)

    # LoRA on many layers (broad)
    config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.1,
        target_modules=[f"encoder.layer.{i}.attention.self.query" for i in range(12)] +
                       [f"encoder.layer.{i}.attention.self.key" for i in range(12)] +
                       [f"encoder.layer.{i}.attention.self.value" for i in range(12)] +
                       [f"encoder.layer.{i}.attention.output.dense" for i in range(12)] +
                       [f"encoder.layer.{i}.output.dense" for i in range(12)],
        bias="none",
        task_type=TaskType.SEQ_CLS
    )

    peft_model = get_peft_model(base_model, config)
    peft_model.to(device)

    optimizer = torch.optim.AdamW(peft_model.parameters(), lr=lr)
    loss_fn = torch.nn.CrossEntropyLoss()

    peft_model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            outputs = peft_model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"LoRA FPB Final Bert Epoch {epoch+1}/{epochs} - loss={total_loss/len(train_loader):.4f}")

    # Evaluate on test
    peft_model.eval()
    test_ds = ds['test']
    test_dataset = FPBDataset(test_ds, tokenizer, max_len=max_len)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, collate_fn=simple_collate)
    correct = 0
    total = 0
    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            outputs = peft_model(input_ids=input_ids, attention_mask=attention_mask)
            pred = outputs.logits.argmax(dim=-1)
            total += labels.size(0)
            correct += (pred == labels).sum().item()
    acc = correct/total if total>0 else 0.0
    print(f"LoRA FPB Final Bert test accuracy: {acc:.4f}")

if __name__ == '__main__':
    main()
