#!/usr/bin/env python3
"""
Corrected large-domain MLM pretraining pilot for FinBERT-like domain adaptation.
This uses Bert-base-uncased, with a proper Trainer API call (no tokenizer kw) and
DataCollatorForLanguageModeling. It trains on FPB train sentences (subset) as a finance corpus.
"""
import random
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertForMaskedLM, DataCollatorForLanguageModeling, TrainingArguments, Trainer
from datasets import load_dataset

class FPBMLMDataset(Dataset):
    def __init__(self, texts, tokenizer, max_len=64):
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_len = max_len
    def __len__(self):
        return len(self.texts)
    def __getitem__(self, idx):
        text = self.texts[idx]
        enc = self.tokenizer(text, padding='max_length', truncation=True, max_length=self.max_len, return_tensors='pt')
        input_ids = enc['input_ids'].squeeze(0)
        attention_mask = enc['attention_mask'].squeeze(0)
        return {'input_ids': input_ids, 'attention_mask': attention_mask}

def main():
    model_name = 'bert-base-uncased'
    max_len = 64
    batch_size = 8
    epochs = 2
    lr = 5e-5
    output_dir = 'finbert_domain_minilm_large_corrected'

    ds = load_dataset('atrost/financial_phrasebank','default')
    train_texts = ds['train']['sentence']
    if len(train_texts) > 3000:
        train_texts = train_texts[:3000]

    tokenizer = BertTokenizer.from_pretrained(model_name)
    dataset = FPBMLMDataset(train_texts, tokenizer, max_len=max_len)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = BertForMaskedLM.from_pretrained(model_name)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device)

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=True, mlm_probability=0.15)

    train_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        learning_rate=lr,
        logging_steps=50,
        disable_tqdm=True,
        save_strategy='epoch',
        weight_decay=0.01,
    )

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=dataset,
        data_collator=data_collator,
    )

    trainer.train()
    trainer.save_model()
    print(f"Domain MLM large corrected pilot finished. Output at {output_dir}")

if __name__ == '__main__':
    main()
