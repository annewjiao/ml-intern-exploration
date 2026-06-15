#!/usr/bin/env python3
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, BertForMaskedLM, DataCollatorForLanguageModeling, TrainingArguments, Trainer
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
    base_model = 'bert-base-uncased'
    ds = load_dataset('atrost/financial_phrasebank','default')
    # Use a larger subset for longer MLM pretraining
    texts = ds['train']['sentence'][:2000]  # 2k samples
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    dataset = FPBMLMDataset(texts, tokenizer, max_len=64)
    loader = DataLoader(dataset, batch_size=8, shuffle=True)

    model = BertForMaskedLM.from_pretrained(base_model)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device)

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=True, mlm_probability=0.15)
    train_args = TrainingArguments(
        output_dir='finbert_domain_mlm_moderate',
        num_train_epochs=2,
        per_device_train_batch_size=8,
        learning_rate=3e-5,
        logging_steps=50,
        save_strategy='epoch',
        weight_decay=0.01,
        disable_tqdm=True
    )

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=dataset,
        data_collator=data_collator
    )

    trainer.train()
    trainer.save_model()
    print("Domain MLM moderate pilot finished: finbert_domain_mlm_moderate")

if __name__ == '__main__':
    main()
